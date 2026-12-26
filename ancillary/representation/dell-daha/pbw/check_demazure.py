"""Exact tests of the multiplicative Demazure convention on a spectral torus.

Standard library only. Graph coefficients are evaluated at two rational
points with no affine collisions. Each point gives a numerical specialization
over the rationals, not an identity check in a rational function field.
Run with assertions enabled: python3 check_demazure.py
"""
from collections import defaultdict
from fractions import Fraction as F
from functools import lru_cache
from itertools import combinations, product

assert __debug__, "These checks require assertions."
MAX_LENGTH = 6


def check(q, point):
    n = len(point)
    # w sends the variables to q^h y_j, recorded in target slot order.
    one = tuple((j, 0) for j in range(n))
    ident = {one: F(1)}

    @lru_cache(None)
    def vals(w):
        return tuple(q**h * point[j] for j, h in w)

    def bump(pair, step):
        j, h = pair
        return j, h + step

    @lru_cache(None)
    def rot(w, step):
        if step == 1:
            return (bump(w[-1], -1),) + w[:-1]
        assert step == -1
        return w[1:] + (bump(w[0], 1),)

    @lru_cache(None)
    def refl(w, i):
        v = list(w)
        if i == 0:
            v[0], v[-1] = bump(w[-1], -1), bump(w[0], 1)
        else:
            v[i-1], v[i] = w[i], w[i-1]
        return tuple(v)

    @lru_cache(None)
    def root(w, i):
        y = vals(w)
        return y[i-1] / y[i] if i else y[-1] / (q*y[0])

    @lru_cache(None)
    def dem(w, i):
        return 1 / (1 - root(w, i))

    def append(op, i):
        # Right multiplication by d_i = (1-s_i)/(1-a_i).
        out = defaultdict(F)
        for w, c in op.items():
            term = c * dem(w, i)
            out[w] += term
            out[refl(w, i)] -= term
        return {g: c for g, c in out.items() if c}

    def rotate(op, step):
        return {rot(w, step): c for w, c in op.items()}

    def word(*letters):
        op = ident
        for i in letters:
            op = append(op, i)
        return op

    @lru_cache(None)
    def inversions(w):
        # Compute I(w) independently of a reduced expression by testing
        # positivity of a=q^(-m)y_i/y_j and negativity of w^(-1)a.
        pos = {j: (slot, h) for slot, (j, h) in enumerate(w)}
        inv = []
        for i, (u, h) in pos.items():
            for j, (v, k) in pos.items():
                if i == j:
                    continue
                for m in range(int(i > j), k-h+1):
                    if m+h-k < 0 or (m+h-k == 0 and u > v):
                        inv.append((i, j, m))
        return tuple(inv)

    def lead(w):
        c = F(1)
        for i, j, m in inversions(w):
            c /= q**(-m)*point[i]/point[j] - 1
        return c

    nodes = range(n)
    for i in nodes:
        assert word(i, i) == word(i)
        assert rotate(append(rotate(ident, 1), i), -1) == word((i-1) % n)
        for j, exponent in product(nodes, (1, -1)):
            # d_i f = s_i(f) d_i + (f-s_i(f))/(1-a_i).
            di = word(i)
            left = {g: c*vals(g)[j]**exponent for g, c in di.items()}
            s_f = vals(refl(one, i))[j]**exponent
            right = {g: c*s_f for g, c in di.items()}
            right[one] += (point[j]**exponent-s_f)*dem(one, i)
            assert left == right
    w = one
    for _ in nodes:
        w = rot(w, 1)
    assert vals(w) == tuple(y / q for y in point)

    braids, commutes = 0, 0
    for i, j in combinations(nodes, 2):
        if n == 2:
            # The two affine A1 nodes generate the infinite dihedral group.
            assert word(i, j, i) != word(j, i, j)
            assert word(i, j) != word(j, i)
        elif (j-i) in (1, n-1):
            assert word(i, j, i) == word(j, i, j)
            braids += 1
        else:
            assert word(i, j) == word(j, i)
            commutes += 1

    # Include all reduced expressions, not only one choice per group element.
    # Require a unique top graph and the expected coefficient. Right rotation
    # by Pi^m preserves the inversion roots, checked for m=-1,0,1.
    seen = {}
    words = [0] * (MAX_LENGTH+1)
    distinct = [0] * (MAX_LENGTH+1)
    top_checks = 0

    def walk(w, op, length):
        nonlocal top_checks
        words[length] += 1
        if w in seen:
            assert op == seen[w]
        else:
            seen[w] = op
            distinct[length] += 1
            for step in (-1, 0, 1):
                v = rot(w, step) if step else w
                rotated = rotate(op, step) if step else op
                assert len(inversions(v)) == length
                assert set(inversions(v)) == set(inversions(w))
                assert rotated[v] == lead(v)
                assert all(len(inversions(g)) < length for g in rotated if g != v)
                top_checks += 1
        if length < MAX_LENGTH:
            for i in nodes:
                v = refl(w, i)
                if len(inversions(v)) == length + 1:
                    walk(v, append(op, i), length+1)

    walk(one, ident, 0)
    # Affine type A growth series (1+z+...+z^(n-1))/(1-z)^(n-1).
    from math import comb
    assert distinct == [sum(comb(d-i+n-2, n-2) for i in range(min(d,n-1)+1))
                        for d in range(MAX_LENGTH+1)]
    return words, distinct, top_checks, braids, commutes


if __name__ == "__main__":
    samples = ((3, (2, 5, 7, 11)), (5, (2, 3, 7, 13)))
    print("Exact rational graph tests at two collision-free points per rank.")
    print("All counts below are per point and include the affine node.")
    for n in (2, 3, 4):
        results = [check(F(q), tuple(map(F, y[:n]))) for q, y in samples]
        assert results[0] == results[1]
        words, distinct, tops, braids, commutes = results[0]
        print("N =", n)
        print("  idempotence:", n, "rotation:", n, "Leibniz:", 2*n*n,
              "cyclic scaling: 1")
        print("  braids:", braids, "commuting pairs:", commutes)
        if n == 2:
            print("  negative controls: no commutation or length-three braid in affine A1")
        print("  reduced expressions by length:", words, "total:", sum(words))
        print("  distinct elements by length:", distinct, "total:", sum(distinct))
        print("  leading graph tests with right rotations:", tops)
    print("All checks passed.")
