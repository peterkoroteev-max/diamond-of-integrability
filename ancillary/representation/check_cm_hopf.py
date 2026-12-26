"""Exact tests for Sec. 6.18. Python standard library, no convergence assumptions.

Test signed chamber offsets and the tensor-factor permutation on all words.
Compute Taylor coefficients of the two-body kernel in individual local
increments, test the two splittings and exhibit the collision ideal defect.
Check the shifted arguments in the reconstructed antipode on both contractions.
"""
from collections import Counter
from fractions import Fraction as Q
from itertools import product, permutations
from math import comb


def test_offsets():
    checks = 0
    for a, b, c in product(range(-3, 4), repeat=3):
        # F on (a,b), F on (a+b,c), then the other parenthesization.
        assert (0, a, a+b) == (0, a, b+a)
        # R between a+b and c, and between a and b+c.
        assert (c, c, -a-b) == tuple(x+y for x, y in zip((c, 0, -a), (0, c, -b)))
        assert (b+c, -a, -a) == tuple(x+y for x, y in zip((b, -a, 0), (c, 0, -a)))
        checks += 1
    print(f"Signed block degrees: {checks} triples, both hexagons.")


def test_frame():
    checks = 0
    for n in range(2, 6):
        names = tuple(range(n))
        for start in permutations(names):
            offsets = tuple(start.index(t) for t in names)
            for cut in range(1, n):
                new_order = start[cut:] + start[:cut]
                shifted = tuple(v+(n-cut if v < cut else -cut) for v in offsets)
                assert tuple(sorted(names, key=shifted.__getitem__)) == new_order
                assert all(shifted[t] == new_order.index(t) for t in names)
        # Rename a monomial with unequal exponents by its color word.
        # The ordinary coefficient flip keeps exponents on persistent strands.
        exponents = (3, 5, 7, 11, 17)[:n]
        for word in permutations(names):
            for i in range(n-1):
                flip = names[:i]+(i+1, i)+names[i+2:]
                carried = dict(zip(flip, (exponents[j] for j in flip)))
                for perm in (names, flip):
                    result = tuple(carried[word[j]] for j in perm)
                    original = tuple(exponents[a] for a in word)
                    assert result == tuple(original[j] for j in perm)
                    checks += 1
    print(f"Distinct-color terms through rank 5: {checks} frame comparisons.")


def taylor(x, y, r, n):
    # omega^r and t^n for x(t)=x*(1+t), holding y fixed.
    # Constant elliptic order: y*x(t)/(x(t)-y)^2.
    if x == y and r == 0:
        return Q(0)
    if r == 0:
        a = Q(x, x-y)
        return Q(x*y, (x-y)**2)*((n+1)*(-a)**n + (n*(-a)**(n-1) if n else 0))
    return sum(m*(Q(x, y)**m*comb(m, n)
                  + Q(y, x)**m*(-1)**n*comb(m+n-1, n))
               for m in range(1, r+1) if r % m == 0)


def test_jets():
    checks = 0
    for centers in ((2, 3, 5), (2, 2, 5), (3, 3, 3), (2, 5, 3, 2, 7)):
        full = tuple(range(len(centers)))
        for r, n, a in product(range(5), range(4), full):
            def entry(i, j):
                # The regular power-sum term removes only i=j, even
                # when two different particle indices have equal centers.
                if i == j:
                    return Q(0)
                if a not in (i, j) and n:
                    return Q(0)
                if j == a:
                    i, j = j, i
                return taylor(centers[i], centers[j], r, n)
            def energy(rows):
                return sum((entry(i, j) for i in rows for j in rows), Q(0))/2
            def mix(rows, cols):
                return sum(entry(i, j) for i in rows for j in cols)
            A, B, C = full[:1], full[1:2], full[2:]
            internal = energy(A)+energy(B)+energy(C)
            assert energy(full) == internal+mix(A, B)+mix(A+B, C)
            assert energy(full) == internal+mix(A, B+C)+mix(B, C)
            checks += 1
        # L detects only the centers. The primitive rank changes sign.
        rank = len(full)
        L = sum(v*v for v in Counter(centers).values())
        B = L-rank
        antipode_B = L+rank
        assert (B == 0) == (len(set(centers)) == rank)
        assert antipode_B-B == 2*rank
    assert taylor(3, 3, 1, 0) == 2 and taylor(3, 3, 0, 0) == 0
    print(f"Jet kernel: {checks} triple splits, repeated centers included.")


def test_antipode_arguments():
    # One weight coordinate suffices, since the shifts are componentwise.
    tests = 0
    for p, q, w, alpha, gamma in product(range(-2, 3), repeat=5):
        # S(a b) in row i, column j with intermediate weight w.
        # The second operator has bidegree gamma, delta.
        delta = gamma + w - p
        lhs = (-p + alpha + gamma, -p + gamma)
        rhs = (delta-w+alpha, -p+gamma)
        assert lhs == rhs
        # m(id tensor S), followed by m(S tensor id) on the other ordering.
        eta = alpha + w - p
        assert -alpha-w+eta == -p
        assert eta == -p+alpha+w
        beta = alpha+q-p
        assert beta-q == alpha-p
        tests += 1
    print(f"Dual shifts and antipode contractions: {tests} scalar weight tests.")


if __name__ == "__main__":
    test_offsets()
    test_frame()
    test_jets()
    test_antipode_arguments()
