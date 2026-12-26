"""Exact finite tests of block crossings and Grekov-Zotov dilations.

No dependencies. Evaluate ordered words on a rational point in ranks 2--4.
Maps retain each final argument tuple. A product acts on argument tuples
from left to right. Positions are numbered from zero.
"""
from collections import Counter
from fractions import Fraction as F
from functools import lru_cache
from itertools import combinations, permutations, product
from math import prod

h, g = 3, 5
counts = Counter()


def add(store, key, value):
    if value:
        store[key] = store.get(key, 0) + value
        if not store[key]:
            del store[key]


def swap(c, i, j):
    d = list(c)
    d[i], d[j] = d[j], d[i]
    return tuple(d)


def move(c, i, n):
    return c[:i] + (c[i]+n*h,) + c[i+1:]


def crossing(A, B, n):
    return [(i, j, n) for i in A for j in reversed(B)]


def inverse(P):
    return [(i, j, -n) for i, j, n in reversed(P)]


def shift(A, n):
    return [(i, None, n) for i in A]


def mode(I, i, n):
    return crossing([i], I[:i], n) + shift([i], n) + crossing([i], I[i+1:], n)


def evaluate(c, word):
    state = {c: 1}
    for i, j, n in word:
        out = {}
        for x, coeff in state.items():
            if j is None:
                add(out, move(x, i, n), coeff)
            else:
                r = F(n*g, x[i]-x[j])
                add(out, x, coeff*(1+r))
                add(out, swap(x, i, j), -coeff*r)
        state = out
    return state


def test_crossings(c, n):
    I = tuple(range(len(c)))
    for p in range(1, len(I)):
        A, B = I[:p], I[p:]
        P = crossing(A, B, n)
        prefix = sum((mode(I, i, n) for i in reversed(A)), [])
        suffix = sum((mode(I, i, n) for i in B), [])
        assert evaluate(c, P + inverse(P)) == {c: 1}
        assert evaluate(c, prefix) == evaluate(c, shift(A, n) + P)
        assert evaluate(c, suffix) == evaluate(c, inverse(P) + shift(B, n))
        counts["two-block cuts"] += 1
    for i in I:
        left = crossing(I[:i], I[i:], n)
        right = crossing(I[:i+1], I[i+1:], n)
        assert evaluate(c, mode(I, i, n)) == evaluate(c, inverse(left)+shift([i], n)+right)
        counts["single modes"] += 1
    for p, q in combinations(range(1, len(I)), 2):
        A, B, C = I[:p], I[p:q], I[q:]
        left = crossing(A, B, n) + crossing(A+B, C, n)
        right = crossing(B, C, n) + crossing(A, B+C, n)
        assert evaluate(c, left) == evaluate(c, right)
        counts["three-block cocycles"] += 1


def ordered(sigma, x):
    # sigma maps local slots to their global positions.
    return tuple(x[sigma.index(i)] for i in range(len(x)))


def matrices(c, row, blocks, modes):
    # Independently propagate shuffle rows using S_i[ng] and pi_{nh}.
    state = {(row, c): 1}
    for a, n in modes:
        for i in list(reversed(range(a)))+[None]+list(reversed(range(a, len(c)-1))):
            out = {}
            for (sigma, x), coeff in state.items():
                if i is None:
                    y = move(x, sigma.index(0), n)
                    # Rotate global positions, then sort within each block.
                    p = tuple((t-1) % len(c) for t in sigma)
                    perm = [j for b in blocks for j in sorted(b, key=p.__getitem__)]
                    add(out, (tuple(p[j] for j in perm), tuple(y[j] for j in perm)), coeff)
                else:
                    j, k = sigma.index(i), sigma.index(i+1)
                    r = F(n*g, x[j]-x[k])
                    add(out, (sigma, x), coeff*r)
                    if any(j in b and k in b for b in blocks):
                        key = sigma, swap(x, j, k)
                    else:
                        key = swap(sigma, j, k), x
                    add(out, key, coeff*(1-r))
            state = out
    return state


def test_splits(c):
    I = tuple(range(len(c)))
    modes = [(i, (1, -1, 2, -2)[i]) for i in I]
    word = sum((mode(I, i, n) for i, n in modes), [])
    for p in range(1, len(c)):
        blocks = I[:p], I[p:]
        for row in permutations(I):
            if any(tuple(sorted(row[i] for i in b)) != tuple(row[i] for i in b) for b in blocks):
                continue
            M = matrices(c, row, blocks, modes)
            direct = {}
            for (sigma, x), v in M.items():
                add(direct, ordered(sigma, x), v)
            assert direct == evaluate(ordered(row, c), word)
            counts["mixed shuffle rows"] += 1
            for d in (-2, 3):
                # Scale the point and the common step index of every mode.
                rescaled = matrices(tuple(d*x for x in c), row, blocks, [(i, d*n) for i, n in modes])
                assert rescaled == {(s, tuple(d*z for z in y)): v for (s, y), v in M.items()}
                counts["dilated shuffle rows"] += 1


def test_bridge(c, cutoff):
    """Right-normal particle/spectral intertwiner in U_{a+1}/U_a.

    The scalar product of gamma functions is removed from every entry.
    Its one-step ratios are rational and reinserted in the cyclic test.
    """
    N = len(c)
    I = tuple(range(N))
    pairs = list(combinations(I, 2))
    order = sorted(permutations(I), key=lambda s: sum(s[i] > s[j] for i, j in pairs))

    def trans(s, i, j):
        return swap(s, s.index(i), s.index(j))

    def rotate(s, m):
        return tuple((a+m) % N for a in s)

    def root(i, j, alpha, m=1):
        return tuple(z+m*((k == j)-(k == i)) for k, z in enumerate(alpha))

    def degrees(K):
        for d in product(range(K+1), repeat=N-1):
            if sum(d) <= K:
                yield tuple(a-b for a, b in zip((0,)+d, d+(0,)))

    # A cyclic step changes the chamber degree by at most N-1.
    terms = list(degrees(cutoff))
    padded = list(degrees(cutoff+N-1))

    def solve(x, step=h, coupling=g, verify=False, support=padded):
        T = {}
        for alpha in support:
            for tau in order:
                for sigma in order:
                    def equation(i):
                        a = tau.index(i)
                        lhs = x[sigma.index(i)]-x[a]-step*alpha[a]
                        rhs = 0
                        for j in I:
                            if i == j:
                                continue
                            b = tau.index(j)
                            row = trans(tau, i, j)
                            rhs += ((j > i)-(b > a))*T.get((sigma, row, alpha), 0)
                            p, q = sorted((a, b))
                            beta = root(q, p, alpha)
                            while beta in available:
                                rhs += (1 if a > b else -1)*T.get((sigma, row, beta), 0)
                                beta = root(q, p, beta)
                        return lhs, coupling*rhs

                    if not any(alpha) and sigma == tau:
                        v = prod(1+F(coupling, x[i]-x[j]) for i, j in pairs if tau[i] > tau[j])
                    else:
                        a = next(j for j in I if alpha[j] or sigma[j] != tau[j])
                        lhs, rhs = equation(tau[a])
                        v = F(rhs, lhs)
                    T[sigma, tau, alpha] = v
                    if verify:
                        for i in I:
                            lhs, rhs = equation(i)
                            assert lhs*v == rhs
                            counts["coordinate entries"] += 1
        return T

    available = set(padded)
    T = solve(c, verify=True)
    for d in (-2, 3):
        assert solve(tuple(d*v for v in c), d*h, d*g) == T
        counts["bridge dilations"] += 1
    shifted = [solve(move(c, i, 1)) for i in I]
    for sigma in order:
        a = sigma.index(0)
        # a(c+h e_a)/a(c) for a(c) = product Gamma(1+u/h)/Gamma(1+(u+g)/h).
        ratio = prod(1+F(g, c[j]-c[a]) for j in range(a))
        ratio /= prod((1+F(g, c[a]-c[j]+h) for j in range(a+1, N)), start=F(1))
        for tau in order:
            for alpha in terms:
                for i in range(N-1):
                    t = F(g, c[sigma.index(i)]-c[sigma.index(i+1)])
                    v = t*T[sigma, tau, alpha] + (1-t)*T[trans(sigma, i, i+1), tau, alpha]
                    assert v == T[sigma, trans(tau, i, i+1), alpha]
                    counts["reflection entries"] += 1
                # Test both sides' support of pi T = T pi, including chamber walls.
                s0, t0 = rotate(sigma, -1), rotate(tau, 1)
                b = t0.index(0)
                assert ratio*shifted[a][s0, tau, alpha] == T.get((sigma, t0, root(b, a, alpha)), 0)
                assert T[sigma, t0, alpha] == ratio*shifted[a].get((s0, tau, root(a, b, alpha)), 0)
                counts["cyclic comparisons"] += 2

    # Signed cocycle. The full bridge is a(c) K(c) with K rational.
    # Strip r_n(c)=a(rho c/n)/a(c) on the RIGHT of J_n, i.e. J_n=Q_n r_n.
    # Then K Q_n = r_n delta_hat_n(K) r_n^{-1}. Conjugation involves
    # only rational gamma ratios because the shift exponents are n*rho*beta.
    truncation = list(degrees(3 if N == 2 else 2))
    zero = (0,)*N
    label = range(len(order))
    reversal = [order.index(p[::-1]) for p in order]
    zeros = [[F(0) for _ in order] for _ in order]

    def act(x, n):
        return tuple(F(v, n) for v in (x if n > 0 else x[::-1]))

    def shift_x(x, alpha):
        return tuple(v+h*b for v, b in zip(x, alpha))

    def ratio_a(x, alpha):
        # a(x+h alpha)/a(x)
        value = F(1)
        for i, j in pairs:
            u = x[i]-x[j]
            d = alpha[i]-alpha[j]
            for m in range(min(0, d)+1, max(0, d)+1):
                q = F(u+m*h, u+g+m*h)
                value *= q if d > 0 else 1/q
        return value

    @lru_cache(None)
    def bridge(x):
        data = solve(x, support=truncation)
        return {z: [[data[s, t, z] for t in order] for s in order] for z in truncation}

    def transform(f, n, x, alpha):
        # r_n delta_hat_n(f) r_n^{-1} at shift alpha.
        beta = act(alpha, n)
        if beta not in truncation:
            return zeros
        beta = tuple(map(int, beta))
        y = act(x, n)
        factor = ratio_a(x, alpha)/ratio_a(y, beta)
        B = f(y, beta)
        perm = reversal if n < 0 else label
        return [[factor*B[i][j] for j in perm] for i in perm]

    def add_product(C, A, B, sign=1):
        for i in label:
            for k in label:
                if A[i][k]:
                    for j in label:
                        C[i][j] += sign*A[i][k]*B[k][j]

    def splits(alpha):
        for beta in truncation:
            rest = tuple(a-b for a, b in zip(alpha, beta))
            if rest in truncation:
                yield beta, rest

    @lru_cache(None)
    def Q(n, x, alpha):
        out = [row[:] for row in transform(lambda y, z: bridge(y)[z], n, x, alpha)]
        for beta, rest in splits(alpha):
            if beta != zero:
                add_product(out, bridge(x)[beta], Q(n, shift_x(x, beta), rest), -1)
        # K_0 is upper triangular in inversion order.
        A = bridge(x)[zero]
        for i in reversed(label):
            for j in label:
                out[i][j] = (out[i][j]-sum(A[i][k]*out[k][j] for k in label if k > i))/A[i][i]
        return out

    if N == 2:
        u = c[0]-c[1]
        a, b = F(u, u+g), F(g, u+g)
        # r_{-1}=1 since reversal followed by negation preserves u.
        assert Q(-1, c, zero) == [[1+b, -b], [b, a]]
    for n, m in product((-2, -1, 2), repeat=2):
        for alpha in truncation:
            out = [row[:] for row in zeros]
            for beta, rest in splits(alpha):
                B = transform(lambda y, z: Q(m, y, z), n, shift_x(c, beta), rest)
                add_product(out, Q(n, c, beta), B)
            assert out == Q(n*m, c, alpha)
            counts["signed cocycle matrices"] += 1


if __name__ == "__main__":
    points = (13, 121, 453, 1055)
    for rank in (2, 3, 4):
        for n in (-2, -1, 0, 1, 2):
            test_crossings(points[:rank], n)
        test_splits(points[:rank])
    mixed = [(0, 1, 1), (0, 2, 2), (1, 2, 1)]
    assert evaluate(points[:3], mixed) != evaluate(points[:3], reversed(mixed))
    # Keep gamma arguments off the pole lattice for the cyclic and signed checks.
    labels = tuple(x+F(j, 7) for j, x in enumerate(points))
    test_bridge(labels[:2], 6)
    test_bridge(labels[:3], 3)
    print("Ranks 2-4:", dict(counts))
    print("The mixed modes (1,2,1) violate the common-mode Yang-Baxter identity.")
