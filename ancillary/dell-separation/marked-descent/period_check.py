"""Exact deck reindexing tests for the DELL rows, N=3,...,7.

Run with Python 3.10+ and assertions enabled. No packages or theta evaluations
are needed. An argument offset (a,b) denotes a*gamma + b*h, with g=gamma-h.
Use the forward multiplier P in D and the inverse backward multiplier L in B.
The tests concern covariance of equations, not existence of a global wave.
"""

from fractions import Fraction as F
from itertools import permutations
from random import Random


def e(n):
    return n * (n - 1) // 2


def norm2(x):
    return sum(i * i for i in x)


def vectors(rng, n, total, cut):
    x = [rng.randint(-cut, cut) for _ in range(n - 1)]
    return x + [total - sum(x)]


def particle(N, j, k, n):
    # Compare the cleared V D_j at q+gk, omega^k P with D_j at q-hk.
    # The common factor is P^(-k) omega^(-|k|^2/2).
    # For uncleared D_j also include V(q-hk)/V(q+gk), independent of n,j.
    r = [x + y for x, y in zip(n, k)]
    assert sum(r) == sum(n) == j and sum(k) == 0 and norm2(k) % 2 == 0
    assert sum(e(x) + x * y for x, y in zip(n, k)) == sum(map(e, r)) - norm2(k) // 2
    assert [x - y for x, y in zip(r, k)] == n  # P exponents
    for i in range(N):
        x, y, z = n[i], k[i], r[i]
        assert (x + y, -y) == (z, -y)  # q+gk+gamma n = q-hk+gamma r
        assert (0, x) == (0, -y + z)  # forward argument in translated frame
        # In the transposed cleared row the theta sees q+gk+gn,
        # and the kernel input moves by gamma k.
        assert (y + x, -y - x) == (z, -z)
        assert (y, -y - x) == (y, -z)
    if not any(n):  # image of the old zero shift
        assert r == k


def separated(N, j, m, ell):
    # Compare B_j at z+N g m, omega^m L with B_j at z-N h m.
    # The common factor is (-1)^(N m) L^(-N m) omega^(-N m(m+1)/2).
    u = j + N * ell
    r = j + N * (ell - m)
    assert r == u - N * m and r % N == j
    assert (u - r) % 2 == N * m % 2 and -u == -r - N * m
    assert j * ell + N * e(ell) - m * u == j * (ell - m) + N * e(ell - m) - N * e(-m)
    assert (N * m - u, -N * m) == (-r, -N * m)  # theta
    assert (0, -u) == (0, -N * m - r)  # backward translated argument
    # At the geometric lift z+N gamma m the shifted output kernel sees N g m.
    assert (N * m, -u) == (N * m, -N * m - r)


def sign(k, N):
    residues = [i % N for i in k]
    if len(set(residues)) != len(k):
        return 0
    j = next(iter(set(range(N)) - set(residues)))
    inversions = sum(a > b for i, a in enumerate(residues) for b in residues[i + 1 :])
    return (-1) ** ((j + sum(k) + inversions) % 2)


def relative(N, l, r, u, v, k, m):
    # Weight class r means u_i+r/d, v_i+r/d are integral.
    d = N - 1
    K = N * d // 2
    assert sum(k) == K - l and sum(m) == l and sum(u) == sum(v) == 0
    delta = [F(K - l, d) - i for i in k]
    eta = [i - F(l, d) for i in m]
    new_l = l + N * r
    assert all((i + F(r, d)).denominator == 1 for i in u + v)
    new_k = [i - int(N * (x + F(r, d))) for i, x in zip(k, u)]
    assert sum(new_k) == K - new_l
    assert sign(new_k, N) == (-1) ** (N * r % 2) * sign(k, N)
    # Changing l to l+d at fixed delta also preserves the cofactor sign.
    assert sign([i - 1 for i in k], N) == sign(k, N)
    D = [x + N * y for x, y in zip(delta, u)]
    H = [x + y for x, y in zip(eta, v)]
    assert D == [F(K - new_l, d) - i for i in new_k]
    assert all((i + F(new_l, d)).denominator == 1 for i in H)
    # Remaining Gaussian exponents after applying the shifted kernel factors.
    left = (norm2(delta) - norm2(D)) / (2 * N) + sum(x * y for x, y in zip(u, D))
    right = (norm2(eta) - norm2(H)) / 2 + sum(x * y for x, y in zip(v, H))
    assert left - right == (N * norm2(u) - norm2(v)) / 2


def test(N):
    rng = Random(1829 + N)
    d = N - 1
    root = [1, -1] + [0] * (d - 2)
    if d == 2:
        w = [F(1, 2), F(-1, 2)]
        primitive = (1 - N) * norm2(w)
    else:
        adjacent = [0, 1, -1] + [0] * (d - 3)
        primitive = sum(i * j for i, j in zip(root, adjacent))
    assert primitive == -1
    rows = blocks = 0
    for j in range(N):
        for a in range(-3, 4):
            for b in range(-4, 5):
                k = vectors(rng, N, 0, 2)
                n = vectors(rng, N, j, 3)
                if b == 0:
                    n = [j] + [0] * (N - 1)
                particle(N, j, k, n)
                separated(N, j, a, b)
                rows += 1
        # One representative of every residue ordering, with positive and
        # negative lifts. Test all possible relative momentum classes.
        for ordering in permutations(i for i in range(N) if i != j):
            k = [i + N * rng.randint(-1, 1) for i in ordering]
            l = N * d // 2 - sum(k)
            m = vectors(rng, d, l, 2)
            for r in range(d):
                u, v = ([i - F(r, d) for i in vectors(rng, d, r, 1)] for _ in range(2))
                relative(N, l, r, u, v, k, m)
                blocks += 1
    print(
        f"N={N}  D rows={rows}  B rows={rows}  relative blocks={blocks}"
        f"  primitive pairing={primitive}  passed"
    )


if __name__ == "__main__":
    if not __debug__:
        raise RuntimeError("Enable assertions for this test.")
    for N in range(3, 8):
        test(N)
