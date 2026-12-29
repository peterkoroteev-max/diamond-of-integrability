"""Numerical test of the Picard-coordinate lift of the relative transport.

Python 3.10+ with mpmath 1.3.0. All theta series are truncated.
The test concerns the compensating factor, independently of a wave.
"""

import mpmath as mp
from random import Random

mp.mp.dps = 80
h = mp.mpf("0.038907")
gamma = mp.mpf("0.091152")
tau = mp.mpc("0.12", "1.31")
rng = Random(521684)


def theta(z):
    return mp.fsum(
        (-1) ** k
        * mp.exp(mp.pi * 1j * tau * k * (k + 1))
        * mp.sin((2 * k + 1) * mp.pi * z)
        for k in range(16)
    )


def dot(a, b):
    return mp.fsum(i * j for i, j in zip(a, b))


def test(N):
    d = N - 1
    # Columns of this basis are pairs of zero-sum roots and one pair of
    # common weights e_d - 1/d. Replace the first root in the first
    # summand by this pair. The root lattice pair has index d.
    roots = [[int(i == j) - int(i == d - 1) for i in range(d)] for j in range(d - 1)]
    w = [mp.mpf(int(j == d - 1)) - mp.mpf(1) / d for j in range(d)]
    basis = [w + w] + [r + [0] * d for r in roots[1:]] + [[0] * d + r for r in roots]
    B = mp.matrix(
        [
            [mp.nint(dot(u[:d], v[:d]) - N * dot(u[d:], v[d:])) for u in basis]
            for v in basis
        ]
    )
    assert abs(abs(mp.det(B)) - N ** (d - 1)) < mp.mpf("1e-60")
    n = len(basis)
    I = B ** (-1)
    # Polarize cross terms using e_i + e_j.
    c = []
    for i in range(n):
        c.append(([i], I[i, i] - sum(I[i, j] for j in range(n) if j != i)))
        for j in range(i):
            if abs(I[i, j]) > mp.mpf("1e-50"):
                c.append(([i, j], I[i, j]))

    def s(ell, beta):
        label = B * ell
        y = mp.mpf(1)
        for idx, a in c:
            k = int(sum(label[i] for i in idx))
            b = sum(beta[i] for i in idx)
            for j in range(min(0, k), max(0, k)):
                z = b + j * gamma
                y *= (theta(z - a * h) / theta(z)) ** (1 if k > 0 else -1)
        return y

    worst = 0
    for rep in range(2):
        beta = mp.matrix([mp.mpc(rng.random(), rng.random() / 4) for _ in range(n)])
        l, m, k = [mp.matrix([rng.randint(-1, 1) for _ in range(n)]) for _ in range(3)]
        base = s(l, beta)
        tests = [
            s(l + m, beta) / (base * s(m, beta + gamma * B * l)),
            s(l, beta + tau * k) / (base * mp.exp(2 * mp.pi * 1j * h * dot(l, k))),
            s(l, beta + k) / base,
        ]
        worst = max(worst, max(abs(y - 1) for y in tests))
    assert worst < mp.mpf("1e-55")
    print(
        f"N={N}, rank {n}, |det B|={int(mp.nint(abs(mp.det(B))))}, largest transport error {mp.nstr(worst,4)}",
        flush=True,
    )


if __name__ == "__main__":
    for N in range(3, 8):
        test(N)
