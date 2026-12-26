"""Check the weighted translations of the complete Cherednik current algebra.

Run python3 -B check_frame.py with mpmath 1.3.0. Theta constants cancel.
The rank-three test checks the integer exponent calculation assuming the
generic divisors in the proof. It does not test multiplicative independence.
"""
from functools import lru_cache
from math import prod
from mpmath import mp

mp.dps = 75
p = mp.mpc(".017", ".003")
t, Q = mp.mpf("1.177"), mp.mpf(".813")
kappa, b1 = mp.mpc(".113", ".022"), mp.mpf("2.41")


@lru_cache(None)
def theta(z):
    return mp.qp(z, p) * mp.qp(p / z, p)


def powers(k, d):
    """Two allowed powers differing by d on a size k subset."""
    r, s = (d, 0) if d % 2 == 0 else (3, 3-d)
    for a in (r, s):
        assert a == 0 or any(a % m == 0 for m in range(2, k))
    assert r - s == d
    return r, s


def ratio(z, k, d):
    r, s = powers(k, d)
    return theta(t**r * z) / theta(t**s * z)


def frame(x):
    n = len(x)
    X = prod(x)
    g = 1 / ratio(kappa * X, n, n*(n-2))
    f = [ratio(kappa * b1 * X / z, n-1, n) for z in x]
    return [g * prod(f[:i] + f[i+1:]) for i in range(n)]


def shifted(x, j, a):
    return x[:j] + [a * x[j]] + x[j+1:]


def swapped(x, j):
    return x[:j] + [x[j+1], x[j]] + x[j+2:]


def error(a, b):
    assert mp.isfinite(a) and mp.isfinite(b) and b != 0
    return abs(a/b - 1)


def check(n):
    x = [mp.mpc(731 + 206*j + 7*j*j, 19 + 3*j) / 1000 for j in range(n)]
    u = frame(x)
    P = [frame(shifted(x, j, p)) for j in range(n)]
    V = [frame(shifted(x, j, Q)) for j in range(n)]
    period = max(error(P[j][i], u[i] * t**(-n * int(i == j)))
                 for i in range(n) for j in range(n))
    curl = max(error(u[i] * V[i][j], u[j] * V[j][i])
               for j in range(n) for i in range(j))
    covariance = max(error(a, b) for j in range(n-1)
                     for a, b in zip(frame(swapped(x, j)), swapped(u, j)))
    residuals = period, curl, covariance
    assert max(residuals) < mp.mpf('1e-65')
    print(f"{n:2}", "".join(f"{mp.nstr(e, 4):>15}" for e in residuals))


if __name__ == "__main__":
    # At rank three the terminal and two-point divisors have t-power zero.
    # A three-point divisor adds 2m to every coordinate. This lattice
    # reduces to zero mod 2, whereas each required single-slot class is odd.
    available = [(0, 0, 0), (2, 2, 2)]
    assert all(all(a % 2 == 0 for a in row) for row in available)
    targets = [tuple(-3 * int(i == j) for i in range(3)) for j in range(3)]
    assert all(any(a % 2 for a in row) for row in targets)
    print("N=3  all three single-slot weights excluded by parity")
    print("Complex p = 0.017 + 0.003i, 75 digits, maximum relative errors")
    print(" N          period           curl    permutation")
    for n in (4, 5, 6, 7, 8):
        check(n)
