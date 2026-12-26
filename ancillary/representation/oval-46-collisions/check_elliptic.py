#!/usr/bin/env python3
"""High-precision checks of the elliptic connection in the collision note.

Run python3 check_elliptic.py with mpmath installed. The variables here
are z=x/(2*pi*i), so d_z + k*Phi replaces the covariant derivative in x.
No elliptic Fourier series is truncated by this script. These finite tests
are independent of the exact proofs and the other two SymPy checks.
"""
from itertools import permutations, combinations
from functools import lru_cache
import mpmath as mp

mp.mp.dps = 70
tau = mp.mpc("0.13", "1.04")
q = mp.exp(mp.pi*mp.j*tau)
k = mp.mpc("0.41", "0.03")
z = tuple(map(mp.mpc, ("0.052", "0.226", "0.423", "0.719")))
t = tuple(map(mp.mpc, ("0.034", "0.153", "0.372", "0.664")))
twopi = 2*mp.pi*mp.j


def theta(x, degree=0):
    return mp.jtheta(1, mp.pi*x, q, degree)*mp.pi**degree


@lru_cache(None)
def phi(x, y):
    return theta(0, 1)*theta(x+y)/(theta(x)*theta(y))


def swapped(row, i, j):
    r = list(row)
    r[i], r[j] = r[j], r[i]
    return tuple(r)


def check(condition, context):
    if not condition:
        raise AssertionError(context)


def verify(n):
    indices = tuple(range(n))
    rows = list(permutations(indices))
    rank = len(rows)
    slots = {a: b for b, a in enumerate(rows)}
    components = {}
    period_error = mp.mpf(0)
    for i, j in combinations(indices, 2):
        A = mp.matrix(rank)
        x = z[i] - z[j]
        for b, a in enumerate(rows):
            c = slots[swapped(a, i, j)]
            y = t[a[i]] - t[a[j]]
            A[b, c] = k*phi(x, y)
            period_error = max(period_error, abs(phi(x+1, y)-phi(x, y)),
                               abs(phi(x+tau, y)-mp.exp(-twopi*y)*phi(x, y)))
        components[i, j], components[j, i] = A, -A
    B = [sum((components[i, j] for j in indices if i != j),
             mp.matrix(rank)) for i in indices]
    comm = max(mp.mnorm(B[i]*B[j]-B[j]*B[i], mp.inf)
               for i, j in combinations(indices, 2))
    check(period_error < mp.mpf("1e-60") and comm < mp.mpf("1e-60"), n)
    print(f"N={n}: {rank} rows, max pair-period error {mp.nstr(period_error, 3)}, "
          f"max commutator norm {mp.nstr(comm, 3)}")

    # A genuinely nonconstant equivariant lift. After subtraction of the
    # singular reflection the first-order operator has the stated limit.
    eps = mp.mpf('1e-27')
    max_error = mp.mpf(0)
    for a in rows:
        b = swapped(a, 0, 1)
        y = t[a[0]] - t[a[1]]
        f = mp.exp(sum((1+b[i])*z[i] for i in range(2, n))/5)
        slope = mp.mpf(b[0]-b[1])/10
        actual = f*(phi(eps, y)*mp.exp(eps*slope)-mp.exp(-eps*slope)/eps)
        expected = f*(2*slope+theta(y, 1)/theta(y))
        max_error = max(max_error, abs(actual-expected))
    check(max_error < mp.mpf("1e-23"), (n, max_error))
    print(f"N={n}: maximum reflection-limit error {mp.nstr(max_error, 3)}")


if __name__ == "__main__":
    for n in (2, 3, 4):
        verify(n)
