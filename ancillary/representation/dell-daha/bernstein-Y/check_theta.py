"""Exact theta-product inversion by two independent expansions.
Run with Python 3. Fractions are exact. Keys are (omega degree, power of -z).
"""
from fractions import Fraction as F
from itertools import combinations
from math import prod

K = 5


def mul(a, b):
    out = {}
    for (i, r), x in a.items():
        for (j, s), y in b.items():
            if i+j <= K:
                ix = i+j, r+s
                out[ix] = out.get(ix, F())+x*y
    return {k: v for k, v in out.items() if v}


def normalize(a):
    """Divide a by its zero z coefficient, which starts with 1."""
    assert a[0, 0] == 1
    out = {}
    for r in range(-K, N+K+1):
        for m in range(K+1):
            v = a.get((m, r), F())-sum(a.get((j, 0), F())*out.get((m-j, r), F())
                                        for j in range(1, m+1))
            if v:
                out[m, r] = v
    return out


def fourier(y):
    f = {(0, 0): F(1)}
    for x in y:
        f = mul(f, {(k*(k-1)//2, k): x**k for k in range(-K, K+2)
                    if k*(k-1)//2 <= K})
    return normalize(f)


def product(A):
    # The determinant is fixed here, so its reciprocal is a scalar.
    det = A[0, N]
    f = dict(A)
    for n in range(1, K+1):
        f = mul(f, {(i+n*r, r): x for (i, r), x in A.items() if i+n*r <= K})
        f = mul(f, {(i+n*(N-r), r-N): x/det for (i, r), x in A.items()
                    if i+n*(N-r) <= K})
    return normalize(f)


for N in (3, 4, 5, 6):
    roots = [F(a, b) for a, b in zip([2, 3, 5, 7, 11, 13], [3, 4, 3, 6, 8, 9])][:N]
    e = [sum(prod(subset) for subset in combinations(roots, r)) for r in range(N+1)]
    H = fourier(roots)
    for r in range(1, N+1):
        c = e[1]*e[r-1]+e[-2]*((e+[0])[r+1]-e[1]*e[r])/e[-1]
        assert H.get((1, r), 0) == c
    for k in range(K+1):
        for r in range(-K, N+K+1):
            if 0 <= k+r <= K:
                assert H.get((k+r, r+N), 0) == e[N]*H.get((k, r), 0)
    # Starting with the actual H, invert coefficient by coefficient.
    A = {key: val for key, val in H.items() if 0 <= key[1] <= N}
    for k in range(1, K+1):
        h = product(A)
        for r in range(1, N):
            A[k, r] = A.get((k, r), F()) + H.get((k, r), F()) - h.get((k, r), F())
    assert {k: v for k, v in A.items() if v} == {(0, r): v for r, v in enumerate(e)}
    assert product(A) == H
    print(f'N={N}  PASS  Fourier sum, recurrence, first correction, inverse and '
          f'normalized product through omega^{K} ({len(H)} nonzero coefficients)')
