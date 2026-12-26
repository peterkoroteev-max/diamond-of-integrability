"""Exact finite field check of the general Hecke averaging algorithm.
Python 3 with NumPy. Tests one regular fiber at N=3,4.
"""
from itertools import product, permutations, combinations_with_replacement
from functools import lru_cache
from math import prod
import numpy as np

p, t = 1009, 7  # p here is a prime, unrelated to either elliptic parameter.


def inverse(A):
    d = len(A)
    w = np.column_stack((A, np.eye(d, dtype=np.int64)))
    for i in range(d):
        j = next(j for j in range(i, d) if w[j, i] % p)
        w[[i, j]] = w[[j, i]]
        w[i] = w[i]*pow(int(w[i, i]), -1, p) % p
        for j in range(d):
            if j != i:
                w[j] = (w[j]-w[j, i]*w[i]) % p
    return w[:, d:]


def test(n):
    mon = list(product(*(range(i+1) for i in range(n))))
    D = len(mon)
    I = np.eye(D, dtype=np.int64)
    W = list(permutations(range(n)))
    rev = lambda x: pow(int(x), -1, p)

    @lru_cache(None)
    def reduce(a):
        # h_{i+1}(y_i,...,y_{n-1}) vanishes in the coinvariant quotient.
        if a in mon:
            return I[:, mon.index(a)]
        i = next(i for i in range(n) if a[i] > i)
        out = np.zeros(D, dtype=np.int64)
        for tail in combinations_with_replacement(range(i, n), i+1):
            if tail[-1] == i:
                continue
            b = list(a)
            b[i] -= i+1
            for j in tail:
                b[j] += 1
            out -= reduce(tuple(b))
        return out % p

    def quotient(i):
        A = t*I
        for j, a in enumerate(mon):
            r, s = a[i:i+2]
            for l in range(abs(r-s)):
                b = list(a)
                b[i], b[i+1] = max(r, s)-l, min(r, s)+l
                A[:, j] += (-1 if r > s else 1)*reduce(tuple(b))
                b[i] -= 1
                b[i+1] += 1
                A[:, j] += (t if r > s else -t)*reduce(tuple(b))
        return A % p

    L = [quotient(i) for i in range(n-1)]
    assert all(np.array_equal((a@a-(t-1)*a)%p, t*I) for a in L)
    for i in range(n-2):
        a, b = L[i:i+2]
        assert not ((a@b@a-b@a@b)%p).any()

    def frame(y):
        arr = [tuple(y[i] for i in w) for w in W]
        S = np.array([[prod(pow(u, k, p) for u, k in zip(x, a)) % p
                       for a in mon] for x in arr], dtype=np.int64)
        T = []
        for i in range(n-1):
            A = np.zeros_like(I)
            for row, z in enumerate(arr):
                a, b = z[i:i+2]
                f = (a-t*b)*rev(a-b) % p
                swap = z[:i]+(b, a)+z[i+2:]
                A[row, row], A[row, arr.index(swap)] = t-f, f
            T.append(A % p)
        V = np.zeros_like(I)
        total = 0
        for w in W:
            word = []
            a = list(w)
            while a != sorted(a):
                i = next(i for i in range(n-1) if a[i] > a[i+1])
                a[i], a[i+1] = a[i+1], a[i]
                word.append(i)
            A = S.copy()
            for j in word:
                A = ((T[j]@A % p)@L[j]) % p
            V = (V + pow(t, -len(word), p)*A) % p
            total += pow(t, len(word), p)
        V = (V*rev(total)) % p
        assert (V[:, 0] == 1).all()
        for i in range(n-1):
            assert not ((T[i]@V-V@L[i])%p).any()
        return np.array(arr), T, V, inverse(V)

    y, _, V, Vi = frame([2, 3, 5, 11][:n])
    v, T, B, Bi = frame([17, 19, 23, 29][:n])
    X = [np.diag([rev(z) for z in v[:, i]]) for i in range(n)]
    Y = [((B@Vi % p)*y[:, i] % p)@(V@Bi % p) % p for i in range(n)]
    for i, a in enumerate(T):
        assert not ((a@X[i]@a-t*X[i+1])%p).any()
        assert not ((a@Y[i+1]@a-t*Y[i])%p).any()
        for j in range(n):
            if j not in (i, i+1):
                assert not ((a@Y[j]-Y[j]@a)%p).any()
    for a in Y:
        for b in Y:
            assert not ((a@b-b@a)%p).any()
    # All central coefficients by recursive elementary sums.
    E = [I]+[np.zeros_like(I) for _ in range(n)]
    for i, a in enumerate(Y):
        for j in range(i+1, 0, -1):
            E[j] = (E[j]+E[j-1]@a) % p
    for i in range(n+1):
        assert not ((E[i]-I*int(E[i][0, 0]))%p).any()
    assert np.array_equal(E[-1], I*(int(prod(y[0]))%p))
    rot = Y[-1]*pow(t, 1-n, p) % p
    for a in T[::-1]:
        rot = rot@a % p
    power = I.copy()
    for r in range(1, n+1):
        power = power@rot % p
        tail = pow(t, -r*(r-1)//2, p)*I
        for a in Y[-r:]:
            tail = tail@a % p
        assert not ((power-tail).sum(axis=1)%p).any()
    assert np.array_equal(power, tail)
    print(f'N={n}, dim={D}, field F_{p}, t={t}. PASS: averaged frames, '
          'both Bernstein relations, commuting Y, center and rotation.')


for n in (3, 4):
    test(n)
