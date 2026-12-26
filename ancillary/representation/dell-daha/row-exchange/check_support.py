"""Exact certificate for all six output permutations in a three-particle row exchange.

Python 3.9+ standard library only. The ordered orbit has basis indexed by
permutations in lexicographic order. For a scalar on the incoming swap,
the output is L = V diag(d) U, where U = F(A,B)^(-1) and V = F'(B,A) s12.
Each of the six vectors of coefficients L[sigma,sigma*tau] equals a 6x6
matrix times d. Proving all six determinants generically nonzero forces
every output permutation to occur for any nonzero incoming scalar.

The monic boundary has G(T)^(-1) = G(1/T). The entries of A^2 B times
each coefficient matrix have bidegree at most (3,3) in A,B. A nonzero
determinant after clearing denominators has bidegree at most (18,18).
Identical vanishing on A=t^n,B=t^m requires a collision of two distinct
monomials. Thus for nonzero n,m, the only primitive slopes to test have
both coordinates of absolute value at most 18. Replacing t by a nonzero
integral power reduces to the primitive slopes with first entry positive.
If a monic-boundary evaluation vanishes, we can use the original elliptic
rows at p=0 with finite anchors as an independent witness of nonvanishing.
"""
from fractions import Fraction as F
from itertools import permutations
from math import gcd, prod

orbit = tuple(permutations(range(3)))
number = {a: i for i, a in enumerate(orbit)}
I = range(6)


def swap(a, i, j):
    b = list(a)
    b[i], b[j] = b[j], b[i]
    return tuple(b)


def ident():
    return [[F(i == j) for j in I] for i in I]


def mul(a, b):
    columns = list(zip(*b))
    return [[sum((x*y for x, y in zip(row, col) if x and y), F(0))
             for col in columns] for row in a]


def eliminate(a, inverse=False):
    """Rational elimination, optionally returning the inverse."""
    a = [row[:] + extra for row, extra in zip(a, ident())]
    det = F(1)
    for j in I:
        k = next((i for i in range(j, 6) if a[i][j]), None)
        if k is None:
            if inverse:
                raise ArithmeticError("singular source matrix")
            return F(0)
        if k != j:
            a[j], a[k] = a[k], a[j]
            det = -det
        pivot = a[j][j]
        det *= pivot
        a[j] = [v / pivot for v in a[j]]
        for i in (I if inverse else range(j+1, 6)):
            if i != j and a[i][j]:
                q = a[i][j]
                a[i] = [v-q*w for v, w in zip(a[i], a[j])]
    if inverse:
        return [row[6:] for row in a]
    return det


def word(x, A, B, flag=None):
    """Strip the terminal shifts from C1[n] C2[m]. Exactly theta_0(u)=1-u."""
    M = ident()
    for i, T in ((0, A), (1, B)):
        if flag is not None:
            kappa, anchors = flag

            def h(k, y):
                return prod((1-y/b for b in anchors[:k]), start=F(1))

            def Z(y):
                return kappa * prod(anchors[:i]) * prod(y[i:])

            diag = ident()
            for r, a in enumerate(orbit):
                y = tuple(x[k] for k in a)
                diag[r][r] = (h(i, T*y[i])/h(i, y[i])
                              * (1-Z(y)*T)/(1-Z(y)))
            M = mul(M, diag)
        for j in range(i+1, 3):
            G = ident()
            for r, a in enumerate(orbit):
                y = tuple(x[k] for k in a)
                u = y[i]/y[j]
                G[r][r] = (1-T*u)/(1-u)
                cross = (T-1)/(1-u)
                if flag is not None:
                    H = Z(y)*T**(j-i)

                    def f(w):
                        return h(i+1, w)/(h(i, T*w)*(1-Z(y)*anchors[i]/w))

                    cross *= (1-H/u)/(1-H)*f(y[i])/f(y[j])
                G[r][number[swap(a, i, j)]] = cross
            M = mul(M, G)
    return M


def certificate(x, A, B, source=None, target=None):
    U = eliminate(word(x, A, B, source), inverse=True)
    S = [ident()[number[swap(a, 0, 1)]] for a in orbit]
    V = mul(word(x, B, A, target), S)
    for tau in orbit:
        rows = []
        for i, sigma in enumerate(orbit):
            col = number[tuple(sigma[j] for j in tau)]
            rows.append([V[i][r] * U[r][col] for r in I])
        yield eliminate(rows), sum(rows[0])


def main():
    x = tuple(map(F, (1, 2, 3)))
    print("Monic boundary, x=(1,2,3), t=2, n=1, m=2")
    print("tau    determinant    coefficient on the first sheet for d=1")
    for tau, (det, value) in zip(orbit, certificate(x, F(2), F(4))):
        print("".join(str(j+1) for j in tau), det, value)
        assert det

    slopes, exceptions = 0, []
    for n in range(1, 19):
        for m in range(-18, 19):
            if not m or n == m or gcd(n, m) != 1:
                continue
            slopes += 1
            for j, (det, _) in enumerate(certificate(x, F(2)**n, F(2)**m)):
                if not det:
                    exceptions.append((n, m, j))
    print("Primitive slopes tested", slopes)
    print("Zero evaluations (n, m, zero-based permutation index)", exceptions)

    x = tuple(map(F, (1, 3, 5)))
    source = F(1, 17), (F(7), F(11))
    flipped = source[0], source[1][::-1]
    for n, m, j in exceptions:
        for target in (source, flipped):
            det = list(certificate(x, F(2)**n, F(2)**m, source, target))[j][0]
            print("Finite-flag witness at p=0, x=(1,3,5), kappa=1/17, t=2")
            print("Modes", (n, m), "swapped anchors", target == flipped)
            print("Determinant", det)
            assert det
    print("Verified for all distinct nonzero integer modes at generic parameters.")


if __name__ == "__main__":
    main()
