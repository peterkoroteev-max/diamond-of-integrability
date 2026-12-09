"""Check the restriction of the joint eRS operator family to a geometric progression.

Use rational arithmetic and the Jacobi expansion. Compare the direct subset
sum on two test functions with the telescoped scalar identity before making
an eigenfunction assumption. No third-party packages are needed.
"""
from argparse import ArgumentParser
from fractions import Fraction as F
from functools import lru_cache
from itertools import combinations
from math import prod


def run(n, degree):
    Q, b, y = F(2, 3), F(5, 7), F(11, 13)
    m = n - 1
    Y = b**m/y
    one = (F(1),) + (F(0),)*degree

    def mul(a, b):
        return tuple(sum(a[j]*b[k-j] for j in range(k+1)) for k in range(degree+1))

    @lru_cache(None)
    def inv(a):
        assert a[0]
        out = [1/a[0]]
        for k in range(1, degree+1):
            out.append(-sum(a[j]*out[k-j] for j in range(1,k+1))/a[0])
        return tuple(out)

    @lru_cache(None)
    def theta(x):
        out = [F(0)]*(degree+1)
        for j in range(-degree-2, degree+3):
            k = j*(j-1)//2
            if k <= degree:
                out[k] += (-1 if j%2 else 1)*x**j
        return tuple(out)

    def arrprod(iterable):
        a = one
        for v in iterable:
            a = mul(a, v)
        return a

    def op(r, last, wave):
        X = tuple(b**i for i in range(m))+(last,)
        out = [F(0)]*(degree+1)
        for I in combinations(range(n),r):
            pairs = [(i,j) for i in I for j in range(n) if j not in I]
            weight = arrprod(mul(theta(b*X[i]/X[j]), inv(theta(X[i]/X[j])))
                             for i,j in pairs)
            shifted = tuple(x*Q if i in I else x for i,x in enumerate(X))
            const = b**(r*(r-1)//2)*wave(shifted)
            for j in range(degree+1):
                out[j] += const*weight[j]
        return out

    waves = (lambda x: prod(z**(j+1) for j,z in enumerate(x)),
             lambda x: sum((j+1)*z**(j+2) for j,z in enumerate(x)))
    for wave in waves:
        out = [F(0)]*(degree+1)
        gauge_ratio = one
        for r in range(n+1):
            if r:
                gauge_ratio = mul(gauge_ratio, mul(theta(Q**(r-1)*Y),
                                                   inv(theta(Q**r*Y/b**n))))
            v = mul(mul(gauge_ratio,theta((Q/b)**r*Y)),op(r,Q**(-r)*y,wave))
            for j in range(degree+1):
                out[j] += (-b**(-m))**r*v[j]
        assert not any(out), (n,degree,out)
    print(f"N={n}: both unrestricted test functions cancel through p^{degree}.")


if __name__ == '__main__':
    args = ArgumentParser(description=__doc__)
    args.add_argument('--ranks', type=int, nargs='+', default=[2,3,4,5])
    args.add_argument('--degree', type=int, default=5)
    a = args.parse_args()
    for n in a.ranks:
        run(n,a.degree)
