"""Exact rank-three check of the interlacing wave against both sides of the dual eCM pencil.

Run with Python 3.9+ and SymPy. All signed Laurent modes, spectral degrees 0--4,
and momentum elliptic degrees 0--2 are compared over the rational numbers.
A coalesced one-row case uses the direct Dirichlet moments at k=-1/2.
The quartic jet detects the elliptic tilt. No finite-mesh branching is used.
"""
from fractions import Fraction as F
from functools import lru_cache
from itertools import product
from math import comb, factorial, prod

import sympy as sp


def rising(x, j):
    return prod(x+i for i in range(j))


def triples(j):
    return ((i, l, j-i-l) for i in range(j+1) for l in range(j-i+1))


def multinomial(alpha):
    return factorial(sum(alpha)) // prod(factorial(i) for i in alpha)


def corners_moments(a, k):
    # For the first row removal, Y1 is a Dirichlet average of the parent.
    # The remaining quadratic's sum S and product P are linear in the same weights.
    v = sp.symbols('v0:3')
    y1 = sum(x*w for x, w in zip(a, v))
    s = sum(a) - y1
    p = sum(v[i]*a[(i+1)%3]*a[(i+2)%3] for i in range(3))
    disc = s*s - 4*p
    @lru_cache(None)
    def moment(i,j,l):
        # For the two-child row, Y2,Y3 = (S +/- sqrt(disc) T)/2,
        # with (1+T)/2 beta(k,k). Odd powers of T integrate to zero.
        cond = 0
        for d in range((j+l)//2+1):
            m = 2*d
            coeff = sum(comb(j,b)*comb(l,m-b)*(-1)**(m-b)
                        for b in range(max(0,m-l),min(j,m)+1))
            cond += coeff*s**(j+l-m)*disc**d*rising(F(1,2),d)/rising(k+F(1,2),d)
        poly = sp.Poly(y1**i*cond/2**(j+l), *v)
        return sum(F(coef)*prod(rising(k,x) for x in alpha)/rising(3*k,sum(alpha))
                   for alpha,coef in poly.terms())
    return moment


def vandermonde(c):
    return prod(c[i]-c[j] for i in range(3) for j in range(i+1,3))


def verify(a, c, h, k, moments=corners_moments):
    u_max, w_max = 4, 2
    m = moments(a,k)
    sq = sum(m(*(2 if n==i else 0 for n in range(3))) for i in range(3))
    # Covariance with sum of squared increments. The top-row square norm is
    # constant, hence drops out of the normalized wave.
    cov = {}
    for d in range(3):
        for alpha in triples(d):
            cov[alpha] = sum(m(*(n+2*(j==i) for j,n in enumerate(alpha))) for i in range(3)) - sq*m(*alpha)
    # b(s)=1+s^2 h^2(1-27w)/(24(1-3w))+O(s^4,w^3).
    b2 = [h*h/24,-h*h,-3*h*h]
    def moment_at(c,d,covariance=False):
        return sum(multinomial(alpha)*prod(x**n for x,n in zip(c,alpha))*
                   (cov[alpha] if covariance else m(*alpha)) for alpha in triples(d))
    def wave(c):
        ans = {}
        for j in range(u_max+1):
            plain = (-1)**j*moment_at(c,j)/factorial(j)
            tilt = ((k-1)*(-1)**(j-2)*moment_at(c,j-2,True)/factorial(j-2)
                    if j>=2 else F(0))
            for w in range(w_max+1):
                ans[w,j] = (plain if w==0 else F(0))+b2[w]*tilt
        return ans

    probe = wave(c)
    assert probe == wave(c[::-1])
    assert all(wave_at_zero == (key==(0,0))
               for key,wave_at_zero in wave((0,0,0)).items())
    if k!=1: assert probe[1,4] != 0

    current, spectral = {}, {}
    def add(target, key, value):
        target[key] = target.get(key,F(0))+value
    for n in product(range(-1,3), repeat=3):
        order = sum(x*(x-1)//2 for x in n)
        if order>w_max: continue
        r=sum(n)
        shifted=wave(tuple(x+h*y for x,y in zip(c,n)))
        ratio=vandermonde(tuple(x+h*k*y for x,y in zip(c,n)))/vandermonde(c)
        exponent=-h*sum(x*y for x,y in zip(n,a))
        for j in range(u_max+1):
            add(spectral,(r,order,j),exponent**j/factorial(j))
            for w in range(w_max-order+1):
                add(current,(r,order+w,j),ratio*shifted[w,j])
    # Use (-z)^r for both Laurent expansions; nothing is divided pointwise by C0.
    for r in sorted({r for r,_,_ in current}):
        for w in range(w_max+1):
            for j in range(u_max+1):
                residual = sum(spectral.get((0,l,i),0)*current.get((r,w-l,j-i),0)
                               -spectral.get((r,l,i),0)*current.get((0,w-l,j-i),0)
                               for l in range(w+1) for i in range(j+1))
                assert residual==0,(r,w,j,k,residual)
    print(f'k={k}: all signed Laurent modes passed through spectral degree 4 and elliptic degree 2')


if __name__ == '__main__':
    for coupling in (F(3,5), F(1), F(7,4), F(-2,5)):
        verify((3,1,-2), (F(-3,2),F(1,5),F(7,4)), F(2,3), coupling)

    # The full-array moments can have a pole at 2k=-1. On the one-row
    # locus (1,0,0) only (3k)_j occurs in the denominator.
    def one_row_dirichlet(a, k):
        assert a == (1,0,0)
        return lambda i,j,l: F(rising(k,i)*rising(k,j)*rising(k,l), rising(3*k,i+j+l))
    verify((1,0,0), (F(-3,2),F(1,5),F(7,4)), F(2,3), F(-1,2), one_row_dirichlet)
