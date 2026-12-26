#!/usr/bin/env python3
"""Marked exchange on the *nonreduced* double and triple fibers.

Use exact polynomial reduction over the rationals and mpmath values for
the Laurent coefficients of the elliptic Kronecker function. No nearby
distinct roots are substituted.
"""
from functools import lru_cache
from itertools import product
import mpmath as mp
import sympy as sp

mp.mp.dps = 65
omega = mp.mpf('0.017')
k = mp.mpf(2)/7
v = mp.mpf('0.141')
w = mp.mpf('0.202')

def theta(x):
    return mp.jtheta(1, mp.pi*x, mp.sqrt(omega))

tprime = mp.diff(theta, 0)

def phi(x, a):
    return tprime*theta(x+a)/(theta(x)*theta(a))

@lru_cache(maxsize=None)
def laurent(a, length):
    # phi(x,a) = 1/x + c[0] + c[1] x + ...
    den = mp.taylor(theta, 0, length+1)[1:]
    num = mp.taylor(theta, a, length)
    num = [tprime*r/num[0] for r in num]
    coeff = [mp.mpf(1)]
    for i in range(1, length+1):
        coeff.append((num[i]-sum(den[j]*coeff[i-j] for j in range(1, i+1)))/den[0])
    return coeff[1:]

def check(n):
    y = sp.symbols('y0:'+str(n))
    top = n*(n-1)//2
    ideal = sp.groebner([sp.symmetric_poly(r, *y) for r in range(1, n+1)],
                        *y, order='lex', domain=sp.QQ)
    powers = list(product(*(range(i+1) for i in range(n))))
    basis = [sp.prod(t**a for t, a in zip(y, p)) for p in powers]
    size = len(basis)

    @lru_cache(maxsize=None)
    def reduce(f):
        rem = sp.Poly(ideal.reduce(sp.expand(f))[1], *y)
        return [int(rem.coeff_monomial(p)) for p in basis]

    # Top-class functional, proportional to the alternating residue.
    pairing = mp.matrix([[reduce(f*g)[-1] for g in basis] for f in basis])
    assert abs(mp.det(pairing)) == 1

    @lru_cache(maxsize=None)
    def matrix(i, mark, transpose=False):
        d = y[i]-y[i+1]
        a, b = laurent(mark, top+1), laurent(k, top+1)
        out = mp.matrix(size)
        for j, f in enumerate(basis):
            sf = f.xreplace({y[i]:y[i+1], y[i+1]:y[i]})
            row = mp.matrix(reduce(sp.cancel((f-sf)/d)))
            for m in range(top+1):
                beta = (-1)**m if transpose else -1
                row += a[m]*mp.matrix(reduce(d**m*f))
                row += beta*b[m]*mp.matrix(reduce(d**m*sf))
            out[:,j] = row/phi(mark, k)
        return out

    eye = mp.eye(size)
    errors = []
    for i in range(n-1):
        for mark in [v, w, v+w]:
            m = matrix(i, mark)
            errors += [mp.norm(m.T*pairing-pairing*matrix(i, mark, True)),
                       mp.norm(matrix(i, -mark)*m-eye)]
    if n == 3:
        errors.append(mp.norm(matrix(0,w)*matrix(1,v+w)*matrix(0,v)
                              -matrix(1,v)*matrix(0,v+w)*matrix(1,w)))
    elif n == 2:
        assert abs(matrix(0,v)[0,1]*(-2)-2/phi(v,k)) < mp.mpf('1e-56')
    print('N=%d, dimension=%d, omega=%s, max error %s' %
          (n, size, omega, mp.nstr(max(errors), 6)))
    assert max(errors)<mp.mpf('1e-55')

if __name__ == '__main__':
    check(2)
    check(3)
