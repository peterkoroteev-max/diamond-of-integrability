"""Meromorphic normalization of the rotated coproduct on the multiplicative cover.

Finite checks for Section 10.16. The two methods for L compare the double
product with the pair in J/B. This also checks the two-row descent obstruction
using the meromorphic continuation of the coefficient, with no mode truncation
at the shifted point. Requires mpmath.
"""
from mpmath import mp

mp.dps = 75
Q, t, omega = map(mp.mpf, ('.36', '.81', '.015'))
errors = []


def same(x, y):
    err = abs(x-y)/max(1, abs(x), abs(y))
    errors.append(err)
    if err > mp.mpf('1e-51'):
        raise AssertionError((x, y, err))


def weight(m):
    return omega**m*(t**m+(Q/t)**m-1-Q**m)/(m*(1-omega**m)*(1-Q**m))


def L(x):
    def part(u):
        return mp.fprod(mp.qp(omega**a*u, Q) for a in range(1, 34))
    return part(t*x)*part(Q*x/t)/(part(x)*part(Q*x))


def sym_pair(x, sign):
    return mp.exp(mp.fsum(weight(m)*(x**(-m)+sign*x**m)/2 for m in range(1, 140)))


def R(x, p):
    def th(u):
        return (1-u) if not p else mp.qp(u,p)*mp.qp(p/u,p)
    return th(t*x)*th(Q*x/t)/(th(x)*th(Q*x))


def phi(x, n, p):
    ell = (1-t)*(1-Q/t)/(1-Q) if not p else mp.qp(t,p)*mp.qp(p/t,p)*mp.qp(Q/t,p)*mp.qp(p*t/Q,p)/(mp.qp(Q,p)*mp.qp(p/Q,p))
    def step(i):
        return R(x*Q**i,p)/ell
    if n >= 0:
        return mp.fprod(step(i) for i in range(n))
    return 1/mp.fprod(step(i) for i in range(n,0))


if __name__ == '__main__':
    for x in map(mp.mpf, ('.59', '1.17', '1.54')):
        same(L(x), sym_pair(x,-1)/sym_pair(x,1))
        same((sym_pair(x,-1)/sym_pair(Q*x,-1))**2, R(x,omega)/R(x,0))
        # Cancel the scalar ell in two profiles of the same length.
        for n in (-2,-1,1,2):
            y=mp.mpf('1.29')
            ratio = phi(x,n,omega)*phi(y,n,0)/(phi(x,n,0)*phi(y,n,omega))
            # Larger arguments require extra terms in the logarithmic sum.
            def gauge(z):
                return mp.exp(mp.fsum(weight(m)*(z**(-m)-z**m)/2 for m in range(1,420)))
            same(ratio, (gauge(x)*gauge(Q**n*y)/(gauge(Q**n*x)*gauge(y)))**2)
            same(phi(x,n,omega)*phi(1/x,-n,omega), 1)
        def ratio(y):
            return -weight(1)+(1-t)*(1-Q/t)/(1-1/Q)*y/(1-Q*y)
        same(ratio(x),mp.diff(L,0)+(1-t)*(1-Q/t)/(1-1/Q)*x/(1-Q*x))
        assert abs(ratio(omega*x)-ratio(x))>mp.mpf('1e-6')
    print(len(errors), 'normalization checks passed. Maximum scaled error', mp.nstr(max(errors),6))
    print('Three period-shift comparisons detected failure of scalar descent.')
