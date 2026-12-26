"""Checks of the finite current relations and the formal square.

Run python3 -B check_toroidal_algebra.py with mpmath and sympy.
The checks of the square use the actual matrix elements of both modes.
They do not attempt to establish PBW or rigidity by numerical testing.
"""
from collections import Counter, defaultdict
from functools import lru_cache
from itertools import product
from mpmath import mp
import sympy as sp

mp.dps = 90
omega, Q, t, z0 = map(mp.mpf, ("0.003", "0.61", "0.83", "0.47"))
s = t / Q
q3 = Q, 1/t, s
worst = defaultdict(lambda: mp.zero)
counts = Counter()


def check(a, b, key, scale=1):
    error = abs(a-b)/max(1, abs(a), abs(b), scale)
    assert mp.isfinite(error) and error < mp.mpf('1e-56'), (a, b, key, error)
    worst[key] = max(worst[key], error)
    counts[key] += 1


@lru_cache(None)
def theta(x):
    return mp.qp(x,omega)*mp.qp(omega/x,omega)


def b(x):
    return theta(t*x)/theta(Q*x)


ell = theta(t)*theta(1/s)/theta(Q)


@lru_cache(None)
def R(x):
    return theta(t*x)*theta(x/s)/(theta(x)*theta(Q*x))


def r(x):
    return R(x)/ell


def g(x):
    return mp.fprod(theta(a*x)/theta(x/a) for a in q3)


def phi(x,a):
    return theta(a*x)/(theta(a)*theta(x))


def cartan(v,V):
    return mp.fprod(r(v/x) for x in V)


def numeric_jets(n):
    # Product of + and - tests with a shared pole, testing the first jet.
    V = [mp.mpf('0.72') + mp.mpf('0.127')*i for i in range(n)]
    pole = mp.mpf('1.46')
    dtheta = -mp.qp(omega,omega)**2
    def fh(x):
        return phi(x/pole,s)*phi(x/pole,1/s)
    terms = []
    for i,u in enumerate(V):
        rest = V[:i]+V[i+1:]
        terms.append(fh(u)*mp.fprod(r(u/v) for v in rest))
        terms.append(-fh(u/Q)*mp.fprod(r(v/u) for v in rest))
        for direction in (-1,1):
            edge = u if direction == 1 else u/Q
            changed = rest+[u*Q**direction]
            def diff(e):
                v = pole*mp.exp(e)
                return cartan(v,changed)-cartan(v,V)*g(v/edge)**direction
            for j in (0,1,2):
                check(mp.diff(diff,mp.zero,j),0,"Cartan jets")
    # fh(p exp(e)) is even with leading coefficient 1/theta'(1)^2.
    residue = -mp.diff(lambda e:cartan(pole*mp.exp(e),V),mp.zero)/dtheta
    check(mp.fsum(terms),residue,"double-pole bracket",mp.fsum(map(abs,terms)))
    for a in (s,1/s):
        for x in map(mp.mpf, ("0.11","0.23","0.49")):
            rhs = mp.fsum(x**k/(1-a*omega**k) for k in range(-115,245))
            check(-dtheta*phi(x,a),rhs,"Laurent expansion")


def reflect(mu):
    return tuple(-a for a in reversed(mu))


def values(mu):
    return tuple(t**(len(mu)-1-i)*Q**a for i,a in enumerate(mu))


def mode(mu,j,sign,m):
    V = values(mu)
    u = V[j]
    if sign == 1:
        return u**m*mp.fprod(R(u/v) for v in V[:j])
    return (u/Q)**m*mp.fprod(R(v/u) for v in V[j+1:])


def square(n):
    tau = t**(n-1)
    L = ell**(n-1)*b(z0)*b(1/(z0*t*tau))/s
    x = mp.sqrt(L/tau)
    y = tau*x
    for d,m in product(range(-3,4),range(-5,6)):
        def tilt(i,k):
            return x**i*y**k
        check(tilt(d,m)*tilt(-m,d),L**d*tau**m,"square character")
        check(tilt(d,m)*tilt(-m,d)*tilt(-d,-m)*tilt(m,-d),1,"fourth power")
        # Implement the action on the four multiplicative coordinate functions.
        def turn(v):
            return v[2],v[3],v[1],v[0]
        def shift(v,i,k):
            return v[0]*Q**(-i),v[1]*Q**i,v[2]*Q**(-k),v[3]*Q**k
        # pullback by turn represents the substitution on the moment algebra
        v = (mp.mpf('0.68'),mp.mpf('1.2'),mp.mpf('0.4'),mp.mpf('1.7'))
        a = shift(turn(v),d,m)
        c = turn(shift(v,-m,d))
        for h,j in zip(a,c):
            check(h,j,"rotated moments")
        # The extended intertwiner goes to b^(-j) with polynomial degree h.
        h,j = 1-n,n-3
        def framing(k,l):
            return -l,k,x**k*y**l
        k,l,A = framing(h,j)
        k1,l1,B = framing(h+d,j+m)
        assert (k1,l1) == (k-m,l+d)
        check(B,A*tilt(d,m),"loop intertwiner character")
        def moments(v,k):
            return v*Q**k, v*Q**(-k)
        xi, eta = mp.mpf('0.72'), mp.mpf('1.17')
        src = moments(xi,h)+moments(eta,j)
        tgt = moments(eta,k)+moments(xi,l)
        assert turn(tgt) == src
    for mu in [(0,)*n,tuple(1-i//2 for i in range(n)),tuple(4-2*i for i in range(n))]:
        nu = reflect(mu)
        for m in range(-4,5):
            check(mp.fsum(v**m for v in values(nu)),
                  tau**m*mp.fsum(v**(-m) for v in values(mu)),"Cartan square")
            for i,sgn in product(range(n),(-1,1)):
                # First reflection contributes L^|mu|, second L^(-|mu|+sgn).
                lhs = L**sum(mu)*mode(nu,n-1-i,sgn,m)*L**(sum(nu)+sgn)
                rhs = (x**sgn*y**m)*(x**(-m)*y**sgn)*Q**(-m)*mode(mu,i,-sgn,-m)
                check(lhs,rhs,"reflected root modes")


def exact_trigonometric():
    u,v,w,a,c = sp.symbols("u v w a c")
    params = a,c,1/(a*c)
    def P(x,y):
        return sp.prod(x-q*y for q in params)
    S = v/w+v/u-u/v-w/v
    rhs = P(1,1)*(u*v*w)**2*S-(u*v*w-w**3)*P(u,v)-(u*v*w-u**3)*P(v,w)
    assert sp.cancel(v*(v**2-u*w)*P(u,w)-rhs) == 0
    print("Trigonometric cubic modulo the two quadratics: exact")


if __name__ == "__main__":
    exact_trigonometric()
    for rank in range(2,6):
        numeric_jets(rank)
        square(rank)
    for name, count in counts.items():
        print(f"{name:25} {count:4}   max scaled error {mp.nstr(worst[name], 5)}")
