#!/usr/bin/env python3
"""Poincare-line transitions on ordered elliptic divisors in ranks 2 and 3.

Run with Python 3, SymPy and mpmath. At a collision the evaluation map uses
coinvariant jets of the repeated roots, reduced over QQ. No nearby distinct
points are substituted. The elliptic functions are evaluated numerically.
These tests concern the ordering bundle and the marked exchange, independently
of any descent claim for the spectral differential operators.
"""
from functools import lru_cache
from itertools import combinations, permutations, product
from math import factorial
import mpmath as mp
import sympy as sp

mp.mp.dps = 100
tau = mp.mpc('0.13', '0.73')
twopi = 2 * mp.pi * mp.j
omega = mp.exp(twopi * tau)
k = mp.mpf(2)/7
marks = tuple(map(mp.mpf, ('0.378','0.237','0.035')))
roots = tuple(map(mp.mpf, ('0.081','0.415','0.701')))


def theta(x):
    return mp.jtheta(1, mp.pi*x, mp.exp(mp.pi*mp.j*tau))


prime = mp.diff(theta, 0)


def phi(x, a):
    return prime*theta(x+a)/(theta(x)*theta(a))


@lru_cache(None)
def series(x, a, length):
    """Regular Taylor part of phi(x+t,a), dropping 1/t at x=0."""
    if x:
        return mp.taylor(lambda t: phi(x+t, a), 0, length)
    den = mp.taylor(theta, 0, length+2)[1:]
    num = mp.taylor(theta, a, length+1)
    out = [mp.mpf(1)]
    for i in range(1, length+2):
        out.append(num[i]/num[0] -
                   sum(den[j]*out[i-j] for j in range(1,i+1))/prime)
    return out[1:]


def swap(v, i):
    return v[:i]+(v[i+1],v[i])+v[i+2:]


def evaluate(poly, matrix):
    value = mp.zeros(matrix.rows)
    for c in reversed(poly):
        value = value*matrix + c*mp.eye(matrix.rows)
    return value


class Cluster:
    """A local Artin algebra for one assignment of the root clusters."""
    def __init__(self, word):
        self.word = word
        self.n = len(word)
        self.t = sp.symbols('t0:'+str(self.n))
        relations = []
        for label in sorted(set(word)):
            slots = [x for x, s in zip(self.t, word) if s == label]
            relations += [sp.symmetric_poly(r,*slots)
                          for r in range(1,len(slots)+1)]
        self.ideal = sp.groebner(relations,*self.t,order='lex',domain=sp.QQ)
        self.exps = list(product(*(range(word[:j+1].count(a))
                                   for j,a in enumerate(word))))
        self.basis = [sp.prod(t**e for t,e in zip(self.t,u)) for u in self.exps]
        self.size = len(self.basis)
        self.degree = sum(self.exps[-1])
        self.M = [self.columns([t*f for f in self.basis]) for t in self.t]

    def columns(self, polys):
        out = mp.zeros(self.size, len(polys))
        for j, f in enumerate(polys):
            rem = sp.Poly(self.ideal.reduce(sp.expand(f))[1], *self.t)
            for i, exp in enumerate(self.exps):
                out[i,j] = int(rem.coeff_monomial(exp))
        return out

    def lifts(self, chart):
        return tuple(roots[a]+chart[a]*tau for a in self.word)

    def exp(self, values):
        mat = sum((c*t for c,t in zip(values,self.M)),mp.zeros(self.size))
        return evaluate([1/mp.factorial(j) for j in range(self.degree+1)],mat)

    def monomial(self, chart, powers):
        val = mp.exp(twopi*sum(a*b for a,b in zip(self.lifts(chart),powers)))
        return val*self.exp([twopi*e for e in powers])

    def multiplier(self, first, second, z, mark_periods):
        old = self.lifts(first)
        periods = [second[j]-first[j] for j in self.word]
        scalar = sum(l*v + n*y + l*n*tau + j*(l+n)*k
                     for j,(y,v,l,n) in enumerate(zip(old,z,periods,mark_periods)))
        return mp.exp(twopi*scalar)*self.exp([twopi*n for n in mark_periods])

    def crossing(self, chart, i, v, source):
        """Local matrices of alpha-beta*s_i. Include the divided difference."""
        a,b = self.t[i:i+2]
        d = self.lifts(chart)[i]-self.lifts(chart)[i+1]
        t = self.M[i]-self.M[i+1]
        reflected = [f.xreplace({a:b,b:a}) for f in source.basis]
        diag = evaluate(series(d,v,self.degree),t)
        off = evaluate(series(d,k,self.degree),t)*self.columns(reflected)
        if not d:
            diag += self.columns([sp.cancel((f-g)/(a-b))
                                  for f,g in zip(self.basis,reflected)])
        return diag/phi(v,k), -off/phi(v,k)


class Ordering:
    def __init__(self, word):
        self.word = word
        n = self.n = len(word)
        self.exps = list(product(*(range(j+1) for j in range(n))))
        self.size = factorial(n)
        self.clusters = {s:Cluster(s) for s in sorted(set(permutations(word)))}
        self.rows = {}
        start = 0
        for s,C in self.clusters.items():
            self.rows[s] = slice(start,start+C.size)
            start += C.size
        assert start == self.size

    @lru_cache(None)
    def V(self, chart):
        out = mp.zeros(self.size)
        for s,C in self.clusters.items():
            for j,m in enumerate(self.exps):
                out[self.rows[s],j] = C.monomial(chart,m)[:,0]
        return out

    @lru_cache(None)
    def inv(self, chart):
        return self.V(chart)**-1

    @lru_cache(None)
    def gram(self, chart):
        # In each monic Artin basis the last coefficient, with sign (-1)^L,
        # is the alternating residue sum_sigma f(w^sigma)/Delta(w^sigma).
        L = self.n*(self.n-1)//2
        functional = (-1)**L*self.inv(chart)[self.size-1,:]
        out = mp.zeros(self.size)
        for i,a in enumerate(self.exps):
            for j,b in enumerate(self.exps):
                val = mp.zeros(self.size,1)
                for s,C in self.clusters.items():
                    m = tuple(t+u for t,u in zip(a,b))
                    val[self.rows[s],0] = C.monomial(chart,m)[:,0]
                out[i,j] = (functional*val)[0]
        return out

    def ratio(self, first, second):
        # Confluent ratio of Vandermondes in multiplicative coordinates.
        def diff(chart, a, b):
            return (mp.exp(twopi*(roots[a]+chart[a]*tau)) -
                    mp.exp(twopi*(roots[b]+chart[b]*tau)))
        out = 1
        for a,b in combinations(self.word,2):
            if a == b:
                out *= omega**(second[a]-first[a])
            else:
                out *= diff(second,a,b)/diff(first,a,b)
        return out

    def transition(self, A, B, z, n, dual=False):
        mult = mp.zeros(self.size)
        for s,C in self.clusters.items():
            block = C.multiplier(A,B,z,n)
            mult[self.rows[s],self.rows[s]] = block**-1 if dual else block
        fac = self.ratio(A,B) if dual else 1
        return fac*self.inv(B)*mult*self.V(A)

    @lru_cache(None)
    def exchange(self, chart, i, v):
        out = mp.zeros(self.size)
        for s,C in self.clusters.items():
            src = swap(s,i)
            diag,off = C.crossing(chart,i,v,self.clusters[src])
            out[self.rows[s],self.rows[s]] += diag
            out[self.rows[s],self.rows[src]] += off
        return self.inv(chart)*out*self.V(chart)


def check(word):
    P = Ordering(word)
    errors = {}
    def equal(a,b,tag):
        err = mp.norm(a-b)/max(1,mp.norm(a),mp.norm(b))
        errors[tag] = max(err,errors.get(tag,0))
        if err > mp.mpf('1e-64'):
            raise AssertionError((word,tag,err))

    z = marks[:P.n]
    A,B,C = (0,0,0),(1,-1,0),(0,1,-1)
    n = (1,0,-1)[:P.n]
    m = (0,-1,1)[:P.n]
    nz = tuple(a+b*tau for a,b in zip(z,n))
    T = P.transition(A,B,z,n)
    S = P.transition(B,C,nz,m)
    J = P.transition(A,C,z,tuple(a+b for a,b in zip(n,m)))
    equal(S*T,J,'cocycle')
    equal(P.transition(B,A,nz,tuple(-j for j in n))*T,
          mp.eye(P.size),'inverse')
    dual = P.transition(A,B,z,n,dual=True)
    equal(dual.T*P.gram(B)*T,P.gram(A),'dual residue')
    equal(mp.det(P.V(B))/mp.det(P.V(A)),
          P.ratio(A,B)**(P.size//2),'confluent Vandermonde')
    for i in range(P.n-1):
        X = P.exchange(A,i,z[i]-z[i+1])
        Y = P.exchange(B,i,nz[i]-nz[i+1])
        moved = P.transition(A,B,swap(z,i),swap(n,i))
        equal(Y*T,moved*X,'marked crossing')
        equal(P.exchange(B,i,nz[i+1]-nz[i])*Y,mp.eye(P.size),'unitarity')
    if P.n == 3:
        v,w = nz[0]-nz[1],nz[1]-nz[2]
        X = lambda i,a: P.exchange(B,i,a)
        equal(X(0,w)*X(1,v+w)*X(0,v),
              X(1,v)*X(0,v+w)*X(1,w),'braid')
    if word == (0,0):
        # Compare the common additive difference coordinate delta=t_1-t_2.
        L = mp.matrix([[1,0],[0,-2]])
        H = L**-1*P.V(B)*T*P.inv(A)*L
        scalar = mp.exp(twopi*(sum(z)+roots[0]+tau+k))
        equal(H,scalar*mp.matrix([[1,0],[mp.pi*mp.j,1]]),'rank-two jet')
    print('root clusters %s, dimension %d, max relative error %s' %
          (word,P.size,mp.nstr(max(errors.values()),6)))


if __name__ == '__main__':
    for word in [(0,1),(0,0),(0,1,2),(0,0,1),(0,0,0)]:
        check(word)
