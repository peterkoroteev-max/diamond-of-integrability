"""Test the Appendix formula using the actual flag determinants in ranks 2,3.
Also test the mixed exchange of the two ungraded operators, and the distinction
between VL and LV. Requires the adjacent check_determinant.py and mpmath.
"""
from collections import defaultdict
from functools import lru_cache
from math import prod
from mpmath import mp
from check_determinant import (theta, Q, t, chain, values, shift, swap, check,
                               symmetric_modes, point, error, modes)
p = mp.mpf('.037')
kappa = mp.mpf('.173')


def flag(N):
    # s_k has multiplier (-1)^N/(kappa*x^N) under x -> p x.
    @lru_cache(None)
    def section(k,x):
        d = N-1-k
        return x**d * theta((-1)**(N+1)*kappa*p**d*x**N,p**N)

    @lru_cache(None)
    def determinant(xs):
        if len(xs)==0:
            return mp.one
        if len(set(xs))!=len(xs):
            return mp.zero
        return mp.det(mp.matrix([[section(k,x) for k in range(N-len(xs),N)]
                                 for x in xs]))

    def stage(i,n):
        def op(arg):
            xs=values(arg)
            result={}
            for j in range(i,N):
                arg2=swap(arg,i,j)
                ratio=determinant((t**n*xs[j],)+xs[i+1:])/determinant(xs[i:])
                tail=determinant(values(arg2)[i+1:])/determinant(xs[i+1:])
                result[shift(arg2,i,n)]= (1 if j==i else -1)*ratio*tail
            return result
        return op

    def word(arg,ns):
        return chain(arg,*(stage(i,n) for i,n in enumerate(ns)))
    check(f"N={N}  literal suffix determinants",symmetric_modes(N,p,kappa,word))


def ungraded():
    x=point(2)

    def M(n,arg,h=kappa):
        x1,x2=values(arg)
        def G(w):
            return theta(-h*w*w,p*p)
        def v(w):
            return w*theta(-h*p*w*w,p*p)/G(w)
        z=t**n
        den=v(x1)-v(x2)
        a=(v(z*x1)-v(x2))/den*G(z*x1)/G(x1)
        b=(v(x2)-v(z*x2))/den*G(z*x2)/G(x2)
        return a,b

    def move(arg,n,m):
        return shift(shift(arg,0,n),1,m)

    def N(m,arg):
        y=move(arg,-m,-m)
        a,b=M(m,y)
        w,r=M(m,swap(y))
        u=prod(values(y))
        coeff=theta(kappa*u*t**(2*m),p)/theta(kappa*u,p)
        return w*coeff/(a*w-b*r),-b*coeff/(a*w-b*r)

    def first(n,h=kappa):
        def op(arg):
            a,b=M(n,arg,h)
            return {shift(arg,0,n):a,shift(swap(arg),0,n):b}
        return op

    def second(m):
        def op(arg):
            w=shift(arg,1,m)
            c,d=N(m,w)
            return {w:t**m*c,swap(w):t**m*d}
        return op

    residual=mp.zero
    for n in modes:
        u=prod(values(x))*Q**(-n)
        rho=t**n*theta(kappa*u*t**(2*n),p)/theta(kappa*u,p)
        actual=chain(x,second(n),first(n,kappa*Q**(-2*n)))
        residual=max(residual,error(actual,{move(x,n,n):rho}))
    check("Dynamical reverse exchange",residual)

    residual=mp.zero
    for n in modes:
        for m in modes:
            left=defaultdict(lambda:mp.zero)
            v,w=move(x,n,m),move(x,m,n)
            a,b=M(n,x)
            c,d=N(m,v)
            left[v]+=t**m*a*c
            left[swap(v)]+=t**m*a*d
            c,d=N(m,swap(w))
            left[w]+=t**m*b*d
            left[swap(w)]+=t**m*b*c
            residual=max(residual,error(left,chain(x,first(n),second(m))))
            v=move(x,0,m)
            a,b=M(n,v)
            w,r=M(n,swap(v))
            c,d=N(m,v)
            right={move(x,n,m):t**m*(c*a+d*r),
                   swap(move(x,0,m+n)):t**m*(c*b+d*w)}
            residual=max(residual,error(right,chain(x,second(m),first(n))))
    check("Unrestricted mixed exchange",residual)

    def sector(ns):
        def op(arg):
            total=defaultdict(lambda:mp.zero)
            for n,m in ns:
                X=prod(values(arg))
                h=theta(kappa*X*t**(n+m),p)/theta(kappa*X,p)
                for y,c in chain(arg,first(n),second(m)).items():
                    total[tuple(sorted(y))]+=c/h
            return total
        return op
    V=sector([(1,-1),(-1,1)])
    L=sector([(1,0),(0,1)])
    u=values(x)[0]/values(x)[1]
    goal=t**(-1)*theta(t**2*u,p)/theta(u,p)*theta(t*Q**2*u,p)/theta(Q**2*u,p)
    check("Left normalized outer coefficient",abs(chain(x,V,L)[move(x,2,-1)]-goal))
    print("Relative difference VL versus LV at sample       ",mp.nstr(error(chain(x,V,L),chain(x,L,V)),6))


if __name__=='__main__':
    flag(2)
    flag(3)
    ungraded()
