"""Exact, finite-order tests of the oval-2 one-row spectral pencil. Python standard library only."""
from fractions import Fraction as F
from itertools import product, combinations
from math import prod
from functools import lru_cache
L = 2  # through omega**2
Q, t = F(2, 3), F(3, 5)
one = (F(1),) + (F(0),)*L
zero = (F(0),)*(L+1)
def plus(a, b): return tuple(x+y for x,y in zip(a,b))
def scale(a, s): return tuple(s*x for x in a)
def times(a, b): return tuple(sum(a[i]*b[n-i] for i in range(n+1)) for n in range(L+1))
def inv(a):
    b = [1/a[0]]
    for n in range(1,L+1): b.append(-sum(a[j]*b[n-j] for j in range(1,n+1))/a[0])
    return tuple(b)
def weight(k): return k*(k-1)//2
ns = [k for k in range(-L-2,L+3) if weight(k)<=L]
def theta(v):
    return tuple(sum((-v)**k for k in ns if weight(k)==n) for n in range(L+1))
@lru_cache(None)
def b(j):
    if j==0: return one
    return times(b(j-1), times(theta(t*Q**(j-1)),inv(theta(Q**j))))
def vand(x): return prod(u-v for u,v in combinations(x,2))
def monic_row(x,m):
    ans=zero
    for alpha in product(range(m+1),repeat=len(x)):
        if sum(alpha)!=m: continue
        c=one
        for l in alpha: c=times(c,b(l))
        ans=plus(ans,scale(c,prod(xi**l for xi,l in zip(x,alpha))))
    return times(ans,inv(b(m)))
def check(x,m,z):
    N=len(x); s=tuple(Q**(m if i==0 else 0)*t**(N-i-1) for i in range(N))
    dz,d0,opz,op0=zero,zero,zero,zero
    for n in product(ns,repeat=N):
        w=sum(map(weight,n))
        if w>L: continue
        r=sum(n); zz=(-z)**r
        d=prod(si**k for si,k in zip(s,n))
        coef=vand(tuple(t**k*xi for k,xi in zip(n,x)))/vand(x)
        wave=monic_row(tuple(Q**k*xi for xi,k in zip(x,n)),m)
        a=(F(0),)*w+scale(wave[:L+1-w],coef)
        c=tuple(d if i==w else F(0) for i in range(L+1))
        dz=plus(dz,scale(c,zz)); opz=plus(opz,scale(a,zz))
        if r==0: d0=plus(d0,c); op0=plus(op0,a)
    assert times(d0,opz)==times(dz,op0),(x,m,z)
if __name__=='__main__':
    count=0
    for N in (2,3):
        for x in [(F(2),F(5),F(11))[:N],(F(3),F(7),F(13))[:N]]:
            for m in (1,2,3,4):
                for z in (F(4,7),F(5,11)):
                    check(x,m,z);count+=1
    print(f'{count} one-row evaluations agree in every coefficient through omega^{L}.')
