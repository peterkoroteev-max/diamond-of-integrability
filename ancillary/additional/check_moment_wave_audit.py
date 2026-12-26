"""Exact independent test of the rank-three moment wave at k=2, h=1.
Operates on coefficients of K and omega directly, without finite row lengths.
A scalar independent of the c coordinates cancels in the cross-multiplied pencil.
"""
from fractions import Fraction as F
from functools import lru_cache
from itertools import product,combinations
from math import prod,factorial
N=3; H=1; G=2; KORDER=4; OORDER=2
c=(F(1),F(4),F(8)); z=F(3,7)
def wt(n):return n*(n-1)//2
def vand(c):return prod(a-b for a,b in combinations(c,2))
ns=[n for n in range(-4,5) if wt(n)<=OORDER]
@lru_cache(None)
def fun(x,r,d):
    # [s^d omega^r] exp(-x*s) Theta(exp(-s))/s, summed at each omega degree.
    return sum(F((-1)**n if n>=0 else (-1)**(-n))*(-x-n)**(d+1)/factorial(d+1) for n in ns if wt(n)==r)
@lru_cache(None)
def wave(x):
    out={}
    for ds in product(range(KORDER+1),repeat=N):
        d=sum(ds)
        if d>KORDER: continue
        # (2)_d values in N dimensions, Dirichlet moments.
        factor=F(prod(factorial(t+1) for t in ds)*factorial(2*N-1),factorial(2*N+d-1))
        for rs in product(range(OORDER+1),repeat=N):
            r=sum(rs)
            if r>OORDER: continue
            out[r,d]=out.get((r,d),0)+factor*prod(fun(a,s,t) for a,s,t in zip(x,rs,ds))
    return out
def addto(t,m,h):
    for (i,j),v in m.items():t[i,j]=t.get((i,j),0)+v*h
def mul(a,b):
    ans={}
    for (r,d),u in a.items():
        for (s,e),v in b.items():
            if r+s<=OORDER and d+e<=KORDER:ans[r+s,d+e]=ans.get((r+s,d+e),0)+u*v
    return ans
D0={}; Dz={}; Bz={}; B0={}
for n in product(ns,repeat=N):
    r=sum(map(wt,n)); nsum=sum(n)
    if r>OORDER:continue
    amp=vand(tuple(x+G*i for x,i in zip(c,n)))/vand(c)
    sh=wave(tuple(x+H*i for x,i in zip(c,n)))
    sm={(s+r,d):u for (s,d),u in sh.items() if s+r<=OORDER}
    sp={(r,d):F((-H*n[0])**d,factorial(d)) for d in range(KORDER+1)}
    addto(Dz,sm,amp*(-z)**nsum); addto(Bz,sp,(-z)**nsum)
    if not nsum: addto(D0,sm,amp); addto(B0,sp,1)
assert mul(B0,Dz)==mul(Bz,D0)
print('Passed: N=3, k=2, h=1, c=(1,4,8), z=3/7; all 15 coefficients through K^4 and omega^2.')
