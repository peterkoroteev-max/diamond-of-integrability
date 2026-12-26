"""Exact checks of first-p coefficients over Q[omega]/omega^4."""
from fractions import Fraction as F
from math import prod
from functools import lru_cache
from itertools import permutations
M=3
class S(tuple):
    def __new__(cls,a=0):
        if isinstance(a,(int,F)): a=[a]+[0]*M
        return tuple.__new__(cls, map(F,a))
    def __add__(u,v): return S([a+b for a,b in zip(u,S(v))])
    __radd__=__add__
    def __neg__(u): return S([-x for x in u])
    def __sub__(u,v): return u+(-S(v))
    def __rsub__(u,v): return S(v)+(-u)
    def __mul__(u,v):
        v=S(v)
        return S([sum(u[j]*v[i-j] for j in range(i+1)) for i in range(M+1)])
    __rmul__=__mul__
    def __truediv__(u,v):
        v=S(v); r=[]
        for i in range(M+1): r.append((u[i]-sum(v[j]*r[i-j] for j in range(1,i+1)))/v[0])
        return S(r)
    def root(u):
        assert u[0]==1
        r=[F(1)]
        for i in range(1,M+1): r.append((u[i]-sum(r[j]*r[i-j] for j in range(1,i)))/2)
        return S(r)
q,t=F(3),F(2)
def terms(x):
    for n in range(-M,M+2):
        k=n*(n-1)//2
        if k<=M:
            v=[F(0)]*(M+1); v[k]=(-F(x))**n
            yield n,S(v)
@lru_cache(None)
def th(x): return sum(a for _,a in terms(x))
@lru_cache(None)
def dx(x): return sum(n*a for n,a in terms(x))
@lru_cache(None)
def R(x): return th(t*x)*th(q*x/t)/(th(x)*th(q*x))
@lru_cache(None)
def tau(x): return th(x)/S(1-x)
@lru_cache(None)
def half(x): return (tau(t*x)*tau(q*x/t)/(tau(x)*tau(q*x))).root()
def P(y):
    a={0:S(1)}
    for x in y:
        v={}
        for r,f in a.items():
            for i,g in terms(x):
                v[r+i]=v.get(r+i,S(0))+f*g
        a={i:b for i,b in v.items() if any(b)}
    return a
def change(y,i,r): return tuple(a*r if j==i else a for j,a in enumerate(y))
def strip(y,I,z):
    n=len(y); k=len(I)
    return S(t**(-k*(k-1)//2))*prod(th(t*z*y[i]/q)/th(z*y[i]) for i in I)*prod(
        half(y[i]/(q*y[j]))*((y[i]/t-y[j])/(y[i]-y[j]))
        for i in I for j in range(n) if j not in I)
def hook(y,h,l,z):
    I=tuple(range(len(y)))
    return strip(y,tuple(i for i in I if i!=l),z/t)/strip(change(y,l,q),I,z/t)*strip(change(y,l,q),(h,),z)
def c(y,h,l):
    y1=change(y,l,q)
    return S(t**(1-len(y)))*prod((t*y[l]-v)/(y[l]-v)*half(v/(q*y[l])) for j,v in enumerate(y) if j!=l)*prod(
         (y1[h]-t*v)/(y1[h]-v)*half(y1[h]/(q*v)) for j,v in enumerate(y1) if j!=h)
for n in [2,3,4]:
    y=tuple(map(F,[5,7,11,13][:n])); I=tuple(range(n))
    a=P(y)
    vel=[]
    for i,x in enumerate(y):
        A=prod(R(x/v) for v in y if v!=x); B=prod(R(v/x) for v in y if v!=x)
        assert A==c(y,i,i)
        vel.append(x*th(q/t)*th(t)/(dx(1)*th(q))*(B-A))
    assert sum(vel[i]/x for i,x in enumerate(y))==S()
    assert any(vel[0][1:])
    vals=[]
    for z in (F(17),F(1,19),F(23,29)):
        diag=sum(hook(y,i,i,z) for i in I)-strip(tuple(q*x for x in y),I,z)/strip(tuple(q*x for x in y),I,z/t)
        vals.append(diag+sum(vel[i]/x*dx(z*x)/th(z*x) for i,x in enumerate(y)))
    assert vals[0]==vals[1]==vals[2]
    count=0
    for h,l in permutations(I,2):
        v=change(change(y,h,t/q),l,q/t)
        u=change(change(y,h,1/q),l,q)
        b,d=P(u),P(v)
        k=-th(t)*th(q*q*y[l]/(t*y[h]))/(th(q)*th(q*y[l]/y[h]))
        for j in a.keys()|b.keys()|d.keys():
            assert d[0]*b.get(j,0)-b[0]*d.get(j,0)==k*(b[0]*a.get(j,0)-a[0]*b.get(j,0))
        z=F(17)
        assert hook(y,h,l,z)==c(y,h,l)*prod(th(z*r)/th(z*s) for r,s in zip(v,y))
        assert (k*c(y,h,l)*(sum(y)-sum(u)))[0]==c(y,h,l)[0]*((1-t)*y[h]/q+(1-1/t)*q*y[l])
        count+=1
    print('N =',n,'all diagonal and',count,'nonzero-shift channels verified modulo omega^4')
    print('  eta_1 through degree one:',str(vel[0][0]),str(vel[0][1]))
