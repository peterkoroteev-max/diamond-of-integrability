"""Exact finite-order regression of the three-particle branching theorem.

Independent direct alternant action on the symmetrized polynomial.
All signed Laurent modes are included, with rational arithmetic in a truncated
omega series. This finite regression complements the all-orders analytic proof.
"""
from collections import defaultdict
from fractions import Fraction as F
from functools import lru_cache
from itertools import permutations, product
from math import prod

Q, t = F(2,3), F(3,5)
ORDER = 2
ZERO = (F(0),)*(ORDER+1)
ONE = (F(1),)+ZERO[1:]


def add(a,b):
    return tuple(x+y for x,y in zip(a,b))


def scale(a,v):
    return tuple(x*v for x in a)


def mul(a,b):
    return tuple(sum(a[i]*b[j-i] for i in range(j+1)) for j in range(ORDER+1))


def inv(a):
    assert a[0]
    out = [1/a[0]]
    for j in range(1,ORDER+1):
        out.append(-sum(a[i]*out[j-i] for i in range(1,j+1))/a[0])
    return tuple(out)


def mult(*args):
    out=ONE
    for s in args:out=mul(out,s)
    return out


MODES=[(n,n*(n-1)//2) for n in range(-ORDER-1,ORDER+3)
       if n*(n-1)//2<=ORDER]


@lru_cache(None)
def theta(v):
    return tuple(sum((-v)**i for i,w in MODES if w==j) for j in range(ORDER+1))


@lru_cache(None)
def b(i):
    if i==0:return ONE
    return mult(b(i-1),theta(t*Q**(i-1)),inv(theta(Q**i)))


@lru_cache(None)
def f(i):
    # f(t Q^i) taking f(t)=1
    if i==0:return ONE
    return mult(f(i-1),theta(t*Q**i),inv(theta(t*t*Q**(i-1))))


@lru_cache(None)
def spectral(exps):
    # u=-z, d(z)=prod Theta(z t^j Q^a), j in descending order
    v=[t**(2-i)*Q**a for i,a in enumerate(exps)]
    ans=defaultdict(lambda:[F(0) for i in range(ORDER+1)])
    for row in product(MODES,repeat=3):
        modes,weights=zip(*row)
        w=sum(weights)
        if w<=ORDER:
            ans[sum(modes)][w]+=prod(x**m for x,m in zip(v,modes))
    return {u:tuple(c) for u,c in ans.items()}


def wave(L,a,bottom):
    d=L+a+bottom
    raw=defaultdict(lambda:ZERO)
    for A in range(a,L+1):
        for B in range(bottom,a+1):
            C=mult(b(L-A),b(A-a),b(a-B),b(B-bottom),f(A-B),f(L-bottom),
                   inv(mult(b(L-a),b(a-bottom),b(A-B),f(L-B),f(A-bottom))))
            for k in range(A-B+1):
                p=(d-A-B,k+B,A-k)
                raw[p]=add(raw[p],mult(C,b(k),b(A-B-k)))
    sym=defaultdict(lambda:ZERO)
    for p,c in raw.items():
        for m in permutations(p):
            sym[m]=add(sym[m],scale(c,F(1,6)))
    assert sym[(L,a,bottom)][0]!=0
    return sym


def check(weight):
    P=wave(*weight)
    d=spectral(weight)
    rows=defaultdict(lambda:defaultdict(lambda:ZERO))
    for p,coef in P.items():
        for powers in permutations((2,1,0)):
            beta=tuple(a+j for a,j in zip(p,powers))
            if not beta[0]>beta[1]>beta[2]:
                continue   # other coefficients follow by antisymmetry
            exps=tuple(p[powers.index(i)] for i in (2,1,0))
            sign=(-1)**sum(powers[i]<powers[j] for i in range(3) for j in range(i+1,3))
            row=rows[beta]
            for u,du in spectral(exps).items():
                row[u]=add(row[u],scale(mul(coef,du),sign))
    for beta,row in rows.items():
        for u in set(d)|set(row):
            left=mul(d[0],row.get(u,ZERO))
            right=mul(d.get(u,ZERO),row[0])
            assert left==right,(weight,beta,u,left,right)
    print(f'{weight}: {len(rows)} alternating rows, all {len(d)} Laurent modes through omega^{ORDER} passed')


if __name__=='__main__':
    for w in ((0,0,0),(3,3,3),(4,4,1),(5,2,2),(4,1,0),(7,3,1),(8,4,0)):
        check(w)
