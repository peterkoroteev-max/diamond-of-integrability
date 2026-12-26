"""Exact ordered-generator and spherical checks for Sections 5, 7, 8 and 9.

Run with Python 3.9 or newer. Only the standard library is needed.
A polynomial is a dictionary taking its exponent tuples to rational numbers.
Products act on the rightmost input first. These tests are finite examples.
"""
from fractions import Fraction as F
from itertools import combinations
from math import comb, prod
from collections import defaultdict

Q,t,d,k=F(5,3),F(7,4),F(3,7),F(5,4)
c=d*k

def add(*polys):
    result=defaultdict(F)
    for p in polys:
        for a,r in p.items():
            result[a]+=r
    return {a:r for a,r in result.items() if r}

def scale(p,z):
    return {a:r*z for a,r in p.items() if r*z}

def minus(p,q):
    return add(p,scale(q,-1))

def raised(a,i,b=1):
    a=list(a)
    a[i]+=b
    return tuple(a)

def X(p,i):
    return {raised(a,i):r for a,r in p.items()}

def diff(p,i):
    return {raised(a,i,-1):r*a[i] for a,r in p.items() if a[i]}

def swap(p,i,j):
    def perm(a):
        b=list(a)
        b[i],b[j]=b[j],b[i]
        return tuple(b)
    return {perm(a):r for a,r in p.items()}

def divdiff(p,i,j):
    """(1-s_ij)/(X_i-X_j), evaluated as a polynomial."""
    result=defaultdict(F)
    for a,r in p.items():
        low=min(a[i],a[j])
        high=max(a[i],a[j])
        for v in range(low,high):
            b=list(a)
            b[i],b[j]=v,low+high-1-v
            result[tuple(b)]+=r if a[i]>a[j] else -r
    return add(result)

def evaluate(p,point):
    return sum(r*prod(x**a for x,a in zip(point,word)) for word,r in p.items())

def run(n):
    rows=range(n)
    unit=(0,)*n
    f={tuple(range(n)):F(1),raised(raised(unit,0,3),n-1):F(2,3)}
    sym=add(*({raised(unit,i,3):F(1)} for i in rows),
            *({raised(raised(unit,i),j):F(2)} for i,j in combinations(rows,2)))

    def hecke(p,i):
        b=divdiff(p,i,i+1)
        return add(scale(p,t),scale(X(b,i),-t),X(b,i+1))

    def Y(p,i):
        for a in range(i-1,-1,-1):
            p=add(hecke(p,a),scale(p,1-t))
        p={a[1:]+a[:1]:r*Q**a[0] for a,r in p.items()}
        for a in range(n-2,i-1,-1):
            p=hecke(p,a)
        return p

    def S(p,i):
        return add(swap(p,i,i+1),scale(divdiff(p,i,i+1),c))

    def U(p,i):
        if i:
            return S(U(S(p,i-1),i-1),i-1)
        for a in range(n-1):
            p=S(p,a)
        result=defaultdict(F)
        for a,r in p.items():
            for b in range(a[-1]+1):
                result[(b,)+a[:-1]]+=r*comb(a[-1],b)*d**(a[-1]-b)
        return add(result)

    def dunkl(p,i):
        return add(diff(p,i),*(scale(divdiff(p,i,j),k) for j in rows if i!=j))

    def Z(p,i):
        return add(X(dunkl(p,i),i),*(scale(swap(p,i,j),k) for j in range(i)))

    for i in range(n-1):
        assert hecke(X(hecke(f,i),i),i)==scale(X(f,i+1),t)
        assert hecke(Y(hecke(f,i),i+1),i)==scale(Y(f,i),t)
    for i,j in combinations(rows,2):
        for op in (Y,U,Z,dunkl):
            assert op(op(f,i),j)==op(op(f,j),i),(n,i,j,op.__name__)
    for i in rows:
        for j in rows:
            if i==j:
                target=add(f,*(scale(swap(f,i,l),k) for l in rows if i!=l))
            else:
                target=scale(swap(f,i,j),-k)
            assert minus(dunkl(X(f,j),i),X(dunkl(f,i),j))==target
            for w,u,s in [(X,U,S),(lambda p,a:scale(Z(p,a),-d),X,lambda p,a:swap(p,a,a+1))]:
                def sij(p,l,h):
                    for a in range(l,h):
                        p=s(p,a)
                    for a in range(h-2,l-1,-1):
                        p=s(p,a)
                    return p
                def cross(l,h):
                    l,h=sorted((l,h))
                    return scale(u(sij(f,l,h),l),c)
                target=cross(i,j) if i!=j else add(scale(u(f,i),-d),
                           *(scale(cross(i,l),-1) for l in rows if l!=i))
                assert minus(w(u(f,j),i),u(w(f,i),j))==target,(n,i,j)
    point=[F(a) for a in (2,7,11,19)[:n]]
    for r in range(1,n+1):
        for op in (Y,U):
            lhs=rhs=F()
            for I in combinations(rows,r):
                word=sym
                translated=point.copy()
                weight=t**comb(r,2) if op==Y else F(1)
                for i in reversed(I):
                    word=op(word,i)
                    translated[i]=point[i]*Q if op==Y else point[i]+d
                    for j in rows:
                        if j in I:continue
                        gap=point[i]-point[j]
                        weight*=((t*point[i]-point[j]) if op==Y else gap+c)/gap
                lhs+=evaluate(word,point)
                rhs+=weight*evaluate(sym,translated)
            assert lhs==rhs,(op.__name__,n,r,lhs,rhs)
    print(f"N={n}  Bernstein, mixed commutators, four commuting families and all spherical shift degrees passed.")

if __name__=='__main__':
    for n in (2,3,4):
        run(n)
