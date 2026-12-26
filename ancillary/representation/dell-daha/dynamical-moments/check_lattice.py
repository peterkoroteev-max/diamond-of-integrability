"""Exact charge computations for the reduced base, Sections 13 and 14.
Run with Python 3.9+. The factors in this test are monomials and all
permutation actions are literal. No theta products or floating point inputs.
"""
from itertools import permutations,product
from fractions import Fraction
from math import lcm
from functools import lru_cache


def add(x,y):
    return tuple(a+b for a,b in zip(x,y))


def scale(n,x):
    return tuple(n*a for a in x)


@lru_cache(None)
def act(s,x):
    y=list(x)
    for i,j in enumerate(s):
        y[j]=x[i]
    return tuple(y)


@lru_cache(None)
def mul(g,h):
    p,a=g
    q,b=h
    return tuple(p[j] for j in q),a+b


@lru_cache(None)
def c(g,h):
    p,a=g
    q,b=h
    z=(0,)*(len(p)-1)+(1,)
    return act(p,scale(a,add(z,scale(-1,act(q,z)))))


def rescale(g):
    p,a=g
    n=len(p)
    return scale(a,act(p,(1,)*(n-1)+(1-n,)))


def test_split(n):
    elements=list(product(permutations(range(n)),(-2,0,1)))
    for g,h in product(elements,repeat=2):
        assert sum(c(g,h))==0
        # (new t_g)(new t_h) in the cocycle raised to power N.
        lhs=add(add(rescale(g),act(g[0],rescale(h))),scale(n,c(g,h)))
        assert lhs==rescale(mul(g,h))
        for k in elements:
            assert add(c(g,h),c(mul(g,h),k))==add(act(g[0],c(h,k)),c(g,mul(h,k)))
    print(f"N={n}: {len(elements)**3} cocycle identities, {len(elements)**2} splitting identities")


def solve(rows):
    a=[list(map(Fraction,r)) for r in rows]
    for j in range(len(a)):
        i=next(k for k in range(j,len(a)) if a[k][j])
        a[j],a[i]=a[i],a[j]
        a[j]=[x/a[j][j] for x in a[j]]
        for k in range(len(a)):
            if k!=j:
                a[k]=[x-a[k][j]*y for x,y in zip(a[k],a[j])]
    return [row[-1] for row in a]


def minimal_order(n):
    # Compute the change of the simple root exponents under each
    # adjacent transposition. Take the first moved coordinate in each
    # difference, since the second one has the opposite sign.
    roots=[tuple(int(i==j)-int(i==j+1) for i in range(n)) for j in range(n-1)]
    z=(0,)*(n-1)+(1,)
    rows=[]
    for j in range(n-1):
        p=list(range(n))
        p[j],p[j+1]=p[j+1],p[j]
        p=tuple(p)
        rows.append([act(p,x)[j]-x[j] for x in roots]+[z[j]-act(p,z)[j]])
    ans=solve(rows)
    if n==3:
        assert ans==[Fraction(1,3),Fraction(2,3)]
    return lcm(*(x.denominator for x in ans))


if __name__=="__main__":
    for n in (3,4):
        test_split(n)
    for n in range(2,26):
        assert minimal_order(n)==n
    print("Ranks 2 through 25: least positive integral multiple is N")
    print("All exact checks passed.")
