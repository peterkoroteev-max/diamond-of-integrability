"""Exact checks of vacuum identities and the regular-polygon root test."""
from fractions import Fraction as F
from itertools import combinations
from math import comb,prod

def qnum(n,t):
    return sum(t**k for k in range(n))

def power(xs):
    return sum(xs)*sum(1/x for x in xs)

def elementary(xs,r):
    return sum(prod(v) for v in combinations(xs,r))

def calc(xs,Q,t,r):
    N=len(xs)
    vals=[0,0,0]
    for I in combinations(range(N),r):
        cross=[(xs[i],xs[j]) for i in I for j in range(N) if j not in I]
        a=t**comb(r,2)*prod((t*x-y)/(x-y) for x,y in cross)
        vals[0]+=a
        vals[1]+=a*sum((1-t)*x/y+(1-1/t)*y/x for x,y in cross)
        vals[2]+=a*power([x*Q if i in I else x for i,x in enumerate(xs)])
    return vals

def test(n,Q,t):
    S=qnum(n,t)
    d=(Q-1)*t**(n-1)+1/Q-1
    a=(1-t)**2*S/t
    b=a*qnum(n-1,t)*(Q-t)/(1-Q*t**(n-1))
    roots=[t**i for i in range(n)]
    for xs in [[F(5*i+2,3*i+7) for i in range(n)],roots]:
        for r in range(1,n+1):
            s,u,v=calc(xs,Q,t,r)
            f=power(xs)
            assert s==elementary(roots,r)
            assert u==a*(1-f)*elementary(roots[1:-1],r-1)
            assert u+a/d*(v-s*f)==b*elementary(roots[1:-1],r-1)
    print('N =', n, 'E1 first variation', b, 'all subset energies PASS')

def gcd_degree(f,g):
    # Polynomials in ascending powers
    while g:
        while len(f)>=len(g):
            a=f[-1]/g[-1]
            k=len(f)-len(g)
            for j,q in enumerate(g):
                f[k+j]-=a*q
            while f and not f[-1]:
                f.pop()
        f,g=g,f
    return len(f)-1

if __name__=='__main__':
    for n in range(2,9):
        test(n,F(13,16),F(7,6))
    for n in range(2,11):
        p=F(1,11)
        poly=[(-1)**j*comb(n,j)*p**comb(j,2) for j in range(n+1)]
        assert gcd_degree(poly,[a*p**j for j,a in enumerate(poly)])==0
    print('regular polygon, t=p=1/11 after Q -> 1, ranks 2 through 10, gcd degree 0')
    print('PASS')
