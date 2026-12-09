"""Check the first omitted partition against the extreme Macdonald coefficient."""
from collections import Counter
from fractions import Fraction as F
from math import prod


def check(q, a, r, k):
    beta = q**(-r)
    t = q/beta
    m = k-r-1
    def c(n,A):
        x=q**n
        return x**r * prod((1-q**(-j)/x)*(1-A*q**(-j)/x)
                     / ((1-q**(-j))*(1-A*q**(-j))) for j in range(1,r+1))
    def B(z):
        return (t*z-q)*(z-t)/(t*(z-q)*(z-1))
    def intervals(A, *pairs):
        z = Counter()
        for d,n in pairs:
            lo,hi,sign=(d,d+n,1) if n>=0 else (d+n,d,-1)
            for i in range(lo,hi):
                z[i-r]+=sign
                z[i]-=sign
        return prod((1-A*q**i)**e for i,e in z.items() if e)
    # Opposite rotation intervals must be evaluated together at kappa=1.
    # The arguments of h pair to beta^{-1}, including in the presence
    # of canceling poles and zeros. Their product has limit beta**k.
    geom=(beta**(-m-2*k)*intervals(F(1),(-k,k),(r+1,-r-1))*beta**k*
          intervals(1/a,(0,k))*intervals(a,(-k,k),(-m,m)))
    part=c(k,a)*prod(B(a/q**j) for j in range(2*k))*c(-r-1,a/q**(2*k))
    assert geom == part == q**(-r*(r+1))*c(k,a)/(intervals(F(1),(0,r+1))*intervals(a,(0,r+1)))
if __name__=='__main__':
    for q,a in ((F(2,3),F(7,5)),(F(4,9),F(5,2))):
        for k in range(1,9):
            for r in range(1,10):
                check(q,a,r,k)
    print('144 first boundary corrections agree, including negative virtual row lengths.')
