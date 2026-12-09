"""Independent raw slice tests of the higher-rank simple-root formulas.
Use Definition 1.1 directly with rational Q, framings and finite rotation.
Interpolation uses all 2r+1 Laurent coefficients and checks extra modes.
"""
from itertools import product
from functools import cache
from fractions import Fraction as F
from check_ers_shiraishi_wave import factors
from check_ers_wilson_full_line import colors


def check(s, i, d, r):
    N=len(s); q=F(2);kap=F(11);s=tuple(map(F,s))
    a,b=s[i],s[(i+1)%N]; D=d[i-1]+d[(i+1)%N]; beta=q**-r
    assert d[i]==0 and r>=D
    other=list(s);other[i]=kap*b;other[(i+1)%N]=a/kap;other=tuple(other)
    def degrees(p):
        z=[0]*N
        for h,lam in enumerate(p):
            for j,l in enumerate(lam):z[(h+j)%N]+=l
        return z
    target=list(d);target[i]=D
    stable=[p for p in colors(N,sum(target)) if degrees(p)==target]
    def diagrams(n):
        for p in stable:
            tails=list(p);old=tails[i]
            L=(old[0] if old else 0)+n-D
            if L< (old[1] if len(old)>1 else 0):continue
            tails[i]=(L,)+old[1:] if L else ()
            yield tuple(tails)
    @cache
    def pair(h,j,l,u,fr):
        v=F(1)
        for g,t in factors(l,u,j-h,N,q):
            w=g*kap**t*fr[j]/fr[h]
            v*=(1-beta*w)/(1-w)
        return v
    def raw(n,fr):
        result=F(0)
        for p in diagrams(n):
            v=beta**(-n-sum(d))
            for h,j in product(range(N),repeat=2):v*=pair(h,j,p[h],p[j],fr)
            result+=v
        return result
    def interp(fr):
        xs=[q**n for n in range(D,D+2*r+1)]
        cs=[raw(n,fr)*q**(r*n) for n in range(D,D+2*r+1)]
        def f(x):
            v=F(0)
            for j,y in enumerate(xs):
                z=cs[j]
                for h,t in enumerate(xs):
                    if h!=j:z*=(x-t)/(y-t)
                v+=z
            return v/x**r
        for n in (D+2*r+1,D+2*r+3):assert f(q**n)==raw(n,fr)
        for n in range(min(D-r,0),D):
            assert f(q**n)==(raw(n,fr) if n>=0 else 0)
        return f
    A=interp(s);B=interp(other);v=a/(kap*b);x=F(23,17)
    assert A(x)==A(v*q**(D-r-1)/x)
    def c(x):
        z=x**r
        for l in range(1,r+1):
            z*=(1-q**-l/x)*(1-v*q**-l/x)/((1-q**-l)*(1-v*q**-l))
        return z
    assert A(q**(D-r-1)/x)==c(v)*B(x)
    print(f'N={N}, root {i+1}, transverse degrees {d}, r={r}: '
          f'{len(stable)} stable shapes; reflection and all boundary modes verified',flush=True)


if __name__=='__main__':
    for i,d,r in [(0,(0,1,2),3),(1,(1,0,1),3),(2,(0,2,0),3)]:
        check((3,5,7),i,d,r)
    for i,d,r in [(1,(1,0,1,2),2),(3,(1,2,1,0),2)]:
        check((3,5,7,13),i,d,r)
