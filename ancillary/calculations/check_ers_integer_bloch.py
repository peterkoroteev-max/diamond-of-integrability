"""Compare the integer-coupling theta section with affine Laumon fixed points.

Uses the Python standard library. Powers in the two cyclic variables are
truncated separately, so a finite box does not certify any unbounded tail.
"""
from fractions import Fraction as F
from itertools import product
from check_ers_shiraishi_wave import stationary


def mul(x,y,k):
    return [sum(x[j]*y[i-j] for j in range(i+1)) for i in range(k+1)]


def power(x,l,k):
    if l<0:
        inv=[1/x[0]]
        for i in range(1,k+1):
            inv.append(-sum(x[j]*inv[i-j] for j in range(1,i+1))/x[0])
        return power(inv,-l,k)
    z=[F(1)]+[F(0)]*k
    for _ in range(l):
        z=mul(z,x,k)
    return z


def solve(A,b):
    rows=[row.copy()+[val] for row,val in zip(A,b)]
    for j in range(len(rows)):
        i=next(h for h in range(j,len(rows)) if rows[h][j])
        rows[i],rows[j]=rows[j],rows[i]
        d=rows[j][j]
        rows[j]=[x/d for x in rows[j]]
        for i in range(len(rows)):
            if i==j: continue
            v=rows[i][j]
            rows[i]=[x-v*y for x,y in zip(rows[i],rows[j])]
    return [row[-1] for row in rows]


def exact_section(r,Q,a,K):
    c=a*Q**r
    def H(j,n): return Q**(j*n)-c**j*Q**(-j*n)
    A=[[H(j,n) for n in range(1,r+1)] for j in range(1,r+1)]
    seed=solve(A,[-H(j,0) for j in range(1,r+1)])
    var=[[F(1)]+[F(0)]*K]+[[v]+[F(0)]*K for v in seed]
    def coeff(n,k):
        l,i=divmod(n,r)
        d=l*i+r*l*(l-1)//2
        if d>k: return F(0)
        return mul(var[i],power(var[-1],l,k-d),k-d)[-1]
    for k in range(1,K+1):
        ns=range(-2*K*r,(2*K+2)*r)
        bk=[-sum(H(j,n)*coeff(n,k) for n in ns) for j in range(1,r+1)]
        for row,v in zip(var[1:],solve(A,bk)):
            row[k]=v
    return coeff


def run(r,Q,a,K):
    wave=stationary((a,F(1)),Q,Q**(r+1),K)
    # The scalar (p;p)_infinity for each theta factor subsequently cancels.
    for j in range(-r,r+1):
        new={}
        for n in range(-2*K-2,2*K+3):
            d=n*(n-1)//2
            w=(-1 if n%2 else 1)*Q**(n*j)
            for (i,h),v in wave.items():
                if max(i+n+d,h+d)<=K:
                    ix=(i+n+d,h+d)
                    new[ix]=new.get(ix,0)+w*v
        wave=new
    ct=[wave[k,k] for k in range(K+1)]
    assert ct[0]==1
    norm={}
    coeff=exact_section(r,Q,a,K)
    for i,h in sorted(product(range(K+1), repeat=2), key=sum):
        norm[i,h]=wave[i,h]-sum(ct[k]*norm[i-k,h-k] for k in range(1,min(i,h)+1))
        assert norm[i,h]==coeff(i-h,h),(r,i,h,norm[i,h],coeff(i-h,h))
    print(f'r={r}, Q={Q}, a={a}: {len(norm)} exact coefficients agree.',flush=True)


if __name__=='__main__':
    for r in (1,2,3):
        run(r,F(2,3),F(7,5),6)


def opposite_edges():
    from check_ers_shiraishi_wave import factors
    from math import prod
    Q,a=F(2,3),F(7,5)
    for r in (1,2,3,4):
        beta=Q**(r+1)
        def H(v):
            return (1-beta*v)/(1-v)
        def c(n):
            return prod(H(Q**(-j))*H(a*Q**(-j))/beta for j in range(1,n+1))
        def edge(m):
            lam=tuple([m]+[v for v in range(m-r,0,-r) for _ in range(2)]) if m else ()
            w=beta**(-sum(lam))
            order=0
            for i,j in product(range(2),repeat=2):
                for v,e in factors((lam,())[i],(lam,())[j],j-i,2,Q):
                    v*=a**(i-j)
                    if v==1:
                        assert e
                        order-=1
                        w*=(beta-1)/e
                    elif beta*v==1:
                        assert e
                        order+=1
                        w*=-e/(1-v)
                    else:
                        w*=H(v)
            return order,w
        for m in range(0,5*r+1):
            l,i=divmod(m,r)
            assert edge(m)==(0,c(i)*c(r)**l),(r,m,edge(m),c(i)*c(r)**l)
        print('opposite-grid extremal weights verified for r',r,'up to position',5*r)


if __name__=='__main__':
    opposite_edges()


def affine_evaluations():
    from collections import Counter, defaultdict
    from math import prod
    from check_ers_shiraishi_wave import factors
    from check_ers_wilson_full_line import colors
    Q, kap, a = F(2,3), F(5,4), F(7,5)
    def cols(L):
        return Counter({j+1:b-(L[j+1] if j+1<len(L) else 0) for j,b in enumerate(L)})
    def part(C):
        return tuple(sum(v for j,v in C.items() if j>=i)
                     for i in range(1,max((j for j in C if C[j]),default=0)+1))
    def move(pair,r):
        left,right=map(cols,pair)
        L,R=[Counter({j:d for j,d in C.items() if not j%2}) for C in (left,right)]
        L[1]=r-right[1]
        for j,d in left.items():
            if j%2:L[j+2]=d
        for j,d in right.items():
            if j%2 and j>1:R[j-2]=d
        return part(L),part(R)
    def degree(z):
        k=sum(z[0][1::2])+sum(z[1][::2])
        return sum(map(sum,z))-2*k,k
    D=3
    for r in (1,2):
        beta=Q**(r+1)
        def weight(z):
            return beta**(-sum(map(sum,z)))*prod(
                (1-beta*v)/(1-v)
                for i,j in product(range(2),repeat=2)
                for x,l in factors(z[i],z[j],j-i,2,Q)
                for v in (x*kap**l*a**(i-j),))
        bases=[z for n in range(r+3*D+1) for z in colors(2,n)
               if degree(z)[1]<=D and all(d<=r for L in z for d in cols(L).values())]
        for h in (-2,-1,0,1,2,3):
            terms=defaultdict(F)
            for zz in bases:
                z=zz
                for _ in range(abs(h)):
                    z=move(z[::-1],r)[::-1] if h>0 else move(z,r)
                m,k=degree(z)
                e=k+h*m+r*h*(h-1)//2
                assert degree(zz)[1]==e
                terms[e,m]+=weight(z)
            cH=(a*Q**r/kap)*(kap*Q**(-r))**(2*h)
            for j in range(1,r+1):
                for depth in range(D+1):
                    assert sum(v*(Q**(m*j)-cH**j*Q**(-m*j))
                               for (e,m),v in terms.items() if e==depth)==0,(r,h,j,depth)
        print(f'r={r}: finite-rotation affine evaluations agree at h=-2,...,3, '
              f'in the first {D+1} shifted winding degrees.')


if __name__=='__main__':
    affine_evaluations()
