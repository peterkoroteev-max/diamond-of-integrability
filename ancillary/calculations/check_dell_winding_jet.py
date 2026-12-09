"""Exact finite test of a rank-two DELL induction step, at any chosen winding.

Usage: python check_dell_winding_jet.py WINDING OMEGA [--modes stable,1,...]
The default tests -WINDING,...,WINDING and the stable range at every winding
through WINDING. With --modes only the final winding is tested. The stable
mode x is an indeterminate; integer modes use the actual allowed partitions.
Requires python-flint and SymPy. All arithmetic is over Q(a,Q,beta,x).
"""
import argparse
from functools import cache
from math import comb
from ers_rank_three_field import C, F
from check_ers_shiraishi_second_winding import table

def verify(K, W, modes=None):
    # Rows of a jet are coefficients of e=kappa-1. Entries in each row
    # are polynomials in omega modulo omega^(W+1).
    a, _, Q, beta, x = map(F,C.gens())
    z, o = F(0), F(1)
    Z = (z,)*(W+1)
    def scalar(v): return (v,)+Z[1:]
    O = scalar(o)
    def add(v,w,sign=1): return tuple(i+j if sign==1 else i-j for i,j in zip(v,w))
    def scale(v,s): return tuple(i*s for i in v)
    def mul(v,w):
        return tuple(sum((v[i]*w[j-i] for i in range(j+1) if v[i] and w[j-i]),z) for j in range(W+1))
    def inv(v):
        if not v[0]: raise ZeroDivisionError
        c=1/v[0]; f=[c]
        for j in range(1,W+1):
            f.append(-c*sum((v[i]*f[j-i] for i in range(1,j+1) if v[i] and f[j-i]),z))
        return tuple(f)
    def jm(v,w):
        return tuple(tuple(sum((v[i][b]*w[h-i][j-b] for i in range(h+1)
                                for b in range(j+1) if v[i][b] and w[h-i][j-b]),z)
                           for j in range(W+1)) for h in range(K+1))
    JE=(O,)+(Z,)*K
    def ji(v):
        v0=inv(v[0]); f=[v0]
        for j in range(1,K+1):
            s=Z
            for i in range(1,j+1): s=add(s,mul(v[i],f[j-i]))
            f.append(mul(scale(v0,-1),s))
        return tuple(f)
    def jp(v,n):
        if n<0: return jp(ji(v),-n)
        if n==0: return JE
        if n==1: return v
        s=jp(v,n//2); s=jm(s,s); return jm(s,v) if n%2 else s
    def tri(j): return j*(j-1)//2
    def it(d): return (n for n in range(-d-1,d+3) if tri(n)<=d)
    def binom(n,j):
        if n<0:return (-1)**j*comb(j-n-1,j)
        return comb(n,j) if j<=n else 0
    def T(M,r,order):
        ans=[[z]*(W+1) for _ in range(order+1)]
        for n in it(W):
            d=tri(n); b=M**n*(-1 if n%2 else 1)
            for i in range(order+1):
                c=binom(r*n,i)
                if c: ans[i][d]+=c*b
        return tuple(map(tuple,ans))
    @cache
    def euler(i,l,s,r):
        M=a**i*Q**l*x**s; pole=int(i==l==s==0)
        if pole and not r:raise ValueError('identically singular denominator')
        A=T(beta*M,r,K);B=T(M,r,K+pole)
        if pole: assert not any(B[0])
        return -pole,jm(A,ji(B[pole:]))
    @cache
    def raw(m,k,sgn,shift):
        val=[Z]*(K+1)
        for row in table(m,k):
            unit=JE; order=k
            for i,l,s,r,n in row:
                v,J=euler(sgn*i,l+s*shift,s,r);order+=v*n;unit=jm(unit,jp(J,n))
            assert order>=0
            for j in range(order,K+1):val[j]=add(val[j],unit[j-order])
        return tuple(scale(v,beta**(-2*k)) for v in val)
    @cache
    def g(m,k,sgn,shift):
        if k==0:return JE
        R=raw(m,k,sgn,shift)
        for h in range(1,k+1):
            P=jm(raw(0,h,sgn,0),g(m,k-h,sgn,shift))
            R=tuple(add(v,w,-1) for v,w in zip(R,P))
        assert not any(any(v) for v in R[:k]), ('rotation pole',m,k,shift,sgn)
        return R
    @cache
    def h(i,l,s):
        # Only called at a nontrivial limiting monomial.
        return euler(i,l,s,0)[1][0]
    @cache
    def one_row_ratio(sign,j,s):
        return scale(mul(h(0,-j,-s),h(sign,-j,-s)),1/beta)
    @cache
    def wave(m,j,k):
        if k<0:return Z
        if m is None:
            # Stationary relative one-row factors c_(m-j)/c_m.
            rel=O
            if j>0:
                for l in range(1-j,1):rel=mul(rel,inv(one_row_ratio(1,l,1)))
            if j<0:
                for l in range(1,1-j):rel=mul(rel,one_row_ratio(1,l,1))
            return mul(rel,g(None,k,1,-j)[k])
        m-=j;sgn=1
        if m<0:k+=m;sgn=-1;m=-m
        if k<0:return Z
        rel=O
        for l in range(1,m+1):rel=mul(rel,one_row_ratio(sgn,l,0))
        return mul(rel,g(m,k,sgn,0)[k])
    @cache
    def amplitude(m,j,r):
        # s2=1; coefficient of (-z)^r in F_Z at X beta^-j.
        v=(x if m is None else Q**m)*beta**(-j)
        f=[z]*(W+1)
        for n in it(W):
            d=tri(n)+tri(r-n)
            if d<=W:f[d]+=v**n*(a/v)**(r-n)
        return tuple(f)
    @cache
    def J(m,k,r):
        ans=Z
        for j in it(k):
            f=wave(m,j,k-tri(j))
            if any(f):ans=add(ans,mul(amplitude(m,j,r),f),-1 if j%2 else 1)
        return ans
    def step(k,ms):
        for m in ms:
            ans=Z
            for i in range(k+1):
                ans=add(ans,mul(J(m,i,1),J(0,k-i,0)))
                ans=add(ans,mul(J(m,i,0),J(0,k-i,1)),-1)
            assert not any(ans), ('nonzero determinant',k,m)
        print('winding',k,'modes',str(ms),'zero through omega degree',W,flush=True)
    if modes is None:
        for k in range(1,K+1):step(k,[*range(-k,0),*range(1,k+1),None])
    else:step(K,modes)

if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('winding',type=int);p.add_argument('omega',type=int)
    p.add_argument('--modes',help='comma-separated list of integers or stable')
    opt=p.parse_args();assert opt.winding>=1 and opt.omega>=0
    ms=None if opt.modes is None else [None if t=='stable' else int(t) for t in opt.modes.split(',')]
    verify(opt.winding,opt.omega,ms)
