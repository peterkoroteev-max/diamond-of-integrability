"""Rank-two proof that the Laumon constant term divided by bulk is regular mod p^3.

All arithmetic is exact. Generic symbols are Q, t and x=s_2/s_1.
A character is encoded by their three integer Laurent exponents. Finite
rotation is kappa. Extract only negative powers of epsilon=kappa-1 before
clearing binomial denominators in the three remaining variables.
"""
from fractions import Fraction as F
from collections import Counter, defaultdict
from itertools import product
from math import prod
from check_ers_wilson_full_line import colors

Z=(0,0,0)
q=(1,0,0)
u=(-1,1,0) # mass u=t/Q, reciprocal rotations q1=1/Q, q2=kappa^-2

def add(a,b): return tuple(x+y for x,y in zip(a,b))
def mul(a,k): return tuple(x*k for x in a)
def sub(a,b): return add(a,mul(b,-1))

def blocks(lam,mu,k):
    # q-Pochhammer entries of Shiraishi's Definition 1.1, rank two.
    for j,h in enumerate(lam):
        e=lam[j+1] if j+1<len(lam) else 0
        for i in range(j+1):
            if (j-i-k)%2: continue
            l=mu[i] if i<len(mu) else 0
            for g in range(h-e): yield e+g-l,j-i
    for j,h in enumerate(mu):
        e=mu[j+1] if j+1<len(mu) else 0
        for i in range(j+1):
            if (j-i+k+1)%2: continue
            l=lam[i] if i<len(lam) else 0
            for g in range(h-e): yield l-h+g,i-j-1

def alpha(d):
    for shapes in colors(2,2*d):
        charge=[0,0]
        for i,lam in enumerate(shapes):
            for j,h in enumerate(lam): charge[(i+j)%2]+=h
        if charge != [d,d]: continue
        A=Counter()
        for i,j in product(range(2),repeat=2):
            for v,h in blocks(shapes[i],shapes[j],j-i):
                y=(v,0,j-i)
                A[sub(y,u),h]+=1
                A[y,h]-=1
        yield A

def bulk(d,fr):
    # Bulk ADHM character in reciprocal coordinates.
    # fr=1 represents a1=kappa*s1, a2=s2, fr=0 represents a1=s1.
    s=[(Z,fr),((0,0,1),0)]
    for shapes in colors(2,d):
        V=[(sub(s[i][0],mul(q,c)),s[i][1]-2*r)
            for i,lam in enumerate(shapes) for r,h in enumerate(lam)
            for c in range(h)]
        T=Counter()
        for a,j in V:
            for b,k in s:
                T[sub(b,a),k-j]+=1
                T[sub(sub(a,b),q),j-k-2]+=1
            for b,k in V:
                v=sub(a,b); h=j-k
                T[v,h]-=1; T[sub(v,q),h]+=1
                T[v,h-2]+=1; T[sub(v,q),h-2]-=1
        assert all(m>=0 for m in T.values()) and sum(T.values())==4*d
        A=Counter()
        for (v,h),m in T.items():
            A[sub(v,u),h]+=m; A[v,h]-=m
        yield A

def join(a,b):
    out=Counter(a)
    out.update(b)
    return out

def laurent(A,epsdegree,d):
    # Each rational product below omits its common u^(2d) factor.
    # Univariate expansion of (1-M kappa^h)^n in epsilon=kappa-1.
    val=0; scalar=F(1); logconst=F(0)
    B=Counter(); logs=[]
    for (v,h),n in A.items():
        if n==0: continue
        if v==Z:
            assert h
            val+=n; scalar*=F(-h)**n; logconst+=F(n*(h-1),2)
        else:
            B[v]+=n
            if h: logs.append((v,-h*n))
    assert val >= -d
    if val==epsdegree: yield scalar,Z,B
    if val+1==epsdegree:
        if logconst: yield scalar*logconst,Z,B
        for v,g in logs:
            c=Counter(B);c[v]-=1
            yield scalar*g,v,c

def canonical(a,m,B):
    out=Counter()
    for v,n in B.items():
        if v<Z:
            # 1-M = -M(1-M^-1)
            if n%2: a=-a
            m=add(m,mul(v,n))
            out[mul(v,-1)]+=n
        else:
            out[v]+=n
    return a,m,tuple(sorted((v,k) for v,k in out.items() if k))

def certify(terms,deg,d):
    pieces=defaultdict(F); count=0
    for sign,arr in terms:
        for a,m,B in laurent(arr,deg,d):
            a,m,T=canonical(a*sign,m,B)
            pieces[m,T]+=a; count+=1
    groups=len(pieces)
    pieces={k:v for k,v in pieces.items() if v}
    assert not pieces, "At these degrees each group cancels separately"
    return count,groups

def check(fr):
    a=list(alpha(1));b=list(bulk(1,fr))
    t1=[(1,A) for A in a]+[(-1,B) for B in b]
    t2=[(1,A) for A in alpha(2)]+[(-1,B) for B in bulk(2,fr)]
    t2+=[(-c,join(B,A)) for B in b for c,A in t1]
    sizes=[certify(t1,-1,1),certify(t2,-2,2),certify(t2,-1,2)]
    print(f"framing kappa^{fr} s1: [p]/eps, [p^2]/eps^2, [p^2]/eps vanish; "
          f"(expanded terms, canonical groups) = {sizes}.")
if __name__=="__main__":
    for fr in [1,0]: check(fr)
