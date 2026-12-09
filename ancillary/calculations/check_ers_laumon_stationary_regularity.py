"""Check the degree bounds used in the formal stationary-limit proof.

The reference computation enumerates the q-Pochhammer entries directly
from Shiraishi Definition 1.1. It tests all framing/Q characters together,
including trivial weights, using finite differences in colored block counts.
It uses only the Python standard library and no numerical parameters.
"""
from collections import Counter
from functools import lru_cache
from itertools import product
from math import comb
from fractions import Fraction
from check_ers_shiraishi_wave import factors


def data(rank, species, seed):
    @lru_cache(None)
    def compute(n):
        parts = []
        for i in range(rank):
            repeat = Counter(seed[i])
            for (a, w), m in zip(species, n):
                if a == i:
                    repeat[w] += rank*m
            parts.append(tuple(sorted(repeat.elements(), reverse=True)))
        out = [Counter() for _ in range(4)]
        poles = []
        for i,j in product(range(rank),repeat=2):
            for qweight, h in factors(parts[i], parts[j], j-i, rank, Fraction(2)):
                v = qweight.numerator.bit_length()-qweight.denominator.bit_length()
                denom_color = (-1,-1) if i == j else (i,j)
                M = (denom_color,v)
                if i==j and v==0:
                    poles.append(-h)
                for r,a in enumerate(out):
                    a[M] += h**r
        expected = [rank*b for m in n for b in range(1,m+1)]
        assert sorted(poles)==sorted(expected)
        return out
    return compute


def diff(f,g,n,alpha,order):
    # Each return dictionary is the exact coefficient in the group ring of
    # the generic framings and first rotation.
    a = Counter()
    for j in product(*(range(x+1) for x in alpha)):
        at = tuple(v+k for v,k in zip(n,j))
        sign = (-1)**(sum(alpha)-sum(j))
        co = sign
        for r,k in zip(alpha,j):
            co *= comb(r,k)
        for fun,v in ((f,1),(g,-1)):
            if fun is None: continue
            for m,x in fun(at)[order].items():
                a[m] += v*co*x
    assert not any(a.values()), (n, alpha, order, a)


def run(rank):
    S=((0,1),(0,2),(1,2))
    seed = [((3,2,1) if i==0 else ((2,1) if i==1 else (1,))) for i in range(rank)]
    f=data(rank,S,seed)
    g=data(rank,S,[()]*rank)
    count=0
    for r in range(4):
        for alpha in product(range(r+3),repeat=len(S)):
            if sum(alpha)==r+2:
                diff(f,None,(0,1,0),alpha,r);count+=1
            if sum(alpha)==r+1:
                diff(f,g,(0,1,0),alpha,r);count+=1
    print(f"rank {rank}: {count} exact finite differences vanish, all characters.")

if __name__=="__main__":
    for rank in (2,3,4): run(rank)

def replicated_bulk():
    # Compare the unconstrained Q-Pochhammer factors at every framing/Q/κ
    # character to the ADHM tangent weights, then apply each pair's bounded
    # κ-shift to obtain the N-replicated affine factors.
    from check_ers_wilson_full_line import colors
    total=0
    for rank in (2,3,4):
        for size in range(5):
            for shapes in colors(rank,size):
                rep=[tuple(w for w in shape for _ in range(rank)) for shape in shapes]
                T=Counter(); expected=Counter(); ordinary=Counter(); root=(0,)*rank
                V=[]
                for i,lam in enumerate(shapes):
                    for r,w in enumerate(lam):
                        for c in range(w):V.append((i,-c,-rank*r))
                def ch(j,i):
                    return tuple(int(k==j)-int(k==i) for k in range(rank))
                for a,v,h in V:
                    for i in range(rank):
                        T[ch(i,a),-v,-h]+=1
                        T[ch(a,i),v-1,h-rank]+=1
                    for b,z,k in V:
                        f=ch(a,b);l=v-z;m=h-k
                        for q,h1,sg in ((l,m,-1),(l-1,m,1),(l,m-rank,1),(l-1,m-rank,-1)):
                            T[f,q,h1]+=sg
                for i,j in product(range(rank),repeat=2):
                    cf=ch(j,i);shift=(j-i)%rank
                    for q,h in factors(shapes[i],shapes[j],0,1,Fraction(2)):
                        l=q.numerator.bit_length()-q.denominator.bit_length()
                        ordinary[cf,l,h*rank]+=1
                        expected[cf,l,h*rank+shift]+=1
                    for q,h in factors(rep[i],rep[j],j-i,rank,Fraction(2)):
                        l=q.numerator.bit_length()-q.denominator.bit_length()
                        expected[cf,l,h]-=1
                assert not any(expected.values()) and T==ordinary, (rank,shapes)
                total+=1
    print(f"{total} ordinary and replicated character dictionaries agree termwise.")

if __name__=="__main__": replicated_bulk()


def finite_parts(rank,seed):
    """Compare the rooted-tree recursion through p^2 with formal division."""
    q=Fraction(2); u=Fraction(3,2)
    s=[Fraction(v) for v in (1,5,7,11)[:rank]]
    keys=[(a,w) for w in (1,2) for a in range(rank)]
    first=range(rank)
    base=(0,)*(2*rank)
    def point(*ids):
        m=list(base)
        for i in ids:m[i]+=1
        return tuple(m)
    def moment(seed):
        @lru_cache(None)
        def f(n):
            parts=[]
            for a in range(rank):
                counts=Counter(seed[a])
                for m,(i,w) in zip(n,keys):
                    if i==a:counts[w]+=rank*m
                parts.append(tuple(sorted(counts.elements(),reverse=True)))
            leading=u**sum(map(sum,parts)); L=Fraction(); H=Fraction()
            pole=0
            for i,j in product(range(rank),repeat=2):
                for v,h in factors(parts[i],parts[j],j-i,rank,q):
                    for C,sg in ((v*s[j]/(s[i]*u),1),(v*s[j]/s[i],-1)):
                        if C==1:
                            assert h
                            pole-=sg; A=-h; b=Fraction(h,2); c=Fraction(h*h,24)
                        else:
                            A=1-C; b=-C*h/A; c=-C*h*h/(2*A*A)
                        leading*=Fraction(A)**sg; L+=sg*b; H+=sg*c
            assert pole==sum(n)
            return leading,L,H
        @lru_cache(None)
        def ratio(n):
            a,b,c=f(n); d,e,h=f(base)
            return a/d,b-e,c-h
        return ratio
    F=moment(seed); E=moment([()]*rank)
    c=[E(point(i))[0] for i in range(2*rank)]
    v=[F(point(i))[1]-E(point(i))[1] for i in range(2*rank)]
    def dd(f,k,i,j):
        return f(point(i,j))[k]-f(point(i))[k]-f(point(j))[k]
    r1=sum(v[i]*c[i] for i in first)
    r2=sum(v[i]*c[i] for i in range(rank,2*rank))
    r2+=sum(c[i]*c[j]*(v[i]*dd(E,1,i,j)
             +(dd(F,2,i,j)-dd(E,2,i,j))/2) for i,j in product(first,repeat=2))
    r2+=r1*r1/2
    def eps(f,n,k):
        a,b,c=f(n); k+=sum(n)
        return a*(1,b,c+b*b/2)[k]
    def lin(f,k):
        return sum(eps(f,point(i),k) for i in first)
    def quad(f):
        return sum(eps(f,point(i,j),0) for i in first for j in range(i,rank)) + sum(
            eps(f,point(i),0) for i in range(rank,2*rank))
    assert lin(F,0)-lin(E,0)==r1
    assert quad(F)-quad(E)-lin(E,0)*r1-lin(E,-1)*(lin(F,1)-lin(E,1))==r2


if __name__=="__main__":
    for rank in (2,3):
        for tails in (((),(1,)),((2,1),()),((2,1),(1,))):
            finite_parts(rank,list(tails)+[()]*(rank-2))
    print("Rooted-tree finite parts equal direct division through p^2 in all six examples.")


def numerator_character():
    # Prime evaluations encode monomials injectively by unique factorization.
    # All sums are in the *group ring* of these characters, never numerical sums
    # of the represented monomials. Multiply by (1-Q) before comparing.
    from check_ers_wilson_full_line import colors
    from itertools import product
    Q,k=Fraction(2),Fraction(3)
    count=0
    for N in range(2,5):
        s=list(map(Fraction,(5,7,11,13)))[:N]
        for d in range(6):
            for lam in colors(N,d):
                A=[Counter() for i in s]; B=[Counter() for i in s]
                for a,rows in enumerate(lam):
                    for j,L in enumerate(rows):
                        i=(a+j)%N
                        x=s[a]*k**(-j)
                        A[i][x]+=1; A[i][x*Q**(-L)]-=1
                        B[i][1/x]+=1; B[i][Q**L/x]-=1
                lhs=Counter();rhs=Counter()
                for i,j in product(range(N),repeat=2):
                    for qval,h in factors(lam[i],lam[j],j-i,N,Q):
                        x=s[i]/s[j]/qval*k**(-h)
                        lhs[x]+=1;lhs[x*Q]-=1
                for i in range(N):
                    for x,n in A[i].items():
                        rhs[Q*x/s[i]]-=n
                        for y,m in B[i-1].items(): rhs[Q*k*x*y]-=n*m
                        for y,m in B[i].items(): rhs[Q*x*y]+=n*m
                    for y,m in B[i-1].items(): rhs[Q*k*s[i]*y]+=m
                assert lhs==rhs,(N,lam,lhs-rhs,rhs-lhs)
                count+=1
    print(f'{count} complete signed tangent characters agree with Shiraishi Definition 1.1.')


if __name__=='__main__':
    numerator_character()
