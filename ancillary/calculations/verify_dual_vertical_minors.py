"""Test the proposed vertical-strip action of both interior GL(3) minors.

The input comes from the proven three-particle branching formula, made
symmetric by averaging. No conjectural four-particle wave is used.
Arithmetic is exact in the polynomial ring over the rationals modulo omega^3. Every Laurent coefficient in z is compared. Values
of the shift Q and coupling t are specialized, so this is a finite check,
not a proof of the rank-three minor identities at generic parameters.
Run with Python 3. No third-party dependencies.
"""
from collections import defaultdict
from fractions import Fraction as F
from functools import lru_cache
from itertools import combinations, permutations, product

ZERO = (F(0),) * 3
ONE = (F(1),F(0),F(0))


def add(a,b):
    return tuple(x+y for x,y in zip(a,b))


def scale(c,a):
    return tuple(c*x for x in a)


def mul(a,b):
    return tuple(sum(a[j]*b[i-j] for j in range(i+1)) for i in range(3))


def div(a,b):
    assert b[0]
    out=[]
    for i in range(3):
        out.append((a[i]-sum(out[j]*b[i-j] for j in range(i)))/b[0])
    return tuple(out)


def prod(fs):
    a=ONE
    for b in fs:
        a=mul(a,b)
    return a


def theta(v):
    return (1-v, v*v-1/v, F(0))


@lru_cache(None)
def spectral(ys):
    # Product of three theta(z y) as a Laurent polynomial in z with series
    # coefficients. To order two, pairs of first corrections must be included.
    result=defaultdict(lambda:list(ZERO))
    for powers in product((-1,0,1,2),repeat=3):
        w=sum(j*(j-1)//2 for j in powers)
        if w>2:
            continue
        c=F((-1)**(sum(powers)%2))
        for y,j in zip(ys,powers):
            c*=y**j
        result[sum(powers)][w]+=c
    return {p:tuple(v) for p,v in result.items()}


def one_case(Q,t,shapes):
    @lru_cache(None)
    def b(n):
        return ONE if n==0 else div(mul(b(n-1),theta(t*Q**(n-1))),theta(Q**n))

    @lru_cache(None)
    def f(n):
        # f(n) represents f(t Q^n)/f(t).
        return ONE if n==0 else div(mul(f(n-1),theta(t*Q**n)),theta(t*t*Q**(n-1)))

    @lru_cache(None)
    def wave(lam):
        L,a,b0=lam
        terms=defaultdict(lambda:ZERO)
        for A in range(a,L+1):
            for B in range(b0,a+1):
                C=div(prod((b(L-A),b(A-a),b(a-B),b(B-b0),f(A-B),f(L-b0))),
                      prod((b(L-a),b(a-b0),b(A-B),f(L-B),f(A-b0))))
                for i in range(A-B+1):
                    al=(sum(lam)-A-B,B+i,A-i)
                    co=prod((C,b(i),b(A-B-i)))
                    for pp in permutations(al):
                        terms[pp]=add(terms[pp],scale(F(1,6),co))
        lead=terms[lam]
        return {al:div(c,lead) for al,c in terms.items()}

    def coeffs(lam,cols):
        # Output in alternating monomials; each dominant regular exponent
        # gives one independent output coordinate.
        out=defaultdict(lambda:defaultdict(lambda:ZERO))
        for ss in permutations(cols):
            sign=(-1)**sum(a<b_ for i,a in enumerate(ss) for b_ in ss[i+1:])
            for al,c in wave(lam).items():
                row=tuple(a+j for a,j in zip(al,ss))
                if not row[0]>row[1]>row[2]:
                    continue
                y=tuple(t**j*Q**a for j,a in zip(ss,al))
                for k,d in spectral(y).items():
                    out[row][k]=add(out[row][k],scale(sign,mul(c,d)))
        return out

    @lru_cache(None)
    def output(lam):
        out=coeffs(lam,(2,1,0))
        diag=spectral(tuple(t**(2-i)*Q**a for i,a in enumerate(lam)))
        return {row:div(cs[0],diag[0]) for row,cs in out.items()}

    count=0
    for lam in shapes:
        y=tuple(Q**a*t**(2-i) for i,a in enumerate(lam))
        for r in (1,2):
            cols=tuple(j for j in (3,2,1,0) if j!=3-r)
            lhs=coeffs(lam,cols)
            rhs=defaultdict(lambda:defaultdict(lambda:ZERO))
            for I in combinations(range(3),r):
                nu=tuple(a+int(i in I) for i,a in enumerate(lam))
                if sorted(nu,reverse=True)!=list(nu):
                    continue
                coef=ONE
                for i in I:
                    for j in range(i):
                        if j in I:
                            continue
                        v=y[j]/y[i]
                        coef=mul(coef,div(mul(theta(v/t),theta(t*v/Q)),
                                         mul(theta(v),theta(v/Q))))
                ds=spectral(tuple(v*(t if i in I else 1) for i,v in enumerate(y)))
                for row,c in output(nu).items():
                    for k,h in ds.items():
                        rhs[row][k]=add(rhs[row][k],prod((coef,c,h)))
            for row in set(lhs)|set(rhs):
                for k in set(lhs[row])|set(rhs[row]):
                    assert lhs[row][k]==rhs[row][k],(Q,t,lam,r,row,k)
                    count+=3
    print(f'Q={Q} t={t}: {len(shapes)} shapes, both minors, {count} coefficient equalities',flush=True)


if __name__=='__main__':
    shapes=((0,0,0),(2,2,2),(3,3,0),(3,1,1),(3,1,0),(3,2,1),(4,2,0),(8,3,0),(9,6,2))
    for q,t in ((F(2,3),F(3,5)),(F(3),F(2))):
        one_case(q,t,shapes)
