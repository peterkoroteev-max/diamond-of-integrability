"""Flat transport, period multipliers and literal reversal on ordered Q-orbits.
The arguments are never sorted. Uses the local check_transport and rows modules.
"""
import rows
from rows import mp, Flag, anchors, apply, distance, move, report, swap
from check_transport import Transport, switch, transpose, nonzero
from itertools import product

p, kappa = mp.mpc(".017", ".003"), mp.mpc(".113", ".022")


def make(N, alt=False):
    b = swap(anchors, 0, 1) if alt else anchors
    return Transport(Flag(N, p, kappa, b))


def delta(a,b):
    return tuple(u-v for u,v in zip(a,b))


def shift(data, v):
    return {tuple((k,e+d) for (k,e),d in zip(arg, v)): w for arg,w in data.items()}


def flat(tr, data, lam, v):
    """Expand the full change of frame."""
    idx = range(len(lam))
    data = shift(tr.F(data, lam, idx), v)
    return tr.F(data, delta(lam, v), idx, inverse=True)


def elementary(tr,data,lam,i,n):
    """Direct truncated formula, omitting every later row."""
    v = tuple(n if j == i else 0 for j in range(len(lam)))
    data = tr.F(data,lam,range(i+1))
    return tr.F(shift(data,v),delta(lam,v),range(i+1),inverse=True)


def path(tr,data,lam,v,order):
    for i in order:
        data = elementary(tr,data,lam,i,v[i])
        lam = tuple(l-v[j] if j == i else l for j,l in enumerate(lam))
    return data


def connection(tr,alt,data,ns,i):
    idx=range(len(ns))
    out=alt.F(data,switch(ns,i),idx)
    return tr.F(transpose(out,i),ns,idx,inverse=True)


def reversal(tr,seed,n,m):
    def A(data,inv=False):
        return tr.F(data,(n,m,0),(0,),inv)
    def B(data,inv=False):
        return tr.F(data,(n,m,0),(1,),inv)
    def C(data,i,k):
        def step(arg):
            return {arg[:i]+a: w for a,w in tr.flag.row(arg[i:],k).items()}
        return apply(data, step)

    def P(data):
        return A(B(A(B(data)),True),True)
    def Z(data):
        data=shift(data,(-n,0,0))
        data=shift(A(data,True),(0,-m,0))
        return shift(A(data),(n,m,0))

    forward=C(C(seed,0,n),1,m)
    reverse=C(C(seed,1,m),0,n)
    left=C(C(P(seed),0,n),1,m)
    right=Z(reverse)
    assert all(sum(e for _,e in a)==0 for a in Z(seed))
    surprise=sum(abs(w) for a,w in reverse.items() if max(abs(e) for _,e in a)>max(abs(n),abs(m)))
    return distance(left,right),distance(left,reverse),surprise


def test(N):
    print(f"Rank {N}")
    tr,alt=make(N),make(N,True)
    seed={tuple((i,0) for i in range(N)):mp.one}
    choices=list(product(range(-1,2), repeat=3)) if N==3 else [(1,-2,1,0),(2,1,-1,0)]
    errs=[[],[],[],[],[]]
    for lam in choices:
        v=(1,-1,0,2)[:N]
        inner=delta(lam,v)
        for i in range(N-1):
            first=flat(tr,connection(tr,alt,seed,lam,i),lam,v)
            last=connection(tr,alt,flat(alt,seed,switch(lam,i),switch(v,i)),inner,i)
            errs[0].append(distance(first,last))
        full=flat(tr,seed,lam,v)
        errs[1].append(distance(full,path(tr,seed,lam,v,range(N))))
        errs[2].append(distance(full,path(tr,seed,lam,v,reversed(range(N)))))
        errs[3].append(distance(tr.C(seed,lam),path(tr,seed,lam,lam,reversed(range(N)))))
        z=flat(tr,full,inner,inner)
        errs[4].append(distance(z,tr.C(seed,lam)))
    for name,err in zip(("exchange with changed flag at both endpoints","ascending elementary transport",
                         "descending elementary transport","descending vs. original word at boundary",
                         "two-stage composition"),errs):
        report(name,max(err))
    if N==3:
        results=[reversal(tr,seed,n,m) for n,m in product((-2,-1,1,2),repeat=2) if n!=m]
        report("literal reversal with two boundary operators",max(e[0] for e in results))
        nonzero("omitting the translation correction (nonzero)",min(e[1] for e in results))
        nonzero("merged support n=1, m=2 (nonzero)",reversal(tr,seed,1,2)[2])
    # Use fresh caches when changing a position by a period.
    lam=(1,2,-1,0)[:N]
    refs=[connection(tr,alt,seed,lam,i) for i in range(N-1)]
    original=rows.base
    errors=[]
    try:
        for k in range(N):
            rows.base=tuple(y*p if j==k else y for j,y in enumerate(original))
            tr1,alt1=make(N),make(N,True)
            for i in range(N-1):
                errors.append(distance(connection(tr1,alt1,seed,lam,i),refs[i]))
    finally:
        rows.base=original
    report("individual periods of all cross-flag coefficients",max(errors))


if __name__=='__main__':
    for rank in (3,4):
        test(rank)
