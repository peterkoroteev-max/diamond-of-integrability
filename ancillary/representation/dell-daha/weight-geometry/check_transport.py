"""Position and character coefficients for the geometric frame formulas.

Run with Python >=3.9, mpmath 1.3.0, and check_exchange.py in this directory.
The first computation evaluates u and the total-coordinate lift at each step.
The second keeps charges separate until the raw operator has been multiplied.
The tolerance and intermediate guard do not give rigorous error bounds.
"""
from functools import lru_cache
from math import prod
from mpmath import mp
import check_exchange as base

mp.dps=80
Q,t=base.Q,base.t
guard=mp.mpf('1e-62')
ns=(1,2,-1,1)

@lru_cache(None)
def m(n,X):
    factor=prod(base.theta(t*Q**j*X)/base.theta(Q**j*X)
                for j in range(min(0,n),max(0,n)))
    return factor if n>=0 else 1/factor

@lru_cache(None)
def total(a):
    return prod(base.value(s) for s in a)

def inv(w):
    return [(kind,i,-e) for kind,i,e in reversed(w)]

def F(w):
    return [('a',i,1) for i in w]

def W(w):
    return [gate for i in w for gate in [('a',i,1),('t',i,1)]]

def J(w,side):
    # Append one physical letter at a time on both channels.
    frame=[]
    for i in w:
        frame=inv(F([i]))+frame+(W([i]) if side else [])
    return frame

def norm(word):
    data={seed:mp.one}
    for kind,i,e in word:
        n=ns[i]
        if kind=='t':
            data={base.shifted(a,i,e*n,0):x for a,x in data.items()}
        else:
            def branches(a):
                scalar=m(n,total(a))**(-e)
                return {b:x*scalar*u[(b if e>0 else a)[i][0]]**(e*n)
                        for b,x in base.A(a,i,n,e<0).items()}
            data=base.apply(data,branches)
        data={k:x for k,x in data.items() if abs(x)>guard}
    return data

def raw(word,weight=0,graph=False):
    zero=(0,)*len(seed)
    data={(seed,zero):mp.one}
    for kind,i,e in word:
        n=ns[i]
        if kind=='t':
            data={(base.shifted(a,i,e*n,0),c):x for (a,c),x in data.items()}
        else:
            def branches(pair):
                a,c=pair
                out={}
                for b,x in base.A(a,i,n,e<0).items():
                    charge=list(c)
                    j=b[i][0] if e>0 else a[i][0]
                    charge[j]+=e*n
                    out[b,tuple(charge)]=x
                return out
            data=base.apply(data,branches)
        data={k:x for k,x in data.items() if abs(x)>guard}
    result={}
    for (a,c),x in data.items():
        assert sum(c)==weight
        if graph:
            assert all(c[j]==k for j,k,l in a)
        result[a]=result.get(a,0)+x*prod(v**j for v,j in zip(u,c))/m(weight,total(seed))
    return {k:x for k,x in result.items() if abs(x)>guard}

def err(lhs,rhs):
    d=max(abs(lhs.get(j,0)-rhs.get(j,0))/(1+abs(rhs.get(j,0))) for j in lhs.keys()|rhs.keys())
    assert d<mp.mpf('1e-47'), d
    return d

def report(w,path):
    current=w
    gates=[[],[]]
    for k in path:
        after=base.swap(current,k,k+1)
        for side in (0,1):
            gates[side]=inv(J(after,side))+J(current,side)+gates[side]
        current=after
    weight=sum(ns[i] for i in w)
    werr=max(err(norm(W(a)),raw(W(a),weight,True)) for a in (w,current))
    p=F(current)+inv(F(w))
    z=inv(W(current))+p+W(w)
    if len(w)==2:
        i,j=w
        z=[('t',i,-1),('a',i,-1),('t',j,-1),('a',i,1),('t',j,1),('t',i,1)]
    elif path==(0,):
        z=inv(W(w[2:]))+inv(W(current[:2]))+p+W(w[:2])+W(w[2:])
    elif path==(1,):
        z=inv(W(current[1:]))+F(current[1:])+inv(F(w[1:]))+W(w[1:])
    left,right=norm(gates[0]),norm(gates[1])
    e1,e2=err(left,raw(p)),err(right,raw(z))
    e3=err(norm(gates[0]+W(w)),norm(W(current)+gates[1]))
    name=lambda v: ''.join(str(j+1) for j in v)
    print(f'{name(w)}->{name(current)} {str(path):12s} {len(left):3} {len(right):3}  '+
          '  '.join(mp.nstr(d,5) for d in (werr,e1,e2,e3)),flush=True)

if __name__=='__main__':
    print('p =',base.p,'Q =',Q,'t =',t,'digits =',mp.dps)
    print('Exchange   path (zero based) #P #Z   W  P  Z  vertical (scaled errors)')
    for N in (3,4):
        seed=tuple((j,0,0) for j in range(N))
        vals=tuple(map(mp.mpf,('1.31','0.77','1.09')))[:N-1]
        u=vals+(1/prod(vals),)
        if N==3:
            for pair in [(0,1),(0,2),(1,2)]:
                report(pair,(0,))
            for seq in [(0,),(1,),(0,1,0),(1,0,1)]:
                report((0,1,2),seq)
        else:
            report((0,1,2,3),(0,1))
    print('All coefficient and graph checks passed.')
