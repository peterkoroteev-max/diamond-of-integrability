"""Check the finite-rotation reflection for indeterminate Q, a, kappa, beta, x.
The stable Laumon weight is divided by its one-row factor. The sector winding
and the two ordinary bulk partitions are fixed. Requires python-flint and sympy.
"""
from check_ers_shiraishi_second_winding import shapes,table
from collections import Counter,defaultdict
from flint import fmpz_mpoly_ctx
from functools import lru_cache
from sys import argv

ctx=fmpz_mpoly_ctx.get(['a','Q','beta','kappa','x'])
@lru_cache(None)
def mon(e):
    return ctx.from_dict({e:1})
def factored(row, reflected):
    # Keep the exact sign and unit monomial in the Laurent polynomial ring.
    v=[0]*5
    factors=Counter()
    sign=-1 if reflected else 1
    for i,j,s,d,n in row:
        e=(-i,j-s,s,d+2*i,-s) if reflected else (i,j,0,d,s)
        for l,power in ((0,-n),(1,n)):
            u=tuple(x+(l if z==2 else 0) for z,x in enumerate(e))
            if next(x for x in u if x)<0:
                sign*=(-1)**(power%2)
                v=[x+power*y for x,y in zip(v,u)]
                u=tuple(-x for x in u)
            factors[u]+=power
    return sign,v,{k:j for k,j in factors.items() if j}

@lru_cache(None)
def binom(e):
    h=tuple(max(0,x) for x in e)
    l=tuple(max(0,-x) for x in e)
    return mon(l)-mon(h)
def check(rows):
    # Replace 1-X^e by X^(-e_-) times the genuine binomial.
    terms=[]
    for sign,v,f in rows:
        v=[x+sum(n*min(0,e[i]) for e,n in f.items()) for i,x in enumerate(v)]
        terms.append((sign,v,f))
    V=[min(v[i] for _,v,_ in terms) for i in range(5)]
    keys={e for _,_,f in terms for e in f}
    powers={e:min(f.get(e,0) for _,_,f in terms) for e in keys}
    poly=ctx.constant(0)
    for sign,v,f in terms:
        p=sign*mon(tuple(x-y for x,y in zip(v,V)))
        for e,m in powers.items():
            if m!=f.get(e,0):
                p*=binom(e)**(f.get(e,0)-m)
        poly+=p
    assert not poly

def run(k):
    groups=defaultdict(list)
    for (l,u),row in zip(shapes(None,k),table(None,k)):
        g=tuple(j for _,j in l[1::2]),tuple(j for _,j in u[::2])
        groups[g].append(factored(row,False))
        groups[g[::-1]].append(factored(row,True))
    for g,rows in groups.items():
        check(rows)
    print(f'winding {k}: exact reflection for {len(groups)} pairs of bulk partitions',flush=True)
if __name__=='__main__':
    for k in range((int(argv[1]) if len(argv)>1 else 2)+1):
        run(k)
