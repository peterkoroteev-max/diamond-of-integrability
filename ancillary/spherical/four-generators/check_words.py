"""Check four_words.py using exact arithmetic on the GL(2) Macdonald basis.
The direct KS test imports the independent Vandermonde expansion in check_boundaries.
The higher-order composition test uses the forward recurrence as input.
"""
from functools import lru_cache
from itertools import permutations
from sympy import Integer, sympify
from four_words import construct
import check_boundaries as ks

def run(P,W,Q,t,compare):
    F,outputs,fwd=construct(P,W)
    Q,t=Integer(Q),Integer(t)
    def ticket(mu):
        return t*Q**mu[0],Q**mu[1]
    def scaleadd(out,data,x):
        for key,v in data.items(): out[key]=out.get(key,0)+v*x
    def nonzeros(out):
        return {k:x for k,x in out.items() if x!=0}
    @lru_cache(None)
    def scalar(s):
        if s.startswith('p**'): return int(s[3:]),0,Integer(1)
        if s.startswith('omega**'): return 0,int(s[7:]),Integer(1)
        return 0,0,sympify(s,locals={'Q':Q,'t':t})
    @lru_cache(None)
    def evaluate(index,mu,p,w,physical):
        op,*arg=F.nodes[index]
        if op=='atom':
            s=arg[0]
            u,v=ticket(mu)
            if s in ('a','b'):
                # b=U^(-1) a. Both are applied by the ordinary Pieri rule.
                offset=-int(s=='b')
                m,n=mu[0]+offset,mu[1]+offset
                out={((m+1,n),0,0):Integer(1)}
                if m>n:
                    z=v/u
                    out[((m,n+1),0,0)]=(1-t*z)*(1-Q*z/t)/((1-z)*(1-Q*z))
                return out
            if s in ('g','h'):
                factor=Integer(1) if s=='g' else 1/(u*v)
                out={(mu,0,0):(u+v)*factor}
                if physical and (p or w):
                    for (i,j),word in fwd.items():
                        if i>p or j>w: continue
                        for (nu,k,l),x in evaluate(word,mu,0,0,False).items():
                            out[nu,i,j]=x*factor
                return nonzeros(out)
            i,j,value=scalar(s)
            return {(mu,i,j):value} if i<=p and j<=w and value else {}
        left,right=arg
        out={}
        if op=='*':
            for (nu,i,j),x in evaluate(right,mu,p,w,physical).items():
                for (target,k,l),y in evaluate(left,nu,p-i,w-j,physical).items():
                    key=target,i+k,j+l
                    out[key]=out.get(key,0)+x*y
        else:
            scaleadd(out,evaluate(left,mu,p,w,physical),1)
            scaleadd(out,evaluate(right,mu,p,w,physical),1 if op=='+' else -1)
        return nonzeros(out)
    source=[(1,1),(2,0),(3,-1)]
    print(f'Q={Q}, t={t}, modulo (p^{P+1}, omega^{W+1}); {len(F.nodes)} expression nodes before pruning.')
    if compare:
        ks.N,ks.Q,ks.t=2,Q,t
        ks.BOX=ks.signature_box(2)
        ks.L=len(ks.BOX)
        ks.SOURCES=[ks.BOX.index(x) for x in source]
        ks.PAIRS=[(0,1)]
        ks.MODES=range(-1,4)
        ks.TARGETS=[(x+1,y) for x,y in ks.BOX]
        ks.ALT=[(d,1 if d[0]>d[1] else -1) for d in permutations((1,0))]
        direct,_=ks.macdonald_frame(ks.direct_modes())
        for mu in source:
            j=ks.BOX.index(mu)
            actual=evaluate(F.args[2],mu,1,1,True)
            goal={(nu,i,k):direct[1,i,k][l,j] for l,nu in enumerate(ks.BOX)
                  for i in range(2) for k in range(2)}
            assert actual==nonzeros(goal), (mu,actual,nonzeros(goal))
        print('  Forward four-letter words match the independent KS sum through p omega.')
    for mu in source:
        for key,index in outputs.items():
            goal=({} if key.startswith('relation_') else
                  evaluate(F.args[2 if key=='c_star' else 3],mu,0,0,False))
            actual=evaluate(index,mu,P,W,True)
            assert actual==goal,(mu,key,actual,goal)
    evaluate.cache_clear()
    print('  Inverse change recovers c,d. All 16 defining relations vanish on all three source signatures.')

if __name__=='__main__':
    if not __debug__: raise SystemExit('Enable Python assertions.')
    for q,t in ((3,2),(2,5)): run(1,1,q,t,True)
    run(3,2,3,2,False)
