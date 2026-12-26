#!/usr/bin/env python3
"""Print the GL(2) relators through any rectangle p^P omega^W.

Only the four operator letters a,b,g,h occur. Intermediate expressions
are shared in a straight-line program. Q,t,p,omega are central. End the
calculation in k[p,omega]/(p^(P+1),omega^(W+1)). No external packages.
"""
from collections import defaultdict
from functools import lru_cache
from itertools import count
import argparse

class Words:
    def __init__(self):
        self.index = {}
        self.nodes = []
        self.zero = self.leaf('0')
        self.one = self.leaf('1')
        self.args = [self.leaf(k) for k in ('a','b','g','h')]

    def put(self, key):
        if key not in self.index:
            self.index[key] = len(self.nodes)
            self.nodes.append(key)
        return self.index[key]

    def leaf(self, name):
        return self.put(('atom',name))

    def add(self, x, y):
        if x == self.zero: return y
        if y == self.zero: return x
        return self.put(('+',x,y))

    def sub(self, x, y):
        if y == self.zero: return x
        if x == y: return self.zero
        return self.put(('-',x,y))

    def mul(self, *xs):
        value = self.one
        for x in xs:
            if x == self.zero: return self.zero
            if x == self.one: continue
            value = x if value == self.one else self.put(('*',value,x))
        return value

    def comm(self, x, y):
        return self.sub(self.mul(x,y), self.mul(y,x))

    def substitute(self, values, targets):
        # Simultaneous substitution, with the replacement expressions held fixed.
        new = dict(zip(self.args, values))
        for i in range(max(targets)+1):
            if i in new: continue
            op, *args = self.nodes[i]
            if op == 'atom': new[i] = i
            else: new[i] = self.put((op, new[args[0]], new[args[1]]))
        return [new[x] for x in targets]

    def export(self, outputs, P, W):
        print('# GL(2) spherical DELL. Ordered multiplication, commutative scalars Q,t,p,omega.')
        print(f'# Work modulo p**{P+1} and omega**{W+1}. Set every relation_* equal to zero.')
        print('# Inputs a,b,g,h. The numbered words are abbreviations, not extra generators.')
        active = set(outputs.values())
        for i in reversed(range(len(self.nodes))):
            if i in active and self.nodes[i][0] != 'atom':
                active.update(self.nodes[i][1:])
        names = {}
        for i in sorted(active):
            op, *args = self.nodes[i]
            if op == 'atom':
                names[i] = '('+args[0]+')' if len(args[0])>1 else args[0]
            else:
                names[i] = 'w'+str(len(names))
                print(f'{names[i]} = {names[args[0]]} {op} {names[args[1]]}')
        for label,i in outputs.items(): print(f'{label} = {names[i]}')

def ordinary(F, axes):
    a,b,c,d = axes
    L,M,A,S = F.leaf,F.mul,F.add,F.sub
    k = L('1/((1+t)*(1+Q/t))')
    q,qp,u,ai = map(L, ('Q','Q+1','1-Q','1/(1-1/Q)'))
    def bracket(x,y,sign):
        return M(L('1/(Q-1)' if sign else '1/(1/Q-1)'), F.comm(x,y))
    R, Rm = bracket(c,a,True), bracket(d,b,True)
    s,r = bracket(d,a,False), bracket(c,b,False)
    def det(x,y,z): return M(k,S(M(qp,x,x),M(ai,F.comm(y,z))))
    U,Ui,V,Vi = det(a,R,s),det(b,Rm,r),det(c,r,R),det(d,s,Rm)
    rel = [S(M(x,y),F.one) for x,y in ((U,Ui),(Ui,U),(V,Vi),(Vi,V))]
    rel += [S(b,M(Ui,a)), S(d,M(Vi,c)), F.comm(a,U), F.comm(c,V)]
    rel.append(S(M(V,U),M(q,q,U,V)))
    rel.extend(S(M(x,y),M(q,y,x)) for x,y in ((c,U),(R,U),(V,a),(V,R)))
    rel += [S(S(M(R,a),M(q,a,R)),M(u,U,c)), S(S(M(c,R),M(q,R,c)),M(u,a,V))]
    rel.append(S(A(A(S(M(R,R),M(q,a,R,c)),M(q,U,c,c)),M(q,a,a,V)),
                 M(L('(1+t)*(1+Q/t)'),U,V)))
    return (U,Ui,V,Vi),rel

def construct(P, W):
    F = Words()
    L,M,A,S = F.leaf,F.mul,F.add,F.sub
    z,o = F.zero,F.one
    a,b,c,d = F.args
    (U,Ui,V,Vi),_ = ordinary(F,F.args)
    @lru_cache(None)
    def detpower(n):
        if not n: return o
        return M(V if n>0 else Vi, detpower(n-1 if n>0 else n+1))
    @lru_cache(None)
    def powersum(n):
        if n == 0: return L('2')
        sign = 1 if n>0 else -1
        if abs(n)==1: return c if n>0 else d
        return S(M(powersum(sign),powersum(n-sign)),
                 M(detpower(sign),powersum(n-2*sign)))
    def collect(zs, key, term):
        zs[key] = A(zs.get(key,z),term)
    # Store omega^w v^j by (w,j). Weighted v degree j+w is nonnegative
    # in every factor, so discard terms with j+w>W+1 even in an inverse.
    def keep(w,j): return 0<=w<=W and 0<=w+j<=W+1
    one = {(0,0):o}
    def add(*series):
        out = {}
        for D in series:
            for idx,x in D.items(): collect(out,idx,x)
        return out
    def mul(*series):
        out = one
        for D in series:
            new = {}
            for (w,j),x in out.items():
                for (r,k),y in D.items():
                    if keep(w+r,j+k): collect(new,(w+r,j+k),M(x,y))
            out = new
        return out
    def const(x): return {(0,0):x}
    minus = const(L('-1'))
    def inv(D):
        assert D[0,0] == o
        tail = {key:S(z,x) for key,x in D.items() if key!=(0,0)}
        out = one
        for _ in range(2*W+1): out = add(one,mul(out,tail))
        return out
    def mode(D,k): return {(w,0):x for (w,j),x in D.items() if j==k}
    def shift(D,s):
        return {(w,j):M(L(f't**({s*j})') if s*j else o,x) for (w,j),x in D.items()}
    def tri(k): return k*(k-1)//2
    indices = [k for k in range(-W,W+2) if tri(k)<=W]
    def theta(x):
        return {(tri(k),k): L(f'(-{x})**({k})') if k else o for k in indices
                if keep(tri(k),k)}
    ratio = mul(theta('t'),inv(theta('Q')))
    product = {}
    for i in indices:
        for j in indices:
            w,k = tri(i)+tri(j),i+j
            if i<j or not keep(w,k): continue
            x = M(detpower(j),powersum(i-j) if i>j else o)
            collect(product,(w,k),x if k%2==0 else S(z,x))
    H = mul(inv(mode(product,0)), product)
    # Laurent coefficients of S_omega(r) from its logarithmic derivative.
    square = [{0:o}]
    for w in range(1,W+1):
        layer={}
        for r in range(1,w+1):
            for k in range(1,r+1):
                if r%k: continue
                for sign in (1,-1):
                    val=L(f'{r}*(1+Q**{k}-t**{k}-(Q/t)**{k})*Q**({0 if sign==1 else -k})/({2*k*w})')
                    for i,x in square[w-r].items(): collect(layer,i+sign*k,M(val,x))
        square.append(layer)
    B1 = {}
    for (w,j),coef in ratio.items():
        for r in range(W-w+1):
            if not keep(w+r,j): continue
            for m,fac in square[r].items():
                n = j+2*m
                yn = M(L(f'1/(Q**({n})-1)'),F.comm(powersum(n),a)) if n else a
                collect(B1,(w+r,j),M(coef,fac,yn,detpower(-m)))
    Hq = {(w,j):M(L(f'Q**({j})') if j else o,x) for (w,j),x in H.items()}
    Ht = shift(H,1)
    B2 = mul(const(U),Ht,inv(Hq))
    B2i = mul(Hq,inv(Ht),const(Ui))
    # W(v) by p-degree, using the two-particle continuant.
    column = [H]+[{} for _ in range(P)]
    invprod = one
    for n in count(1):
        if tri(n+1)>P: break
        invprod = mul(invprod,shift(B2i,-n))
        prev,cur = one,shift(B1,-n)
        for m in range(2,2*n+1):
            prev,cur = cur,add(mul(cur,shift(B1,m-1-n)),mul(minus,prev,shift(B2,m-1-n)))
        column[tri(n+1)] = mul(minus if n%2 else one,H,invprod,cur)
    # Left normalization, avoiding the syntactic rather than semantic constant of H_0.
    G=[]
    for p in range(P+1):
        rhs = mul(minus,mode(column[p],1))
        for k in range(1,p+1): rhs=add(rhs,mul(minus,mode(column[k],0),G[p-k]))
        G.append(rhs)
    fwd = {(p,w):x for p,D in enumerate(G) for (w,j),x in D.items() if (p,w)!=(0,0)}
    def central(p,w):
        return M(L(f'p**{p}') if p else o,L(f'omega**{w}') if w else o)
    dc=dh=z
    for (p,w),x in fwd.items():
        dc=A(dc,M(x,central(p,w)))
        dh=A(dh,M(x,Vi,central(p,w)))
    ci,di=c,d
    for k in range(P+W):
        u,v=F.substitute((a,b,ci,di),(dc,dh))
        ci,di=S(c,u),S(d,v)
    _,rel = ordinary(F,(a,b,ci,di))
    outputs = {'c_star':ci, 'd_star':di}
    outputs.update({f'relation_{j+1:02d}':x for j,x in enumerate(rel)})
    return F,outputs,fwd

if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('p_order',type=int,nargs='?',default=1)
    parser.add_argument('omega_order',type=int,nargs='?',default=1)
    args=parser.parse_args()
    P,W=args.p_order,args.omega_order
    if min(P,W)<0: parser.error('Use nonnegative orders.')
    F,outputs,_=construct(P,W)
    F.export(outputs,P,W)
