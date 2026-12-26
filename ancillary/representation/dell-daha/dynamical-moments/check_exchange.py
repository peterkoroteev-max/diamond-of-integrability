"""Direct coefficient tests for the two boundary values of the exchange at complex p.
All states are ordered, with entries (label, exponent of Q, exponent of Q^s).
Requires Python 3.9+ and mpmath. No Taylor truncation in p.
"""
from functools import lru_cache
from collections import defaultdict
from math import prod
from mpmath import mp
mp.dps = 80
p, kappa = mp.mpc(".017", ".003"), mp.mpc(".113", ".022")
t, Q = mp.mpf("1.177"), mp.mpf(".813")
x = tuple(map(mp.mpf, (".731", ".953", "1.237", "1.559")))
b = tuple(map(mp.mpf, ("2.41", "3.37", "4.21")))
ns = (1, 2, -1, 0)
seed = tuple((j,0,0) for j in range(3))
s = mp.sqrt(2)/4
# Fixed branch throughout each test.

@lru_cache(None)
def theta(u):
    return mp.qp(u,p)*mp.qp(p/u,p)

def swap(a,i,j):
    a=list(a)
    a[i],a[j]=a[j],a[i]
    return tuple(a)

@lru_cache(None)
def value(z):
    j,m,l=z
    return x[j]*Q**(m+s*l)

def shifted(a,i,alpha,beta):
    j,m,l=a[i]
    return a[:i]+((j,m+alpha,l+beta),)+a[i+1:]

def apply(data,fn):
    out=defaultdict(lambda:mp.zero)
    for a,r in data.items():
        for y,d in fn(a).items():
            out[y]+=r*d
    return out

@lru_cache(None)
def A(a,i,exponent,inv):
    if exponent==0:
        return {a:mp.one}
    N=len(a)
    T=t**exponent
    z=kappa*prod(b[:i])*prod(value(z0) for z0 in a[i:])
    def h(v):
        return prod(theta(v/c) for c in b[:i])
    def d(v):
        return h(T*v)/h(v)*theta(z*T)/theta(z)
    def f(v):
        return h(v)*theta(v/b[i])/(h(T*v)*theta(b[i]*z/v))
    if i==N-1:
        return {a:d(value(a[i]))**(-1 if inv else 1)}
    coeff=d(value(a[i])) if not inv else mp.one
    terms={a:coeff}
    steps=range(i+1,N)
    for j in (reversed(steps) if inv else steps):
        Z=z*T**(j-i)
        r=1/T if inv else T
        def factor(arg):
            v,w=value(arg[i]),value(arg[j])
            u=v/w
            direct=theta(r*u)/theta(u)
            flip=-theta(r)*theta(Z/u)*f(v)/(theta(Z)*theta(u)*f(w))
            if inv:
                scalar=theta(Z)**2/(theta(Z*T)*theta(Z/T))
                direct*=scalar
                flip*=scalar
            return {arg:direct,swap(arg,i,j):flip}
        terms=apply(terms,factor)
    if inv:
        terms={arg:v/d(value(arg[i])) for arg,v in terms.items()}
    return terms

# Each elementary letter records the two components of the height in 1,s.
z0,z1,mid,nxt=(0,0),(1,0),(0,1),(1,1)
def F(w,h=z1):
    return [('a',i,h,1) for i in w]

def T(w,h=z1):
    return [('t',i,h,1) for i in w]

def W(w,h):
    return [gate for i in w for gate in (F([i],h)+T([i],h))]

def inv(word):
    return [(k,i,h,-l) for k,i,h,l in reversed(word)]

def K(w,h):
    return inv(W(w,h))+F(w)+T(w)

def crossing(w,v,h):
    return K(v,h)+inv(K(w,h))

def run(word):
    state={seed:mp.one}
    for k,i,(r,l),sign in word:
        if k=='t':
            state={shifted(a,i,r*ns[i]*sign,l*ns[i]*sign):v for a,v in state.items()}
        elif k=='a':
            arg=ns[i]*(r+s*l)
            state=apply(state,lambda a:A(a,i,arg,sign<0))
        elif k=='z':
            def Z(arg):
                u=value(arg[-1])
                return prod(theta(t*u/c)/theta(u/c) for c in b[:len(arg)-1])*theta(kappa*prod(b[:len(arg)-1])*t*u)/theta(kappa*prod(b[:len(arg)-1])*u)
            state={j:d*Z(j)**sign for j,d in state.items()}
        else:
            raise ValueError(k)
        # Keep every entry until its coefficient is below a guard threshold.
        state={a:c for a,c in state.items() if abs(c)>mp.mpf('1e-62')}
    return state

def verify(label,l,r):
    a,b=run(l),run(r)
    err=max(abs(a.get(j,0)-b.get(j,0))/(1+abs(b.get(j,0))) for j in a.keys()|b.keys())
    print(f"{label:47} {len(a):3} {len(b):3}   {mp.nstr(err,7)}",flush=True)
    assert err<mp.mpf('1e-48')


# A register entry is a finite signed word in actual C's. Free reductions
# here suffice to verify the transport of the label without a word problem.
def reduce_name(w):
    out=[]
    for j in w:
        if out and out[-1]==-j:
            out.pop()
        else:
            out.append(j)
    return out

def deg(name):
    return sum((1 if i>0 else -1)*ns[abs(i)-1] for i in name)

def zpow(d):
    return [('z',0,z0,d)] if d else []

def times(*factors):
    coeff,name=[],[]
    for body,q in factors:
        k=deg(name)
        coeff+=zpow(k)+body+zpow(-k)
        name=reduce_name(name+q)
    return coeff,name

def inverse(u):
    coeff,name=u
    return zpow(-deg(name))+inv(coeff)+zpow(deg(name)),[-i for i in name[::-1]]

def one(i):
    return F([i])+zpow(-ns[i]),[i+1]

def product(w):
    return times(*(one(i) for i in w))

def braid(w,seq):
    cur=w
    transition=([],[])
    for i in seq:
        a,b=map(one,cur[i:i+2])
        cross=times(b,a,inverse(b),inverse(a))
        prefix=product(cur[:i])
        transition=times(prefix,cross,inverse(prefix),transition)
        cur=swap(cur,i,i+1)
    coeff,q=transition
    assert deg(q)==0
    assert reduce_name(q+[i+1 for i in w])==[i+1 for i in cur]
    return cur,coeff,inv(W(cur,z1))+coeff+W(w,z1)

def report(w,seq):
    out,P,Z=braid(w,seq)
    label=''.join(str(i+1) for i in w)+' -> '+''.join(str(i+1) for i in out)+' '+str(seq)
    if len(w)==2:
        i,j=w
        target=inv(T([i]))+inv(F([i]))+inv(T([j]))+F([i])+T([j])+T([i])
    else:
        target=crossing(w,out,z1)
    verify(label+' P',P,F(out)+inv(F(w)))
    verify(label+' Z',Z,target)
    verify(label+' vertical',P+W(w,z1),W(out,z1)+Z)

if __name__=='__main__':
    print('Complex p =',p,'  Q =',Q,'  t =',t)
    print('Test                                         supports   scaled residual')
    for pair in [(0,1),(1,2),(0,2)]:
        report(pair,(0,))
    for seq in [(0,),(1,),(0,1,0),(1,0,1)]:
        report((0,1,2),seq)
    ns=(1,2,-1,1)
    seed=tuple((j,0,0) for j in range(4))
    report((0,1,2,3),(0,1))
    print('All operator coefficients and label updates passed.')
