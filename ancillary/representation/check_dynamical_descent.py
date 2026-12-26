"""Dynamical descent of the finite Laumon and omitted-column matrices.

Run with Python 3 and mpmath, next to check_laumon_branch.py. Each equality
is a numerical check. Determinants and cotangent weights are built separately.
"""
from functools import lru_cache
from itertools import permutations, combinations, product
from collections import Counter
from mpmath import mp
from check_laumon_branch import cotangent

mp.dps = 155
cache = lru_cache(None)
w, q0, t0, z0, z1, xi = map(mp.mpf, ("0.003", "0.61", "0.83", "0.47", "0.38", "0.72"))
seen = Counter()
worst = {}


@cache
def theta(x):
    return mp.qp(x,w)*mp.qp(w/x,w)


def poin(x,s):
    return theta(x*s)/(theta(x)*theta(s))


def check(a,b,kind):
    if isinstance(a,mp.matrix):
        d = max(abs(a[i,j]-b[i,j])/max(1,abs(a[i,j]),abs(b[i,j]))
                for i in range(a.rows) for j in range(a.cols))
    else:
        d = abs(a-b)/max(1,abs(a),abs(b))
    assert mp.isfinite(d) and d < mp.mpf("1e-49"), (kind,d)
    worst[kind] = max(worst.get(kind,0),d)
    seen[kind] += 1


@cache
def labels(n,d,hi=None):
    if n == 0:
        return ((),) if d == 0 else ()
    hi = d if hi is None else min(hi,d)
    return tuple((j,)+u for j in range(hi,-1,-1) for u in labels(n-1,d-j,j))


def grids(mu,top):
    cur = tuple(a-b for a,b in zip(reversed(top),reversed(mu)))
    if len(top)==1:
        yield (cur,)
    else:
        for sub in product(*(range(b,a+1) for a,b in zip(top,top[1:]))):
            for u in grids(mu,sub):
                yield u+(cur,)


@cache
def flags(mu):
    for_m = []
    n = len(mu)
    for grid in grids(mu,mu):
        d = (0,) + tuple(map(sum,grid))
        m = tuple(a+d[i+1]-d[i] for i,a in enumerate(reversed(mu)))
        if tuple(sorted(m,reverse=True)) != m:
            continue
        weights = tuple((a-b,k+mu[-1-a]-mu[-1-b]) for a,b,k in cotangent(grid))
        for_m.append((m,sum(d),weights))
    return for_m


@cache
def laumon(n,d,q,t):
    lab = labels(n,d)
    out = mp.matrix(len(lab))
    s=t/q
    for j,mu in enumerate(lab):
        for m,deg,weights in flags(mu):
            term = mp.fprod(theta(s*t**a*q**k)/theta(t**a*q**k) for a,k in weights)
            out[lab.index(m),j] += term/s**deg
    return out


def rho(n):
    return tuple(range(n-1,-1,-1))


def k(m):
    return sum(j*(j-1)//2 for j in m)


def roots(mu,q,t):
    return tuple(t**i*q**a for i,a in zip(rho(len(mu)),mu))


def elt(mu,z,q,t):
    return mp.fprod(theta(z*x) for x in roots(mu,q,t))


@cache
def incidence(n,d,r):
    # Each term of the determinant chooses distinct powers in decreasing
    # column order with N-r omitted. Read the dominant alternating output.
    src,dst = labels(n,d),labels(n,d+r)
    terms = []
    for powers in permutations(a for a in range(n+1) if a!=n-r):
        sign = (-1)**sum(a<b for i,a in enumerate(powers) for b in powers[i+1:])
        for i,nu in enumerate(dst):
            m = tuple(a+b-h for a,b,h in zip(nu,rho(n),powers))
            if min(m) < 0:
                continue
            terms.append((i,src.index(tuple(sorted(m,reverse=True))),sign,m,powers))
    return terms


@cache
def alt(n,d,r,z,q,t):
    out=mp.matrix(len(labels(n,d+r)),len(labels(n,d)))
    for i,j,sign,m,powers in incidence(n,d,r):
        out[i,j]+=sign*mp.fprod(theta(z*t**h*q**a) for a,h in zip(m,powers))
    return out


def R(u,q,t):
    return theta(t*u)*theta(q*u/t)/(theta(u)*theta(q*u))


def b(y,q,t):
    return theta(t*y)/theta(q*y)


def ell(q,t):
    return theta(t)*theta(q/t)/theta(q)


def norm(n,r,z,q,t):
    return b(z,q,t)**r*ell(q,t)**(r*(n-1)-r*(r-1)//2)


def step(mu,I):
    return tuple(a+int(i in I) for i,a in enumerate(mu))


def coeff(X,I,z,q,t):
    a = mp.fprod(R(X[i]/X[j],q,t) for i in I for j in range(i) if j not in I)
    return a*mp.fprod(b(z*X[i],q,t) for i in I)/norm(len(X),len(I),z,q,t)


def strip(n,d,r,z,q,t):
    src,dst=labels(n,d),labels(n,d+r)
    out=mp.matrix(len(dst),len(src))
    for j,mu in enumerate(src):
        X=roots(mu,q,t)
        for I in combinations(range(n),r):
            nu=step(mu,I)
            if nu in dst:
                out[dst.index(nu),j]=coeff(X,I,z,q,t)
    return out


def lift(mat,src,dst,q,t):
    # Actual action on test sections of P(xi,s) in each source summand.
    s=t/q
    return mp.matrix([[mat[i,j]*poin(xi*q**(k(mu)-k(nu)),s)
                       for j,mu in enumerate(src)] for i,nu in enumerate(dst)])


def run_blocks(n,d,q,t):
    src=labels(n,d)
    c=laumon(n,d,q,t)
    A=alt(n,d,0,z0,q,t)
    A1=alt(n,d,0,z1,q,t)
    ref=elt(src[0],z1,q,t)/elt(src[0],z0,q,t)
    h=(A1**-1)*A*ref
    diag=mp.diag([ref*elt(mu,z0,q,t)/elt(mu,z1,q,t) for mu in src])
    check(h*c,c*diag,"spectral determinant")
    out=[lift(c,src,src,q,t),lift(h,src,src,q,t)]
    for r in range(1,n+1):
        dst=labels(n,d+r)
        c2=laumon(n,d+r,q,t)
        B=(alt(n,d+r,0,z0,q,t)**-1)*alt(n,d,r,z0,q,t)/norm(n,r,z0,q,t)
        e=strip(n,d,r,z0,q,t)
        check(B*c,c2*e,"omitted determinant")
        out += [lift(B,src,dst,q,t),lift(e,src,dst,q,t)]
    return out


def action(X,xi,I,z,q,t):
    n=len(X)
    u=mp.fprod(X[i]/t**(n-1-i) for i in I)
    return (tuple(a*q**(i in I) for i,a in enumerate(X)),xi/u,coeff(X,I,z,q,t))


def compose(X,I,J):
    Y,b1,a=action(X,xi,I,z0,q0,t0)
    Z,b2,c=action(Y,b1,J,z0,q0,t0)
    return a*c*poin(b2,t0/q0)


def run_ordered(n):
    X=tuple(mp.mpf("0.41")+mp.mpf("0.13")*j for j in range(n))
    def value(I,Y=X,q=q0,t=t0,z=z0,y=xi):
        _,b1,a=action(Y,y,I,z,q,t)
        return a*poin(b1,t/q)
    for r in range(1,n+1):
        for I in combinations(range(n),r):
            val=value(I)
            check(value(I,q=w*q0),xi*val,"ordered Q period")
            check(value(I,t=w*t0),val/xi,"ordered t period")
            check(value(I,z=w*z0),val,"ordered z period")
            check(value(I,y=w*xi),q0/t0*val,"ordered xi period")
            for j in range(n):
                check(value(I,Y=tuple(x*w**(i==j) for i,x in enumerate(X))),val,"ordered X period")
        for r2 in range(1,r):
            terms={}
            for I in combinations(range(n),r):
                for J in combinations(range(n),r2):
                    m=tuple(int(i in I)+int(i in J) for i in range(n))
                    terms.setdefault(m,[]).append((compose(X,I,J),compose(X,J,I)))
            for pairs in terms.values():
                check(mp.fsum(x for x,y in pairs),mp.fsum(y for x,y in pairs),"ordered commutation")


def J(mu):
    return tuple(-i for i in reversed(mu))


def check_charge(n):
    q,t=q0,t0
    s=t/q
    zp=1/(z0*t**n)
    def scalar(p,a,h):
        return (h/a)/(b(p,a,h)*b(1/(p*h**n),a,h)*ell(a,h)**(n-1))
    g=scalar(z0,q,t)
    check(g,scalar(zp,q,t),"reflection involution")
    check(g,scalar(z0*w,q,t),"reflection z period")
    def global_h(a,h):
        return scalar(z0,a,h)*poin(a*xi,h/a)
    check(global_h(q*w,t),xi*global_h(q,t),"reflection Q period")
    check(global_h(q,t*w),global_h(q,t)/xi,"reflection t period")
    for mu in (tuple(2-i for i in range(n)),tuple(1-i//2 for i in range(n))):
        for r in range(1,n+1):
            for I in combinations(range(n),r):
                dest=J(step(J(mu),I))
                if sorted(dest,reverse=True)!=list(dest):
                    continue
                comp=tuple(i for i in range(n) if n-1-i not in I)
                t1 = coeff(roots(J(mu),q,t),I,z0,q,t)
                t2 = coeff(roots(mu,q,t),comp,zp,q,t)/coeff(roots(dest,q,t),tuple(range(n)),zp,q,t)
                check(t1,t2*g**r,"opposite strips")
                assert k(J(mu))-k(J(dest))==k(mu)-k(dest)+r
    for mu in labels(n,4):
        original = Counter()
        dual = Counter()
        for shape,out in ((mu,original),(J(mu),dual)):
            for m,d,weights in flags(shape):
                out[m] += mp.fprod(theta(s*t**a*q**k)/theta(t**a*q**k)
                                    for a,k in weights)/s**d
        assert {J(m) for m in original}==set(dual)
        for m,x in original.items():
            check(x,dual[J(m)],"Laumon inversion")


def check_mixed(n,d):
    # Compute on the full integral-signature lattice: downward steps can
    # cross the zero-part boundary. Check every distinct-across-rows path.
    q,t,z,y=q0,t0,z0,z1
    s=t/q
    def up(mu):
        for i in range(n):
            if i and mu[i]==mu[i-1]:
                continue
            yield step(mu,(i,)), coeff(roots(mu,q,t),(i,),z,q,t)
    def down(mu):
        for i in range(n):
            if i+1<n and mu[i]==mu[i+1]:
                continue
            other=tuple(j for j in range(n) if i!=j)
            nu=tuple(a-(i==j) for j,a in enumerate(mu))
            yield nu, coeff(roots(mu,q,t),other,y,q,t)/coeff(roots(nu,q,t),tuple(range(n)),y,q,t)
    alpha, beta = 1/(q*z),1/(t*y)
    # theta'(1) times the residue of the test function at alpha.
    scalar = theta(t/q)*b(y,q,t)/(b(z,q,t)*b(y*alpha,q,t))
    def cart(mu,v):
        return (elt(mu,1/(t*v),q,t)*elt(mu,t/(q*v),q,t) /
                (ell(q,t)**n*elt(mu,1/v,q,t)*elt(mu,1/(q*v),q,t)))
    for mu in labels(n,d):
        out=Counter()
        for nu,c in up(mu):
            for dst,h in down(nu):
                out[dst]+=c*h
            i=next(i for i in range(n) if nu[i]!=mu[i])
            a=y/roots(mu,q,t)[i]
            check(cart(nu,y)*R(a,q,t),cart(mu,y)*R(a/q,q,t),"Cartan exchange")
        for nu,c in down(mu):
            for dst,h in up(nu):
                out[dst]-=c*h
        for dst,a in out.items():
            expected=scalar*(cart(mu,beta)-cart(mu,alpha)) if dst==mu else mp.zero
            check(a,expected,"mixed bracket")
        for i,j in permutations(range(n),2):
            pi,pj=step(mu,(i,)),step(mu,(j,))
            if any(sorted(lam,reverse=True)!=list(lam) for lam in (pi,pj,step(pi,(j,)))):
                continue
            X=roots(mu,q,t)
            r=X[i]/X[j]
            lhs=coeff(X,(j,),y,q,t)*coeff(roots(pj,q,t),(i,),z,q,t)
            rhs=coeff(X,(i,),z,q,t)*coeff(roots(pi,q,t),(j,),y,q,t)
            check(lhs*R(r,q,t),rhs*R(r/q,q,t),"two distinct upper steps")


def check_rotation(n,d):
    # Restrict to a positive block and its reflected integral signatures.
    # Evaluate the independent central Laurent translation at a generic scalar.
    q,t,z=q0,t0,z0
    test_T=mp.mpf("1.23")
    zp=1/(z*t**n)
    H=(t/q)*test_T/(b(z,q,t)*b(zp,q,t)*ell(q,t)**(n-1))
    pos=labels(n,d)
    lab=pos+tuple(map(J,pos))
    l=len(lab)
    M,reflection=mp.matrix(l),mp.matrix(l)
    for j,mu in enumerate(lab):
        reflection[lab.index(J(mu)),j]=H**(-sum(mu))
        for m,total,weights in flags(mu):
            val=mp.fprod(theta((t/q)*t**a*q**k)/theta(t**a*q**k)
                         for a,k in weights)/(t/q)**total
            M[lab.index(m),j]+=val*test_T**(k(mu)-k(m))
    rot,square=mp.matrix(2*l),mp.matrix(2*l)
    rot[:l,l:]=reflection*(M**-1)
    rot[l:,:l]=M
    square[:l,:l]=square[l:,l:]=reflection
    check(rot**2,square,"rotation square")
    check(rot**4,mp.eye(2*l),"rotation fourth power")
    assert mp.norm(M**4-mp.eye(l),mp.inf)>mp.mpf("1e-4")


if __name__=="__main__":
    for n in range(2,6):
        run_ordered(n)
        check_charge(n)
        for d in (2,3):
            check_rotation(n,d)
            check_mixed(n,d)
            base=run_blocks(n,d,q0,t0)
            for q,t,factor in ((q0*w,t0,xi),(q0,t0*w,1/xi)):
                test=run_blocks(n,d,q,t)
                for a,b0 in zip(base,test):
                    check(factor*a,b0,"lifted matrix periods")
        print(f"N={n} passed", flush=True)
    for tag,count in seen.items():
        print(tag,count,mp.nstr(worst[tag],5))
