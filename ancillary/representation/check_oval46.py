"""Exact spot checks for the formal actions at ovals 4 and 6 (Python 3.9+).

No external packages. Work modulo a prime at nonsingular particle positions.
Compare whole coefficient dictionaries (every translation, no test-vector
projection). Neither the integral nor a numerical approximation is used.
"""
from itertools import combinations, product
from functools import lru_cache
from math import prod, isqrt

P = 1000000007
h, g = 3, 5
k = g * pow(h, -1, P) % P

def add(out, x, a):
    v = (out.get(x, 0) + a) % P
    if v:
        out[x] = v
    else:
        out.pop(x, None)

def exponential(log, bound):
    # Polynomial monomials are tuples (row size, signed power).
    F = [{(): 1}]
    for d in range(1, bound+1):
        out = {}
        for j in range(1, d+1):
            for x, coeff in log[j].items():
                for y, b in F[d-j].items():
                    add(out, tuple(sorted(x+y)), j*coeff*b*pow(d,-1,P))
        F.append(out)
    return F

def elementary(c, r):
    return sum(prod(sub) for sub in combinations(c, r)) % P

def check(c, bound):
    N = len(c)
    mmax = bound // 2

    @lru_cache(None)
    def ev(op, x):
        # Each output is a dictionary with keys equal to final positions.
        tag, *a = op
        if tag == 'p':
            n,m = a
            ans = {}
            for j in range(1, min(n,abs(m))+1):
                sign = 1 if m>0 else -1
                base = ('e',n,sign*j)
                if j==abs(m):
                    terms, mult = ev(base,x), j
                else:
                    terms, mult = word((base,('p',n,m-sign*j)),x), 1
                for y,v in terms.items():
                    add(ans, y, (-1)**(j-1)*mult*v)
            return ans
        if tag=='e':
            n,j = a
            sign = 1 if j>0 else -1
            ans = {}
            for I in combinations(range(N-n,N),abs(j)):
                z = list(x)
                v = 1
                for i in I:
                    z[i] += sign*h
                    for l in range(N-n,N):
                        if l not in I:
                            gap = x[i]-x[l]
                            v = v*(gap+sign*g)*pow(gap,-1,P)%P
                add(ans,tuple(z),v)
            return ans
        if tag=='M':
            return {x:elementary(x,a[0])}
        if tag=='shift':
            ns, r = a
            y = tuple(u+g*n for u,n in zip(x,ns))
            v = elementary(y,r)
            for i,j in combinations(range(N),2):
                v = v*(y[i]-y[j])*pow(x[i]-x[j],-1,P)%P
            return {tuple(u+h*n for u,n in zip(x,ns)):v}
        raise ValueError(op)

    def word(ops, x):
        out = {x:1}
        for op in ops:
            z = {}
            for y,b in out.items():
                for w,v in ev(op,y).items():
                    add(z,w,b*v)
            out = z
        return out

    def unit():
        return {(0,()):1}

    def mul(A,B):
        out = {}
        for (d,a),v in A.items():
            for (e,b),w in B.items():
                if d+e<=bound:
                    add(out,(d+e,a+b),v*w)
        return out

    def evaluate(F):
        out = {}
        for (i,ops),b in F.items():
            for y,v in word(ops,c).items():
                add(out, (i,tuple((w-x)//h for w,x in zip(y,c))),b*v)
        return out

    def equal(A,B,tag):
        a,b=evaluate(A),evaluate(B)
        if a!=b:
            for key in set(a)|set(b):
                if a.get(key)!=b.get(key):
                    raise AssertionError((tag,key,a.get(key),b.get(key)))
        return len(a)

    def exp_powers(log):
        return {(d,tuple(('p',n,m) for n,m in ops)):v
                for d,terms in enumerate(exponential(log,bound))
                for ops,v in terms.items()}

    W=unit()
    for n in range(2,N+1):
        log=[{} for _ in range(bound+1)]
        for m in range(1,mmax+1):
            for d in range(2*m,bound+1,2*m):
                a=(k-1)*pow(m,-1,P)
                add(log[d],(),-a)
                for i,j in product((n-1,n),repeat=2):
                    add(log[d],((i,m),(j,-m)), a if i==j else -a)
        W=mul(W,exp_powers(log))
    for (d,n),v in evaluate(W).items():
        assert sum(n)==0
    sums={}
    for (d,n),v in evaluate(W).items():
        add(sums,d,v)
    assert sums=={0:1}
    log=[{} for _ in range(bound+1)]
    for m in range(1,bound+1):
        for d in range(m,bound+1,2*m):
            for j in (m,-m):
                add(log[d],((N,j),),(1-k)*pow(m,-1,P))
    WD=mul(W,exp_powers(log))

    C=[{} for _ in range(N+1)]
    raw=[{} for _ in range(N+1)]
    L=[{} for _ in range(N+1)]
    radius=isqrt(bound)+1
    for n in product(range(-radius,radius+1),repeat=N):
        d=sum(x*x for x in n)
        j=sum(n)
        if 0<=j<=N and d-j<=bound:
            C[j][d-j,(('shift',n,0),)] = 1
        if d<=bound:
            for r in range(N+1):
                L[r][d,(('shift',n,r),)] = (-1)**(j%2)
    # Theta coefficients in ordinary symmetric Laurent power sums.
    # Start with prod(1-zY_i). Exponentiate the remaining two tails.
    blocks={(0,i,(('e',N,i),) if i else ()): (-1)**i for i in range(N+1)}
    def gen_mult(A,B):
        out={}
        for (d,i,ops),v in A.items():
            for (e,j,op2),w in B.items():
                if d+e<=bound:
                    add(out,(d+e,i+j,ops+op2),v*w)
        return out
    loggen={}
    for m in range(1,mmax+1):
        for d in range(2*m,bound+1,2*m):
            for j in (m,-m):
                add(loggen,(d,j,(('p',N,j),)),-pow(m,-1,P))
    term=blocks
    for order in range(mmax+1):
        for (d,j,ops),v in term.items():
            if 0<=j<=N:
                add(raw[j],(d,ops),(-1)**j*v)
        term={key:v*pow(order+1,-1,P)%P for key,v in gen_mult(term,loggen).items()}
    nw=0
    for j in range(1,N+1):
        nw+=equal(mul(C[j],mul(W,raw[0])),mul(C[0],mul(W,raw[j])),('pencil',j))
    nb=0
    for r in range(1,N+1):
        T={(0,(('M',r),)):1}
        total=T.copy()
        for j in range(1,r//2+1):
            out={}
            for m in range(1,mmax+1):
                a=k*(1-k)*pow(j*m,-1,P)
                for d in range(2*m,bound+1,2*m):
                    F=T
                    for l in (m,-m):
                        op=(('p',N,l),)
                        z={}
                        for (v,w),coef in F.items():
                            if v+d<=bound:
                                add(z,(v,op+w),coef)
                                add(z,(v,w+op),-coef)
                        F=z
                    for (v,w),coef in F.items():
                        add(out,(d+v,w),a*coef)
            T=out
            for key,v in out.items():
                add(total,key,v)
        nb+=equal(mul(L[r],WD),mul(L[0],mul(WD,total)),('coordinates',r))
    print(f'N={N}, s^{bound}, c={c}, h={h}, g={g}: PASS  '
          f'{nw} pencil and {nb} coordinate nonzero entries',flush=True)

def finite_branch_tests():
    """Check the finite-Q identities before taking the additive limit."""
    from fractions import Fraction as F
    from random import Random
    random = Random(46)
    Q, t = F(2,3), F(4,7)
    count = 0
    for r in range(2,8):
        for _ in range(5):
            lam = tuple(sorted((random.randrange(10) for i in range(r)), reverse=True))
            nu = tuple(random.randint(b,a) for a,b in zip(lam,lam[1:]))
            for m in range(1,4):
                u,v = Q**m,t**m
                b = v+u/v-1-u

                def weights(row):
                    return [v**(len(row)-i-1)*u**a for i,a in enumerate(row)]

                # All logs below are coefficients after stripping d_m.
                def log_r(x):
                    return -b*(x+1/(u*x))

                def log_j(row):
                    return -sum((log_r(v**(i-j)*u**(-d))
                            for i,j in combinations(range(len(row)),2)
                            for d in range(1,row[i]-row[j]+1)),F(0))/2

                def log_factor(i,j,d):
                    ans=F(0)
                    for l in range(d):
                        x=v**(j-i)*u**l
                        ans+=v*x+1/(v*x)-u*x-1/(u*x)
                    return ans

                def symmetrized(parent, child):
                    y,z = weights(parent),weights(child)
                    a,c = sum(y),sum(z)
                    a1,c1 = sum(1/x for x in y),sum(1/x for x in z)
                    return (u-v)/(1-u)*((1+1/v)*(a*a1+c*c1)/2-a*c1/v-c*a1)

                raw=F(0)
                for j in range(r-1):
                    for i in range(j+1):
                        raw+=log_factor(i,j,nu[i]-nu[j])+log_factor(i,j,lam[i]-lam[j+1])
                        raw-=log_factor(i,j,lam[i]-nu[j])+log_factor(i,j,nu[i]-lam[j+1])
                assert raw+log_j(lam)-log_j(nu)==(symmetrized(lam,nu)
                        -symmetrized((0,)*r,(0,)*(r-1)))

                # Test every permitted strip, omitting the common one-body term.
                y=weights(lam)
                for mask in product((0,1),repeat=r):
                    dst=tuple(x+v_ for x,v_ in zip(lam,mask))
                    if sorted(dst,reverse=True)!=list(dst):
                        continue
                    lhs=log_j(lam)-log_j(dst)
                    rhs=F(0)
                    for i in range(r):
                        for j in range(r):
                            if mask[i] and not mask[j]:
                                val=log_r(y[i]/y[j])
                                rhs+=val/2
                                if j<i:
                                    lhs+=val
                    assert lhs==rhs
                    count+=1
    print(f'Finite Q and t, N=2..7: PASS  90 branching and {count} strip identities',flush=True)

if __name__=='__main__':
    finite_branch_tests()
    print(f'Prime {P}. All shifts, through indicated degree in s (omega=s^2).')
    for coords, deg in [((11,104),10), ((-21,10,99),8), ((11,72,171,268),6),
                        ((-189,70,121,204,380),4)]:
        check(coords,deg)
