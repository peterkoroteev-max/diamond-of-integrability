"""Check the two-particle graded lift by ordinary composition on orbit points.
Requires mpmath. Uses actual shifts, including those of the grade and the
arguments of the next coefficient. The comparison of operator supports
uses distinct formal argument tags, without specializing a test function.
"""
from collections import defaultdict
from functools import lru_cache
from itertools import product
from mpmath import mp
mp.dps = 63
Q, t = mp.mpf('0.787'), mp.mpf('1.219')
base = mp.mpf('0.681')/mp.mpf('1.127')
modes = range(-2,3)
errors = defaultdict(float)


def check(label, x, y):
    if isinstance(x, dict):
        for v in set(x)|set(y):
            check(label, x.get(v,0), y.get(v,0))
        return
    err = abs(x-y)/(1+abs(x)+abs(y))
    errors[label] = max(errors[label], err)
    assert err < mp.mpf('1e-43'), (label, err, x, y)


def swap(x):
    a,b,j = x
    return (b,a,-j)


def move(x,n,m):
    a,b,j = x
    return ((a[0],a[1]+n),(b[0],b[1]+m),j+n-m)


def ratio(x):
    a,b,_ = x
    return base**(b[0]-a[0]) * Q**(a[1]-b[1])


def add(dest, src, weight=1):
    for key,val in src.items():
        dest[key] += weight*val


def word(x,*factors):
    result = {x:mp.one}
    for g in factors:
        new = defaultdict(lambda:mp.zero)
        for y,c in result.items():
            add(new,g(y),c)
        result = new
    return result


def run(p,kind):
    @lru_cache(None)
    def theta(x):
        if p == 0:
            return 1-x
        return mp.qp(x,p)*mp.qp(p/x,p)

    @lru_cache(None)
    def d(m,u):
        if not p or not m or kind=='cover':
            return mp.one
        return sum(theta(v*mp.sqrt(p)*t**(-m)*u)/theta(v*mp.sqrt(p)*u)
                   for v in (-1,1))/2

    def F(n,m,u):
        return t**m*theta(t**(n-m)*u)/theta(u)

    @lru_cache(None)
    def raw(n,u,j):
        a = F(n,0,u)
        b = (F(n-j,n,u) - F(n-j,0,u)*d(n,Q**(n-j)*u))/d(n-j,Q**n/u)
        return a,b

    @lru_cache(None)
    def coef(n,x):
        a,b = raw(n,ratio(x),x[-1])
        v,w = raw(n,ratio(swap(x)),-x[-1])
        det = a*v-b*w
        return a,b,v/det,-b/det

    def R(n,inv=False):
        def op(x):
            a,b,c,d0 = coef(n,x)
            return {x:c,swap(x):d0} if inv else {x:a,swap(x):b}
        return op

    def step(i,j):
        return lambda x:{move(x,i,j):mp.one}

    def L(n):
        return lambda x:word(x,R(n),step(n,0))

    def B(m):
        return lambda x:{y:t**m*c for y,c in word(x,step(0,m),R(m,True)).items()}

    def exch(n,m,x):
        # Independently evaluate the right sides of the two normal forms.
        forward,reverse = [defaultdict(lambda:mp.zero) for _ in range(2)]
        a,b,_,_ = coef(n,x)
        v = move(x,n,m)
        w = move(x,m,n)
        _,_,c,d0 = coef(m,v)
        forward[v] += t**m*a*c
        forward[swap(v)] += t**m*a*d0
        _,_,c,d0 = coef(m,swap(w))
        forward[w] += t**m*b*d0
        forward[swap(w)] += t**m*b*c
        v1 = move(x,0,m)
        a,b,_,_ = coef(n,v1)
        s_a,s_b,_,_ = coef(n,swap(v1))
        _,_,c,d0 = coef(m,v1)
        reverse[v] += t**m*(c*a+d0*s_b)
        reverse[swap(move(x,0,n+m))] += t**m*(c*b+d0*s_a)
        return forward,reverse

    start = ((0,0),(1,0),0)
    for j in range(-3,4):
        x = (start[0],start[1],j)
        u = ratio(x)
        for n in modes:
            goal = {move(x,n,n):t**n}
            check("fixed mode, forward",word(x,L(n),B(n)),goal)
            check("fixed mode, reverse",word(x,B(n),L(n)),goal)
            a,b,_,_ = coef(n,x)
            if p and kind=='bloch':
                aa,bb = raw(n,p*u,j)
                check("two line multipliers",aa,t**(-n)*a)
                check("two line multipliers",bb,t**n*b)
            if not p:
                check("GZ forward coefficients",a,(1-t**n*u)/(1-u))
                check("GZ forward coefficients",b,(t**n-1)/(1-u))
            for m in modes:
                fwd,rev = exch(n,m,x)
                check("exchange, forward",word(x,L(n),B(m)),fwd)
                check("exchange, reverse",word(x,B(m),L(n)),rev)

        # Apply the ordered products to a symmetric vector in degree zero.
        # Record each input shift separately after removing the permutation.
        actual,expected = [defaultdict(lambda:mp.zero) for _ in range(2)]
        for n,m in product(modes,repeat=2):
            orbit=tuple(sorted((n,m)))
            for y,c in word(x,L(n),B(m)).items():
                if y[-1]==0:
                    actual[orbit,tuple(sorted(y[:2]))]+=c
            target=move(x,n,m)
            if target[-1]==0:
                expected[orbit,target[:2]] += F(n,m,u)
        check("all spherical mode orbits with degree",actual,expected)
    print("p =",p,"  choice =",kind)
    for name,err in errors.items():
        print(f"  {name:43s} {mp.nstr(err,5)}")
    errors.clear()


if __name__=='__main__':
    for p,kind in [(mp.mpf(".037"),'bloch'), (mp.mpc('.021','.017'),'bloch'),
                   (mp.mpf('.037'),'cover'), (mp.zero,'cover')]:
        run(p,kind)
