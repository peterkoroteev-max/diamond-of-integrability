"""Check negative and positive translation reconstruction on nonsymmetric data.
Run with Python 3 and mpmath. Reuses the theta function from check_graph.
"""
from itertools import permutations, product, combinations
from functools import lru_cache
from mpmath import mp
from check_graph import p, Q, t, xx, theta, g

cache = lru_cache(None)
mp.dps = 80


def run(N):
    x = xx[:N]
    o = (0,)*N
    unit = tuple(tuple(int(i == j) for j in range(N)) for i in range(N))
    err = {}
    def test(label, u, v):
        e = abs(u-v)/(1+abs(u)+abs(v))
        err[label] = max(e, err.get(label, 0))
        assert e < mp.mpf('1e-48'), (label, e)

    def add(a, b):
        return tuple(i+j for i,j in zip(a,b))

    def neg(a):
        return tuple(-i for i in a)

    @cache
    def coords(l):
        return tuple(z*Q**j for z, j in zip(x, l))

    @cache
    def a(l, n):
        z = coords(l)
        return mp.fprod(t**n[j]*theta(t**(n[i]-n[j])*z[i]/z[j])/theta(z[i]/z[j])
                        for i,j in combinations(range(N),2))

    @cache
    def f(l):
        return mp.fsum(g(z) for z in coords(l))

    @cache
    def weighted(l, n):
        # Increasing-order product of the P_i and their inverses.
        c = mp.mpf(1)
        for i, b in enumerate(n):
            for _ in range(abs(b)):
                if b > 0:
                    c *= a(l, unit[i])
                    l = add(l, unit[i])
                else:
                    l = add(l, neg(unit[i]))
                    c /= a(l, unit[i])
        return c

    # Independent construction of H_1 and H_{N-1} H_N^{-1} to order 1.
    # The latter must agree with omega^{-1} H_{-1}.
    def support(r, k):
        return [n for n in product(range(-1, 3), repeat=N)
                if sum(n) == r and sum(i*(i-1)//2 for i in n) == k]

    def order1(r, pivot, reverse, use_words):
        def step(l, n):
            if not use_words:
                return a(l, n)
            ratio = a(l, n)/weighted(l, n)
            return ratio*weighted(l, n)
        c = {}
        for n in support(r, pivot+1):
            c[n] = step(o, n)
        for n in support(0, 1):
            for m in support(r, pivot):
                v = add(n, m)
                c[v] = c.get(v, 0)-step(o, n)*step(n, m)
        if reverse:
            c = {add(n, (-1,)*N): h/t**(N*(N-1)//2) for n,h in c.items()}
        return c

    # Basis B = Artin monomials in X. Projections use an inverse orbit matrix.
    perms = list(permutations(range(N)))
    exps = list(product(*(range(i+1) for i in range(N))))
    def phi(seq):
        return mp.mpf(1)+mp.fsum((i+1)*z**(i+1) for i,z in enumerate(seq))
    def probe(l):
        seq = coords(l)
        X = tuple(g(z) for z in seq)
        B = mp.matrix([[mp.fprod(X[j]**d for j,d in zip(w,b)) for b in exps]
                       for w in perms])
        col = mp.matrix([phi(tuple(seq[j] for j in w)) for w in perms])
        return B[0,:], mp.lu_solve(B,col), col[0]

    for sign in (1,-1):
        first = order1(1,0,False,False) if sign == 1 else order1(N-1,0,True,False)
        residual = order1(sign, int(sign < 0),False,True)
        for n in sorted(first.keys() | residual.keys()):
            test('order-one subtraction',first.get(n,0),residual.get(n,0))
        w = unit if sign == 1 else [neg(l) for l in unit]
        probes = [probe(l) for l in w]
        for i,l in enumerate(w):
            roots = [f(y) for j,y in enumerate(w) if j != i]
            B, _, val = probes[i]
            # Lagrange projection of the N surviving moment vectors.
            result = mp.matrix(len(exps),1)
            k = 1 if sign == 1 else a(o,l)*a(l,unit[i])
            for j,y in enumerate(w):
                z = mp.fprod((f(y)-s)/(f(l)-s) for s in roots)
                h = a(o,y) if sign == 1 else a(o,add(y,(1,)*N))/t**(N*(N-1)//2)
                result += z*h*probes[j][1]
            test('positive projection' if sign == 1 else 'inverse projection',
                 (B*result)[0]/k, weighted(o,l)*val)
            if sign == 1:
                test('direct correction',first[l],
                     -mp.fsum(a(o,add(l,neg(s)))*a(add(l,neg(s)),s) for s in w if s!=l))
            else:
                nu = add(l,(1,)*N)
                factor = 1/(a(l,unit[i])*weighted(o,nu))
                test('complement inverse',factor*weighted(o,nu)*val,(B*result)[0]/k)

    def rho(i, l):
        z = coords(l)
        u, y = mp.mpf('.937')*mp.fprod(z), z[i]/mp.mpf('1.06')
        return theta(t**N*y)/theta(y)*theta(u/t)/theta(u)
    for i,j in combinations(range(N),2):
        test('untwisted pair',rho(i,o)*rho(j,unit[i]),rho(j,o)*rho(i,unit[j]))
    print(f'N={N}, complex p, {mp.dps} working digits')
    for label, value in err.items():
        print(label, mp.nstr(value,6))


for N in (3,4):
    run(N)
print('PASS')
