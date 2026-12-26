"""Check the relative characters before and after the complete row shifts.

Run python3 -B check_moments.py with mpmath 1.3.0. Multiplicative theta
constants cancel. Each term records the original label and its Q exponent
separately in each slot. No truncation in p or approximation by derivatives.
"""
from functools import lru_cache
from itertools import combinations, permutations
from math import prod
from mpmath import mp

mp.dps = 85
p, kappa = mp.mpc(".017", ".003"), mp.mpc(".113", ".022")
t, Q = mp.mpf("1.177"), mp.mpf(".813")
points = tuple(map(mp.mpf, (".731", ".953", "1.237", "1.559")))
anchors = tuple(map(mp.mpf, ("2.41", "3.37", "4.21")))


@lru_cache(None)
def theta(y):
    return mp.qp(y,p)*mp.qp(p/y,p)


def h(i,y):
    return prod(theta(y/b) for b in anchors[:i])


@lru_cache(None)
def d(N,y):
    c = kappa*prod(anchors[:N-1])
    return h(N-1,t*y)*theta(c*t*y)/(h(N-1,y)*theta(c*y))


def scaled(a,b):
    return abs(a-b)/(1+abs(b))


def seed(N):
    return tuple((i,0) for i in range(N))


def shifted(a,i,n):
    j,e = a[i]
    return a[:i]+((j,e+n),)+a[i+1:]


def swapped(a,i,j):
    a = list(a)
    a[i],a[j] = a[j],a[i]
    return tuple(a)


def values(x,a):
    return tuple(x[j]*Q**n for j,n in a)


def row(x,i,n):
    """Return ordered terms of A_i[n], before the T_i^n on the right."""
    N, a = len(x), t**n
    z = kappa*prod(anchors[:i])*prod(x[i:])
    f = h(i,a*x[i])*theta(a*z)/(h(i,x[i])*theta(z))
    if i == N-1:
        return {seed(N):f}

    def g(y):
        return h(i+1,y)/(y*h(i,a*y)*theta(anchors[i]*z/y))

    out = {seed(N):f*g(x[i])}
    for j in range(i+1,N):
        v = 1/(z*a**(j-i))
        buf = {}
        for arg,c in out.items():
            y = values(x,arg)
            u = y[i]/y[j]
            buf[arg] = c*theta(a*u)/theta(u)
            buf[swapped(arg,i,j)] = -c*theta(a)*theta(v*u)/(theta(v)*theta(u))
        out = buf
    return {arg:c/g(values(x,arg)[i]) for arg,c in out.items()}


def montest(x):
    N = len(x)
    errors, gaps, shifted_gaps = [], [], []
    for n in (1,-2):
        for i,j in combinations(range(N),2):
            def z(y):
                return d(N,y[i])/d(N,y[j])
            terms = row(x,i,n)
            swap = swapped(seed(N),i,j)
            comm = {a:c*z(values(x,a))-z(x)*c for a,c in terms.items()}
            assert comm[seed(N)] == 0
            gaps.append(abs(comm[swap]))
            errors.append(scaled(comm[swap],terms[swap]*(1/z(x)-z(x))))
            # A homogeneous scalar moment rule for the complete row would
            # require the same output scalar on the direct and swap paths.
            direct = z(values(x,shifted(seed(N),i,n)))
            flipped = z(values(x,shifted(swap,i,n)))
            shifted_gaps.append(abs(direct-flipped))
    assert min(gaps+shifted_gaps)>mp.mpf('1e-12')
    print(f'N={N}  {len(gaps)} single swaps, min |commutator| {mp.nstr(min(gaps),6)}, '
          f'min shifted scalar gap {mp.nstr(min(shifted_gaps),6)}')
    return max(errors)


def cocycle(x):
    N = len(x)
    mu = (2,-3,1,0)[:N]
    a,b = (1,-1,2,0)[:N], (0,2,-1,-2)[:N]

    def permuted(k,v):
        return tuple(v[k.index(j)] for j in range(N))

    def chi(u,v,y):
        return prod((d(N,Q**n*z)/d(N,z))**r for n,r,z in zip(u,v,y))

    def char(v,y):
        return prod(d(N,z)**r for r,z in zip(v,y))

    errors = []
    for pi in permutations(range(N)):
        rho = pi[1:]+pi[:1]
        nu = permuted(rho,mu)
        eta = permuted(pi,nu)
        gx = tuple(Q**a[j]*x[j] for j in pi)
        ab = tuple(i+j for i,j in zip(a,permuted(pi,b)))
        # g=T^a pi, k=T^b rho. Test the relative character action,
        # the scalar cocycle of the product gk, and p-periodicity.
        errors.append(scaled(char(nu,gx),chi(a,eta,x)*char(eta,x)))
        errors.append(scaled(chi(ab,eta,x),chi(a,eta,x)*chi(b,nu,gx)))
        for j in range(N):
            xp = x[:j]+(p*x[j],)+x[j+1:]
            errors.append(scaled(chi(a,eta,xp),chi(a,eta,x)))
    return max(errors)


def terminal(x):
    N = len(x)
    j = N-1
    errors = []
    for i in range(j):
        # C_N[1] s_iN C_N[1]^{-1}. The inverse translates FIRST.
        a = shifted(seed(N),j,1)
        a = swapped(a,i,j)
        a = shifted(a,j,-1)
        coeff = row(x,j,1)[seed(N)]/row(values(x,a),j,1)[seed(N)]
        # V_N V_i^{-1} s_iN
        b = shifted(shifted(seed(N),j,1),i,-1)
        pred = d(N,x[j])/d(N,values(x,b)[i])
        b = swapped(b,i,j)
        assert a == b and a[i] == (j,1) and a[j] == (i,-1)
        errors.append(scaled(coeff,pred))
    return max(errors)


if __name__ == '__main__':
    print('Complex p = 0.017+0.003i, Q = 0.813, t = 1.177, 85 working digits')
    for n in (3,4):
        x = points[:n]
        errs = (montest(x),cocycle(x),terminal(x))
        assert max(errs)<mp.mpf('1e-75')
        print('  max scaled errors for commutator, character cocycle and terminal conjugation',
              *(mp.nstr(y,5) for y in errs))
    print('All checks passed.')
