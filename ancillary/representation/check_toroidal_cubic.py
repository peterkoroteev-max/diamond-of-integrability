"""Numerical checks of the six-pole cubic for the summed elliptic currents.

Run python3 check_toroidal_cubic.py with mpmath. The formulas are evaluated
on the multiplicative cover. The ordered word has labels u,v,w from left to
right, so w is the label at the first step of a path. In a single matrix
entry all paths have the same auxiliary translation. We sum its scalar
coefficients using the original one-box weights, independently of the
shuffle factors. We check both raising and reflected lowering currents.
"""
from collections import Counter, defaultdict
from functools import lru_cache
from itertools import permutations, product

from mpmath import mp


mp.dps = 90
omega, Q, t = map(mp.mpf, ("0.003", "0.61", "0.83"))
s = t/Q
q = (Q, 1/t, s)
probes = tuple(map(mp.mpf, ("0.34", "0.44", "0.51", "1.12", "1.27")))
P = probes + (s/mp.fprod(probes),)
indices = tuple(product(range(6), repeat=3))
cache = lru_cache(None)
worst = defaultdict(lambda: mp.zero)


def verify(name, value, target, scale=None):
    if scale is None:
        scale = max(1, abs(value), abs(target))
    error = abs(value-target)/scale
    assert mp.isfinite(error) and error < mp.mpf("1e-60"), (name, error)
    worst[name] = max(worst[name], error)


@cache
def theta(u):
    return mp.qp(u, omega)*mp.qp(omega/u, omega)


@cache
def wp(u):
    # Weierstrass function up to scaling and a constant. Pair the two tails.
    def term(x):
        return x/(1-x)**2
    return term(u)+mp.fsum(term(omega**j*u)+term(omega**j/u)
                           for j in range(1, 43))


def zeta(u):
    return mp.fprod(theta(v*u) for v in q)/theta(u)**3


def numerator(u, v, w, params=q):
    return ((u*v)**3 * theta(u*w/v**2) * theta(u*v*w)**2
            * mp.fprod(theta(h*w/u) for h in params))


def denominator(u, v, w):
    return mp.fprod(theta(x/p) for x in (u, v, w) for p in P)


def kernel(u, v, w):
    return numerator(u, v, w)/denominator(u, v, w)


def coefficients(shift, mass):
    points = probes + (mass/mp.fprod(probes),)
    params = (shift, 1/(mass*shift), mass)
    # The factor theta(mass) in the denominator makes the residue
    # interpolation literal. It cancels from the homogeneous cubic.
    d = [theta(mass/p)/(theta(mass)*theta(1/p)
         * mp.fprod(theta(p/r) for r in points if r != p)) for p in points]
    return {(i,j,k): numerator(points[i], points[j], points[k], params)
            * d[i]*d[j]*d[k] for i,j,k in indices}


A = coefficients(Q, s)


@cache
def b(y):
    return theta(t*y)/theta(Q*y)


@cache
def probe_values(x):
    return tuple(b(x/(Q*p))/b(1/(Q*p)) for p in P)


@cache
def contract(left, middle, right):
    terms = [A[i,j,k]*left[i]*middle[j]*right[k] for i,j,k in indices]
    return mp.fsum(terms), mp.fsum(abs(v) for v in terms)


def test_functions():
    for triple in (("0.65", "0.70", "0.99"), ("1.53", "0.86", "0.74"),
                   ("0.48", "1.24", "0.98")):
        x, y, z = map(mp.mpf, triple)
        a, d, c = x/y, y/z, z/x
        terms = [(wp(l)-wp(m))*zeta(1/h)
                 for l,m,h in ((a,d,c), (d,c,a), (c,a,d))]
        verify("collinearity", mp.fsum(terms), 0, mp.fsum(map(abs, terms)))
        for u,v,w in permutations((x,y,z)):
            interp, _ = contract(probe_values(u), probe_values(v), probe_values(w))
            verify("residues", interp, kernel(u,v,w))
            verify("particle period", kernel(omega*u,v,w)*s, kernel(u,v,w))
        terms = [kernel(u,v,w)*zeta(u/v)*zeta(u/w)*zeta(v/w)
                 for u,v,w in ((x,y,z), (y,z,x), (z,x,y))]
        verify("cyclic shuffle", mp.fsum(terms), 0, mp.fsum(map(abs, terms)))

    # The ordered wheel has ratios x/y=Q, y/z=1/t, z/x=s.
    y = mp.mpf("0.91")
    x, z = Q*y, t*y
    for h in q:
        verify("wheel zeros", zeta(1/h), 0)
        assert abs(zeta(h)) > mp.mpf("1e-10")
    value = kernel(x,y,z)
    assert abs(value) > mp.mpf("1e-10")
    verify("wheel interpolation", contract(*map(probe_values, (x,y,z)))[0], value)
    print("Nonzero ordered wheel coefficient =", mp.nstr(value, 10))

    # All 216 coefficients have the same parameter multiplier.
    pivot = max(A, key=lambda k: abs(A[k]))
    for shift, mass in ((omega*Q,s), (Q,omega*s)):
        other = coefficients(shift, mass)
        for key in indices:
            verify("projective periods", A[key]/A[pivot], other[key]/other[pivot])


@cache
def R(u):
    return theta(t*u)*theta(Q*u/t)/(theta(u)*theta(Q*u))


ell = theta(t)*theta(Q/t)/theta(Q)


@cache
def lower_probes(n, v):
    # Reflected argument z'=1/(z t^N). The omitted common reflection
    # factor ell^(1-N) times the auxiliary translation is independent of z.
    values = []
    for p in P:
        z = 1/(Q*p)
        zp = 1/(z*t**n)
        values.append(s/(b(z)*b(zp)) * b(zp)/b(zp*v/Q))
    return tuple(values)


@cache
def edges(mu, sign):
    n = len(mu)
    V = tuple(t**(n-1-i)*Q**a for i,a in enumerate(mu))
    result = []
    for i,v in enumerate(V):
        nu = tuple(a+sign*(j == i) for j,a in enumerate(mu))
        if any(a < b0 for a,b0 in zip(nu,nu[1:])):
            continue
        if sign == 1:
            weight = ell**(1-n)*mp.fprod(R(v/z) for z in V[:i])
            values = probe_values(v)
            power = -mu[i]
        else:
            weight = mp.fprod(R(z/v) for z in V[i+1:])
            values = lower_probes(n,v)
            power = mu[i]-1
        result.append((nu, weight, values, power))
    return result


def kinetic(mu):
    return sum(a*(a-1)//2 for a in mu)


def test_paths(n):
    counts = Counter()
    inputs = ((0,)*n, tuple(2-i//2 for i in range(n)),
              tuple(n-2*i for i in range(n)))
    for sign in (1,-1):
        for mu in inputs:
            outputs = defaultdict(list)
            for m1, a, right, j in edges(mu,sign):
                for m2, b0, middle, k in edges(m1,sign):
                    for nu, c, left, l in edges(m2,sign):
                        assert j+k+l == kinetic(mu)-kinetic(nu)
                        value, size = contract(left,middle,right)
                        outputs[nu].append((a*b0*c*value, abs(a*b0*c)*size))
            for nu, terms in outputs.items():
                kind = tuple(sorted((abs(a-b0) for a,b0 in zip(mu,nu)
                                     if a != b0), reverse=True))
                counts[kind] += 1
                value = mp.fsum(a for a,_ in terms)
                scale = mp.fsum(s0 for _,s0 in terms)
                assert scale > 0
                verify("upper cubic" if sign == 1 else "lower cubic", value, 0, scale)
    assert counts[(3,)] and counts[(2,1)] and (n == 2 or counts[(1,1,1)])
    print(f"N={n}  matrix entries by total step pattern {dict(counts)}")


if __name__ == "__main__":
    test_functions()
    for rank in range(2,6):
        test_paths(rank)
    print("Maximum normalized errors")
    for key in sorted(worst):
        print(f"  {key:<24} {mp.nstr(worst[key], 5)}")
