"""Unnormalized interpolation on the exact collision lifts, with p nonzero.

Run python3 check_wall.py with mpmath installed.  We work at omega=0.
Both shifts are tested by applying the spherical operators to a symmetric
test function times powers of sum g(x_j).  The two colliding positions and
the triple collisions are evaluated by limits from two directions.
"""

from functools import lru_cache
from itertools import combinations
from mpmath import mp

mp.dps = 150
cache = lru_cache(None)
p = mp.mpc('0.017', '0.003')
Q, t = mp.mpf('0.813'), mp.mpf('1.177')
a, b = mp.mpf('1.03'), mp.mpf('1.67')
z, y, w = [mp.mpc(u, v) for u, v in
           [('.71', '.26'), ('1.24', '-.28'), ('1.89', '.11')]]
# Jacobi triple product with its scalar factor omitted.
# The logarithmic derivative at 1 is -prod_{k>=1}(1-p^k)^2.
pk = tuple(p**k for k in range(1, 102))
dtheta = -mp.fprod((1-q)**2 for q in pk)


@cache
def theta(u):
    return (1-u)*mp.fprod((1-q*u)*(1-q/u) for q in pk)


@cache
def g(u):
    return theta(u/(Q*a))*theta(Q*u/b)/(theta(u/a)*theta(u/b))


@cache
def log_g_derivative(u):
    # u g'(u), from derivatives of the theta factors.
    def dlog(v):
        return -v/(1-v)+mp.fsum(q/(v-q)-q*v/(1-q*v) for q in pk)
    return g(u)*(dlog(u/(Q*a))+dlog(Q*u/b)-dlog(u/a)-dlog(u/b))


def move(x, i, factor):
    return x[:i]+(factor*x[i],)+x[i+1:]


def probe(x):
    return 1+mp.fsum(x)**2+mp.fprod(x)**(-1)


def delta(x):
    return mp.fprod(v*theta(u/v) for u, v in combinations(x, 2))


def coeff(x, i, s):
    # H_1 or H_{N-1} H_N^{-1}, evaluated using the monic Delta.
    if s == 1:
        return delta(move(x, i, t))/delta(x)
    comp = tuple(u if i == j else t*u for j, u in enumerate(x))
    return delta(comp)/(delta(x)*t**(len(x)*(len(x)-1)//2))


def expected(x, i, s):
    # Analytically remove each simple pole before specializing.
    u = x[i]
    def pair(v):
        if u == v:
            return theta(t**s)*(log_g_derivative(Q**s*u)-log_g_derivative(u))/dtheta
        return theta(t**s*u/v)/theta(u/v)*(g(Q**s*u)-g(u)-g(Q**s*v)+g(v))
    return mp.fprod(pair(v) for j, v in enumerate(x) if j != i)


def interpolate(x, s):
    n = len(x)
    nodes = []
    weights = []
    for i in range(n):
        xi = move(x, i, Q**s)
        nodes.append(mp.fsum(g(u) for u in xi))
        weights.append(coeff(x, i, s)*probe(xi))
    moments = [mp.fsum(c*v**k for c, v in zip(weights, nodes)) for k in range(n)]
    for i in range(n):
        poly = [mp.mpf(1)]
        for j, v in enumerate(nodes):
            if i != j:
                poly = [l-v*r for l, r in zip([0]+poly, poly+[0])]
        yield mp.fsum(c*m for c, m in zip(poly, moments))


def err(a, b):
    return abs(a-b)/(1+abs(a)+abs(b))


def test(name, x):
    n = len(x)
    confluent = len(set(x)) < n
    directions = [(1, -2, 3, 6), (-2, -1, 4, 7)] if confluent else [(0,)*n]
    worst = [0, 0]
    min_unit = mp.inf
    for direction in directions:
        xx = tuple(u*mp.exp(k*mp.mpf('1e-35')) for u, k in zip(x, direction))
        for j, s in enumerate((1, -1)):
            for i, r in enumerate(interpolate(xx, s)):
                unit = expected(x, i, s)
                min_unit = min(min_unit, abs(unit))
                target = unit*probe(move(x, i, Q**s))
                worst[j] = max(worst[j], err(target, r))
    assert min_unit > mp.mpf('1e-18'), name
    assert max(worst) < mp.mpf('1e-29' if confluent else '1e-120'), (name, worst)
    print(f'{n}  {name:<21} {mp.nstr(worst[0], 6):>13}  {mp.nstr(worst[1], 6):>13}  {mp.nstr(min_unit, 6):>12}')


if __name__ == '__main__':
    print('p=0.017+0.003i, Q=0.813, t=1.177. 150 digits. omega=0.')
    print('Ordinary coincidences: two approach directions at step 1e-35.')
    print('N  exact limiting tuple      error +        error -      min |unit|')
    for n in (2, 3, 4):
        tail = (y, w)[:n-2]
        test('z,z', (z, z)+tail)
        test('Q z,z', (Q*z, z)+tail)
        test('Q^-2 z,z', (Q**(-2)*z, z)+tail)
        if n >= 3:
            test('z,z,z', (z, z, z)+tail[1:])
            test('Q z,z,z', (Q*z, z, z)+tail[1:])
            test('Q z,z,Q^-1 z', (Q*z, z, z/Q)+tail[1:])
    # The extra sheet of X_1=X_2 is generically distinct from a collision.
    other = a*b/z
    assert err(g(z), g(other)) < mp.mpf('1e-130')
    gap = abs(g(Q*z)-g(Q*other))
    assert gap > mp.mpf('1e-6')
    print('Second sheet x_1 x_2=ab. Forward-coordinate gap', mp.nstr(gap,12))
    print('PASS')
