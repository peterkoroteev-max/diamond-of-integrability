"""Recover the sheets, the KS shift graphs and the twisted products.
Run with Python 3 and mpmath. No data files or cached theta values are needed.
N=3 through omega^2, N=4 through omega^1. The position parameter stays complex.
"""
from functools import lru_cache
from itertools import permutations, product
from mpmath import mp

mp.dps = 160
cache = lru_cache(None)
p = mp.mpc("0.017", "0.003")
t, Q = mp.mpf("1.177"), mp.mpf("0.813")
a, b = mp.mpf("1.03"), mp.mpf("1.67")
xx = tuple(mp.mpc(u, v) for u, v in
           [(".71", ".26"), ("1.24", "-.28"), ("1.89", ".11"), ("-.7", ".53")])


@cache
def theta(x):
    ans, pk = 1-x, p
    while abs(pk) * max(abs(x), 1/abs(x)) > mp.eps/20:
        ans *= (1-pk*x)*(1-pk/x)
        pk *= p
    return ans


@cache
def g(x):
    return theta(x/(Q*a))*theta(x*Q/b)/(theta(x/a)*theta(x/b))


def fit(fn):
    """Recover a rational function of X of bidegree at most (2,2)."""
    A, B = [], []
    for q in (".34", ".51", "1.21", "1.48", "2.13"):
        u = mp.mpf(q)
        v, h = g(u), fn(g(Q*u), g(u/Q))
        A.append([1, v, v*v, -h*v, -h*v*v])
        B.append(h)
    a0, a1, a2, d1, d2 = mp.lu_solve(A, B)
    return lambda v: (a0+v*(a1+a2*v))/(1+v*(d1+d2*v))


trace = fit(lambda u, v: u+v)
norm = fit(lambda u, v: u*v)


def test(N, K):
    x = xx[:N]
    E = [tuple(int(j == i) for j in range(N)) for i in range(N)]
    zero = (0,)*N
    errors = {}

    def compare(label, left, right):
        err = abs(left-right)/(1+abs(right))
        errors[label] = max(errors.get(label, 0), err)
        if not err < mp.mpf("1e-70"):
            raise ArithmeticError((label, mp.nstr(err, 8)))

    # From the determinant conjugation, G=sum_j g(Q*x_j) is given. From
    # that single scalar recover each ordered forward coordinate by
    # interpolation on the sheet orbit, without choosing square root signs.
    X = tuple(map(g, x))
    G = mp.fsum(g(Q*u) for u in x)
    pairs = []
    for u, v in zip(x, X):
        compare("sheet involution", g(a*b/u), v)
        compare("forward and backward", g(Q*a*b/u), g(u/Q))
        mid = trace(v)/2
        rad = mp.sqrt(mid*mid-norm(v))
        pairs.append((mid+rad, mid-rad))
    roots = list(product(*pairs))
    sums = list(map(mp.fsum, roots))
    assert len(set(sums)) == 2**N
    def recover(z):
        L = [mp.fprod((z-y)/(s-y) for j, y in enumerate(sums) if j != k)
             for k, s in enumerate(sums)]
        return tuple(mp.fsum(l*row[i] for l, row in zip(L, roots))
                     for i in range(N))
    forward = recover(G)
    for i, u in enumerate(x):
        compare("primitive element", forward[i], g(Q*u))
    for y in product(*[(u, a*b/u) for u in x]):
        row = recover(mp.fsum(g(Q*u) for u in y))
        for i, u in enumerate(y):
            compare("primitive element", row[i], g(Q*u))

    @cache
    def oriented(i, j):
        if j == 0:
            return X[i]
        if j == 1:
            return forward[i]
        if j < 0:
            return trace(oriented(i, j+1))-oriented(i, j+2)
        return trace(oriented(i, j-1))-oriented(i, j-2)

    def add(u, v):
        return tuple(i+j for i, j in zip(u, v))

    @cache
    def point(l):
        return tuple(u*Q**k for u, k in zip(x, l))

    @cache
    def delta(y):
        return mp.fprod(y[j]*theta(y[i]/y[j]) for i in range(N)
                        for j in range(i+1, N))

    @cache
    def d(l, n):
        y = point(l)
        return delta(tuple(u*t**j for u, j in zip(y, n)))/delta(y)

    # At these truncations D_0 and D_1 require only {-1,0,1,2} per slot.
    support = {(r, k): [] for r in (0, 1) for k in range(K+1)}
    for n in product(range(-1, 3), repeat=N):
        key = sum(n), sum(i*(i-1)//2 for i in n)
        if key in support:
            support[key].append(n)

    @cache
    def graphs(l, k):
        # Independent coefficient propagation for comparison with moments.
        out = {n: d(l, n) for n in support[1, k]}
        for h in range(1, k+1):
            for n in support[0, h]:
                for m, c in graphs(add(l, n), k-h).items():
                    key = add(n, m)
                    out[key] = out.get(key, 0)-d(l, n)*c
        return out

    @cache
    def wave(l):
        y = point(l)
        return 1+sum(y)**2+1/mp.fprod(y)

    @cache
    def f(l):
        return mp.fsum(g(u) for u in point(l))

    @cache
    def act(l, k, j):
        # [omega^k] H_1(f^j psi)(Q^l x) by the left-normalized pencil.
        ans = mp.fsum(d(l, n)*f(add(l, n))**j*wave(add(l, n))
                      for n in support[1, k])
        return ans-mp.fsum(d(l, n)*act(add(l, n), k-h, j)
                            for h in range(1, k+1) for n in support[0, h])

    shifts = sorted({l for k in range(K+1) for l in graphs(zero, k)})
    nodes = {l: mp.fsum(oriented(i, j) for i, j in enumerate(l)) for l in shifts}
    for l in shifts:
        compare("shifted nodes", nodes[l], f(l))
    assert len(set(nodes.values())) == len(shifts)
    moments = [[act(zero, k, j) for j in range(len(shifts))]
               for k in range(K+1)]
    extracted = {}
    for l in shifts:
        # Coefficients of the Lagrange polynomial, in ascending order.
        coeff = [mp.mpf(1)]
        for m in shifts:
            if m == l:
                continue
            coeff = [(a-nodes[m]*b)/(nodes[l]-nodes[m])
                     for a, b in zip([0]+coeff, coeff+[0])]
        for k, data in enumerate(moments):
            val = mp.fsum(c*d for c, d in zip(coeff, data))/wave(l)
            compare("graph extraction", val, graphs(zero, k).get(l, 0))
            extracted[k, l] = val

    @cache
    def phi(u):
        return theta(t*u)/theta(u)

    def A(i, l):
        y = point(l)
        return mp.fprod(phi(y[i]/y[j]) for j in range(N) if j != i)

    @cache
    def c(i, j, l):
        return A(i, l)*A(j, add(l, E[i]))/(A(j, l)*A(i, add(l, E[j])))

    for i in range(N):
        compare("unit shift", extracted[0, E[i]], A(i, zero))
    for i, j in permutations(range(N), 2):
        z = x[i]/x[j]
        compare("pair factor", c(i, j, zero),
                phi(z)*phi(1/(Q*z))/(phi(1/z)*phi(z/Q)))
    for i, j, k in permutations(range(N), 3):
        compare("three-shift cocycle", c(i, j, zero)*c(i, k, E[j])*c(j, k, zero),
                c(j, k, E[i])*c(i, k, zero)*c(i, j, E[k]))
    print(f"N={N}, {2**N} sheets, {len(shifts)} candidate shifts through omega^{K}")
    for label, err in errors.items():
        print(f"  {label:<25} max scaled discrepancy {mp.nstr(err, 6)}")


if __name__ == "__main__":
    print("p=0.017+0.003i, Q=0.813, t=1.177, 160 decimal digits")
    test(3, 2)
    test(4, 1)
    print("PASS")
