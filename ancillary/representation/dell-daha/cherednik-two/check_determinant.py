"""Numerical coefficient checks for ordinary difference-reflection products.

Run with Python 3 and mpmath. An argument is a tuple of pairs (a,b)
representing Q**b x_a. Keeping these pairs exact distinguishes the two
permutations on arbitrary functions. Sorting the pairs is the sole step
that restricts a product to symmetric functions.
"""
from collections import defaultdict
from functools import lru_cache
from itertools import product
from math import prod
from mpmath import mp

mp.dps = 66
Q, t = map(mp.mpf, ("0.787", "1.219"))
base = tuple(map(mp.mpf, ("0.681", "1.127", "1.803")))
modes = range(-2, 3)


@lru_cache(None)
def theta(z, p):
    if p == 0:
        return 1 - z
    return mp.qp(z, p) * mp.qp(p / z, p)


def point(rank):
    return tuple((j, 0) for j in range(rank))


def values(arg):
    return tuple(base[j] * Q**b for j, b in arg)


def swap(arg, i=0, j=1):
    a = list(arg)
    a[i], a[j] = a[j], a[i]
    return tuple(a)


def shift(arg, i, n):
    return tuple((j, b + n * (r == i)) for r, (j, b) in enumerate(arg))


def chain(arg, *steps):
    terms = {arg: mp.one}
    for step in steps:
        out = defaultdict(lambda: mp.zero)
        for a, w in terms.items():
            for b, coeff in step(a).items():
                out[b] += w * coeff
        terms = out
    return terms


def error(lhs, rhs):
    return max(abs(lhs.get(a, 0) - rhs.get(a, 0)) / (1 + abs(rhs.get(a, 0)))
               for a in set(lhs) | set(rhs))


def check(label, residual):
    print(f"{label:<47} {mp.nstr(residual, 5)}")
    assert residual < mp.mpf("1e-50"), (label, residual)


def vandermonde(xs, p):
    return prod(y * theta(x / y, p) for i, x in enumerate(xs) for y in xs[i+1:])


def symmetric_modes(rank, p, kappa, word):
    """Compare every permuted mode orbit, hence every common theta weight."""
    start = point(rank)
    xs = values(start)
    actual, expected = defaultdict(dict), defaultdict(dict)
    for ns in product(modes, repeat=rank):
        orbit = tuple(sorted(ns))
        for a, w in word(start, ns).items():
            b = tuple(sorted(a))
            actual[orbit][b] = actual[orbit].get(b, 0) + w
        ys = tuple(x * t**n for x, n in zip(xs, ns))
        frame = theta(kappa * prod(ys), p) / theta(kappa * prod(xs), p)
        expected[orbit][tuple(enumerate(ns))] = (
            frame * vandermonde(ys, p) / vandermonde(xs, p))
    return max(error(actual[k], expected[k]) for k in expected)


def two_particle(p, kappa):
    start = point(2)
    X = prod(values(start))

    def G(x):
        return theta(-kappa * x*x, p*p)

    def v(x):
        return x * theta(-kappa * p * x*x, p*p) / G(x)

    def U(i, n):
        def step(arg):
            x = values(arg)[i]
            return {shift(arg, i, n): G(t**n * x) / G(x)}
        return step

    def gate(n, kind):
        def step(arg):
            x, y = values(arg)
            if kind in ("L", "Linv"):
                x, y = x * Q**(-n), y * Q**(-n)
            a = (v(t**n*x) - v(y)) / (v(x) - v(y))
            b = (v(y) - v(t**n*y)) / (v(x) - v(y))
            r = a + b
            if kind in ("Rinv", "Linv"):
                # The inverse uses the adjugate of the two-point matrix.
                a, b = (v(x) - v(t**n*y)) / (v(x) - v(y)), -b
            if kind in ("Rinv", "L"):
                a, b = a/r, b/r
            return {arg: a, swap(arg): b}
        return step

    def C1(n):
        return gate(n, "R"), U(0, n)

    def C2(n):
        return U(1, n), gate(n, "Linv")

    def word(arg, ns):
        return chain(arg, *C1(ns[0]), *C2(ns[1]))

    inverse_errors, central_errors, boundary_errors = [], [], []
    for n in modes:
        for direction in ("R", "L"):
            a, b = gate(n, direction), gate(n, direction + "inv")
            for arg in (start, swap(start)):
                for pair in ((a, b), (b, a)):
                    inverse_errors.append(error(chain(arg, *pair), {arg: 1}))
        c = t**n * theta(kappa * X * t**(2*n), p) / theta(kappa * X, p)
        target = {((0, n), (1, n)): c}
        central_errors.append(error(word(start, (n, n)), target))

        if p == 0:
            # GZ equations (1.6)-(1.7) with t_GZ = 1/t and z_GZ = t z.
            def gz_R(arg, exponent):
                x, y = values(arg)
                u = t**(-exponent)
                return {arg: (x - u*y)/(x-y), swap(arg): (u-1)*y/(x-y)}

            a = chain(start, lambda arg: gz_R(arg, n), U(0, n))
            b = chain(start, U(1, n), lambda arg: gz_R(arg, -n))
            boundary_errors.append(error(chain(start, *C1(n)),
                                         {arg: t**n * w for arg, w in a.items()}))
            boundary_errors.append(error(chain(start, *C2(n)), b))
    check("N=2  R and L two-sided inverses", max(inverse_errors))
    check("N=2  C1[n] C2[n] before restriction", max(central_errors))
    check("N=2  25 modes on symmetric inputs",
          symmetric_modes(2, p, kappa, word))
    if boundary_errors:
        check("N=2  individual GZ factors", max(boundary_errors))


def three_particle(p, kappa):
    anchors = tuple(map(mp.mpf, ("3.14", "4.91")))
    kappas = [kappa, kappa * anchors[0], kappa * prod(anchors)]

    def th(u):
        return theta(u, p)

    def h(i, u):
        return prod(th(u/a) for a in anchors[:i]) if p != 0 else 1

    def leading(i, n):
        def step(arg):
            xs = values(arg)
            x, X, T = xs[i], prod(xs[i:]), t**n
            d = h(i, T*x)/h(i, x) * th(kappas[i]*X*T)/th(kappas[i]*X)
            return {arg: d}
        return step

    def reflection(i, k, n):
        def step(arg):
            xs = values(arg)
            x, z, X, T = xs[i], xs[k], prod(xs[i:]), t**n
            A = kappas[i] * X * T**(k-i)

            def f(u):
                return h(i+1, u) / (h(i, T*u) * th(kappas[i+1]*X/u))

            alpha = th(T*x/z)/th(x/z)
            beta = -th(T) * th(A*z/x) / (th(x/z) * th(A)) * f(x)/f(z)
            return {arg: alpha, swap(arg, i, k): beta}
        return step

    def word(arg, ns):
        steps = []
        for i, n in enumerate(ns):
            steps.append(leading(i, n))
            steps.extend(reflection(i, k, n) for k in range(i+1, len(ns)))
            steps.append(lambda a, i=i, n=n: {shift(a, i, n): 1})
        return chain(arg, *steps)

    check("N=3  125 modes on symmetric inputs",
          symmetric_modes(3, p, kappa, word))


def exchanges(p):
    start = point(3)
    a = mp.mpf("0.381")
    ordinary, resonant, inverse = [], [], []

    def th(z):
        return theta(z, p)

    def R(i, j, spectral, T):
        def step(arg):
            xs = values(arg)
            u = xs[i] / xs[j]
            alpha = th(T*u) / th(u)
            beta = -th(T)*th(spectral*u)/(th(spectral)*th(u))
            return {arg: alpha, swap(arg, i, j): beta}
        return step

    for n in modes:
        if n == 0:
            continue
        T = t**n
        for b, group in ((mp.mpf("0.761"), ordinary), (1/T, resonant)):
            word = (R(0, 1, a, T), R(0, 2, a*b, T), R(1, 2, b, T))
            group.append(error(chain(start, *word), chain(start, *reversed(word))))
        scalar = th(T*a)*th(T/a)/(th(a)*th(1/a))
        inverse.append(error(chain(start, R(0, 1, a, T), R(1, 0, 1/a, T)),
                             {start: scalar}))
    check("N=3  bare reflection unitarity", max(inverse))
    check("N=3  generic Yang-Baxter equation", max(ordinary))
    check("N=3  spectator specialization", max(resonant))


if __name__ == "__main__":
    for position_p, auxiliary in ((mp.mpf("0.037"), mp.mpf("0.173")), (mp.zero, mp.zero)):
        print(f"p = {position_p}, kappa = {auxiliary}")
        two_particle(position_p, auxiliary)
        three_particle(position_p, auxiliary)
        exchanges(position_p)
