"""Exact checks of the tautological kernel on finite affine Springer stages.

Run python3 check_springer_interpolation.py with the Python standard library.
We construct the interpolation polynomials by reverse tableaux and compare
the resulting binomial kernel with monic Macdonald branching. Both the
constant term and the first elliptic coefficient are tested at Q=2, t=3.
The full formal gauge is invertible, so nondegeneracy reduces to order zero.
"""
from fractions import Fraction
from functools import lru_cache
from itertools import combinations_with_replacement, product
from math import prod


Q, t = Fraction(2), Fraction(3)
cache = lru_cache(None)


def box(n, width):
    return sorted((v[::-1] for v in combinations_with_replacement(
        range(width + 1), n)), key=lambda v: (sum(v), v))


def translate(shape, k):
    return tuple(a + k for a in shape)


@cache
def roots(mu):
    return tuple(t**(len(mu) - 1 - i) * Q**a for i, a in enumerate(mu))


@cache
def interlacings(top):
    return tuple(product(*(range(b, a + 1) for a, b in zip(top, top[1:]))))


def hook(shape, i, j):
    # Rows and columns start at zero.
    arm = shape[i] - 1 - j
    leg = sum(k > j for k in shape[i + 1:])
    return (1 - Q**arm * t**(leg + 1)) / (1 - Q**(arm + 1) * t**leg)


@cache
def strip(top, bottom):
    # Macdonald VI (7.11'): hook ratio on rows meeting the horizontal
    # strip, excluding columns meeting it. The skew boxes are listed too.
    skew = tuple((i, j) for i, (a, b) in enumerate(zip(top, bottom + (0,)))
                 for j in range(b, a))
    rows, cols = {i for i, _ in skew}, {j for _, j in skew}
    psi = prod(hook(bottom, i, j) / hook(top, i, j)
               for i in rows for j in range((bottom + (0,))[i]) if j not in cols)
    return psi, skew


@cache
def interpolation(shape, x):
    # Reverse tableaux, in coordinates X_i=t^(N-i) Q^lambda_i.
    if not shape:
        return Fraction(1)
    value = 0
    for row in interlacings(shape):
        psi, skew = strip(shape, row)
        factors = prod(x[0] - Q**j * t**(len(shape) - 1 - i) for i, j in skew)
        value += psi * factors * interpolation(row, x[1:])
    return value


@cache
def f(a, b):
    # The independent finite-product normalization of the ordinary
    # branching rule used in the Laumon calculation.
    assert b >= 0
    return prod((1 - t**a * Q**k) / (1 - t**(a + 1) * Q**(k - 1))
                for k in range(1, b + 1))


@cache
def branch(top, row):
    return prod(Fraction(f(j-i, row[i]-row[j]) * f(j-i, top[i]-top[j+1]),
                         f(j-i, top[i]-row[j]) * f(j-i, row[i]-top[j+1]))
                for i in range(len(row)) for j in range(i, len(row)))


@cache
def macdonald(mu, x):
    # This recursion also accepts negative signatures.
    if len(mu) == 1:
        return x[0]**mu[0]
    return sum(branch(mu, row) * x[0]**(sum(mu) - sum(row))
               * macdonald(row, x[1:]) for row in interlacings(mu))


@cache
def log_gauge(x):
    # [omega] log G(X).
    return ((1 - t) * (1 + Q/t) / (2 * (Q - 1))
            * sum(a/b for i, a in enumerate(x) for j, b in enumerate(x) if i != j))


@cache
def orbital(mu):
    # Coefficients of g_mu(omega)/J_mu from the finite orbit, computed
    # without G. h is [omega] log(h_+(s;omega)/h_+(s;0)).
    def h(s):
        return (1 - t)*s + (1 - 1/t)/s

    constant = t**(-sum(i * a for i, a in enumerate(mu)))
    linear = 0
    for i, a in enumerate(mu):
        for j in range(i + 1, len(mu)):
            for k in range(a - mu[j]):
                s = t**(j - i) * Q**k
                constant *= (1 - s) / (1 - t*s)
                linear += (h(1/(Q*s)) - h(s))/2
    return constant, constant * linear


def determinant(matrix):
    # Rational elimination. The factorization predicts nonzero leading
    # principal minors in the chosen order, so pivoting should be unnecessary.
    m = [row[:] for row in matrix]
    result = 1
    for i, pivot in enumerate(m):
        assert pivot[i]
        result *= pivot[i]
        for row in m[i+1:]:
            multiplier = row[i] / pivot[i]
            for j in range(i+1, len(m)):
                row[j] -= multiplier * pivot[j]
    return result


def run(n, width):
    labels = box(n, width)
    base = roots((0,) * n)
    table = {u: {k: interpolation(k, roots(u)) for k in labels} for u in labels}
    for u in labels:
        for k in labels:
            if any(a > b for a, b in zip(k, u)):
                assert table[u][k] == 0, (u, k)
        assert table[u][u] != 0
    principal = {u: macdonald(u, base) for u in labels}
    norms = {u: table[u][u] * principal[u] for u in labels}
    entries = 0
    # The two lower bounds may differ. The last test also varies the widths.
    for a, b, right_width in [(0, 0, width), (1, 1, width), (1, 2, width-1)]:
        right = box(n, right_width)
        matrix = []
        for u in labels:
            mu = translate(u, -a)
            row = []
            const, linear = orbital(mu)
            for v in right:
                nu = translate(v, -b)
                shift = Q**(-n*a*b) * (prod(roots(mu))/prod(base))**(-b)
                shift *= (prod(roots(nu))/prod(base))**(-a)
                value = shift * sum(table[u][k] * table[v][k] / norms[k] for k in right)
                first = value * (log_gauge(base) - log_gauge(roots(mu)) - log_gauge(roots(nu)))
                p = macdonald(mu, roots(nu))
                assert value == p / macdonald(mu, base) == p * const, (mu, nu)
                assert first == p * (linear - const * log_gauge(roots(nu))), (mu, nu)
                assert value == macdonald(nu, roots(mu)) / macdonald(nu, base), (mu, nu)
                row.append(value)
                entries += 1
            matrix.append(row)
        if right_width == width:
            predicted = prod(table[u][u]/principal[u] for u in labels)
            predicted *= Q**(n*a*b*len(labels) - (a+b)*sum(map(sum, labels)))
            assert determinant(matrix) == predicted != 0
    print(f"N={n}  width={width}  size={len(labels)}  kernel pairs={entries}  "
          "determinants=2  exact")


if __name__ == "__main__":
    for rank, bound in [(2, 5), (3, 4), (4, 3), (5, 3)]:
        run(rank, bound)
