"""Exact first-order obstruction to an eRS image of the rotated Cartan.

Run with Python 3 and SymPy. Compute the ordinary eRS eigenvalue correction
by interpolation of the particle operator in symmetric Laurent monomials,
then independently by the Macdonald Pieri formula. A rotated Cartan
eigenvalue would have zero mixed forward difference on every legal square.
"""

from functools import lru_cache
from itertools import combinations_with_replacement, permutations
from math import prod

from sympy import Matrix, Rational, eye, trace

Q, t = Rational(1, 2), Rational(1, 3)


def points(mu):
    return tuple(t ** (len(mu) - 1 - i) * Q**k for i, k in enumerate(mu))


def pieri(mu):
    def R(u):
        return (1 - t*u) * (1 - Q*u/t) / ((1 - u) * (1 - Q*u))

    V = points(mu)
    return sum(x * (
        (1 - t) * (prod(R(x/y) for y in V if x != y) - 1)
        + (1 - 1/t) * (prod(R(x/(Q*y)) for y in V if x != y) - 1)
    ) for x in V)


@lru_cache(None)
def orbit(mu):
    return tuple(set(permutations(mu)))


def monomial(mu, X):
    return sum(prod(x**a for x, a in zip(X, exps)) for exps in orbit(mu))


def evaluate(labels, s):
    X = tuple(Rational(p)**s for p in (1, 2, 3)[:len(labels[0])])
    values = [monomial(mu, X) for mu in labels]
    zeroth, first = [0]*len(labels), [0]*len(labels)
    for i, x in enumerate(X):
        ratios = [x/y for j, y in enumerate(X) if i != j]
        h = prod((1 - t*u)/(1 - u) for u in ratios)
        dh = h * sum((1 - t)*u + (1 - 1/t)/u for u in ratios)
        shifted = X[:i] + (Q*x,) + X[i+1:]
        for j, mu in enumerate(labels):
            f = monomial(mu, shifted)
            zeroth[j] += h * f
            # Only polynomial columns are needed. Their first variations
            # have no exponent below -1 after diagonal pole cancellation.
            if mu[-1] >= 0:
                first[j] += dh * f
    return values, zeroth, first


@lru_cache(None)
def matrices(n, degree):
    labels = [mu[::-1] for mu in combinations_with_replacement(
        range(-1, degree+n), n) if sum(mu) == degree]
    size = len(labels)
    V, M0, M1 = map(Matrix, zip(*(evaluate(labels, s)
                                 for s in range(1, size + 2))))
    inverse = V[:size, :].inv()
    D0, D1 = inverse * M0[:size, :], inverse * M1[:size, :]
    # Include one extra evaluation point outside the interpolation matrix.
    assert V*D0 == M0 and V*D1 == M1
    return labels, D0, D1


@lru_cache(None)
def correction(mu):
    assert mu[-1] >= 0
    labels, D0, D1 = matrices(len(mu), sum(mu))
    unit = eye(len(labels))
    projector = unit
    energy = sum(points(mu))
    for nu in labels:
        if nu != mu:
            other = sum(points(nu))
            projector = projector * (D0 - other*unit) / (energy - other)
    assert trace(projector) == 1 and D0*projector == energy*projector
    # The unperturbed eigenline is polynomial, validating the zeroed columns.
    assert all(projector[i, :].is_zero_matrix
               for i, nu in enumerate(labels) if nu[-1] < 0)
    answer = trace(D1*projector)
    assert answer == pieri(mu), (mu, answer, pieri(mu))
    return answer


def square(mu, expected):
    def step(i, j):
        nu = (mu[0]+i, mu[1]+j) + mu[2:]
        assert nu == tuple(sorted(nu, reverse=True))
        return correction(nu)

    mixed = step(1, 1) - step(1, 0) - step(0, 1) + step(0, 0)
    assert mixed == expected and mixed != 0
    print(f"N={len(mu)}  mu={mu}  delta_E={step(0, 0)}  mixed={mixed}")


if __name__ == "__main__":
    square((1, 0), Rational(-49, 506))
    square((2, 0), Rational(-91, 10810))
    square((2, 1, 0), Rational(-1501199, 91611300))
    print("All matrix and Pieri corrections agree. All three squares fail additivity.")
