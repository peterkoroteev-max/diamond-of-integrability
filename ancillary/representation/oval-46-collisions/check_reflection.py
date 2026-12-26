#!/usr/bin/env python3
"""Exact local tests of the collision action for ovals 4 and 6.

Run with python3 check_reflection.py (SymPy only). We set h=1 by
homogeneity and leave k=g/h indeterminate. The coordinates x_i are
logarithms of the multiplicative lifts Y_i. These are tests on ordered,
generally nonsymmetric inputs, not proofs of the identities in all ranks.

We implement the KZ derivatives on the entire regular representation
before taking the identity component. No gauge matrix is evaluated. For
a word of length m we store the numerator over Vandermonde^m, allowing
ordinary polynomial division to check cancellation at all diagonals,
including the triple intersection. All polynomial arithmetic is exact.
"""
from functools import lru_cache
from itertools import combinations, permutations
from math import factorial, prod

from sympy import QQ, bernoulli
from sympy.polys.rings import ring

R, x, y, z, k = ring("x,y,z,k", QQ)
nu = k * (k - 1)
TAYLOR = 6  # include degree six in the regular parts of both potentials


def require(condition, message):
    if not condition:
        raise AssertionError(message)


def lift(f, xs):
    """F_sigma(x) = f(x_{sigma(1)},...,x_{sigma(N)})."""
    return {p: f.compose({a: xs[j] for a, j in zip(xs, p)})
            for p in permutations(range(len(xs)))}


def swap(p, i, j):
    """Index of the coefficient selected by the left transposition."""
    return tuple(j if t == i else i if t == j else t for t in p)


class LogKZ:
    def __init__(self, xs):
        self.xs = xs
        self.id = tuple(range(len(xs)))
        self.pairs = list(combinations(self.id, 2))
        self.delta = prod(xs[i] - xs[j] for i, j in self.pairs)
        self.d_delta = [self.delta.diff(a) for a in xs]
        self.quotient = {(i, j): self.delta.exquo(xs[i] - xs[j])
                         for i, j in permutations(self.id, 2)}

    def derivatives(self, f):
        """Return Delta^m times the indicated entry of D_{i1}...D_{im}F."""
        F = lift(f, self.xs)

        @lru_cache(None)
        def num(word, p=self.id):
            if not word:
                return F[p]
            i, tail = word[0], word[1:]
            b = num(tail, p)
            return (self.delta * b.diff(self.xs[i])
                    - len(tail) * self.d_delta[i] * b
                    + k * sum(self.quotient[i, j] * num(tail, swap(p, i, j))
                              for j in self.id if i != j))
        return num

    def rational(self, r, f):
        """The matching formula for I_2 and I_3 in three particles."""
        num = self.derivatives(f)
        total = sum(num(S) for S in combinations(self.id, r))
        for i, j in self.pairs:
            remaining = tuple(t for t in self.id if t not in (i, j))
            unpaired = () if r == 2 else remaining
            total += nu * self.quotient[i, j]**2 * num(unpaired)
        return total.exquo(self.delta**r)

    def correction(self, r, f, order):
        """Insert the regular pair kernel at the chosen elliptic order."""
        num = self.derivatives(f)
        total = R.zero
        for i, j in self.pairs:
            u = self.xs[i] - self.xs[j]
            if order == 0:
                # Y_i Y_j/(Y_i-Y_j)^2 - 1/u^2 = e^u/(e^u-1)^2 - 1/u^2.
                v = -sum(u**m * int(bernoulli(m+2).p) * (m+1)
                         / (int(bernoulli(m+2).q) * factorial(m+2))
                         for m in range(0, TAYLOR+1, 2))
            else:
                # [omega] V/nu = Y_i/Y_j + Y_j/Y_i.
                v = sum(2*u**m / factorial(m) for m in range(0, TAYLOR+1, 2))
            unpaired = () if r == 2 else tuple(t for t in self.id if t not in (i, j))
            total += nu * v * num(unpaired)
        return total.exquo(self.delta**(r-2))

    def integral(self, r, f, order):
        regular = self.correction(r, f, order)
        return regular + self.rational(r, f) if order == 0 else regular


def test_two():
    kz = LogKZ((x, y))
    u, b = x-y, (x+y)/2
    for n in range(9):
        f = (1 + b**2) * u**n
        num = kz.derivatives(f)
        H = (-sum(num((i, i)) for i in kz.id)/2 + nu*f).exquo(u**2)
        # The physical exponents are k and 1-k respectively.
        a, m = (k, n) if n % 2 == 0 else (1-k, n-1)
        expected = -u**n/2
        if m:
            expected -= m*(m-1+2*a) * (1+b**2) * u**(n-2)
        require(H == expected, f"rank two, ordered power {n}")
    print("PASS rank 2: both channels, normal powers 0 through 8")


def jet(f):
    # The error starts in even degree TAYLOR+2. One unpaired derivative
    # and a second-order rational integral, or one third-order integral,
    # can lower that degree by at most three. Ignore the degree of k.
    return R.from_dict({p: a for p, a in f.items() if sum(p[:3]) <= TAYLOR-2})


def test_three():
    kz = LogKZ((x, y, z))
    f = 1 + x - 3*y*z + x**3*y + x*y**2*z**2 + x**4*y**2*z
    num = kz.derivatives(f)
    for p in permutations(kz.id):
        for word in permutations(kz.id):
            require(num(word, p) == num(kz.id, p), "KZ flatness")
    print("PASS rank 3: all orders of the three derivatives on all six lifts")

    for b in (x**4*y**2*z, f):
        a2, a3 = (kz.rational(r, b) for r in (2, 3))
        require(a2 and a3, "trivial rational integral test")
        left, right = kz.rational(2, a3), kz.rational(3, a2)
        require(left and left == right, "rational commutator")
        for r, value in ((2, a2), (3, a3)):
            for p, bp in lift(b, kz.xs).items():
                require(kz.rational(r, bp) == lift(value, kz.xs)[p],
                        "right-permutation covariance")
    print("PASS rank 3: exact rational I2, I3, commutator and permutation covariance")

    A = lambda b, j: kz.integral(2, b, j)
    B = lambda b, j: kz.integral(3, b, j)
    require(not jet(A(B(f, 0), 0) - B(A(f, 0), 0)), "trigonometric commutator")
    first = jet(A(B(f, 0), 1) - B(A(f, 1), 0))
    second = jet(A(B(f, 1), 0) - B(A(f, 0), 1))
    require(first and first == -second, "elliptic commutator")
    print(f"PASS rank 3: [I2,I3] at omega^0 and omega^1 through log degree {TAYLOR-2}")
    print("PASS exact division by Vandermonde powers throughout (symbolic k)")


if __name__ == "__main__":
    test_two()
    test_three()
