#!/usr/bin/env python3
"""Exact ordered-minor checks in two and three particles.

Run "python3 check_minors.py" with Python 3 and SymPy installed.
Optional arguments --degree 8 and --seed 23 change the order and row data.

Each row is a different tensor factor of (Q^2)^{tensor N}.  A column
indexed by k has independent random integral 2 by 2 entries in the rows.
Distinct rows commute, while entries of each row need not commute.

We test each proposed minor against the signed complementary column
determinant.  Independently, we weight the classical Vandermonde by
    exp(-sum_m p^m P_m(Z) P_{-m}(Z) / (m (1-p^m))) / prod_m (1-p^m).
Only after computing the Laurent coefficients do we send each Z_i^k
to its row entry c_k(i).  This is a linear operation, not substitution
of powers of one commuting matrix.  The comparison is after division on
the left by the unweighted staircase determinant and before the KS pivot.
All checks are finite tests over the rationals, not a general proof.
"""
from argparse import ArgumentParser
from collections import defaultdict
from fractions import Fraction
from functools import lru_cache
from itertools import permutations
from random import Random

from sympy import Matrix, eye, kronecker_product, zeros


def partitions(n, upper):
    if not n:
        yield ()
    for k in range(min(n, upper), 0, -1):
        for tail in partitions(n-k, k):
            yield (k,) + tail


def sign(indices):
    return (-1)**sum(a > b for j, b in enumerate(indices) for a in indices[:j])


def gaps(n, lam):
    b, d = len(lam), (lam[0] if lam else 0)
    conjugate = [sum(x >= j for x in lam) for j in range(1, d+1)]
    return (tuple(lam[i-1]-i for i in range(b, 0, -1)) +
            tuple(n+j-1-conjugate[j-1] for j in range(1, d+1)))


def weighted_vandermonde(n, degree):
    """Obtain V_d from d V_d = sum_{k<=d} k [p^k]log(weight) V_{d-k}."""
    base = {tuple(n-1-j for j in perm): sign(perm)
            for perm in permutations(range(n))}
    series = [base]
    logarithm = [{}]
    for d in range(1, degree+1):
        term = defaultdict(int)
        for m in range(1, d+1):
            if d % m:
                continue
            term[(0,)*n] += d//m
            for i in range(n):
                for j in range(n):
                    power = [0]*n
                    power[i] += m
                    power[j] -= m
                    term[tuple(power)] -= d//m
        logarithm.append(term)
        acc = defaultdict(int)
        for k in range(1, d+1):
            for a, x in logarithm[k].items():
                for b, y in series[d-k].items():
                    acc[tuple(i+j for i, j in zip(a, b))] += x*y
        row = {a: Fraction(x, d) for a, x in acc.items() if x}
        assert all(c.denominator == 1 for c in row.values())
        series.append({a: int(c) for a, c in row.items()})
    return series


def check(n, degree, seed):
    rng = Random(1000*n+seed)
    dim = 2**n
    identity, zero = eye(dim), zeros(dim)
    columns = range(-degree, n+degree)
    # Modulo 7 these blocks are scalar powers at distinct nonzero points.
    # Every staircase is therefore invertible for every choice of seed.
    # The actual computations are over Q, never reduced modulo 7.
    rows = [[pow(i+1, k, 7)*eye(2)
             + 7*Matrix(2, 2, [rng.randint(-5, 5) for _ in range(4)])
             for k in columns] for i in range(n)]

    def row(i, k):
        return rows[i][columns.index(k)]

    @lru_cache(None)
    def lifted(i, k):
        return kronecker_product(eye(2**i), row(i, k), eye(2**(n-1-i)))

    @lru_cache(None)
    def monomial(exponents):
        return kronecker_product(*(row(i, k) for i, k in enumerate(exponents)))

    @lru_cache(None)
    def det(indices):
        return sum((sign(perm)*monomial(tuple(indices[i] for i in perm))
                    for perm in permutations(range(n))), zero)

    def staircase(s):
        return det(tuple(range(s+n-1, s-1, -1)))

    @lru_cache(None)
    def inverse(s):
        return staircase(s).inv()

    @lru_cache(None)
    def B(j, s):
        if j == 0:
            return identity
        if not 1 <= j <= n:
            return zero
        keep = tuple(k for k in range(s+n, s-1, -1) if k != s+n-j)
        return inverse(s)*det(keep)

    # Check Cramer's convention row by row, including both boundary shifts.
    for i in range(n):
        assert any(row(i, k)*row(i, 0) != row(i, 0)*row(i, k) for k in columns)
    for s in range(-degree, degree):
        for i in range(n):
            rebuilt = sum(((-1)**(j-1)*lifted(i, s+n-j)*B(j, s)
                           for j in range(1, n+1)), zero)
            assert rebuilt == lifted(i, s+n), (n, s, i)
        assert B(n, s)*inverse(s+1)*staircase(s) == identity
        for j in range(1, n):
            for k in range(j+1, n+1):
                assert B(j, s)*B(k, s) == B(k, s)*B(j, s)
    assert B(1, -1)*B(1, 0) != B(1, 0)*B(1, -1)

    def ordered(b, h, reverse=False):
        # Assign one gap at a time.  A subset records the used gap indices.
        states = {0: identity}
        for s in range(-b, len(h)-b):
            new = {}
            for used, partial in states.items():
                for j, gap in enumerate(h):
                    r = n+s-gap
                    if used & (1 << j) or not 0 <= r <= n:
                        continue
                    next_set = used | (1 << j)
                    parity = bin(used >> (j+1)).count('1')
                    factor = B(r, s)
                    value = factor*partial if reverse else partial*factor
                    new[next_set] = new.get(next_set, zero) + (-1)**parity*value
            states = new
        out = states.get((1 << len(h))-1, zero)
        for i in range(b, 0, -1):
            out = inverse(1-i)*staircase(-i)*out
        return out

    weighted = weighted_vandermonde(n, degree)
    total = duplicates = crossings = reversed_failures = 0
    print(f"N={n}, {dim} by {dim} matrices over Q, seed={seed}")
    for d, polynomial in enumerate(weighted):
        from_gaps = zero
        for lam in partitions(d, d):
            total += 1
            h = gaps(n, lam)
            result = ordered(len(lam), h)
            if len(set(h)) != len(h):
                duplicates += 1
                target = zero
            else:
                keep = tuple(k for k in range(n+(lam[0] if lam else 0)-1,
                                              -len(lam)-1, -1) if k not in h)
                assert len(keep) == n
                target = sign(h)*inverse(0)*det(keep)
                if h != tuple(sorted(h)) and target != zero:
                    crossings += 1
            assert result == target, (n, lam, h, "complementary determinant")
            if ordered(len(lam), h, reverse=True) != result:
                reversed_failures += 1
            from_gaps += (-1)**d*result

        direct = inverse(0)*sum((value*monomial(k)
                                 for k, value in polynomial.items()), zero)
        assert direct == from_gaps, (n, d, "weighted Vandermonde")
        print(f"  p^{d}  Laurent terms {len(polynomial):3d}, "
              f"nonzero entries {sum(x != 0 for x in direct):3d}, match")
    assert reversed_failures
    if degree >= 4:
        assert duplicates and crossings
    print(f"  {total} individual minors match, {duplicates} repeated gaps, "
          f"nonzero crossings {crossings}")
    print(f"  Reversing the companion product fails for {reversed_failures} minors.")


if __name__ == "__main__":
    args = ArgumentParser(description=__doc__)
    args.add_argument("--degree", type=int, default=6)
    args.add_argument("--seed", type=int, default=17)
    options = args.parse_args()
    if options.degree < 1:
        args.error("--degree must be positive")
    if not __debug__:
        raise RuntimeError("Run Python without -O to keep assertions enabled")
    for rank in (2, 3):
        check(rank, options.degree, options.seed)
    print("All exact checks passed.")
