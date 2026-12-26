"""Check the elliptic correction for arbitrary integral shift monomials.

Run with Python 3 and mpmath. The genus calculation uses signed characters
and products. The operator calculation uses Cartan power sums and logarithms.
They meet in the composition identities, including overlapping and reverse
steps, where the trigonometric part of a naive theta ratio can be singular.
"""
from functools import lru_cache
from itertools import product
from random import Random

from mpmath import mp

mp.dps = 70
Q, t, omega = map(mp.mpf, ("0.79", "0.91", "0.0019"))
X = tuple(map(mp.mpf, ("1", "1.17", "0.85", "1.07", "1.28")))
tol = mp.mpf("1e-54")
# All bases used below have coordinates X_i Q^k, |k| <= 6.
modes = range(1, 51)
coeff = {m: omega**m * (t**m + (Q/t)**m - 1 - Q**m)
         / (m * (1 - omega**m)) for m in modes}


def add(a, b):
    return tuple(i + j for i, j in zip(a, b))


@lru_cache(None)
def P(i, j, k, l):
    """theta(v)/(1-v), canceled first, for v=X_i/X_j Q^k t^l."""
    v = X[i] / X[j] * Q**k * t**l
    return mp.fprod((1 - omega**n * v) * (1 - omega**n / v)
                    for n in range(1, 30))


@lru_cache(None)
def moving(base, step):
    # Signed weights of V_step over the lattice translated by 'base'.
    # A negative step -a contributes -Q^-a - ... - Q^-1 in that row.
    return tuple((i, base[i]+k, 1 if a > 0 else -1)
                 for i, a in enumerate(step) for k in range(min(a, 0), max(a, 0)))


@lru_cache(None)
def genus(base, step):
    """Square root of the normalized genus of Z + Q^-1 Z^dual."""
    V = moving(base, step)
    complement = (tuple((i, k, 1) for i, k in enumerate(base))
                  + tuple((i, k, -sign) for i, k, sign in V))
    value = mp.one
    for i, a, sign in V:
        for j, b, other in complement:
            k = a - b
            # The two weights for each line of Z=V tensor (W-V)^dual.
            first = P(i, j, k, 1) / P(i, j, k, 0)
            second = P(j, i, -k-1, 1) / P(j, i, -k-1, 0)
            value *= (first * second)**(sign * other)
    return mp.sqrt(value)


@lru_cache(None)
def moment(base, m):
    return mp.fsum((X[i] * Q**k)**m for i, k in enumerate(base))


@lru_cache(None)
def operator(base, step):
    """Apply the exponential in the Cartan modes to a single shift."""
    end = add(base, step)
    out = mp.zero
    for m in modes:
        p, n = moment(base, m), moment(base, -m)
        a = (moment(end, m) - p) / (Q**m - 1)
        b = (moment(end, -m) - n) / (Q**(-m) - 1)
        out -= coeff[m] * (a*(n-b) + Q**(-m)*b*(p-a)) / 2
    return mp.exp(out)


@lru_cache(None)
def pair(i, j, k):
    """Normalized surface zeta R_omega/R_0 at (X_i/X_j) Q^k."""
    return (P(i, j, k, 1) * P(i, j, k+1, -1)
            / (P(i, j, k, 0) * P(i, j, k+1, 0)))


def cross(base, a, b):
    V, U = moving(base, a), moving(add(base, a), b)
    return mp.fprod(pair(i, j, k-l)**(s*r)
                    for i, k, s in V for j, l, r in U)


def run(rank):
    origin = (0,)*rank
    unit = (1,)+(0,)*(rank-1)
    worst, counts = mp.zero, dict(genus=0, pairs=0, triples=0)

    def check(lhs, rhs, kind, label):
        nonlocal worst
        err = abs(lhs-rhs) / max(1, abs(lhs), abs(rhs))
        if not mp.isfinite(err) or err > tol:
            raise AssertionError((label, lhs, rhs, err))
        worst = max(worst, err)
        counts[kind] += 1

    def one(base, n):
        check(genus(base, n), operator(base, n), "genus", (base, n))

    def two(a, b):
        check(genus(origin, a) * genus(a, b),
              genus(origin, add(a, b)) * cross(origin, a, b),
              "pairs", (a, b))

    def three(a, b, c):
        left = cross(origin, a, b) * cross(origin, add(a, b), c)
        right = cross(a, b, c) * cross(origin, a, add(b, c))
        check(left, right, "triples", (a, b, c))
        check(genus(origin, a)*genus(a, b)*genus(add(a, b), c),
              operator(origin, add(add(a, b), c))*left,
              "genus", (a, b, c))

    if rank <= 2:
        steps = list(product(range(-2, 3), repeat=rank))
        for a in steps:
            one(origin, a)
        for a, b in product(steps, repeat=2):
            two(a, b)
        for a, b, c in product(product(range(-1, 2), repeat=rank), repeat=3):
            three(a, b, c)
    else:
        rng = Random(400+rank)
        def sample():
            return tuple(rng.randint(-2, 2) for _ in origin)
        for _ in range(10):
            a, b, c = sample(), sample(), sample()
            one(a, b)
            two(a, b)
            three(a, b, c)
    # Explicit repeated and reverse shifts, including exact cancellations.
    mixed = tuple(2 if i % 2 == 0 else -1 for i in range(rank))
    for a in (unit, mixed):
        back = tuple(-k for k in a)
        two(a, a)
        two(a, back)
        three(a, a, back)
        three(a, back, a)
    print(f"N={rank} {counts} max scaled error={mp.nstr(worst, 5)}")


if __name__ == "__main__":
    for rank in range(1, 6):
        run(rank)
    print("Virtual genera, Cartan exponentials and composition checks passed.")
