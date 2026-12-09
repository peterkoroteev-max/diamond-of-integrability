"""Exact rational-position KS commutator certificate for three particles.

Run python3 verify_dual_cm_winding.py [k ...]. By default verifies weights 0--4.
Python integers suffice. The optional gmpy2 module speeds up large products.
"""

from collections import Counter, defaultdict
from functools import lru_cache
from itertools import combinations, product
from math import prod
import sys

try:
    from gmpy2 import mpz
except ImportError:
    mpz = int

PAIRS = tuple(combinations(range(3), 2))


def shift_paths(k):
    """Return ordered words in [omega^k](C1 C0^-1 C2 - C2 C0^-1 C1)."""
    modes = defaultdict(list)
    for n in product(range(-k - 1, k + 3), repeat=3):
        winding = sum(j * (j - 1) // 2 for j in n)
        if sum(n) in (0, 1, 2) and winding <= k:
            modes[sum(n)].append((winding, n))
    result = defaultdict(Counter)

    def collect(sign, path):
        total = tuple(map(sum, zip(*path)))
        if total != tuple(sorted(total, reverse=True)):
            return  # permutation symmetry
        prefix = [0] * 3
        numerator, denominator = [], []
        for n in path:
            for i, j in PAIRS:
                if n[i] == n[j]:
                    continue
                # X=(c1-c2)/h, Y=(c2-c3)/h, G=g/h.
                # Encode a linear form as u X+v Y+a+b G.
                base = (int(i == 0), int(j == 2), prefix[i] - prefix[j])
                numerator.append(base + (n[i] - n[j],))
                denominator.append(base + (0,))
            prefix = [a + b for a, b in zip(prefix, n)]
        result[total][tuple(sorted(denominator)), tuple(sorted(numerator))] += sign

    def extend(remaining, last, sign, path):
        for w, n in modes[last]:
            if w == remaining:
                collect(sign, path + (n,))
        for w, n in modes[0]:
            if 0 < w <= remaining:
                extend(remaining - w, last, -sign, path + (n,))

    for left, right, sign in [(1, 2, 1), (2, 1, -1)]:
        for w, n in modes[left]:
            extend(k - w, right, sign, (n,))
    return result


def clear_denominators(paths):
    common = Counter()
    for (den, num), coefficient in paths.items():
        if coefficient:
            common |= Counter(den)
    terms = Counter()
    for (den, num), coefficient in paths.items():
        if coefficient:
            factors = num + tuple((common - Counter(den)).elements())
            terms[tuple(sorted(factors))] += coefficient
    return {row: t for row, t in terms.items() if t}


def verify_orbit(terms):
    if not terms:
        return 0, 0
    d_g = max(sum(b != 0 for u, v, a, b in row) for row in terms)
    d_x = max(sum(u for u, v, a, b in row) for row in terms)
    types = ((1, 0), (0, 1), (1, 1))
    rows = [
        (tuple(tuple(f for f in row if f[:2] == typ) for typ in types), t)
        for row, t in terms.items()
    ]
    # Interpolation in G. For each specialization evaluate X=B, Y=B^(d_x+1).
    # Exponents do not overlap and the coefficient norm bound is strictly < B.
    # A nonzero coefficient of least packed degree cannot vanish modulo B.
    for g in range(d_g + 1):
        bound = sum(abs(t) * prod(u + v + abs(a + b * g) for u, v, a, b in row)
                    for row, t in terms.items())
        x = mpz(2) ** bound.bit_length()
        y = x ** (d_x + 1)

        @lru_cache(None)
        def value(factors):
            return prod(u * x + v * y + a + b * g for u, v, a, b in factors)

        total = sum(t * prod(value(part) for part in row) for row, t in rows)
        if total != 0:
            raise ArithmeticError(f"Nonzero packed polynomial at g/h={g}")
    return len(terms), d_g


if __name__ == "__main__":
    for k in map(int, sys.argv[1:] or range(5)):
        results = [verify_orbit(clear_denominators(paths))
                   for _, paths in sorted(shift_paths(k).items())]
        print(f"weight {k} passed: {len(results)} shift orbits, "
              f"degree in g/h at most {max(d for _, d in results)}", flush=True)
