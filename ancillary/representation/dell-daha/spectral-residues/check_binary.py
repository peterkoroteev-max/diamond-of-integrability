"""Exact check of the two-color resultant calculation in Appendix F.

Run python3 -B check_binary.py. This check uses the standard library.
A column corresponds to one monomial P(D) of degree b-a. The column
stores the evaluation of a! b! times the symmetric polarization of
Res(C,D) P(D), reduced modulo all elementary symmetric polynomials
of the b source infinitesimals. Column reduction is over the rationals
using integer row operations. No leading-term prediction is used.
"""

from collections import defaultdict
from functools import lru_cache
from itertools import combinations_with_replacement
from math import comb, factorial, gcd


@lru_cache(None)
def resultant(a):
    """Expand the 2a by 2a Sylvester determinant in increasing powers."""
    terms = defaultdict(int)

    def determinant(row, used, factors, sign):
        if row == 2 * a:
            C = tuple(sorted(factors[:a]))
            D = tuple(sorted(factors[a:]))
            terms[C, D] += sign
            return
        for power in range(a + 1):
            column = row % a + power
            if used & (1 << column):
                continue
            parity = (used >> (column + 1)).bit_count() % 2
            determinant(row + 1, used | (1 << column), factors + (power,),
                        -sign if parity else sign)

    determinant(0, 0, (), 1)
    return [(C, D, k) for (C, D), k in terms.items() if k]


@lru_cache(None)
def polar(powers, slots):
    """Assign labeled factors to v(1+epsilon) slots followed by v(1)'s."""
    if not slots:
        return [((), factorial(len(powers)))]
    out = defaultdict(int)
    for j, power in enumerate(powers):
        for tail, coeff in polar(powers[:j] + powers[j+1:], slots - 1):
            for degree in range(power + 1):
                out[(degree,) + tail] += comb(power, degree) * coeff
    return list(out.items())


def insert(powers, index, slots):
    """Assign a factor to the exceptional e_index and polarize the rest."""
    multiplicity = powers.count(index)
    if not multiplicity:
        return []
    j = powers.index(index)
    return [(exp, multiplicity * k)
            for exp, k in polar(powers[:j] + powers[j+1:], slots)]


def coinvariant(b):
    """Reduce by h_{i+1}(epsilon_i,...,epsilon_{b-1}) for 0 <= i < b."""
    @lru_cache(None)
    def reduce_monomial(exp):
        for i, power in enumerate(exp):
            if power <= i:
                continue
            out = defaultdict(int)
            for tail in combinations_with_replacement(range(i, b), i+1):
                if tail[-1] == i:
                    continue
                u = list(exp)
                u[i] -= i + 1
                for j in tail:
                    u[j] += 1
                for basis, value in reduce_monomial(tuple(u)):
                    out[basis] -= value
            return [(e, v) for e, v in out.items() if v]
        return [(exp, 1)]
    return reduce_monomial


def column(a, b, P, reduce_monomial):
    """Evaluate full polarization with variables ordered X, s, Y."""
    raw = defaultdict(int)
    for C, D, coeff in resultant(a):
        X = insert(C, a, a-1)
        if not X:
            continue
        Y = insert(tuple(sorted(D + P)), 0, b-a)
        for x, r in X:
            for y, t in Y:
                raw[x + (0,) + y] += coeff * r * t
    reduced = defaultdict(int)
    for exp, k in raw.items():
        if k:
            for m, value in reduce_monomial(exp):
                reduced[m] += value * k
    return {m: v for m, v in reduced.items() if v}


def verify(a, b):
    reduce_monomial = coinvariant(b)
    pivots = {}
    for P in combinations_with_replacement(range(a+1), b-a):
        col = column(a, b, P, reduce_monomial)
        while col:
            row = min(col)
            d = gcd(*col.values())
            col = {m: v // d for m, v in col.items()}
            if row not in pivots:
                pivots[row] = col
                break
            other = pivots[row]
            v, w = col[row], other[row]
            col = {m: k * w for m, k in col.items()}
            for m, k in other.items():
                col[m] = col.get(m, 0) - v * k
                if not col[m]:
                    del col[m]
    print(f"{a:2} {b:2} {factorial(b):7} {comb(b,a):8} {len(pivots):6}")
    if len(pivots) != comb(b, a):
        raise ValueError(f"rank deficiency for a={a}, b={b}")


if __name__ == "__main__":
    print(" a  b    rows  columns   rank")
    for b in range(1, 7):
        for a in range(1, b+1):
            verify(a, b)
    print("Every evaluation matrix has full column rank over Q.")
