"""Check the pure framing exchange term by term, with all parameters symbolic.

Each endpoint weight is a signed multiset of h(a**i Q**l x**s kappa**d).
A stable shape has an unbounded first row of length m+j above a bounded
partition U, and a second partition V. The exchange swaps U and V and
keeps j unchanged. All powers and multiplicities are compared exactly.
"""

from itertools import product
from fractions import Fraction
from math import prod

from check_ers_shiraishi_second_winding import shapes, table
from check_ers_shiraishi_wave import factors


def weight_key(A, B):
    assert A and A[0][0] == 1
    assert all(s == 0 for s, _ in A[1:] + B)
    return A[0][1], tuple(w for _, w in A[1:]), tuple(w for _, w in B)


def swapped(row):
    return sorted((-i - s, l, s, d + 2 * i + s, n) for i, l, s, d, n in row)


def original(pair, a, Q, beta, kappa):
    box_count = sum(map(sum, pair))
    return beta ** (-box_count) * prod(
        (1 - beta * a ** (i - j) * Qpower * kappa**h)
        / (1 - a ** (i - j) * Qpower * kappa**h)
        for i, j in product(range(2), repeat=2)
        for Qpower, h in factors(pair[i], pair[j], j - i, 2, Q)
    )


def finite_weight_check():
    # Independent framing allows the original integer head to be evaluated
    # directly without a resonant denominator. Its transformed head is
    # evaluated by the affine endpoint table at x'=kappa*x/a.
    Q, beta, kap, a = map(Fraction, [2, 3, 5, 7])
    x = Q**11
    for k in (1, 3, 6):
        pairs = list(shapes(None, k))
        rows = table(None, k)
        D = {weight_key(A, B): S for (A, B), S in zip(pairs, rows)}
        for z in dict.fromkeys((0, len(pairs) // 3, len(pairs) // 2, len(pairs) - 1)):
            A, B = pairs[z]
            j, U, V = weight_key(A, B)
            physical = ((11 + j,) + U, V)
            val = original(physical, a, Q, beta, kap) / original(
                ((11,), ()), a, Q, beta, kap
            )
            alt_a = kap**2 / a
            alt_x = kap * x / a
            transformed = beta ** (-2 * k) * prod(
                (
                    (1 - beta * alt_a**i * Q**l * alt_x**s * kap**d)
                    / (1 - alt_a**i * Q**l * alt_x**s * kap**d)
                )
                ** n
                for i, l, s, d, n in D[j, V, U]
            )
            assert val == transformed, (k, j, U, V)
    print(
        "Representative uncompressed finite-row weights match the exchanged endpoint weights."
    )


def main():
    target = (1, 4, 14, 40, 105, 252, 574, 1240, 2580)
    for k, count in enumerate(target):
        pairs = list(shapes(None, k))
        rows = table(None, k)
        assert len(pairs) == len(rows) == count
        D = {weight_key(A, B): S for (A, B), S in zip(pairs, rows)}
        assert len(D) == count
        for (j, U, V), S in D.items():
            assert swapped(S) == sorted(D[j, V, U]), (k, j, U, V)
        print(f"Winding {k}: {len(D)} individual multiplicity tables agree.")
    finite_weight_check()


if __name__ == "__main__":
    main()
