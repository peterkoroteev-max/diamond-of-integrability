"""Check the full-defect partition sum at t = Q using integer coefficients.

Run from the manuscript directory with
    python3 ancillary/calculations/check_dell_equal_shift_defect.py

The default checks ranks two and three through total colored degree 12.
Use --degree to change the cutoff, or --ranks to specify other ranks.
The comparison is in the independent sector variables, with p their product.
"""

import argparse
from collections import Counter
from functools import lru_cache


@lru_cache(None)
def partitions(size, largest):
    """Ordinary partitions, recorded by their row lengths."""
    if size == 0:
        return ((),)
    return tuple(
        (first,) + rest
        for first in range(min(size, largest), 0, -1)
        for rest in partitions(size - first, first)
    )


def degrees(size, rank):
    """All charge vectors of a prescribed total colored degree."""
    if rank == 1:
        yield (size,)
    else:
        for first in range(size + 1):
            for rest in degrees(size - first, rank - 1):
                yield (first,) + rest


def diagram_counts(rank, cutoff):
    """Enumerate multipartitions by assigning a color to each individual box."""
    total = Counter({(0,) * rank: 1})
    for framing in range(rank):
        counts = Counter()
        for size in range(cutoff + 1):
            for diagram in partitions(size, size):
                charge = [0] * rank
                for row in diagram:
                    for column in range(row):
                        charge[(framing + column) % rank] += 1
                counts[tuple(charge)] += 1
        combined = Counter()
        for charge, mult in total.items():
            for other, weight in counts.items():
                if sum(charge) + sum(other) <= cutoff:
                    combined[tuple(a + b for a, b in zip(charge, other))] += mult * weight
        total = combined
    return total


def divide_by_bulk(numerator, rank, cutoff):
    # Unramified fixed points of instanton number j are all multipartitions
    # of ordinary size j. Their unramified monomial is p^j.
    bulk = Counter()
    for charge, mult in numerator.items():
        bulk[sum(charge)] += mult
    quotient = {}
    for size in range(cutoff + 1):
        for charge in degrees(size, rank):
            quotient[charge] = numerator[charge] - sum(
                bulk[j] * quotient[tuple(a - j for a in charge)]
                for j in range(1, min(charge) + 1)
            )
    return quotient


def inverse_theta_product(rank, cutoff):
    coeff = {(0,) * rank: 1}
    for a in range(rank):
        for b in range(a + 1, rank):
            # x_a/x_b and p*x_b/x_a in colored sector coordinates.
            interval = tuple(int(a <= i < b) for i in range(rank))
            complement = tuple(1 - v for v in interval)
            for root in (interval, complement):
                for winding in range((cutoff - sum(root)) // rank + 1):
                    weight = tuple(v + winding for v in root)
                    # Multiply by (1 - y^weight)^(-1) modulo the cutoff.
                    for charge, mult in list(coeff.items()):
                        for multiple in range(1, (cutoff - sum(charge)) // sum(weight) + 1):
                            target = tuple(x + multiple * y for x, y in zip(charge, weight))
                            coeff[target] = coeff.get(target, 0) + mult
    return coeff


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--degree", type=int, default=12)
    parser.add_argument("--ranks", type=int, nargs="+", default=[2, 3])
    args = parser.parse_args()
    if min(args.ranks) < 2 or args.degree < max(args.ranks):
        parser.error("Use ranks of at least 2 and a cutoff that includes one full winding.")
    for rank in args.ranks:
        numerator = diagram_counts(rank, args.degree)
        normalized = divide_by_bulk(numerator, rank, args.degree)
        product = inverse_theta_product(rank, args.degree)
        for charge, observed in normalized.items():
            expected = product.get(charge, 0)
            if observed != expected:
                raise AssertionError((charge, observed, expected))
        balanced = [normalized[(j,) * rank] for j in range(args.degree // rank + 1)]
        print(f"N={rank}, total degree <= {args.degree}: {len(normalized)} charge vectors agree.")
        print(f"  Coefficients at charges (j,...,j), starting at j=0: {balanced}")


if __name__ == "__main__":
    main()
