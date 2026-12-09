"""Check the fourth position winding of the two-particle DELL eigenfunction.

Use the rational Weierstrass field at generic parameters, with the momentum
elliptic parameter exact. Framing exchange at the first unproved winding
reduces 38 candidate poles in x to the 18 with no framing factor. The two
unpaired candidates in the exchanged frame are regular by the same identity.
The translation identity in the manuscript eliminates the last pure candidate
x=beta and the constant. With only beta and a*beta left, the reflected sum
has at most one pole in each of four distinct Q-orbits. A difference of an
elliptic function and its Q-translate has zero sum of principal parts on
each orbit. A constant of this form also vanishes.

Run    python check_dell_fourth_winding.py
or     python check_dell_fourth_winding.py --stage poles --pole=-2,0
for the single candidate x=Q^(-2). The optional --verbose shows secondary
principal parts in the framing variable. This calculation requires python-flint.
"""

import argparse
from collections import defaultdict
from fractions import Fraction
from time import monotonic

from check_dell_winding_two_residues import boundary, jet, roots, test_two, whole


def check_at(terms, root, constant, verbose):
    start = monotonic()
    order = 0 if constant else -1
    _, coefficients = jet(terms, root, order)
    by_order = defaultdict(dict)
    for (degree, monomial), value in coefficients.items():
        if not constant or degree == 0:
            by_order[degree][monomial] = value
    for degree, polynomial in sorted(by_order.items()):
        print(f"At {root}, degree {degree}: {len(polynomial)} jet monomials.", flush=True)
        test_two(polynomial, (root, degree), verbose=verbose)
    print(f"Certified {root}, {'constant' if constant else 'principal part'} "
          f"({monotonic() - start:.1f} seconds).", flush=True)


def pole_exponents(value):
    try:
        q, b = map(int, value.split(","))
    except ValueError as exc:
        raise argparse.ArgumentTypeError("use two integer exponents q,b") from exc
    return (0, q, b)


def verify(stage, selected, verbose):
    terms = whole(4)
    assert len(terms) == 4290
    assert all(
        sum(v[0] * n for v, n in term) == sum(v[3] * n for v, n in term) == 0
        for term in terms
    ), "unexpected elliptic multiplier in a or x"
    candidates = roots(terms)
    assert all(Fraction(i).denominator == 1 for root in candidates for i in root)
    candidates = [tuple(map(int, root)) for root in candidates]
    pure = [root for root in candidates if root[0] == 0]
    shifted = {(0, q, b) for i, q, b in candidates if i == 1}
    assert len(candidates) == 38 and len(pure) == 18 and len(shifted) == 20
    assert set(pure) <= shifted
    assert shifted - set(pure) == {(0, -2, 1), (0, -1, 1)}
    if stage in ("all", "poles"):
        required = [p for p in pure if p != (0, 0, 1)]
        assert len(required) == 17
        if selected and not set(selected) <= set(pure):
            raise ValueError("requested point is outside the pure candidate list")
        for root in selected or required:
            check_at(terms, root, False, verbose)
    if stage == "constant":
        check_at(terms, (0, 1, 0), True, verbose)
    if stage in ("all", "boundaries"):
        for m in range(1, 5):
            actual = jet(boundary(m, 4), (0, 0, 0), 0)[1]
            stable = jet(terms, (0, m, 0), 0)[1]
            actual = {f: v for (degree, f), v in actual.items() if degree == 0}
            stable = {f: v for (degree, f), v in stable.items() if degree == 0}
            assert actual == stable, f"boundary mismatch at m={m}"
            assert len(actual) == (6722, 10553, 12855, 13357)[m - 1]
            print(f"Certified short row {m}, {len(actual)} monomials.", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--stage", choices=("poles", "constant", "boundaries", "all"),
                        default="all")
    parser.add_argument("--pole", type=pole_exponents, action="append",
                        help="test a particular pair of exponents Q^q beta^b")
    parser.add_argument("--verbose", action="store_true")
    args = parser.parse_args()
    if args.pole and args.stage != "poles":
        parser.error("--pole requires --stage poles")
    verify(args.stage, args.pole, args.verbose)
