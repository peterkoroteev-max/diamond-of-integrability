"""Check finite-rotation rank-two Laumon identities at t = Q^(-r).

Read every raw fixed-point weight from the two original Nekrasov row intervals.
For each pair of retained row lists, compare all reflected charge coefficients
and evaluate r odd theta tests. No stationary limit or charge translation is
used. The defaults cover r=1,...,4 at winding <=6 over exact rationals when
omega=0, and winding <=4 at a nonzero momentum elliptic parameter with
60 decimal digits. Elliptic evaluations use mpmath.
"""
from argparse import ArgumentParser
from collections import Counter, defaultdict
from fractions import Fraction
from functools import cache
from itertools import product
from math import prod

from check_ers_laumon_bulk_scalar import blocks
from check_wilson_fundamental_normalization import partitions


def fillings(first, second, r):
    """Recover all intervening rows with adjacent drops between zero and r."""
    first, second = first+(0,), second+(0,)

    def gaps(rows):
        for upper, lower in zip(rows, rows[1:]):
            yield range(max(lower, upper-r), min(upper, lower+r)+1)

    for left in product(range(first[0], first[0]+r+1), *gaps(first)):
        lam = tuple(n for pair in zip(left, first) for n in pair if n)
        for right in product(*gaps(second)):
            mu = tuple(n for pair in zip(second, right) for n in pair if n)
            yield lam, mu


@cache
def weights(diagrams):
    factors = Counter()
    for i, j in product(range(2), repeat=2):
        for q, rotation in blocks(diagrams[i], diagrams[j], j-i):
            factors[i-j, q, rotation] += 1
    return factors


def verify(r, winding, elliptic):
    if elliptic:
        from mpmath import mp
        mp.dps = 60
        Q, kappa, a, omega = map(mp.mpf, (".733", "1.037", "1.538", ".018"))
        tolerance = mp.mpf("1e-47")
        parameters = [mp.mpf(".57")+mp.mpf(".019")*i for i in range(2*r+1)]

        @cache
        def theta(z):
            return mp.qp(z, omega)*mp.qp(omega/z, omega)

        normalization = Q**(-mp.mpf(r+1)/2)
    else:
        Q, kappa, a = map(Fraction, (4, 3, 109))
        parameters = [Fraction(7+2*i, 13) for i in range(2*r+1)]
        theta = lambda z: 1-z
        tolerance = 0
        normalization = Fraction(2)**(-r-1)

    @cache
    def euler(i, j, h, frame):
        z = frame**i * Q**j * kappa**h
        return normalization*theta(Q**(r+1)*z)/theta(z)

    def weight(diagrams, frame):
        return prod(euler(i, j, h, frame)**n for (i, j, h), n in weights(diagrams).items())

    @cache
    def odd(m, shift):
        x, c = Q**m, a*Q**r/kappa
        return x*theta(c/x**2)*prod(
            theta(z*x)*theta(z*c/x) for z in parameters[shift:shift+r-1]
        )

    def equal(x, y, scale, key):
        if tolerance:
            assert abs(x-y) <= tolerance*scale, (key, abs(x-y)/scale)
        else:
            assert x == y, key

    edge = prod(euler(0, -i, 0, a)*euler(1, -i, -1, a) for i in range(1, r+1))
    totals = [0, 0, 0]
    for k in range(winding+1):
        for first_size in range(k+1):
            for first, second in product(partitions(first_size), partitions(k-first_size)):
                original, reflected = defaultdict(int), defaultdict(int)
                for diagrams in fillings(first, second, r):
                    m = sum(map(sum, diagrams))-2*k
                    original[m] += weight(diagrams, a)
                for diagrams in fillings(second, first, r):
                    m = sum(map(sum, diagrams))-2*k
                    reflected[r-m] += edge*weight(diagrams, kappa**2/a)
                assert original.keys() == reflected.keys()
                if not original:
                    continue
                for m, v in original.items():
                    equal(v, reflected[m], max(abs(v), abs(reflected[m])),
                          (r, k, first, second, m, "reflection"))
                for shift in range(r):
                    terms = [v*odd(m, shift) for m, v in original.items()]
                    equal(sum(terms), 0, sum(map(abs, terms)), (r, k, first, second, shift, "moment"))
                totals[0] += 1
                totals[1] += len(original)
                totals[2] += r
    mode = "elliptic sample" if elliptic else "omega=0, exact rational sample"
    print(f"r={r}, k<={winding}, {mode}: {totals[0]} retained sectors, "
          f"{totals[1]} reflections, {totals[2]} odd moments.", flush=True)


if __name__ == "__main__":
    cli = ArgumentParser(description=__doc__)
    cli.add_argument("--max-r", type=int, default=4)
    cli.add_argument("--rational-winding", type=int, default=6)
    cli.add_argument("--elliptic-winding", type=int, default=4)
    args = cli.parse_args()
    if args.max_r < 1 or min(args.rational_winding, args.elliptic_winding) < 0:
        cli.error("max-r must be positive and the windings must be nonnegative")
    for r in range(1, args.max_r+1):
        verify(r, args.rational_winding, False)
        verify(r, args.elliptic_winding, True)
