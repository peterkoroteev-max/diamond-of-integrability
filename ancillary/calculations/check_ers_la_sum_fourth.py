"""Exact finite-order tests of the two-particle stationary Laumon wave.
Run --generic-quartic for the full rational-tail interpolation.
Run --generic-quintic for the finite-mode interpolation at degree five.
Use --integer 1 --order 6 for the independent sextic check at t=Q**2.
With --integer r use t=Q**(r+1), with Q, a=s1/s2 and x=Q**m indeterminate.
With --beta B use a nonzero rational specialization of beta=Q/t.
Dependencies: python-flint >=0.9 and SymPy. The formal rotation is exp(v).
"""

import argparse
from collections import Counter
from fractions import Fraction
from functools import cache
from math import prod
from flint import fmpz_mpoly_ctx
from check_ers_shiraishi_second_winding import table

cli = argparse.ArgumentParser(description=__doc__)
group = cli.add_mutually_exclusive_group(required=True)
group.add_argument("--integer", type=int)
group.add_argument("--beta", type=Fraction)
group.add_argument(
    "--generic-quartic",
    action="store_true",
    help="Certify all sixteen direct interpolation slices.",
)
group.add_argument(
    "--generic-quintic",
    action="store_true",
    help="Certify the quintic via the four independent position modes.",
)
cli.add_argument(
    "--jobs", type=int, default=1, help="Number of concurrent interpolation slices."
)
cli.add_argument("--order", type=int, default=4, choices=range(1, 7))
cli.add_argument(
    "--pbw",
    action="store_true",
    help="For integral r use invariance of the PBW trace and of the particle wave to reduce to r+1 stable modes.",
)
cli.add_argument(
    "--core",
    action="store_true",
    help="Use the geometric boundary and PBW reduction; check the k-1 independent finite residuals.",
)
cli.add_argument(
    "--input-only",
    action="store_true",
    help="Only compare the compressed weight tables with the original products in a generic interpolation run.",
)
args = cli.parse_args()
if args.generic_quartic or args.generic_quintic:
    from concurrent.futures import ThreadPoolExecutor
    from subprocess import run
    from sys import executable
    from pathlib import Path

    # Compare endpoint tables against the original uncompressed Nekrasov
    # products before running the exact polynomial certificates. This separate
    # numerical specialization checks implementation of the table generator.
    from check_ers_shiraishi_wave import factors
    from check_ers_wilson_full_line import colors
    from itertools import product

    q, b, a, kap = map(Fraction, [2, 3, 5, 7])
    h = lambda M: (1 - b * M) / (1 - M)

    def W(pair):
        return b ** (-sum(map(sum, pair))) * prod(
            h(a ** (i - j) * M * kap**u)
            for i, j in product(range(2), repeat=2)
            for M, u in factors(pair[i], pair[j], j - i, 2, q)
        )

    test_degree = 4 if args.generic_quartic else 5
    for m in (0, 1, 2, 3, 4, 5, 7) if args.generic_quartic else (0, 1, 2, 3, 4):
        base = W((((m,) if m else ()), ()))
        actual = sorted(
            W(pair) / base
            for pair in colors(2, m + 2 * test_degree)
            if sum(pair[0][1::2]) + sum(pair[1][::2]) == test_degree
        )
        for mtype in [m, None] if m >= test_degree else [m]:
            compressed = sorted(
                b ** (-2 * test_degree)
                * prod(
                    h(a**i * q ** (d + m * s) * kap**u) ** v for i, d, s, u, v in row
                )
                for row in table(mtype, test_degree)
            )
            assert actual == compressed
    if args.input_only:
        print(f"Finite-rotation input tables agree at degree {test_degree}.")
        raise SystemExit(0)
    constants = list(map(Fraction, [-3, -2, 2, 3, 4, 5, 7, 11, 13, 17])) + [
        Fraction(2, 3)
    ]
    if args.generic_quintic:
        constants.append(Fraction(3, 4))
    assert len(set(constants) | {1 / b for b in constants}) == (
        22 if args.generic_quartic else 24
    )
    assert args.jobs >= 1
    flags = [f"--beta={b}" for b in constants] + [f"--integer={r}" for r in range(1, 6)]

    def check(flag):
        run(
            [executable, "-B", str(Path(__file__).resolve()), flag]
            + ([] if args.generic_quartic else ["--order", "5", "--core"]),
            check=True,
        )
        print("passed interpolation slice", flag, flush=True)

    with ThreadPoolExecutor(max_workers=args.jobs) as pool:
        list(pool.map(check, flags))
    print(
        f"All {27 if args.generic_quartic else 29} distinct interpolation values certified, including reciprocal constants."
    )
    raise SystemExit(0)
r = args.integer
assert r is None or r >= 1
assert not args.pbw or r is not None
C = fmpz_mpoly_ctx.get(["a", "q", "x"])
one = C.constant(1)
zero = C.constant(0)


class F:
    # Reduced quotients of integer multivariate polynomials. Cross-cancel before
    # multiplication; in addition only the gcd of the denominators can cancel.
    __slots__ = ("n", "d")

    def __init__(self, n, d=1):
        self.n = C.constant(n) if isinstance(n, int) else n
        self.d = C.constant(d) if isinstance(d, int) else d

    def __add__(self, y):
        if not isinstance(y, F):
            y = F(y)
        if not y.n:
            return self
        if not self.n:
            return y
        N, D = self.n, self.d
        M, E = y.n, y.d
        if D == E:
            R = N + M
            if not R:
                return F(0)
            g = R.gcd(D)
            return F(R // g, D // g)
        g = D.gcd(E)
        d = D // g
        e = E // g
        A = N * e + M * d
        if not A:
            return F(0)
        if g.is_one():
            return F(A, d * E)
        h = A.gcd(g)
        return F(A // h, d * (E // h))

    __radd__ = __add__

    def __neg__(self):
        return F(-self.n, self.d)

    def __sub__(self, y):
        return self + (-y)

    def __rsub__(self, y):
        return -self + y

    def __mul__(self, y):
        if not isinstance(y, F):
            y = F(y)
        if not self.n or not y.n:
            return F(0)
        N, D = self.n, self.d
        M, E = y.n, y.d
        g = N.gcd(E) if not E.is_one() else one
        h = M.gcd(D) if not D.is_one() else one
        return F((N // g) * (M // h), (D // h) * (E // g))

    __rmul__ = __mul__

    def __pow__(self, n):
        if not n:
            return F(1)
        if n < 0:
            return F(self.d ** (-n), self.n ** (-n))
        return F(self.n**n, self.d**n)

    def __truediv__(self, y):
        return self * (y**-1 if isinstance(y, F) else F(1, y))

    def __rtruediv__(self, y):
        return self**-1 * y

    def stats(self):
        return len(self.n), len(self.d)

    def shift(self, j):
        def conv(P):
            T = P.to_dict()
            e = min((key[1] - j * key[2] for key in T), default=0)
            return (
                C.from_dict({(u, v - j * z - e, z): c for (u, v, z), c in T.items()}),
                e,
            )

        P, e = conv(self.n)
        Q, f = conv(self.d)
        q = C.gen(1)
        return F(P * q ** max(0, e - f), Q * q ** max(0, f - e))


a, q, x = map(F, C.gens())
b = q ** (-r) if r is not None else F(args.beta.numerator, args.beta.denominator)
K = args.order


def mono(i, l, s):
    return a**i * q**l * x**s


@cache
def factor(i, l, s, d, bflag):
    M = mono(i, l, s) * (b if bflag else 1)
    if M.n == M.d:
        if d == 0:
            return None
        return (
            F(-d),
            [F(d, 2), F(d * d, 24), F(0), F(-(d**4), 2880), F(0), F(d**6, 181440)][:K],
            1,
        )
    e = 1 - M
    co = [
        -(d * M / e),
        -d * d * M / (2 * e**2),
        -(d**3) * M * (1 + M) / (6 * e**3),
        -(d**4) * M * (1 + 4 * M + M**2) / (24 * e**4),
    ]
    if K >= 5:
        co.append(-(d**5) * M * (1 + 11 * M + 11 * M**2 + M**3) / (120 * e**5))
    if K >= 6:
        co.append(
            -(d**6) * M * (1 + 26 * M + 66 * M**2 + 26 * M**3 + M**4) / (720 * e**6)
        )
    return e, co, 0


def weight(row, sign, k):
    powers = Counter()
    for i, l, s, d, n in row:
        powers[i * sign, l, s, d, False] -= n
        if r is not None:
            powers[i * sign, l - r, s, d, False] += n
        else:
            powers[i * sign, l, s, d, True] += n
    L = b ** (-2 * k)
    z = 0
    units = []
    for args, n in powers.items():
        if not n:
            continue
        f = factor(*args)
        if f is None:
            assert n > 0, ("uncanceled zero denominator", args)
            return {}
        e, co, v = f
        z += n * v
        units.append((e, n, co))
    assert z >= -k
    if z > K - k:
        return {}
    needed = K - k - z
    logs = [F(0) for _ in range(needed)]
    for e, n, co in units:
        L *= e**n
        for i in range(needed):
            logs[i] += n * co[i]
    series = [L]
    for d in range(1, K - k - z + 1):
        series.append(
            sum(((i + 1) * logs[i] * series[d - 1 - i] for i in range(d)), start=F(0))
            / d
        )
    return {d + z: v for d, v in enumerate(series)}


@cache
def raw(m, k, s):
    terms = [[] for _ in range(K + 1)]
    for row in table(m, k):
        for j, v in weight(row, s, k).items():
            terms[k + j].append(v)

    def total(L):
        if not L:
            return F(0)
        while len(L) > 1:
            L = [L[j] + L[j + 1] for j in range(0, len(L) - 1, 2)] + (
                L[-1:] if len(L) % 2 else []
            )
        return L[0]

    return [total(L) for L in terms]


@cache
def G(m, k, s, j):
    if k == 0:
        return F(int(j == 0))
    if m == 0 or j < -k or j > K - k:
        return F(0)
    w = raw(m, k, s)[k + j] - raw(0, k, s)[k + j]
    for l in range(1, k):
        for v in range(-l, min(j, K - l) + 1):
            w -= raw(0, l, s)[l + v] * G(m, k - l, s, j - v)
    return w


@cache
def regular(m, k, s):
    for l in range(1, k + 1):
        for d in range(-l, 0):
            assert G(m, l, s, d).n.is_zero(), ("stationary pole", m, l, s, d)
    return True


@cache
def rr(v, s):
    Z = q**v
    return (1 - b / Z) / (1 - 1 / Z) * (1 - b * a**s / Z) / (1 - a**s / Z) / b


@cache
def ff(m, k, s=1):
    if k < 0:
        return F(0)
    if m < 0:
        return ff(-m, k + m, -s)
    regular(m, k, s)
    return G(m, k, s, 0) * prod((rr(i, s) for i in range(1, m + 1)), start=F(1))


def aa(j, z):
    return a * (b / q) ** j / z + (q / b) ** j * z


def hh(j):
    return j * (j - 1) // 2


# The only additional poles after specialization of x=Q**m come from
# positive h factors with M=1, or inverse h factors with beta*M=1.
# The finite table equals the specialized stable one for m>=k.
for k in range(1, K + 1):
    for row in table(None, k):
        for i, l, S, d, n in row:
            if i == 0 and S and (n > 0 or r is not None):
                m = Fraction(-l + (r if n < 0 else 0), S)
                if m.denominator == 1:
                    assert m < k, (k, m)
assert len(table(None, K)) == (4, 14, 40, 105, 252, 574)[K - 1]
print(
    f"Stable table: {len(table(None,K))} partition pairs. Starting direct boundary checks.",
    flush=True,
)
ens = [a + 1]
for k in range(1, K + 1):
    S = F(0)
    for j in range(-K, K + 2):
        d = k - hh(j)
        if d >= 0:
            S += (-1 if j % 2 else 1) * (
                aa(j, q ** (-j)) * ff(-j, d)
                - sum(
                    (ens[l] * ff(-j, d - l) for l in range(min(d, k - 1) + 1)),
                    start=F(0),
                )
            )
    ens.append(S)
    modes = range(1, k) if args.core else range(-k, k + r + 1 if args.pbw else K + 2)
    for m in modes:
        if not m:
            continue
        T = F(0)
        for j in range(-K, K + 2):
            d = k - hh(j)
            if d >= 0:
                T += (-1 if j % 2 else 1) * (
                    aa(j, q ** (m - j)) * ff(m - j, d)
                    - sum((ens[l] * ff(m - j, d - l) for l in range(d + 1)), start=F(0))
                )
        assert T.n.is_zero(), ("boundary", k, m)
    print("verified energy and finite modes at degree", k, flush=True)
if args.core:
    print(f"All independent finite residuals verified through degree {K}.", flush=True)
    raise SystemExit(0)
if args.pbw:
    print(
        f"All modes through degree {K} verified using the integer-coupling invariant Laurent-polynomial criterion.",
        flush=True,
    )
    raise SystemExit(0)
regular(None, K, 1)
gs = [G(None, k, 1, 0) for k in range(K + 1)]
print(
    "verified all negative powers of log(kappa) in the stable normalized wave",
    flush=True,
)


def r(z):
    return (1 - b / z) / (1 - 1 / z) * (1 - b * a / z) / (1 - a / z) / b


S = F(0)
for j in range(-K, K + 2):
    d = K - hh(j)
    if d < 0:
        continue
    rel = (
        prod((r(x * q**i) for i in range(1, 1 - j)), start=F(1))
        if j < 0
        else 1 / prod((r(x / q**i) for i in range(j)), start=F(1))
    )
    S += (
        (-1 if j % 2 else 1)
        * rel
        * (
            aa(j, x / q**j) * gs[d].shift(j)
            - sum((ens[l] * gs[d - l].shift(j) for l in range(d + 1)), start=F(0))
        )
    )
    print("j", j, S.stats(), flush=True)
assert S.n.is_zero()
print(f"Full position-dependent wave verified through degree {K}.", flush=True)
