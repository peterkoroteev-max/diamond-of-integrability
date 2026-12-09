"""Exact three-particle comparison of the affine Laumon wave and both eRS equations.

For --shell 2, use three independent parameters Q, s1/s3, s2/s3 and the
fourth parameter beta=Q/t. This includes the coefficient [p] in both
position directions and on their common diagonal. --shell 3 extends them.
Requires python-flint. Finite evaluation with --sample requires only the
standard library and SymPy used by the shared combinatorial modules.
"""

from collections import Counter
from functools import cache
from itertools import combinations, product
from math import prod, factorial
import argparse
from fractions import Fraction
from check_ers_wilson_full_line import colors

cli = argparse.ArgumentParser(description=__doc__)
cli.add_argument("--shell", type=int, default=2)
cli.add_argument("--sample", action="store_true")
args = cli.parse_args()
if args.sample:
    F = Fraction
    a, b, q, beta = map(F, [5, 7, 2, 3])
else:
    from ers_rank_three_field import F, C

    a, b, q, beta, _ = map(F, C.gens())
s = (a, b, F(1))
t = q / beta
K = args.shell
assert 2 <= K <= 5
# Downward closed truncation: all first winding sectors in the indicated
# shell and the balanced charge (2,2,2) needed for both second energies.
D = {d for d in product(range(K + 1), repeat=3) if min(d) <= 1 or max(d) <= 2}
zero3 = (0, 0, 0)


@cache
def factors(lam, mu, col):
    # Exponents of Q and kappa in Shiraishi Def 1.1 (zero-based rows).
    out = Counter()
    for j, l in enumerate(lam):
        after = lam[j + 1] if j + 1 < len(lam) else 0
        for i in range(j + 1):
            if (j - i - col) % 3 == 0:
                u = mu[i] if i < len(mu) else 0
                for e in range(after - u, l - u):
                    out[e, j - i] += 1
    for j, l in enumerate(mu):
        after = mu[j + 1] if j + 1 < len(mu) else 0
        for i in range(j + 1):
            if (j - i + col + 1) % 3 == 0:
                v = lam[i] if i < len(lam) else 0
                for e in range(v - l, v - after):
                    out[e, i - j - 1] += 1
    return out


@cache
def H(i, j, l, h):
    M = q**l * s[j] / s[i]
    if i == j and l == 0:
        assert h
        L = (beta - 1) / h
        U = (1 + beta) / (2 * (beta - 1))
        log1 = h * U
        return L, log1, h * h * (F(1, 12) - U**2 / 2), -1
    B = beta * M
    return (
        (1 - B) / (1 - M),
        h * (M / (1 - M) - B / (1 - B)),
        F(h * h, 2) * (M / (1 - M) ** 2 - B / (1 - B) ** 2),
        0,
    )


def fterms(P):
    return [
        (H(i, j, l, h), n)
        for i, j in product(range(3), repeat=2)
        for (l, h), n in factors(P[i], P[j], j - i).items()
    ]


def ladd(vals):
    if not vals:
        return F(0)
    while len(vals) > 1:
        vals = [vals[i] + vals[i + 1] for i in range(0, len(vals) - 1, 2)] + (
            vals[-1:] if len(vals) % 2 else []
        )
    return vals[0]


# raw sums through the Laurent orders actually needed at each cyclic degree.
weights = {d: [[] for _ in range(3)] for d in D}
counts = Counter()
for degree in range(3 * K + 1):
    for P in colors(3, degree):
        d = [0] * 3
        for i, lam in enumerate(P):
            for j, l in enumerate(lam):
                d[(i + j) % 3] += l
        d = tuple(d)
        if d not in D:
            continue
        counts[d] += 1
        l = beta ** (-degree)
        fs = fterms(P)
        h = min(d)
        val = sum(z[3] * n for z, n in fs)
        assert val >= -h
        # For W_d only a finite part is needed; when d+1 is retained, one
        # additional term is needed for scalar constant-term division.
        up = (
            2 - h
            if tuple(i - min(d) for i in d) == zero3
            else int(tuple(i + 1 for i in d) in D)
        )
        for z, n in fs:
            l *= z[0] ** n
        if val <= up:
            weights[d][val + h].append(l)
        if val + 1 <= up:
            l1 = ladd([z[1] * n for z, n in fs])
            weights[d][val + 1 + h].append(l * l1)
        if val + 2 <= up:
            l2 = ladd([z[2] * n for z, n in fs])
            weights[d][val + 2 + h].append(l * (l2 + l1**2 / 2))
raw = {d: [ladd(group) for group in indices] for d, indices in weights.items()}
print("raw degrees ready", len(D), flush=True)
waves = {}
for d in sorted(D, key=sum):
    h = min(d)
    w = list(raw[d])
    for ell in range(1, h + 1):
        previous = waves[tuple(i - ell for i in d)]
        bal = raw[(ell,) * 3]
        for j in range(3):
            w[j] -= ladd([bal[z] * previous[j - z] for z in range(j + 1)])
    assert all(not w[j] for j in range(h)), ("stationary pole", d)
    waves[d] = w
f = {d: waves[d][min(d)] for d in D}


@cache
def coeff(I):
    A = {zero3: prod((s[i] for i in I), start=F(1))}

    def append(A, v, c):
        B = dict(A)
        for m, b in A.items():
            u = tuple(i + j for i, j in zip(m, v))
            while u in D:
                B[u] = B.get(u, F(0)) + (1 - c) * b
                u = tuple(i + j for i, j in zip(u, v))
        return B

    for i, j in product(I, set(range(3)) - set(I)):
        pos = tuple(int(min(i, j) <= h < max(i, j)) for h in range(3))
        c = t if i > j else 1 / t
        for l in range(K + 1):
            v = tuple(l + x for x in pos)
            if v in D:
                A = append(A, v, c)
            v = tuple(l - x for x in pos)
            if v in D:
                A = append(A, v, 1 / c)
    return A


energies = {}
for r in (1, 2):
    ens = [ladd([prod(s[i] for i in I) for I in combinations(range(3), r)])]
    for d in sorted(D, key=lambda d: (sum(d), d)):
        h = min(d)
        terms = []
        for I in combinations(range(3), r):
            for shift, z in coeff(I).items():
                u = tuple(i - j for i, j in zip(d, shift))
                if u in D and f[u]:
                    terms.append(z * q ** sum(u[(i - 1) % 3] - u[i] for i in I) * f[u])
        v = ladd(terms)
        if min(d) == max(d) and h > 0:
            ens.append(v)
        rhs = ladd([ens[j] * f[tuple(i - j for i in d)] for j in range(h + 1)])
        assert not v - rhs, ("eRS residual", r, d)
        print("passed", r, d, "diagrams", counts[d], flush=True)
    energies[r] = ens
print("Both eRS Hamiltonians verified on the whole truncation.", flush=True)
