"""Exact ray certificates for the rank-three affine Laumon eigenfunction.
Cyclic degrees (M,b,c) have either one long coordinate or are bounded.
Shifting the chamber cut permutes the cyclic degrees and the framings.
"""

import argparse
from collections import Counter, defaultdict
from functools import cache
from fractions import Fraction
from itertools import product, combinations
from math import prod
from ers_rank_three_field import F, C
from check_wilson_fundamental_normalization import partitions
from check_ers_wilson_full_line import colors

parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument("--width", type=int, default=2, choices=range(1, 5))
parser.add_argument("--sample", action="store_true")
args = parser.parse_args()
a, b, q, be, x = map(F, C.gens())
if args.sample:
    a, b, q, be = map(F, [5, 7, 2, 3])
s = (a, b, F(1))
t = q / be


def add(L):
    L = list(L)
    if not L:
        return F(0)
    while len(L) > 1:
        L = [L[i] + L[i + 1] for i in range(0, len(L) - 1, 2)] + (
            L[-1:] if len(L) % 2 else []
        )
    return L[0]


@cache
def triples(b, c, m=None):
    R = []
    for total in range(b + c, b + 2 * c + 1):
        for U in colors(3, total):
            oc = [0] * 3
            for i, part in enumerate(U):
                for j, v in enumerate(part):
                    oc[(max(i, 1) + j) % 3] += v
            if oc[1:] != [b, c]:
                continue
            off = oc[0]
            if m is not None and m - off < (U[0][0] if U[0] else 0):
                continue
            head = (1, -off) if m is None else (0, m - off)
            A = ((head,) if head != (0, 0) else ()) + tuple((0, v) for v in U[0])
            R.append((A, tuple((0, v) for v in U[1]), tuple((0, v) for v in U[2])))
    return R


@cache
def endpoint(P):
    E = Counter()
    for i, j in product(range(3), repeat=2):
        for side, (L, M) in enumerate(((P[i], P[j]), (P[j], P[i]))):
            for n, W in enumerate(L):
                T = L[n + 1] if n + 1 < len(L) else (0, 0)
                for k in range(n + 1):
                    V = M[k] if k < len(M) else (0, 0)
                    if not side:
                        if (n - k - j + i) % 3:
                            continue
                        lo, hi, H = (
                            (T[0] - V[0], T[1] - V[1]),
                            (W[0] - V[0], W[1] - V[1]),
                            n - k,
                        )
                    else:
                        if (n - k + j - i + 1) % 3:
                            continue
                        lo, hi, H = (
                            (V[0] - W[0], V[1] - W[1]),
                            (V[0] - T[0], V[1] - T[1]),
                            k - n - 1,
                        )
                    D = (int(j == 0) - int(i == 0), int(j == 1) - int(i == 1), H)
                    E[*D, *lo] += 1
                    E[*D, *hi] -= 1
    return E


@cache
def reduced(B, Cc, m=None):
    L = []
    head = (1, 0) if m is None else (0, m)
    base = endpoint((((head,) if head != (0, 0) else ()), (), ()))
    for p in triples(B, Cc, m):
        ends = endpoint(p).copy()
        ends.subtract(base)
        st = defaultdict(dict)
        for (i, j, H, S, l), n in ends.items():
            if n:
                st[i, j, H, S][l] = n
        row = []
        for (i, j, H, S), ints in st.items():
            v = 0
            for l in range(min(ints), max(ints) + 1):
                v += ints.get(l, 0)
                if v:
                    row.append((i, j, S, l, H, v))
            assert not v
        L.append(row)
    return L


@cache
def factor(i, j, S, l, H):
    z = a**i * b**j * x**S * q**l
    if not (i or j or S or l):
        assert H
        return (be - 1) / H, H * (1 + be) / (2 * (be - 1)), -1
    return (1 - be * z) / (1 - z), H * (z / (1 - z) - be * z / (1 - be * z)), 0


@cache
def raw(B, Cc, m=None, qshift=0):
    vals = [[], []]
    for row in reduced(B, Cc, m):
        l = be ** (-B - Cc)
        logs = []
        v = 0
        for i, j, S, e, H, n in row:
            M, D, k = factor(i, j, S, e + qshift * S, H)
            l *= M**n
            logs.append(D * n)
            v += k * n
        assert v >= -1
        if v in (-1, 0):
            vals[v + 1].append(l)
        if v == -1:
            vals[1].append(l * add(logs))
    return tuple(map(add, vals))


@cache
def R(Z):
    return (1 - be / Z) / (1 - 1 / Z) * (1 - be * a / b / Z) / (1 - a / b / Z) / be


def base(n):
    return prod((R(q**i) for i in range(1, n + 1)), start=F(1))


@cache
def f(B, Cc, m, off):  # divided by c_{m} at finite m, or c_{M+off} for formal x
    if B < 0 or Cc < 0 or (m is not None and m < 0):
        return F(0)
    p, v = raw(B, Cc, m, off)
    if min(B, Cc) > 0 and (m is None or m >= 1):
        # Subtract raw balanced weight times c_{M-1}(kappa)/c_M(kappa) times H_{B-1,C-1}.
        # The quotient is regular because one of the short colours is now zero.
        Z = x * q**off if m is None else q**m
        # Its linear term includes the derivative of the framing denominator.
        # Derivative log of 1/R_kappa at v=0.
        z = a / b / Z
        D = z / (1 - z) - be * z / (1 - be * z)
        # evaluate H_{B-1,C-1} and its first derivative directly at the shifted base
        # using the original reduced lists. Here no singular term can occur.
        fp = F(0)
        der = F(0)
        for row in reduced(B - 1, Cc - 1, None if m is None else m - 1):
            l = be ** (-B - Cc + 2)
            logs = []
            for i, j, S, e, H, n in row:
                M, ld, val = factor(i, j, S, e + (off - 1) * S, H)
                assert not val
                l *= M**n
                logs.append(ld * n)
            fp += l
            der += l * add(logs)
        bp, bv = raw(1, 1, 1, 0)
        bp *= base(1)
        bv *= base(1)
        # raw(1,1,1) is already divided by c_1(kappa), so restore its linear term.
        z1 = a / b / q
        bv += bp * (-1) * (z1 / (1 - z1) - be * z1 / (1 - be * z1))
        v -= (bv * fp + bp * (D * fp + der)) / R(Z)
        p -= bp * fp / R(Z)
    assert not p, ("pole", B, Cc, m, off)
    return v


def full(d):
    if min(d) < 0:
        return F(0)
    return f(d[1], d[2], d[0], 0) * base(d[0])


@cache
def rel(u):  # c_{M-u}/c_M
    if u >= 0:
        return 1 / prod((R(x / q**i) for i in range(u)), start=F(1))
    return prod((R(x * q**i) for i in range(1, 1 - u)), start=F(1))


pairs = ((0, 1), (1, 2), (0, 2))


def theta(r, d, energy):
    M, B, Cc = d
    L = []
    for J in product(range(-3, 5), repeat=3):
        h = sum(j * (j - 1) // 2 for j in J)
        v = (h + J[0] + J[2], h + J[1] + J[2], h)
        n = (None if M is None else M - v[0], B - v[1], Cc - v[2])
        if n[1] < 0 or n[2] < 0 or (M is not None and n[0] < 0):
            continue
        if M is None:
            W = f(n[1], n[2], None, -v[0]) * rel(v[0])
        else:
            W = full(n)
        for I in combinations(range(3), r):
            expo = sum((n[(i - 1) % 3] or 0) - (n[i] or 0) for i in I)
            z = q**expo
            if M is None:
                z *= (x / q ** v[0]) ** (int(1 in I) - int(0 in I))
            e = sum(j * (int(vv in I) - int(uu in I)) for j, (uu, vv) in zip(J, pairs))
            L.append((-1 if sum(J) % 2 else 1) * prod(s[i] for i in I) * t**e * z * W)
        for i, ee in enumerate(energy):
            y = (None if M is None else n[0] - i, n[1] - i, n[2] - i)
            if y[1] < 0 or y[2] < 0 or (M is not None and y[0] < 0):
                continue
            V = (
                full(y)
                if M is not None
                else f(y[1], y[2], None, -v[0] - i) * rel(v[0] + i)
            )
            L.append(-(-1 if sum(J) % 2 else 1) * ee * V)
    return add(L)


@cache
def start(B, Cc):
    # Here r is a row index. No shift-dependent denominator can develop a new
    # zero at a larger M: the remaining factors have nontrivial framing, or
    # require beta to be a power of Q, which is excluded in the rational field.
    ints = []
    for P, row in zip(triples(B, Cc), reduced(B, Cc)):
        head_shift = P[0][0][1]
        ints.append((P[0][1][1] if len(P[0]) > 1 else 0) - head_shift)
        for i, j, S, l, H, n in row:
            if not i and not j and S:
                exc = Fraction(-l, S)
                if exc.denominator == 1:
                    ints.append(exc.numerator + 1)
    if B and Cc:
        ints.append(1 + start(B - 1, Cc - 1))
    return max([0, *ints])


def threshold(B, Cc):
    A = []
    for J in product(range(-3, 5), repeat=3):
        h = sum(j * (j - 1) // 2 for j in J)
        v = (h + J[0] + J[2], h + J[1] + J[2], h)
        for ell in (0, 1):
            b0, c0 = B - v[1] - ell, Cc - v[2] - ell
            if min(b0, c0) >= 0:
                A.append(v[0] + ell + start(b0, c0))
    return max(A)


def exchange(B, Cc):
    # Exchanging the first bounded tail with the next complete partition gives
    # (a,b,x)->(kappa*b,a/kappa,kappa*b*x/a). Compare every multiplicity.
    R = {
        (P[0][0], P[0][1:], P[1], P[2]): z
        for P, z in zip(triples(B, Cc), reduced(B, Cc))
    }
    for (head, U, V, W), row in R.items():
        assert sorted(
            (j - S, i + S, S, l, H + i - j + S, n) for i, j, S, l, H, n in row
        ) == sorted(R[head, V, U, W])


for r in (1, 2):
    E0 = add(prod(s[i] for i in I) for I in combinations(range(3), r))
    E1 = theta(r, (1, 1, 1), [E0])
    for B in range(args.width + 1):
        for Cc in range(args.width + 1):
            if min(B, Cc) > 1:
                continue
            exchange(B, Cc)
            cut = threshold(B, Cc)
            # Explicitly check all bounded exceptions and the rational tail.
            for m in range(cut):
                assert not theta(r, (m, B, Cc), [E0, E1]), ("edge", r, m, B, Cc)
            assert not theta(r, (None, B, Cc), [E0, E1]), ("tail", r, B, Cc)
            print(
                f"r={r}, short charges ({B},{Cc}): {len(triples(B,Cc))} stable shapes; cutoff {cut}; all finite checks and rational tail passed.",
                flush=True,
            )
