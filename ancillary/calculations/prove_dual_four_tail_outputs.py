"""Prove the four-particle two-box coefficient for fixed partial-sum differences.

The input partition is arbitrary. After multiplying out its common determinant
power, x,v,r are independent characters specializing to the three Q powers of
its parts. A row of the alternating output is delta + mu + (1,1,0,0)
minus sum d_i(e_i-e_{i+1}). At fixed d, branching requires only bounded
departures from the minimal interlacing tail. No theta series is truncated.

Default: all eight positive triples with entries at most two, using
python-flint for the 2-variable rational function calculations. Give
--deficits 1,1,1 for the standard-library-only certificate for the first row.
Run with assertions enabled.
"""

from itertools import permutations, combinations, product
from functools import cache
from prove_dual_gl3_minor import q, t, x, v, r, Z, plus, neg, th, one, zero, prod, canon


def qshift(a, i):
    return plus(a, q, i)


def tshift(a, i):
    return plus(a, t, i)


def diff(a, b):
    return plus(a, b, -1)


@cache
def fr(a, h):  # Finite f(a Q^h)/f(a), in additive exponent vectors.
    if not h:
        return one
    if h < 0:
        return fr(qshift(a, h), -h) ** -1
    return prod(th(qshift(a, j + 1)) / th(tshift(qshift(a, j), 1)) for j in range(h))


@cache
def cf(a, L):
    """Coefficient of the tail (lambda[1:] + L) in the monic branch."""
    n = len(a)
    out = one
    for i in range(n - 1):
        for j in range(i, n - 1):
            A = tshift(diff(a[i + 1], a[j + 1]), j - i)
            B = tshift(diff(a[i], a[j + 1]), j - i)
            out = out * fr(A, L[i] - L[j]) * fr(qshift(B, -L[j]), L[j]) / fr(A, L[i])
    return out


@cache
def coeff(a, d):
    """Coefficient at the exponent lambda + d, continued from separated parts."""
    assert sum(d) == 0
    if any(sum(d[:i]) > 0 for i in range(1, len(d))):
        return zero
    if len(d) == 1:
        return one
    b = -d[0]
    ans = zero
    for L in product(range(b + 1), repeat=len(a) - 1):
        if sum(L) != b:
            continue
        e = tuple(h - j for h, j in zip(d[1:], L))
        w = coeff(tuple(qshift(y, j) for y, j in zip(a[1:], L)), e)
        if w:
            ans = ans + cf(a, L) * w
    return ans


def psi(a):
    return th(plus(a, diff(t, q))) * th(diff(a, t)) / (th(a) * th(diff(a, q)))


def ac(a, row, h, z):
    """Coefficient of the output with exponent lambda + row for columns h."""
    P = zero
    for H in permutations(h):
        d = tuple(m - v for m, v in zip(row, H))
        w = coeff(a, d)
        if w:
            T = prod(
                th(plus(z, tshift(qshift(ai, di), hi))) for ai, hi, di in zip(a, H, d)
            )
            sg = sum(i < j for k, i in enumerate(H) for j in H[k + 1 :]) % 2
            P = P + (-T if sg else T) * w
    return P


def universal(i, ds=(1, 1, 1)):
    """Clear the difference of the two evaluated coefficients at spectral root i."""
    a = (x, v, r, Z)
    u = tuple(tshift(e, 3 - j) for j, e in enumerate(a))
    z = neg(u[i])
    top = (4, 3, 1, 0)
    delta = (3, 2, 1, 0)
    row = tuple(c + d - e for c, d, e in zip(top, (0,) + ds, ds + (0,)))
    result = ac(a, row, top, z)
    for I in combinations(range(4), 2):
        if i not in I:
            continue
        b = tuple(qshift(y, int(j in I)) for j, y in enumerate(a))
        coef = prod(psi(diff(u[k], u[j])) for j in I for k in range(j) if k not in I)
        coef = coef * prod(
            th(plus(z, tshift(u[j], 1))) / th(plus(z, qshift(u[j], 1))) for j in I
        )
        newrow = tuple(h - int(j in I) for j, h in enumerate(row))
        result = result - coef * ac(b, newrow, delta, z)
    return canon(result)


if __name__ == "__main__":
    import argparse

    if not __debug__:
        raise SystemExit("Run this proof without -O.")
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--deficits", help="one triple, e.g. 1,1,1")
    args = parser.parse_args()
    cases = tuple(product((1, 2), repeat=3))
    if args.deficits:
        d = tuple(map(int, args.deficits.split(",")))
        if len(d) != 3 or min(d) < 0:
            parser.error("give three nonnegative integers")
        cases = (d,)
    for d in cases:
        sizes = []
        for i in range(4):
            F = universal(i, d)
            sizes.append(len(F))
            if d == (1, 1, 1):
                from prove_dual_gl3_minor import prove

                prove(F, (0, 1, 2, 3, 4))
            else:
                from dual_minor_theta_interpolation import rec

                rec(F, (0, 1, 2, 3, 4))
        print(
            d,
            "four root evaluations proved, initial signed product counts",
            sizes,
            flush=True,
        )
