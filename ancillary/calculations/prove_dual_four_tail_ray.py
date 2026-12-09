"""Prove four-row two-box coefficients with an arbitrary third partial-sum deficit.

Call with --prefix 1,1 for the first unbounded family. The defaults cover
first and second deficits 1 or 2. The variable S represents Q^m independently.
The lower bound on m is recorded from every terminal two-variable coefficient.
Smaller positive m are separately certified using the original finite branch.
At m=0 the dominance-face factorization also applies. No Fourier truncation
or numerical choices of parameters occur. Run with assertions enabled.
"""

from itertools import combinations, permutations, product
from functools import cache
from prove_dual_gl3_minor import (
    q,
    t,
    x,
    v,
    r,
    s,
    Z,
    plus,
    neg,
    th,
    one,
    prod,
    zero,
    canon,
)
from prove_dual_four_tail_outputs import (
    psi,
    cf,
    diff,
    tshift,
    qshift,
    universal as fixed,
)
from dual_minor_theta_interpolation import rec

# a3 = Q^mu3, a4=1. s now denotes Q^m. w=r is the unshifted gap.
THRESH = 0


def segment(h, fun):
    if h < 0:
        return prod(fun(j) ** -1 for j in range(h + 1, 1))
    return prod(fun(j) for j in range(1, h + 1))


def vpart(y):
    return th(y) / th(plus(y, diff(t, q)))


@cache
def twopart(a, d):
    # actual wave coefficient has transfer m+b, shifted bottom gap w Q^h;
    # divide by p_m(w) once. The normalized expression is meromorphic in s=Q^m.
    w = r
    h = diff(diff(a[0], a[1]), w)
    assert h[1:] == (0,) * 5
    h = h[0]
    b = -d[0]
    global THRESH
    THRESH = max(THRESH, -b)
    return (
        segment(b, lambda j: th(qshift(plus(t, s), j - 1)) / th(qshift(s, j)))
        * segment(h, lambda j: vpart(qshift(w, j)))
        / segment(h - b, lambda j: vpart(qshift(diff(w, s), j)))
    )


@cache
def coeff(a, d):
    assert sum(d) == 0
    if len(a) == 2:
        return twopart(a, d)
    if any(sum(d[:i]) > 0 for i in range(1, len(d) - 1)):
        return zero
    b = -d[0]
    ans = zero
    for L in product(range(b + 1), repeat=len(a) - 1):
        if sum(L) != b:
            continue
        e = tuple(h - j for h, j in zip(d[1:], L))
        c = coeff(tuple(qshift(y, j) for y, j in zip(a[1:], L)), e)
        if c:
            ans = ans + cf(a, L) * c
    return ans


def ac(a, row, h, z):
    P = zero
    for H in permutations(h):
        d = tuple(m - v for m, v in zip(row, H))
        w = coeff(a, d)
        if w:
            T = prod(
                th(plus(z, tshift(qshift(plus(ai, s, ds), di), hi)))
                for ai, hi, di, ds in zip(a, H, d, (0, 0, -1, 1))
            )
            sg = sum(i < j for k, i in enumerate(H) for j in H[k + 1 :]) % 2
            P = P + (-T if sg else T) * w
    return P


def universal(i, A=1, B=1):
    a = (x, v, r, Z)
    u = tuple(tshift(e, 3 - j) for j, e in enumerate(a))
    z = neg(u[i])
    top = (4, 3, 1, 0)
    delta = (3, 2, 1, 0)
    row = (4 - A, 3 + A - B, 1 + B, 0)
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


def verify_prefix(a, b):
    global THRESH
    THRESH = 0
    twopart.cache_clear()
    coeff.cache_clear()
    sizes = []
    for i in range(4):
        expression = universal(i, a, b)
        sizes.append(len(expression))
        rec(expression, tuple(range(6)))
    for m in range(1, THRESH):
        for i in range(4):
            rec(fixed(i, (a, b, m)), tuple(range(5)))
    print(
        (a, b),
        "all third deficits m >=",
        THRESH,
        "certified in one elliptic calculation, initial signed products",
        sizes,
        "smaller positive deficits checked separately",
        list(range(1, THRESH)),
        flush=True,
    )


if __name__ == "__main__":
    import argparse

    if not __debug__:
        raise SystemExit("Run this proof without -O.")
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--prefix", help="first two positive deficits, for example 1,1")
    args = parser.parse_args()
    prefixes = tuple(product((1, 2), repeat=2))
    if args.prefix:
        p = tuple(map(int, args.prefix.split(",")))
        if len(p) != 2 or min(p) < 1:
            parser.error("give two positive integers")
        prefixes = (p,)
    for a, b in prefixes:
        verify_prefix(a, b)
