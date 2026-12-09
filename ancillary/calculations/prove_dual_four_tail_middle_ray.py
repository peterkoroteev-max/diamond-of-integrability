"""Prove the two-box coefficient on four-particle rows of deficits (a,m,c).

The middle deficit m varies freely. M represents the independent character
Q^m throughout the elliptic interpolation. The other independent characters
are Q,t and the three determinant-reduced top parts. The two end deficits
control the finite number of terms before the central two-variable coefficient.

Requires Python 3.9+ and python-flint. Run without -O. The default covers the
three pairs up to reversal in {1,2}^2. For (2,m,2) complementing the
partitions supplies the other two necessary evaluations from roots 2 and 3.
Use --all-roots to check each of the four original nodes directly.
"""

from functools import cache
from itertools import permutations, combinations, product
from prove_dual_gl3_minor import (
    q,
    t,
    x,
    v,
    r,
    s as M,
    Z,
    plus,
    neg,
    th,
    zero,
    prod,
)
from prove_dual_four_tail_outputs import qshift, tshift, diff, cf, psi
from dual_minor_theta_interpolation import canon, rec


def Pr(a, step, n):
    """Product of step(a Q^j), 0 <= j < n, extended by reciprocals."""
    if n < 0:
        return Pr(qshift(a, n), step, -n) ** -1
    return prod(step(qshift(a, i)) for i in range(n))


def br(y):
    return th(tshift(y, 1)) / th(qshift(y, 1))


def hr(y):
    return th(y) / th(plus(y, diff(t, q)))


@cache
def pm(W, ell, k):
    """p_{m+k}(W Q^ell)/p_m(W) by cancellation at both endpoints."""
    return (
        Pr(M, br, k)
        * Pr(qshift(W, 1), hr, ell)
        / Pr(qshift(diff(W, M), 1), hr, ell - k)
    )


@cache
def coeff(ai, I, d):
    """The monomial offsets are d+(0,-m,m,0), relative to the raised input."""
    A = tuple(qshift(a, j) for a, j in zip(ai, I))
    W = diff(ai[1], ai[2])
    if d[0] > 0 or d[3] < 0:
        return zero
    val = zero
    for L in product(range(-d[0] + 1), repeat=3):
        if sum(L) != -d[0]:
            continue
        P = cf(A, L)
        b = tuple(qshift(y, l) for y, l in zip(A[1:], L))
        J = d[3] - L[2]
        if J < 0:
            continue
        # Invert the suffix and take x4 first, so its lowest exponent gives
        # the second bounded departure J. Inverting it back leaves x2,x3.
        C = tuple(map(neg, reversed(b)))
        for u in range(J + 1):
            V = (u, J - u)
            # after reverting x3,x2, remaining highest (a2+L0-V1,a3+L1-V0)
            ell = I[1] - I[2] + L[0] - L[1] - V[1] + V[0]
            k = L[0] - V[1] - d[1]
            val += P * cf(C, V) * pm(W, ell, k)
    return val


def gen(i, first=1, last=1):
    a = (x, v, r, Z)
    V = tuple(tshift(y, 3 - j) for j, y in enumerate(a))
    z = neg(V[i])

    def ac(I, H):
        row = (4 - first, 3 + first, 1 - last, last)
        res = zero
        for h in permutations(H):
            d = tuple(b - j - p for b, j, p in zip(row, I, h))
            p = coeff(a, I, d)
            if p:
                T = prod(
                    th(
                        plus(
                            z,
                            tshift(
                                plus(
                                    qshift(y, dj + j),
                                    M,
                                    (-1 if k == 1 else (1 if k == 2 else 0)),
                                ),
                                h0,
                            ),
                        )
                    )
                    for k, (y, j, dj, h0) in enumerate(zip(a, I, d, h))
                )
                sig = sum(k < l for i, k in enumerate(h) for l in h[i + 1 :]) % 2
                res += (-p if sig else p) * T
        return res

    ans = ac((0, 0, 0, 0), (4, 3, 1, 0))
    for ix in combinations(range(4), 2):
        if i not in ix:
            continue
        I = tuple(int(k in ix) for k in range(4))
        w = prod(psi(diff(V[j], V[k])) for k in ix for j in range(k) if j not in ix)
        w *= prod(
            th(plus(z, tshift(V[k], 1))) / th(plus(z, qshift(V[k], 1))) for k in ix
        )
        ans -= w * ac(I, (3, 2, 1, 0))
    return canon(ans)


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--ends", nargs=2, type=int, metavar=("A", "C"))
    parser.add_argument("--root", type=int, choices=range(1, 5))
    parser.add_argument("--all-roots", action="store_true")
    args = parser.parse_args()
    if not __debug__:
        raise SystemExit("Run this proof without -O.")
    cases = [tuple(args.ends)] if args.ends else [(1, 1), (1, 2), (2, 2)]
    if any(min(a, c) < 0 for a, c in cases):
        parser.error("The end deficits are nonnegative.")
    for a, c in cases:
        nodes = (1, 2) if (a, c) == (2, 2) and not args.all_roots else range(4)
        for j in [args.root - 1] if args.root else nodes:
            T = gen(j, a, c)
            print(
                "end deficits",
                a,
                c,
                "spectral root",
                j + 1,
                "signed products",
                len(T),
                flush=True,
            )
            rec(T, (0, 1, 2, 3, 4, 5))
            print("proved", (a, c, j + 1), flush=True)
