"""Certify the two-box coefficient for two independent outer deficits.

For (m,b,n) the spectral weights, X=Q^m, and Y=Q^n vary independently.
Use --central 1 for the first family, --central 2 for the second, and
--root 0 through 3 to run a single spectral evaluation. The printed lower
bounds for m,n make both long terminal products genuine partition products.
The smaller outer deficits follow from prove_dual_four_tail_ray.py,
complementation, and the dominance-face reduction. Requires python-flint
for the generic marked Weierstrass leaves. Run with assertions enabled.
"""

from itertools import permutations, combinations, product
from functools import cache
from prove_dual_gl3_minor import E, plus, neg
import dual_minor_theta_interpolation as eng

Z = (0,) * 7
q, t, x, v, r, X, Y = [tuple(int(i == j) for i in range(7)) for j in range(7)]


class Expr(E):
    """The existing theta-product dictionary with a seven-character unit."""

    def __add__(self, other):
        return Expr(super().__add__(other))

    def __neg__(self):
        return Expr(super().__neg__())

    def __mul__(self, other):
        return Expr(super().__mul__(other))

    def __pow__(self, k):
        if not k:
            return one
        if len(self) != 1:
            raise ValueError("Expected one nonzero theta product.")
        (u, f), c = next(iter(self.items()))
        if c not in (1, -1):
            raise ValueError("Expected unit coefficient.")
        return Expr(
            {
                (tuple(k * i for i in u), tuple((v, k * n) for v, n in f)): (
                    c if k % 2 else 1
                )
            }
        )


one = Expr({(Z, ()): 1})
zero = Expr()


def th(u):
    if u == Z:
        return zero
    if u < Z:
        return -Expr({(u, ()): 1}) * th(neg(u))
    return Expr({(Z, ((u, 1),)): 1})


def prod(terms):
    o = one
    for term in terms:
        o = o * term
    return o


def diff(a, b):
    return plus(a, b, -1)


def qshift(a, j):
    return plus(a, q, j)


def tshift(a, j):
    return plus(a, t, j)


@cache
def fr(a, h):
    if h < 0:
        return fr(qshift(a, h), -h) ** -1
    return prod(th(qshift(a, j + 1)) / th(tshift(qshift(a, j), 1)) for j in range(h))


@cache
def cf(a, L):
    o = one
    for i in range(len(L)):
        for j in range(i, len(L)):
            A = tshift(diff(a[i + 1], a[j + 1]), j - i)
            B = tshift(diff(a[i], a[j + 1]), j - i)
            o = o * fr(A, L[i] - L[j]) * fr(qshift(B, -L[j]), L[j]) / fr(A, L[i])
    return o


def psi(a):
    return th(plus(a, diff(t, q))) * th(diff(a, t)) / (th(a) * th(diff(a, q)))


def seg(k, fn):
    if k < 0:
        return prod(fn(i) ** -1 for i in range(k + 1, 1))
    return prod(fn(i) for i in range(1, k + 1))


def g(v):
    return th(v) / th(plus(v, diff(t, q)))


@cache
def relp(w, X, h, b):
    return (
        seg(b, lambda j: th(qshift(plus(t, X), j - 1)) / th(qshift(X, j)))
        * seg(h, lambda j: g(qshift(w, j)))
        / seg(h - b, lambda j: g(qshift(diff(w, X), j)))
    )


TMIN = [0, 0]


def vecq(z):
    assert z[1:] == (0,) * 6
    return z[0]


@cache
def coeff(a, d):
    # Row slopes with the chosen central deficit are (-m,m,-n,n).
    if len(a) == 2:
        b = -d[0]
        TMIN[1] = max(TMIN[1], -b)
        return relp(r, Y, vecq(diff(diff(*a), r)), b)
    b = -d[0]
    ans = zero
    if len(a) == 3:
        if b < 0:
            return zero
        for l in range(b + 1):
            L = (l, b - l)
            w = coeff(
                tuple(qshift(z, j) for z, j in zip(a[1:], L)),
                tuple(j - l for j, l in zip(d[1:], L)),
            )
            if w:
                ans = ans + cf(a, L) * w
        return ans
    # L1=m+b−J; next dominance forces d[1]−b+J<=0.
    for J in range(b - d[1] + 1):
        h0 = b - J
        TMIN[0] = max(TMIN[0], -h0)
        for l in range(J + 1):
            L = (h0, l, J - l)
            aa = (qshift(plus(a[1], X), h0), qshift(a[2], l), qshift(a[3], J - l))
            w = coeff(aa, tuple(j - h for j, h in zip(d[1:], L)))
            if not w:
                continue
            # (0,0) is the only long diagonal branching factor; the remainder is short.
            g12 = diff(x, v)
            C = relp(g12, X, vecq(diff(diff(a[0], a[1]), g12)), h0)
            # (i,j) with i>0 smaller branching coefficient of last 3 variables
            C = C * cf(a[1:], L[1:])
            for j in (1, 2):
                aj = tshift(diff(a[1], a[j + 1]), j)
                bj = tshift(diff(a[0], a[j + 1]), j)
                C = (
                    C
                    * fr(qshift(bj, -L[j]), L[j])
                    / fr(qshift(plus(aj, X), h0 - L[j]), L[j])
                )
            ans = ans + C * w
    return ans


def ac(a, row, cols, z):
    S = zero
    for h in permutations(cols):
        d = tuple(k - j for k, j in zip(row, h))
        W = coeff(a, d)
        if W:
            ty = [
                th(plus(z, tshift(qshift(plus(ai, xx, sg), di), hi)))
                for ai, hi, di, xx, sg in zip(a, h, d, (X, X, Y, Y), (-1, 1, -1, 1))
            ]
            e = sum(i < j for k, i in enumerate(h) for j in h[k + 1 :])
            S = S + (-W if e % 2 else W) * prod(ty)
    return S


def universal(i, B):
    a = (x, v, r, Z)
    u = tuple(tshift(e, 3 - j) for j, e in enumerate(a))
    z = neg(u[i])
    row = (4, 3 - B, 1 + B, 0)
    T0 = ac(a, row, (4, 3, 1, 0), z)
    for I in combinations(range(4), 2):
        if i not in I:
            continue
        b = tuple(qshift(y, int(j in I)) for j, y in enumerate(a))
        coef = prod(psi(diff(u[k], u[j])) for j in I for k in range(j) if k not in I)
        coef = coef * prod(
            th(plus(z, tshift(u[j], 1))) / th(plus(z, qshift(u[j], 1))) for j in I
        )
        newrow = tuple(h - int(j in I) for j, h in enumerate(row))
        T0 = T0 - coef * ac(b, newrow, (3, 2, 1, 0), z)
    return eng.canon(T0)


if __name__ == "__main__":
    import argparse

    if not __debug__:
        raise SystemExit("Run this proof without -O.")
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--central", type=int, help="fixed positive middle partial-sum difference")
    parser.add_argument("--describe", action="store_true", help="count signed products and give transfer bounds without asserting vanishing")
    parser.add_argument("--root", type=int, choices=range(4))
    args = parser.parse_args()
    if args.central is not None and args.central < 1:
        parser.error("--central must be positive")
    for B in (args.central,) if args.central else (1, 2):
        TMIN[:] = [0, 0]
        coeff.cache_clear()
        for i in (args.root,) if args.root is not None else range(4):
            expression = universal(i, B)
            if not args.describe:
                eng.rec(expression, tuple(range(7)))
            assert all(j <= B + 1 for j in TMIN)
            print(
                "central deficit",
                B,
                "spectral root",
                i + 1,
                "enumerated signed products" if args.describe else "proved in the stable range, initial signed products",
                len(expression),
                "sufficient lower bounds on both outer deficits",
                tuple(TMIN),
                flush=True,
            )
