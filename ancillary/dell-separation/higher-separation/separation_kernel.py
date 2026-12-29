"""Build the separation kernel directly from the theta-current equation.

Run with Python 3.10+, in the same directory as energy_checks.py and
localization_checks.py. No packages are needed. The kernel function takes
no eigenvalues, eigenfunctions, or localization data. It uses the entrywise
balanced normalization on the normalized transform U, not on U A_0^{-1}.
The input to the comparison is the full stationary fixed-point sum.
"""

from functools import lru_cache
from itertools import product, combinations
from energy_checks import Ring, e, below, grad, degrees, separated
from localization_checks import localized


def kernel(R, cut, alpha, Q, t):
    N = len(alpha)
    order = degrees(N, cut)
    z = (0,) * N
    # Position Vandermonde after removing its leading monomial.
    c = {z: 1}

    def theta_steps(a, b):
        for m in range(-cut - 1, cut + 2):
            g = tuple(e(m) + m * (a <= j < b) for j in range(N))
            if below(g, cut):
                yield g, m

    for a, b in combinations(range(N), 2):
        nc = {}
        for g, m in theta_steps(a, b):
            for x, w in c.items():
                y = tuple(r + s for r, s in zip(x, g))
                if below(y, cut):
                    nc[y] = nc.get(y, 0) + (-1 if m % 2 else 1) * w
        c = {g: w for g, w in nc.items() if w}

    @lru_cache(None)
    def theta(x):
        value = [0] * (R.w + 1)
        for r in range(-R.w - 1, R.w + 3):
            if e(r) <= R.w:
                value[e(r)] = R.red(value[e(r)] + R.power(-x, r))
        return tuple(value)

    @lru_cache(None)
    def entry(beta, h):
        r = R.one
        for y in beta:
            r = R.mul(r, theta(R.red(h * y)))
            if r == R.zero:
                break
        return r

    @lru_cache(None)
    def zero_mode(beta):
        cur = {0: R.one}
        for y in beta:
            nxt = {}
            for k, r in cur.items():
                for j in range(-R.w - 1, R.w + 3):
                    if e(j) > R.w:
                        continue
                    val = R.power(y, j)
                    v = (0,) * e(j) + tuple(R.red(val * w) for w in r[: R.w + 1 - e(j)])
                    nxt[k + j] = R.add(nxt.get(k + j, R.zero), v)
            cur = nxt
        return cur[0]

    def scale(n, r):
        return tuple(R.red(n * v) for v in r)

    starts = {}
    for x in order:
        a = grad(x)
        starts[x] = []
        for g, w in c.items():
            y = tuple(r + s for r, s in zip(x, g))
            if below(y, cut):
                b = tuple(
                    R.red(v * R.power(Q, j) * R.power(t, l))
                    for v, j, l in zip(alpha, a, grad(g))
                )
                starts[x].append((y, w, b, zero_mode(b)))
        assert sum(y == x for y, _, _, _ in starts[x]) == 1
    ends = {}
    for y in order:
        for i in range(N - 1):
            ends[y, i] = []
            for g, m in theta_steps(i, N - 1):
                r = tuple(v - w for v, w in zip(y, g))
                if min(r) < 0:
                    continue
                h = R.red(
                    R.power(alpha[i], -1) * R.power(Q, -grad(r)[i]) * R.power(t, -m)
                )
                ends[y, i].append((r, -1 if m % 2 else 1, h))
    # Sites form a downward closed box. The same difference and initial
    # frequency give the same coefficient when translated by a balanced degree.
    raw, transform = {}, {}
    n_residual = 0
    for span in order:
        dif = grad(span)
        for x in product(*(range(cut + 1 - v) for v in span)):
            y = tuple(r + s for r, s in zip(x, span))
            pivots = []
            rhs = []
            for i in range(N - 1):
                res = R.zero
                for r, sign, h in ends[y, i]:
                    for b, c0, beta, _ in starts[x]:
                        if r == y and b == x:
                            piv = entry(beta, h)
                            continue
                        old = raw.get((r, b))
                        if old is not None and old != R.zero:
                            term = entry(beta, h)
                            if term != R.zero:
                                res = R.add(res, scale(sign * c0, R.mul(term, old)))
                pivots.append(piv)
                rhs.append(res)
            total = R.zero
            for b, c0, beta, v in starts[x]:
                if b == x:
                    a0 = v
                elif (y, b) in raw:
                    total = R.add(total, scale(c0, R.mul(v, raw[y, b])))
            if any(dif):
                i = next(i for i in range(N - 1) if dif[i])
                val = R.div(scale(-1, rhs[i]), pivots[i])
            else:
                target = R.one if span == z else R.zero
                val = R.div(R.add(target, total, -1), a0)
            for r, pivot in zip(rhs, pivots):
                assert R.add(r, R.mul(val, pivot)) == R.zero, (x, y, "incompatible row")
                n_residual += 1
            raw[y, x] = val
            transform[y, x] = R.add(total, R.mul(a0, val))
    print(
        "  Direct kernel:",
        len(transform),
        "entries,",
        n_residual,
        "row tests, all passed",
    )
    return transform


def run(cut, w, prime, Q, t, first):
    R = Ring(w, prime)
    last = 1
    for a in first:
        last = R.red(last * R.power(a, -1))
    alpha = (*first, last)
    N = len(alpha)
    print(
        f"N={N}, cutoff={cut}, omega=0..{w}, Q={Q}, t={t}, alpha={alpha}, field={prime or 'rationals'}",
        flush=True,
    )
    U = kernel(R, cut, alpha, Q, t)
    local = localized(R, cut, Q, t, tuple(R.power(a, -1) for a in alpha))
    image = {d: R.zero for d in local}
    for (y, x), v in U.items():
        image[y] = R.add(image[y], R.mul(v, local[x]))
    # Generate scalar solutions independently from the balanced equations.
    _, rows = separated(R, cut, Q, t, alpha)
    f = {(0,) * N: R.one}
    for i, scalar in enumerate(rows[:-1]):
        g = {}
        for (m, n), v in scalar.items():
            for d, u in f.items():
                a = tuple(y + (m if i <= j < N - 1 else n) for j, y in enumerate(d))
                if below(a, cut):
                    g[a] = R.add(g.get(a, R.zero), R.mul(u, v))
        f = g
    C = [image[(j,) * N] for j in range(cut + 1)]
    assert C[0] == R.one
    for d, v in image.items():
        r = R.zero
        for j in range(min(d) + 1):
            r = R.add(r, R.mul(C[j], f.get(tuple(x - j for x in d), R.zero)))
        if v != r:
            raise AssertionError(("product", d, v, r))
    print(
        "  Passed",
        len(image) * (w + 1),
        "image coefficients including every mixed winding in the box.",
    )
    print("  [p] of scalar normalization:", C[1])
    print(
        "  First interior root coefficient (input, output), omega=0:",
        local[(1,) + (0,) * (N - 1)][0],
        image[(1,) + (0,) * (N - 1)][0],
        flush=True,
    )


if __name__ == "__main__":
    run(1, 1, None, 4, 9, (5, 7, 11))
    run(3, 3, 1000000007, 9, 25, (2, 7, 11))
    run(2, 3, 1000000009, 25, 4, (3, 7, 11, 13))
    run(1, 2, 1000000007, 4, 9, (5, 7, 11, 13, 17))
