"""Two-particle DELL, position degree two or three and momentum degree one.

All chamber exponents, including the boundary, and all parameter values
are certified by identities over a rational function field. Requires
python-flint and SymPy. Colors and stationary normalization are those
of the complete first-winding calculation.
"""

from functools import cache
from math import prod
from check_dell_first_mixed_identity import (
    J,
    F,
    C,
    a,
    Q,
    t,
    x,
    beta,
    w,
    B,
    K,
    e0,
    check,
    h,
)
from check_ers_shiraishi_second_winding import table

Z = J(0)
O = J(1)
two = J(2)
limit = 2


@cache
def factor(i, l, s, v):
    M = a**i * Q**l * x**s
    S = (1 - beta) * (M - 1 / (beta * M))
    S1 = v * (1 - beta) * (M + 1 / (beta * M))
    S2 = v * v * S / 2
    S3 = v * v * S1 / 6
    if (i, l, s) == (0, 0, 0):
        assert v
        D = (1 + beta) / (2 * (beta - 1))
        return (
            (beta - 1) / v * (1 + w * S),
            v * D + w * S1,
            v * v * (1 / J(12) - D**2 / 2) + w * S2,
            v**3 * (D**3 / 3 - D / 12) + w * S3,
            -1,
        )
    U = beta * M
    return (
        h(M),
        v * (M / (1 - M) - U / (1 - U)) + w * S1,
        v * v * (M / (1 - M) ** 2 - U / (1 - U) ** 2) / 2 + w * S2,
        v**3 * (M * (1 + M) / (1 - M) ** 3 - U * (1 + U) / (1 - U) ** 3) / 6 + w * S3,
        0,
    )


@cache
def raw(m, k, sign):
    out = [Z] * (limit + 1)
    for row in table(m, k):
        L = beta ** (-2 * k)
        D = Z
        E = Z
        T = Z
        order = 0
        for i, l, s, v, n in row:
            c, d, e, u, o = factor(sign * i, l, s, v)
            L = L * c**n
            D = D + n * d
            E = E + n * e
            if limit >= 3:
                T = T + n * u
            order += n * o
        assert order >= -k
        jet = [L, L * D, L * (E + D**2 / 2)]
        if limit >= 3:
            jet.append(L * (T + D * E + D**3 / 6))
        for j in range(limit + 1):
            h = j - k - order
            if 0 <= h <= limit:
                out[j] = out[j] + jet[h]
    return out


@cache
def G(m, k, sign, exp):
    if not k:
        return O if not exp else Z
    if m == 0 or exp < -k or exp > limit - k:
        return Z
    g = raw(m, k, sign)[k + exp] - raw(0, k, sign)[k + exp]
    for l in range(1, k):
        for v in range(-l, min(exp, limit - l) + 1):
            g = g - raw(0, l, sign)[l + v] * G(m, k - l, sign, exp - v)
    return g


@cache
def regular(m, k, s):
    for l in range(1, k + 1):
        for exp in range(-l, 0):
            z = G(m, l, s, exp)
            assert not z.f and not z.d, (m, k, s, exp)
    return True


@cache
def f(m, k, s=1):
    if k < 0:
        return Z
    if m < 0:
        return f(-m, k + m, -s)
    regular(m, k, s)
    c = prod((h(1 / Q**i) * h(a**s / Q**i) / beta for i in range(1, m + 1)), start=O)
    return G(m, k, s, 0) * c


def shift(y, j):  # x -> x/Q**j, q is generator 2, x is generator 4
    def conv(P):
        T = P.to_dict()
        d = min((e[2] - j * e[4] for e in T), default=0)
        return (
            C.from_dict(
                {(u, v, l - j * i - d, b, i): n for (u, v, l, b, i), n in T.items()}
            ),
            d,
        )

    def sh(z):
        n, dn = conv(z.n)
        d, dd = conv(z.d)
        return F(n * C.gen(2) ** max(dn - dd, 0), d * C.gen(2) ** max(dd - dn, 0))

    return J(sh(y.f), sh(y.d))


def hh(j):
    return j * (j - 1) // 2


def fund(j, z):  # generator with shift weight z*t**j, plus its reflected weight
    u = z * t**j
    return u + a / u


def rr(v):
    return h(1 / v) * h(a / v) / beta


def run():
    from fractions import Fraction

    for d in range(1, limit + 1):
        rows = table(None, d)
        ex = {Fraction(-l, s) for row in rows for i, l, s, v, n in row if i == 0 and s}
        assert len(rows) == (4, 14, 40)[d - 1] and ex == set(range(-d, d))
    energies = [e0]
    for k in range(1, limit + 1):
        for m in [0, *[i for i in range(-k, 4) if i]]:
            residual = Z
            for j in range(-2, 4):
                d = k - hh(j)
                z = Q ** (m - j)
                if d < 0:
                    continue
                acc = fund(j, z) * f(m - j, d)
                for i in range(min(len(energies) - 1, d) + 1):
                    acc = acc - energies[i] * B(-j, z) * f(m - j, d - i)
                residual = residual + (-1 if j % 2 else 1) * acc
            if not m:
                energies.append(residual / B(0, O))
            else:
                assert not residual.f and not residual.d, (
                    k,
                    m,
                    residual.f.stats(),
                    residual.d.stats(),
                )
        print("finite modes and energy at position degree", k, flush=True)
    regular(None, limit, 1)
    gs = [G(None, k, 1, 0) for k in range(limit + 1)]
    print(
        "pole cancellation for all stable modes at position degree", limit, flush=True
    )
    residual = Z
    for j in range(-2, 4):
        d = limit - hh(j)
        z = x / Q**j
        if d < 0:
            continue
        rel = (
            prod((rr(x * Q**i) for i in range(1, 1 - j)), start=O)
            if j < 0
            else 1 / prod((rr(x / Q**i) for i in range(j)), start=O)
        )
        acc = fund(j, z) * shift(gs[d], j)
        for i in range(d + 1):
            acc = acc - energies[i] * B(-j, z) * shift(gs[d - i], j)
        residual = residual + (-1 if j % 2 else 1) * rel * acc
    check("position degree " + str(limit) + " all modes", residual)


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--degree", choices=(2, 3), type=int, default=2)
    limit = parser.parse_args().degree
    run()
