"""Direct Laumon localization and comparison to the DELL particle wave.

Run with Python 3.10+, standard library, assertions enabled.
Keep energy_checks.py in this directory. Adapted from the three-particle
laumon_fixed_points.py. Uses Shiraishi's tangent weights in zero-based
rows (arXiv:1903.07495, Def. 1.1), with the elliptic and per-box
normalizations of the Diamond. The procedure localized() uses no
Hamiltonians or energies. The comparison step uses only particle().
"""

from functools import lru_cache
from itertools import product
from energy_checks import Ring, particle


@lru_cache(None)
def partition_rows(cutoff, color, ceiling):
    yield_list = [((0,) * len(cutoff), ())]
    for size in range(1, min(ceiling, cutoff[color]) + 1):
        remaining = list(cutoff)
        remaining[color] -= size
        for d, tail in partition_rows(
            tuple(remaining), (color + 1) % len(cutoff), size
        ):
            w = list(d)
            w[color] += size
            yield_list.append((tuple(w), (size,) + tail))
    return yield_list


@lru_cache(None)
def tangent(lam, mu, col, N):
    seq = []
    for j, l in enumerate(lam):
        after = lam[j + 1] if j + 1 < len(lam) else 0
        for i in range(j + 1):
            if (j - i - col) % N == 0:
                u = mu[i] if i < len(mu) else 0
                seq.extend((e, j - i) for e in range(after - u, l - u))
    for j, l in enumerate(mu):
        after = mu[j + 1] if j + 1 < len(mu) else 0
        for i in range(j + 1):
            if (j - i + col + 1) % N == 0:
                v = lam[i] if i < len(lam) else 0
                seq.extend((e, i - j - 1) for e in range(v - l, v - after))
    return tuple(seq)


def localized(R, K, Q, t, s):
    """Work in jets in eps=kappa-1 with coefficients in the omega ring R.

    At cyclic degree d multiply each raw coefficient by eps^min(d).
    This regularizes every fixed point. Since min(d-l)=min(d)-l, scalar
    division is ordinary convolution of regular jets, to order K.
    """
    N = len(s)
    beta = R.red(Q * R.power(t, -1))
    empty = (R.zero,) * (K + 1)
    unit = (R.one,) + empty[1:]

    def add(x, y, sign=1):
        return tuple(R.add(a, b, sign) for a, b in zip(x, y))

    def mul(x, y):
        c = list(empty)
        for i, v in enumerate(x):
            if v == R.zero:
                continue
            for j in range(K + 1 - i):
                if y[j] != R.zero:
                    c[i + j] = R.add(c[i + j], R.mul(v, y[j]))
        return tuple(c)

    @lru_cache(None)
    def theta(x, h):
        # theta_omega(x * (1+eps)^h) through one extra order for simple poles
        c = [[0] * (R.w + 1) for _ in range(K + 2)]
        for m in range(-R.w - 1, R.w + 3):
            w = m * (m - 1) // 2
            if w > R.w:
                continue
            v = R.power(-x, m)
            binom = 1
            for j in range(K + 2):
                c[j][w] = R.red(c[j][w] + binom * v)
                binom = binom * (h * m - j) // (j + 1)
        return tuple(map(tuple, c))

    @lru_cache(None)
    def ratio(i, j, e, h):
        x = R.red(s[j] * R.power(s[i], -1) * R.power(Q, e))
        pole = int(x == 1)
        if pole:
            assert i == j and e == 0 and h != 0
        num = theta(R.red(beta * x), h)
        den = theta(x, h)[pole:]
        quot = []
        for n in range(K + 1):
            v = num[n]
            for m in range(n):
                v = R.add(v, R.mul(quot[m], den[n - m]), -1)
            quot.append(R.div(v, den[0]))
        return pole, tuple(quot)

    @lru_cache(None)
    def pair(i, j, lam, mu):
        poles = 0
        value = unit
        for l, h in tangent(lam, mu, j - i, N):
            v, term = ratio(i, j, l, h)
            poles += v
            value = mul(value, term)
        return poles, value

    raw = {d: empty for d in product(range(K + 1), repeat=N)}
    count = 0

    def accumulate(shapes, remaining, poles, value):
        # When appending one partition, evaluate just the ordered pairs
        # involving this partition and one of the preceding partitions.
        nonlocal count
        i = len(shapes)
        if i == N:
            count += 1
            d = tuple(K - x for x in remaining)
            shift = min(d) - poles
            assert shift >= 0
            b = R.power(beta, -sum(d))
            scaled = empty[:shift] + tuple(
                tuple(R.red(z * b) for z in col) for col in value[: K + 1 - shift]
            )
            raw[d] = add(raw[d], scaled)
            return
        for deg, lam in partition_rows(remaining, i, K):
            extended = shapes + (lam,)
            weight = value
            exponent = poles
            for a, b in (
                [(i, i)] + [(i, j) for j in range(i)] + [(j, i) for j in range(i)]
            ):
                p, factor = pair(a, b, extended[a], extended[b])
                exponent += p
                if factor != unit:
                    weight = mul(weight, factor)
            accumulate(
                extended, tuple(d - c for d, c in zip(remaining, deg)), exponent, weight
            )

    accumulate((), (K,) * N, 0, unit)
    assert raw[(0,) * N] == unit
    normalized = {}
    for d in sorted(raw, key=sum):
        v = raw[d]
        for l in range(1, min(d) + 1):
            rest = tuple(n - l for n in d)
            v = add(v, mul(raw[(l,) * N], normalized[rest]), -1)
        assert v[: min(d)] == empty[: min(d)], ("stationary pole", d)
        normalized[d] = v
    print("  Geometric sum:", count, "colored fixed points, stationary poles canceled")
    return {d: v[min(d)] for d, v in normalized.items()}


def check(geom, omega_max, prime, Q, t, initial):
    R = Ring(omega_max, prime)
    last = 1
    for x in initial:
        last = R.red(last * R.power(x, -1))
    alpha = (*initial, last)
    print(
        f"N={len(alpha)}, Q={Q}, t={t}, alpha={alpha}, field={prime or 'rationals'}",
        flush=True,
    )
    s = tuple(R.power(x, -1) for x in alpha)
    local = localized(R, geom, Q, t, s)
    _, wave = particle(R, geom, Q, t, alpha)
    for d, v in local.items():
        assert wave[d] == v, (d, wave[d], v)
    print(
        "  Localization and wave agree through cyclic degree",
        geom,
        "per variable,",
        len(local) * (omega_max + 1),
        "coefficients.",
        flush=True,
    )
    return local


if __name__ == "__main__":
    check(1, 1, None, 4, 9, (5, 7, 11))
    check(3, 3, 1000000007, 9, 25, (2, 7, 11))
    check(2, 3, 1000000009, 25, 4, (3, 7, 11, 13))
    check(1, 2, 1000000007, 4, 9, (5, 7, 11, 13, 17))
