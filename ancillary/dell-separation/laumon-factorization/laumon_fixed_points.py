"""Fixed-point check for the full stationary Laumon elliptic genus at N=3.

Use zero-based rows of Shiraishi, arXiv:1903.07495, Def. 1.1, with the
elliptic replacement and the per-box normalization in the Diamond.
The tangent weight enumeration follows check_ers_rank_three_laumon.py.
Here we keep the momentum elliptic parameter and take the stationary
limit only AFTER division by the whole position-constant term.
No particle Hamiltonians or separated equations enter this routine.
"""

from functools import lru_cache
from itertools import product


@lru_cache(None)
def partition_rows(cutoff, color, ceiling):
    yield_list = [((0, 0, 0), ())]
    for size in range(1, min(ceiling, cutoff[color]) + 1):
        remaining = list(cutoff)
        remaining[color] -= size
        for d, tail in partition_rows(tuple(remaining), (color + 1) % 3, size):
            w = list(d)
            w[color] += size
            yield_list.append((tuple(w), (size,) + tail))
    return yield_list


@lru_cache(None)
def tangent(lam, mu, col):
    seq = []
    for j, l in enumerate(lam):
        after = lam[j + 1] if j + 1 < len(lam) else 0
        for i in range(j + 1):
            if (j - i - col) % 3 == 0:
                u = mu[i] if i < len(mu) else 0
                seq.extend((e, j - i) for e in range(after - u, l - u))
    for j, l in enumerate(mu):
        after = mu[j + 1] if j + 1 < len(mu) else 0
        for i in range(j + 1):
            if (j - i + col + 1) % 3 == 0:
                v = lam[i] if i < len(lam) else 0
                seq.extend((e, i - j - 1) for e in range(v - l, v - after))
    return tuple(seq)


def localized(R, K, Q, t, s):
    """Work in jets in eps=kappa-1 with coefficients in the omega ring R.

    At cyclic degree d multiply each raw coefficient by eps^min(d).
    This regularizes every fixed point. Since min(d-l)=min(d)-l, scalar
    division is ordinary convolution of regular jets, to order K.
    """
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
        for l, h in tangent(lam, mu, j - i):
            v, term = ratio(i, j, l, h)
            poles += v
            value = mul(value, term)
        return poles, value

    raw = {d: empty for d in product(range(K + 1), repeat=3)}
    count = 0
    for da, lam in partition_rows((K,) * 3, 0, K):
        for db, mu in partition_rows(tuple(K - i for i in da), 1, K):
            dcmax = tuple(K - i - j for i, j in zip(da, db))
            for dc, eta in partition_rows(dcmax, 2, K):
                d = tuple(K - i + j for i, j in zip(dcmax, dc))
                shapes = (lam, mu, eta)
                count += 1
                poles = 0
                value = unit
                for i, j in product(range(3), repeat=2):
                    v, term = pair(i, j, shapes[i], shapes[j])
                    poles += v
                    if term != unit:
                        value = mul(value, term)
                shift = min(d) - poles
                assert shift >= 0
                b = R.power(beta, -sum(d))
                scaled = empty[:shift] + tuple(
                    tuple(R.red(z * b) for z in col) for col in value[: K + 1 - shift]
                )
                raw[d] = add(raw[d], scaled)
    assert raw[(0, 0, 0)] == unit
    normalized = {}
    for d in sorted(raw, key=sum):
        v = raw[d]
        for l in range(1, min(d) + 1):
            rest = tuple(n - l for n in d)
            v = add(v, mul(raw[(l,) * 3], normalized[rest]), -1)
        assert v[: min(d)] == empty[: min(d)], ("stationary pole", d)
        normalized[d] = v
    print("  Geometric sum:", count, "colored fixed points, stationary poles canceled")
    return {d: v[min(d)] for d, v in normalized.items()}
