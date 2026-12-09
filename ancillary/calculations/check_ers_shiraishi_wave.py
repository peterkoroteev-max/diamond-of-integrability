"""Test the normalized Shiraishi series in finite cyclic chamber boxes.

Implement Definitions 1.1, 1.2, 1.11 and 1.13 of arXiv:1903.07495.
The comparison uses the stationary ordinary eRS operator in Conjecture 1.14,
in the homogeneous chamber. At a chosen K, all exponents of every cyclic
chamber variable are between 0 and K. This is a finite wave test and is
distinct from proving all chamber coefficients at fixed p-degree.
"""

from fractions import Fraction as F
from functools import lru_cache
from itertools import product
from check_ers_wilson_full_line import binom_power, chamber, colors, div, mul


def factors(lam, mu, k, n, q):
    # The two products in Shiraishi's Definition 1.1; i,j below are zero-based.
    for j, length in enumerate(lam):
        after = lam[j + 1] if j + 1 < len(lam) else 0
        for i in range(j + 1):
            if (j - i - k) % n:
                continue
            u = mu[i] if i < len(mu) else 0
            for h in range(length - after):
                yield q ** (-u + after + h), j - i
    for j, length in enumerate(mu):
        after = mu[j + 1] if j + 1 < len(mu) else 0
        for i in range(j + 1):
            if (j - i + k + 1) % n:
                continue
            a = lam[i] if i < len(lam) else 0
            for h in range(length - after):
                yield q ** (a - length + h), i - j - 1


def stationary(s, q, t, K):
    n, coupling = len(s), q / t  # last Shiraishi argument
    degrees = sorted(product(range(K + 1), repeat=n), key=sum)
    zero = lambda: [F(0)] * (K + 1)
    accum = {m: zero() for m in degrees}

    @lru_cache(None)
    def factor(v, h):
        # (1-(q/t) v kappa^h)/(1-v kappa^h), with kappa=1+eps.
        b = [v * x for x in binom_power(h, K + 1)]
        num = [-coupling * x for x in b]
        num[0] += 1
        den = [-x for x in b]
        den[0] += 1
        if not any(num):
            return 0, tuple(zero())
        nv, dv = int(num[0] == 0), int(den[0] == 0)
        assert num[nv] and den[dv], (v, h)
        return nv - dv, tuple(div(num[nv:], den[dv:], K))

    @lru_cache(None)
    def pair(lam, mu, i, j):
        d = 0
        a = [F(1)] + [F(0)] * K
        for v, h in factors(lam, mu, j - i, n, q):
            k, w = factor(v * s[j] / s[i], h)
            d += k
            a = mul(a, w, K)
        return d, tuple(a)

    for degree in range(n * K + 1):
        for diagrams in colors(n, degree):
            m = [0] * n
            for i, lam in enumerate(diagrams):
                for row, length in enumerate(lam):
                    m[(i + row) % n] += length
            if max(m) > K:
                continue
            m = tuple(m)
            a = [coupling ** (-degree)] + [F(0)] * K
            val = 0
            for i, j in product(range(n), repeat=2):
                d, w = pair(diagrams[i], diagrams[j], i, j)
                val += d
                a = mul(a, w, K)
            off = val + min(m)
            assert off >= 0, (diagrams, m, off)
            a = ([F(0)] * off + a)[: K + 1]
            accum[m] = [x + y for x, y in zip(accum[m], a)]

    # The constant term in position ratios has m=(d,...,d); divide before NS.
    out = {}
    for m in degrees:
        a = list(accum[m])
        h = min(m)
        for d in range(1, h + 1):
            v = mul(accum[(d,) * n], out[tuple(x - d for x in m)], K)
            a = [x - y for x, y in zip(a, v)]
        assert not any(a[:h]), (s, m, a)
        out[m] = a
    return {m: a[min(m)] for m, a in out.items()}


if __name__ == "__main__":
    for q, t in [(F(1, 2), F(1, 3)), (F(2, 3), F(3, 5))]:
        for s, K in [((5, 7), 4), ((5, 7, 11), 3), ((5, 11, 29, 83), 2)]:
            s = tuple(map(F, s))
            _, wave = chamber(s, q, t, K, return_wave=True)
            shiraishi = stationary(s, q, t, K)
            for m in wave:
                assert wave[m] == shiraishi[m], (q, t, s, m, wave[m], shiraishi[m])
            print(
                f"Q={q}, t={t}, N={len(s)}, K={K}: all {len(wave)} "
                "normalized chamber coefficients agree.",
                flush=True,
            )
