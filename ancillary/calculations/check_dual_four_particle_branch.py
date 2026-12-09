"""Check the four-particle branch directly, independently of the minor proof.

At two rational choices of Q,t, both the new four-particle wave and the
ordinary alternant are formed from their definitions. Checks symmetry,
monicity, and the complete spectral Laurent polynomial modulo omega^3.
This finite check supplements the uniform theta identity in Theorem 2.20.
Requires Python 3.9+ with its standard library.
"""

from collections import defaultdict
from fractions import Fraction as F
from functools import cache
from itertools import product, permutations
from verify_dual_vertical_minors import ZERO, ONE, add, scale, mul, div, theta


def check(Q, t, shapes):
    @cache
    def f(j, h):
        if not h:
            return ONE
        assert h > 0
        return div(
            mul(f(j, h - 1), theta(t**j * Q**h)), theta(t ** (j + 1) * Q ** (h - 1))
        )

    @cache
    def wave(lam):
        n = len(lam)
        if n == 1:
            return {lam: ONE}
        result = defaultdict(lambda: ZERO)
        for tail in product(*(range(lam[j + 1], lam[j] + 1) for j in range(n - 1))):
            c = ONE
            for i in range(n - 1):
                for j in range(i, n - 1):
                    c = mul(
                        c,
                        div(
                            mul(
                                f(j - i, tail[i] - tail[j]),
                                f(j - i, lam[i] - lam[j + 1]),
                            ),
                            mul(
                                f(j - i, lam[i] - tail[j]),
                                f(j - i, tail[i] - lam[j + 1]),
                            ),
                        ),
                    )
            for mon, d in wave(tail).items():
                e = (sum(lam) - sum(tail),) + mon
                result[e] = add(result[e], mul(c, d))
        assert result[lam] == ONE
        assert all(
            result.get(tuple(sorted(mon, reverse=True))) == v
            for mon, v in result.items()
        )
        return result

    @cache
    def spectral(points):
        vals = defaultdict(lambda: [F(0)] * 3)
        for ks in product((-1, 0, 1, 2), repeat=len(points)):
            d = sum(k * (k - 1) // 2 for k in ks)
            if d > 2:
                continue
            s = F((-1) ** (sum(ks) % 2))
            for k, y in zip(ks, points):
                s *= y**k
            vals[sum(ks)][d] += s
        return {n: tuple(c) for n, c in vals.items()}

    for lam in shapes:
        staircase = tuple(range(len(lam) - 1, -1, -1))
        diag = spectral(tuple(t**h * Q**j for h, j in zip(staircase, lam)))
        out = defaultdict(lambda: defaultdict(lambda: ZERO))
        for powers in permutations(staircase):
            sign = (-1) ** sum(
                a < b for i, a in enumerate(powers) for b in powers[i + 1 :]
            )
            for e, c in wave(lam).items():
                dst = tuple(h + j for h, j in zip(powers, e))
                if not all(dst[i] > dst[i + 1] for i in range(len(dst) - 1)):
                    continue
                ds = spectral(tuple(t**h * Q**j for h, j in zip(powers, e)))
                for k, g in ds.items():
                    out[dst][k] = add(out[dst][k], scale(sign, mul(c, g)))
        for dst, row in out.items():
            for k in set(row) | set(diag):
                assert mul(diag[0], row.get(k, ZERO)) == mul(
                    diag.get(k, ZERO), row[0]
                ), (lam, dst, k)
        print(
            "Q,t",
            Q,
            t,
            "partition",
            lam,
            "alternating coordinates",
            len(out),
            "verified modulo omega^3",
            flush=True,
        )


if __name__ == "__main__":
    for Q, t in ((F(2, 3), F(3, 5)), (F(3), F(2))):
        check(
            Q, t, ((0, 0, 0, 0), (3, 1, 1, 0), (3, 2, 1, 0), (4, 2, 1, 0), (3, 2, 2, 1))
        )
