"""Compare the full HSZ line with independent formal eRS chamber calculations.

Only rational arithmetic and the Python standard library are used. The particle
calculation expands the theta shifts in the N cyclic chamber variables with
product p. The line calculation enumerates all ordinary and auxiliary partitions
at the indicated degree, resolves the second rotation poles before the limit,
and takes exterior coefficients by Newton's identity. No surface wave is used.
"""

from fractions import Fraction as F
from functools import lru_cache
from itertools import combinations, product
from math import factorial, prod
from collections import Counter, defaultdict

from check_wilson_fundamental_normalization import partitions


def chamber(s, q, t, K, return_wave=False):
    n = len(s)
    zero = (0,) * n
    degrees = sorted(product(range(K + 1), repeat=n), key=sum)

    # Multiply by (1-c*y^v)/(1-y^v).
    def append(A, v, c):
        out = dict(A)
        for m, a in A.items():
            j = tuple(x + y for x, y in zip(m, v))
            while max(j) <= K:
                out[j] = out.get(j, 0) + (1 - c) * a
                j = tuple(x + y for x, y in zip(j, v))
        return out

    @lru_cache(None)
    def terms(I):
        a = {
            zero: t ** (len(I) * (len(I) - 1) // 2)
            * prod(s[i] * t ** (i + 1 - n) for i in I)
        }
        for i in I:
            for j in set(range(n)) - set(I):
                # Reverse the theta argument when X_i/X_j has negative degree.
                pos = tuple(int(min(i, j) <= h < max(i, j)) for h in range(n))
                c = t if i > j else 1 / t
                if i < j:
                    a = {m: b * t for m, b in a.items()}
                for k in range(K + 1):
                    v = tuple(k + x for x in pos)
                    if max(v) <= K:
                        a = append(a, v, c)
                    v = tuple(k - x for x in pos)
                    if min(v) >= 0 and max(v) <= K:
                        a = append(a, v, 1 / c)
        return {m: b for m, b in a.items() if b}

    Is = {r: list(combinations(range(n), r)) for r in range(1, n)}

    @lru_cache(None)
    def shift(I, m):
        return q ** sum(m[(i - 1) % n] - m[i] for i in I)

    wave = {zero: s[0] ** 0}
    E = {r: [sum(terms(I)[zero] for I in Is[r])] for r in Is}

    def action(r, m):
        res = 0
        for I in Is[r]:
            for k, b in terms(I).items():
                h = tuple(x - y for x, y in zip(m, k))
                if h in wave:
                    res += b * wave[h] * shift(I, h)
        return res

    for m in degrees[1:]:
        if len(set(m)) == 1:
            for r in Is:
                E[r].append(action(r, m))
            # Fix the position-constant coefficients of the wave.
            wave[m] = 0
        else:
            ewave = sum(
                E[1][k] * wave[tuple(x - k for x in m)] for k in range(1, min(m) + 1)
            )
            gap = sum(terms(I)[zero] * shift(I, m) for I in Is[1]) - E[1][0]
            if not gap:
                raise ValueError(f"resonant framing at {m}")
            wave[m] = (ewave - action(1, m)) / gap
    # Check the equation for each Hamiltonian on the full truncated cube.
    for r in E:
        for m in degrees:
            rhs = sum(
                E[r][j] * wave[tuple(x - j for x in m)] for j in range(min(m) + 1)
            )
            assert not (action(r, m) - rhs), (s, r, m)
    return (E, wave) if return_wave else E


def mul(a, b, k):
    return [sum(a[j] * b[i - j] for j in range(i + 1)) for i in range(k + 1)]


def div(a, b, k):
    out = []
    for i in range(k + 1):
        out.append((a[i] - sum(b[j] * out[i - j] for j in range(1, i + 1))) / b[0])
    return out


def binom_power(a, k):
    b = [F(1)]
    for j in range(1, k + 1):
        b.append(b[-1] * (a - j + 1) / j)
    return b


def colors(n, d):
    if not n:
        if d == 0:
            yield ()
        return
    for k in range(d + 1):
        for lam in partitions(k):
            for tail in colors(n - 1, d - k):
                yield (lam,) + tail


def bulk_moments(s, q, t, K):
    """For each power-sum monomial, normalize at finite rotation then take NS."""
    n = len(s)
    q1, u = 1 / q, t / q
    shapes = [lam for r in range(1, n) for lam in partitions(r)]
    # For p^d retain powers eps^-d,...,eps^(K-d). This bound is stable
    # under multiplication. eps=q2-1 and d<=K, so the limit is retained.
    L = K + 1
    zeros = lambda: [F(0)] * L
    uninserted = [zeros() for _ in range(K + 1)]
    raw = {lam: [zeros() for _ in range(K + 1)] for lam in shapes}
    for d in range(K + 1):
        for diagrams in colors(n, d):
            boxes = [
                (s[i] * q1**c, r)
                for i, shape in enumerate(diagrams)
                for r, length in enumerate(shape)
                for c in range(length)
            ]
            T = Counter()
            for a, r in boxes:
                for b in s:
                    T[b / a, -r] += 1
                    T[q1 * a / b, 1 + r] += 1
                for b, h in boxes:
                    v = a / b
                    k = r - h
                    T[v, k] -= 1
                    T[q1 * v, k] += 1
                    T[v, k + 1] += 1
                    T[q1 * v, k + 1] -= 1
            assert all(m >= 0 for m in T.values())
            # In HSZ coordinates the tangent factors are (y-u)/(sqrt(u)*(y-1)).
            # The tangent dimension is 2Nd.
            val = 0
            a = [u ** (-n * d)] + [F(0)] * K
            for (v, k), m in T.items():
                if not m:
                    continue
                arr = [v * b for b in binom_power(k, K + 1)]
                num = list(arr)
                num[0] -= u
                den = list(arr)
                den[0] -= 1
                if not any(num):
                    a = zeros()
                    break
                nv = int(num[0] == 0)
                dv = int(den[0] == 0)
                assert num[nv] and den[dv], (v, k, u, s)
                rat = div(num[nv:], den[dv:], K)
                for _ in range(m):
                    a = mul(a, rat, K)
                val += m * (nv - dv)
            assert val >= -d
            w = ([F(0)] * (val + d) + a)[:L]
            uninserted[d] = [x + y for x, y in zip(uninserted[d], w)]
            # The Adams powers of the universal sheaf (positive box convention).
            B = {}
            for j in range(1, n):
                V = zeros()
                for v, h in boxes:
                    for k, b in enumerate(binom_power(j * h, K)):
                        V[k] += v**j * b
                rot = binom_power(j, K)
                rot[0] = F(0)
                bj = [(1 - q1**j) * b for b in mul(rot, V, K)]
                bj[0] += sum(x**j for x in s)
                B[j] = bj
            for lam in shapes:
                z = w
                for j in lam:
                    z = mul(z, B[j], K)
                raw[lam][d] = [x + y for x, y in zip(raw[lam][d], z)]
    moment = {}
    for lam in shapes:
        coeff = []
        for d in range(K + 1):
            v = list(raw[lam][d])
            for k in range(1, d + 1):
                a = mul(uninserted[k], coeff[d - k], K)
                v = [x - y for x, y in zip(v, a)]
            assert all(x == 0 for x in v[:d]), (s, lam, d, v)
            coeff.append(v)
        moment[lam] = [v[d] for d, v in enumerate(coeff)]
    return moment


def line(s, q, t, K):
    n = len(s)
    bulk = bulk_moments(s, q, t, K)
    u, v = t / q, 1 / t
    L = {}
    for r in range(1, n):
        result = [F(0)] * (K + 1)
        for lam in partitions(r):
            alpha = []
            Z = []
            for d in range(K + 1):
                total = 0
                count = 0
                for aux in partitions(d):
                    count += 1
                    B = lambda j: 1 - (1 - u**j) * (1 - v**j) * sum(
                        u ** (j * i) * v ** (j * h)
                        for i, a in enumerate(aux)
                        for h in range(a)
                    )
                    total += prod(B(j) for j in lam)
                alpha.append(F(total))
                Z.append(F(count))
            # Normalized auxiliary weights specialize termwise to 1.
            moments = mul(bulk[lam], div(alpha, Z, K), K)
            k = (-1) ** (r - len(lam)) / F(
                prod(j**m * factorial(m) for j, m in Counter(lam).items())
            )
            result = [a + k * b for a, b in zip(result, moments)]
        L[r] = result
    return L


if __name__ == "__main__":
    cases = [
        ((5, 7), 5),
        ((5, 7, 11), 4),
        ((5, 11, 29, 83), 3),
        ((5, 11, 29, 83, 241), 2),
    ]
    for q, t in [(F(1, 2), F(1, 3)), (F(2, 3), F(3, 5))]:
        for tup, K in cases:
            first = tuple(map(F, tup))
            second = (17 * first[0],) + first[1:-1] + (first[-1] / 17,)
            assert prod(first) == prod(second)
            for s in [first, second]:
                E = chamber(s, q, t, K)
                L = line(s, q, t, K)
                assert E == L, (s, E, L)
            print(
                f"Q={q}, t={t}, N={len(first)}: both framings, all "
                f"noncentral coefficients agree through p^{K}.",
                flush=True,
            )

    # Compare to the older independent monomial-symmetric projection in GL(3).
    q, t = F(1, 2), F(1, 3)
    expected = {
        (F(1, 36), F(1, 3), F(1)): (
            F(8830984452662, 28501571401875),
            F(6604642328942, 85504714205625),
        ),
        (F(1, 18), F(1, 6), F(1)): (
            F(3934935988, 6164353125),
            F(1589439854, 18493059375),
        ),
    }
    for s, values in expected.items():
        E = chamber(s, q, t, 2)
        L = line(s, q, t, 2)
        assert E == L
        assert (E[1][2], E[2][2]) == values
        print(
            "Partition framing",
            tuple(map(str, s)),
            ": p^2 coefficients =",
            tuple(map(str, values)),
            flush=True,
        )
