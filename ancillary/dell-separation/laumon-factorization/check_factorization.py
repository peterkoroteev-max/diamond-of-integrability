"""Direct factorization test in the three-particle full flag chamber.

Python 3.10+, standard library. The particle and scalar row routines are
adapted from the infinite-shift checks and now return the wave coefficients.
A third recursion computes the Fourier kernel independently. It takes no
information from the energies, the particle wave or the scalar solutions.
Independently, laumon_fixed_points.py evaluates the geometric series.
The matrix is applied to that direct sum after comparing the two inputs.
"""

from laumon_fixed_points import localized
from fractions import Fraction
from functools import lru_cache
from itertools import product


def e(m):
    return m * (m - 1) // 2


def below(d, limit):
    return all(0 <= n <= limit for n in d)


def difference(d, shift, k=0):
    return tuple(n - m - k for n, m in zip(d, shift))


def grad(d):
    return tuple(d[i] - d[i - 1] for i in range(len(d)))


def degrees(dim, cutoff):
    return sorted(product(range(cutoff + 1), repeat=dim), key=sum)


class Ring:
    """Truncated series with rational or prime-field coefficients."""

    def __init__(self, omega_max, prime):
        self.w = omega_max
        self.p = prime
        self.zero = (0,) * (omega_max + 1)
        self.one = (1,) + (0,) * omega_max

    def red(self, x):
        return x % self.p if self.p else x

    def power(self, x, n):
        return pow(x, n, self.p) if self.p else Fraction(x) ** n

    def add(self, a, b, sign=1):
        return tuple(self.red(x + sign * y) for x, y in zip(a, b))

    def mul(self, a, b):
        return tuple(
            self.red(sum(a[i] * b[k - i] for i in range(k + 1)))
            for k in range(self.w + 1)
        )

    def div(self, a, b):
        if b[0] == 0:
            raise ArithmeticError("Resonant pivot")
        inv = self.power(b[0], -1)
        q = []
        for k in range(self.w + 1):
            q.append(self.red(inv * (a[k] - sum(q[i] * b[k - i] for i in range(k)))))
        return tuple(q)


def particle(R, cutoff, Q, t, P):
    """Clear all three theta denominators and solve D_1 f = E_1 D_0 f.

    Coordinates Y = (X2/X3, X3/X1, p X1/X2) satisfy prod(Y)=p.
    The raw shift coefficients are in the odd theta convention.
    At every nonconstant relative monomial test D_2 separately.
    """
    origin = (0, 0, 0)
    # Fourier coefficients of prod_{a<b} Theta_p(Y_a ... Y_{b-1}).
    C = {origin: 1}
    for a, b in ((0, 1), (0, 2), (1, 2)):
        out = {}
        for m in range(-cutoff - 1, cutoff + 2):
            delta = tuple(e(m) + m * (a <= i < b) for i in range(3))
            for d, c in C.items():
                v = tuple(x + y for x, y in zip(d, delta))
                if below(v, cutoff):
                    out[v] = out.get(v, 0) + (-1 if m % 2 else 1) * c
        C = {d: c for d, c in out.items() if c}

    modes = []
    for n in product(range(-R.w, R.w + 2), repeat=3):
        deg = sum(map(e, n))
        if deg <= R.w and 0 <= sum(n) <= 2:
            modes.append((sum(n), deg, n))
    b = (R.red(P[1] * R.power(t, -1)), P[2], R.red(P[0] * t))

    @lru_cache(None)
    def shifts(delta, source):
        dd, ds = grad(delta), grad(source)
        s = [R.red(b[i] * R.power(t, dd[i]) * R.power(Q, ds[i])) for i in range(3)]
        v = [[0] * (R.w + 1) for _ in range(3)]
        for j, h, n in modes:
            term = C[delta]
            for x, m in zip(s, n):
                term = R.red(term * R.power(x, m))
            v[j][h] = R.red(v[j][h] + term)
        return tuple(map(tuple, v))

    # f is normalized by its constant relative Fourier mode, at every winding.
    f, g0, energy = {}, {}, {}
    for d in degrees(3, cutoff):
        g = [R.zero] * 3
        for delta in C:
            src = difference(d, delta)
            if delta == origin or not below(src, cutoff):
                continue
            for j, op in enumerate(shifts(delta, src)):
                g[j] = R.add(g[j], R.mul(op, f[src]))
        diag = shifts(origin, d)

        def residual(j):
            value = g[j]
            for k in range(min(d) + 1):
                if k in energy:
                    prev = g[0] if k == 0 else g0[difference(d, origin, k)]
                    value = R.add(value, R.mul(energy[k][j], prev), -1)
            return value

        if min(d) == max(d):
            f[d] = R.one if d == origin else R.zero
        else:
            pivot = R.add(R.mul(energy[0][1], diag[0]), diag[1], -1)
            f[d] = R.div(residual(1), pivot)
        for j in range(3):
            g[j] = R.add(g[j], R.mul(diag[j], f[d]))
        g0[d] = g[0]
        if min(d) == max(d):
            energy[d[0]] = tuple(R.div(residual(j), g0[origin]) for j in range(3))
        for j in (1, 2):
            if residual(j) != R.zero:
                raise AssertionError(("particle residual", j, d, residual(j)))
    return energy, f


def separated(R, cutoff, Q, t, lambdas, sqrt_t):
    """Solve the independent row equations in (Z,p/Z), Z = exp(2 pi i z).

    T acts by Z -> Z/Q. The first two rows determine the common energies
    at every balanced degree by a 2-by-2 solve. Test the unused third row
    at each such degree as an independent compatibility condition.
    """

    @lru_cache(None)
    def B(v):
        b = [[0] * (R.w + 1) for _ in range(3)]
        for j in range(3):
            for ell in range(-R.w - 1, R.w + 2):
                h = ell * j + 3 * e(ell)
                if 0 <= h <= R.w:
                    b[j][h] = R.red(b[j][h] + R.power(-v, j + 3 * ell))
        return tuple(map(tuple, b))

    def row(v, E):
        out = R.zero
        for b, a in zip(B(v), E):
            out = R.add(out, R.mul(b, a))
        return out

    chi = [R.red(x * sqrt_t) for x in lambdas]
    a, b = B(chi[0])[1:]
    c, d = B(chi[1])[1:]
    det = R.add(R.mul(a, d), R.mul(b, c), -1)
    f = [{} for _ in chi]
    E = {}
    for deg in degrees(2, cutoff):
        balanced = deg[0] == deg[1]
        forcing = []
        for i, v in enumerate(chi):
            rest = B(v)[0] if deg == (0, 0) else R.zero
            for m in range(-cutoff - 1, cutoff + 2):
                r = (e(m) + m, e(m))
                for k in range(min(deg) + 1):
                    src = difference(deg, r, k)
                    if src == deg or not below(src, cutoff) or k not in E:
                        continue
                    u = R.red(v * R.power(t, -m) * R.power(Q, src[1] - src[0]))
                    rest = R.add(
                        rest, R.mul(row(u, E[k]), f[i][src]), -1 if m % 2 else 1
                    )
            forcing.append(rest)
            if balanced:
                f[i][deg] = R.one if deg == (0, 0) else R.zero
            else:
                pivot = row(R.red(v * R.power(Q, deg[1] - deg[0])), E[0])
                f[i][deg] = R.div(R.add(R.zero, rest, -1), pivot)
                if R.add(R.mul(pivot, f[i][deg]), rest) != R.zero:
                    raise AssertionError(("separated residual", i, deg))
        if balanced:
            k = deg[0]
            x, y = forcing[:2]
            e1 = R.div(R.add(R.mul(b, y), R.mul(d, x), -1), det)
            e2 = R.div(R.add(R.mul(c, x), R.mul(a, y), -1), det)
            E[k] = (R.one if k == 0 else R.zero, e1, e2)
            for i, v in enumerate(chi):
                value = R.add(forcing[i], row(v, (R.zero, e1, e2)))
                if value != R.zero:
                    raise AssertionError(("constant mode", i, k, value))
    return E, f


def relative_matrix(R, q, k, rho):
    # q^2=Q, k^2=t. Input and output T eigenvalues are rho*q^j
    # and (rho/k)*q^i. Use companion N divided by (omega;omega)_infinity.
    def scale(v, x):
        return tuple(R.red(x * r) for r in v)

    def neg(v):
        return scale(v, -1)

    def det(v, w):
        return R.add(R.mul(v[0], w[1]), R.mul(v[1], w[0]), -1)

    def mul(v, z):
        return tuple(R.mul(t, z) for t in v)

    def sub(v, w):
        return tuple(R.add(x, y, -1) for x, y in zip(v, w))

    def solve(v, w, rhs):
        d = det(v, w)
        return R.div(det(rhs, w), d), R.div(det(v, rhs), d)

    @lru_cache(None)
    def theta_pair(x, kind):
        f = [[0] * (R.w + 1) for i in range(2)]
        for d in range(-4 * R.w - 6, 4 * R.w + 7):
            if kind == "F":
                l = d % 2
                c = 1
                order = (d * d - l) // 4
            else:
                if d % 3 == 0:
                    continue
                l = 1 - d % 2
                c = -((-1) ** l) * (3 - 2 * (d % 3))
                order = (d * d - 1 - 3 * l) // 12
            if order <= R.w:
                f[l][order] = R.red(f[l][order] + c * R.power(x, d))
        return tuple(map(tuple, f))

    def terms(i, j, e, n):
        for d in range(-4 * n - 6, 4 * n + 7):
            if d % 2 == e:
                deg = (d * d - e) // 4
                if deg > n:
                    continue
                x = R.red(rho * R.power(k, d - 1) * R.power(q, i - d))
                yield ("M", i - d, j, n - deg), tuple(
                    neg(v) for v in theta_pair(x, "G")
                )
            elif d % 3:
                deg = (d * d - 1 - 3 * e) // 12
                if deg > n:
                    continue
                x = R.red(rho * R.power(q, j) * R.power(k, d))
                c = -((-1) ** e) * (3 - 2 * (d % 3))
                yield ("N", i, j + d, n - deg), tuple(
                    scale(v, c) for v in theta_pair(x, "F")
                )

    def pair(i, j, e, n, u, v):
        vals = dict(terms(i, j, e, n))
        f, g = vals.pop(u), vals.pop(v)
        rhs = (R.zero, R.zero)
        for key, weight in vals.items():
            rhs = sub(rhs, mul(weight, coef(*key)))
        return solve(f, g, rhs)

    @lru_cache(None)
    def coef(label, i, j, n):
        assert (i - j) % 2 == (label == "N")
        # No support truncation is imposed in these local recursions.
        if i == j:
            if not i:
                return R.zero if n else R.one
            s = 1 if i > 0 else -1
            return pair(i - s, i, 1, n, ("M", i, i, n), ("M", i - 2 * s, i, n))[0]
        s = 1 if j > i else -1
        if label == "N" and abs(j - i) == 1:
            return pair(i, i, 0, n, ("N", i, i + s, n), ("N", i, i - s, n))[0]
        j0 = j if label == "M" else j - s
        return pair(i, j0, 0, n, ("M", i, j0, n), ("N", i, j0 + s, n))[label == "N"]

    def test(cut):
        eq = zero = 0
        for i, j, n in product(
            range(-cut, cut + 1), range(-cut, cut + 1), range(cut + 1)
        ):
            e = (i - j) % 2
            value = coef("N" if e else "M", i, j, n)
            if j - i > 2 * n - e:
                assert value == R.zero, (i, j, n, value)
                zero += 1
            rhs = (R.zero, R.zero)
            for key, weight in terms(i, j, e, n):
                rhs = sub(rhs, mul(weight, coef(*key)))
            assert rhs == (R.zero, R.zero), (i, j, n, rhs)
            eq += 2
        print(
            "  Kernel recurrence:",
            eq,
            "scalar coefficient vectors;",
            zero,
            "forbidden entries zero",
        )

    return coef, test


def check(cutoff, omega_max, prime, q, k, mu, rho):
    R = Ring(omega_max, prime)
    Q, t = q * q, k * k
    P = (R.power(mu, -2), R.red(mu * rho), R.red(mu * R.power(rho, -1)))
    lambdas = (
        R.red(k * R.power(P[1], -1)),
        R.power(k * P[2], -1),
        R.power(k**3 * P[0], -1),
    )
    print(
        "Q, t, center, relative =",
        Q,
        t,
        mu,
        rho,
        "over",
        prime or "the rationals",
        flush=True,
    )
    matrix, test = relative_matrix(R, q, k, rho)
    test(cutoff)
    # Test the two-sided ratio of the bilateral kernel at p=omega=0.
    zeta_sq = R.red(rho * rho * R.power(t, -1))
    for j in range(-cutoff * 2, cutoff * 2):
        a = R.red(
            matrix("M", j + 1, j + 1, 0)[0]
            * (1 - zeta_sq * R.power(Q, j + 1) * R.power(t, -1))
        )
        b = R.red(
            matrix("M", j, j, 0)[0] * q * R.power(k, -1) * (1 - zeta_sq * R.power(Q, j))
        )
        assert a == b, ("bilateral", j, a, b)
    E, eig = particle(R, cutoff, Q, t, P)
    framing = (R.red(t * R.power(P[1], -1)), R.power(P[2], -1), R.power(t * P[0], -1))
    fin = localized(R, cutoff, Q, t, framing)
    for d in sorted(eig, key=sum):
        assert fin[d] == eig[d], ("genus mismatch", d, fin[d], eig[d])
    print(
        "  Stationary elliptic genus agrees with the pencil at every tested coefficient"
    )
    EH, rows = separated(R, cutoff, Q, t, lambdas, k)
    assert E == EH
    # Coordinates on input: (x2/x3,x3/x1,p*x1/x2).
    # Output: (Z1/Z2,Z2,p/Z1). Incident and outgoing characters stripped.
    # Column j=2*d-e-f. At kernel p^n, output degree D=d+n+(i-j)/2.
    # At target D<=cutoff the input obeys d<=D by the proved support bound.
    out = {d: R.zero for d in fin}
    for (d, e, f), val in fin.items():
        col = 2 * d - e - f
        center = R.power(R.red(q * R.power(k, -1)), 3 * (e - f))
        for n in range(cutoff - max(e, f) + 1):
            for D in range(d, cutoff + 1):
                i = 2 * (D - n) - e - f
                term = R.mul(matrix("M", i, col, n), val)
                key = (D, e + n, f + n)
                out[key] = R.add(out[key], tuple(R.red(center * v) for v in term))
    scalar = [out[(k1,) * 3] for k1 in range(cutoff + 1)]
    off = matrix("M", 2, 0, 0)
    diag = R.mul(matrix("M", 2, 2, 0), fin[(1, 0, 0)])
    assert R.add(off, diag) == out[1, 0, 0] == R.zero
    print(
        "  Cancellation of pure U, order zero:",
        off[0],
        "+",
        diag[0],
        "= 0 in the coefficient field",
    )
    assert scalar[0] == R.one
    wave = {d: R.zero for d in fin}
    # Z1=UV, p/Z1=W and Z2=V, p/Z2=UW.
    for (a, b), x in rows[0].items():
        for (c, d), y in rows[1].items():
            deg = a + d, a + c, b + d
            if below(deg, cutoff):
                wave[deg] = R.add(wave[deg], R.mul(x, y))
    for deg in fin:
        val = R.zero
        for j in range(min(deg) + 1):
            val = R.add(val, R.mul(scalar[j], wave[tuple(x - j for x in deg)]))
        if val != out[deg]:
            raise AssertionError((deg, val, out[deg]))
    print(
        "  Passed",
        len(fin) * (omega_max + 1),
        "image coefficients, cyclic degrees 0..",
        cutoff,
        ", omega 0..",
        omega_max,
    )
    print("  [p^1] normalization, through omega^1:", scalar[1][:2])
    print("  [U V W^0] of normalized image, through omega^1:", wave[1, 1, 0][:2])


if __name__ == "__main__":
    check(2, 1, None, 2, 3, 5, 7)
    check(4, 3, 1000000007, 3, 5, 2, 11)
    check(4, 3, 1000000009, 5, 2, 7, 3)
