"""Exact N=3 comparison of the particle and separated DELL energies.

Run with Python 3.10+ and the standard library: python3 check_chamber.py
The two recursions only share basic arithmetic, parameters and truncation.
All omega-series are tuples of coefficients, in increasing order.
Tests cover a rectangular range in p and omega, including all mixed orders.
These finite checks are evidence and do not prove a generic identity.
"""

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
        return tuple(self.red(sum(a[i] * b[k - i] for i in range(k + 1)))
                     for k in range(self.w + 1))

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
    return energy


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
                    rest = R.add(rest, R.mul(row(u, E[k]), f[i][src]), -1 if m % 2 else 1)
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
    return E


def check(cutoff, omega_max, prime, Q, sqrt_t, P1, P2):
    R = Ring(omega_max, prime)
    t = R.red(sqrt_t * sqrt_t)
    P = (P1, P2, R.power(P1 * P2, -1))
    lambdas = (R.red(sqrt_t * R.power(P2, -1)), R.power(sqrt_t * P[2], -1),
               R.power(sqrt_t ** 3 * P1, -1))
    first = particle(R, cutoff, Q, t, P)
    second = separated(R, cutoff, Q, t, lambdas, sqrt_t)
    if first != second:
        raise AssertionError((first, second))
    field = f"mod {prime}" if prime else "rational"
    print(f"PASS {field}, Q={Q}, sqrt(t)={sqrt_t}, P1={P1}, P2={P2}, P3=1/(P1 P2)")
    print(f"  E1 and E2 agree for all 0 <= deg(p) <= {cutoff}, 0 <= deg(omega) <= {omega_max}")
    print(f"  {2*(cutoff+1)*(omega_max+1)} energy coefficients, {(cutoff+1)**3} particle degrees, "
          f"{(cutoff+1)**2} degrees per separated row")
    print("  Third separated row compatible at every tested winding")
    for i in (1, 2):
        print(f"  [p^1 omega^1] E{i} = {first[1][i][1]}")


if __name__ == "__main__":
    check(3, 2, None, 7, 3, 5, 11)
    check(5, 5, 1000000007, 7, 3, 5, 11)
    check(5, 5, 1000000009, 13, 5, 2, 7)
