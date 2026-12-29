"""Independent comparison of the DELL pencil and all N Baxter branches.

Run with Python 3.10+, standard library only, assertions enabled.
Uses a finite prime field or the rational numbers with truncated series in
omega. The inputs are Q, t and the same centered ordered odd weights
alpha_i = t^(i-(N+1)/2) P_{i+1}, i=1,...,N, in one-based indexing with
particle N+1 identified with 1. Ordered framing a_{i+1} = 1/alpha_i.
The backward character in Baxter row i is 1/(sqrt(t)*alpha_i).
The code uses only sqrt(t) times this character. This avoids square roots.

The particle computation solves the first Hamiltonian for its wave and
evaluates every mode separately. The scalar computation independently
determines the energies by the N-1 balanced equations and checks the Nth.
Neither routine uses the energies found by the other.

The chamber recursion and ring operations extend the three-particle tests
of check_factorization.py. The code tests a necessary spectral compatibility,
and by itself does not construct a separation kernel.
"""

from itertools import combinations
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


def particle(R, cutoff, Q, t, alpha):
    """Clear the common Vandermonde and solve D_r f = E_r D_0 f.

    Cycle Y=(X_2/X_3,...,X_N/X_1,p X_1/X_2), with prod(Y)=p.
    The representation uses the odd theta convention.
    """
    N = len(alpha)
    origin = (0,) * N
    C = {origin: 1}
    for a, b in combinations(range(N), 2):
        out = {}
        for m in range(-cutoff - 1, cutoff + 2):
            delta = tuple(e(m) + m * (a <= i < b) for i in range(N))
            if not below(delta, cutoff):
                continue
            for d, c in C.items():
                v = tuple(x + y for x, y in zip(d, delta))
                if below(v, cutoff):
                    out[v] = out.get(v, 0) + (-1 if m % 2 else 1) * c
        C = {d: c for d, c in out.items() if c}

    mode_indices = [m for m in range(-R.w - 1, R.w + 3) if e(m) <= R.w]

    @lru_cache(None)
    def local_modes(x):
        return tuple((m, e(m), R.power(x, m)) for m in mode_indices)

    @lru_cache(None)
    def momentum(weights):
        # Extract the powers (-z)^r from the product of theta_omega(z*b_i)
        # without cutting off any intermediate mode in z.
        cur = {(0, 0): 1}
        for x in weights:
            nxt = {}
            for m, l, c in local_modes(x):
                for (j, h), b in cur.items():
                    if h + l > R.w:
                        continue
                    key = (j + m, h + l)
                    nxt[key] = R.red(nxt.get(key, 0) + b * c)
            cur = nxt
        return tuple(
            tuple(cur.get((j, h), 0) for h in range(R.w + 1)) for j in range(N)
        )

    def shifts(delta, source):
        dd, ds = grad(delta), grad(source)
        s = tuple(
            R.red(alpha[i] * R.power(t, dd[i]) * R.power(Q, ds[i])) for i in range(N)
        )
        return tuple(tuple(R.red(C[delta] * x) for x in row) for row in momentum(s))

    # f is normalized by its constant relative Fourier mode, at every winding.
    f, g0, energy = {}, {}, {}
    for d in degrees(N, cutoff):
        g = [R.zero] * N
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
        for j in range(N):
            g[j] = R.add(g[j], R.mul(diag[j], f[d]))
        g0[d] = g[0]
        if min(d) == max(d):
            energy[d[0]] = tuple(R.div(residual(j), g0[origin]) for j in range(N))
        for j in range(1, N):
            if residual(j) != R.zero:
                raise AssertionError(("particle residual", j, d, residual(j)))
    return energy, f


def solve(R, A, b):
    """Unit-pivot Gaussian elimination over the truncated omega ring."""
    a = [[*row, z] for row, z in zip(A, b)]
    for j in range(len(a)):
        pivot = next(i for i in range(j, len(a)) if a[i][j][0])
        a[j], a[pivot] = a[pivot], a[j]
        a[j] = [R.div(x, a[j][j]) for x in a[j]]
        for i, row in enumerate(a):
            if i != j:
                a[i] = [R.add(x, R.mul(row[j], y), -1) for x, y in zip(row, a[j])]
    return tuple(line[-1] for line in a)


def separated(R, cutoff, Q, t, alpha):
    """Independently determine all balanced scalar energies. Check the unused row."""
    N = len(alpha)

    @lru_cache(None)
    def B(v):
        b = [[0] * (R.w + 1) for _ in range(N)]
        for j in range(N):
            for ell in range(-R.w - 1, R.w + 2):
                h = ell * j + N * e(ell)
                if 0 <= h <= R.w:
                    b[j][h] = R.red(b[j][h] + R.power(-v, j + N * ell))
        return tuple(map(tuple, b))

    def row(v, E):
        out = R.zero
        for b, a in zip(B(v), E):
            out = R.add(out, R.mul(b, a))
        return out

    chi = [R.power(x, -1) for x in alpha]
    A = [B(v)[1:] for v in chi[:-1]]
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
            coeffs = solve(R, A, [R.add(R.zero, x, -1) for x in forcing[:-1]])
            E[k] = (R.one if k == 0 else R.zero, *coeffs)
            for i, v in enumerate(chi):
                value = R.add(forcing[i], row(v, (R.zero, *coeffs)))
                if value != R.zero:
                    raise AssertionError(("constant mode", i, k, value))
    return E, f


def check(cutoff, omega_max, prime, Q, t, initial):
    R = Ring(omega_max, prime)
    last = 1
    for x in initial:
        last = R.red(last * R.power(x, -1))
    alpha = (*initial, last)
    N = len(alpha)
    print(
        f"N={N}, Q={Q}, t={t}, alpha={alpha}, field={prime or 'rationals'}", flush=True
    )
    b, rows = separated(R, cutoff, Q, t, alpha)
    a, wave = particle(R, cutoff, Q, t, alpha)
    assert a == b, (a, b)
    print(
        "  All",
        N - 1,
        "particle energies agree through p^%d omega^%d." % (cutoff, omega_max),
    )
    print(
        "  Tested %d nonconstant particle residuals, %d extra balanced scalar coefficients."
        % (
            (len(wave) - cutoff - 1) * (N - 1) * (omega_max + 1),
            (cutoff + 1) * (omega_max + 1),
        )
    )
    print("  [p omega] E_1 ... E_(N-1):", tuple(x[1] for x in a[1][1:]), flush=True)
    return a, wave, rows


if __name__ == "__main__":
    check(1, 1, None, 4, 9, (5, 7, 11))
    check(4, 3, 1000000007, 9, 25, (2, 7, 11))
    check(3, 3, 1000000009, 25, 4, (3, 7, 11, 13))
    check(2, 2, 1000000007, 4, 9, (5, 7, 11, 13, 17))
