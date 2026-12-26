"""Coefficient checks for the mixed additive braid. Requires Python 3.9+ and mpmath.

An argument is an ordered tuple of (label, exponent) pairs for Q**exponent*x_label.
Paths are accumulated before any symmetrization. The order in a word is the
order in the displayed product, since we evaluate the output row of a kernel.
Indices in the program start at zero. Theta products use mpmath's q-Pochhammer
function, with the common factor (p;p)_infinity canceled from ratios.
"""
from collections import defaultdict
from functools import lru_cache
from itertools import product
from math import prod
from mpmath import mp

mp.dps = 66
Q, t = map(mp.mpf, (".787", "1.219"))
base = tuple(map(mp.mpf, (".681", "1.127", "1.803", "2.317", "2.857")))
modes = range(-2, 3)


def start(rank):
    return tuple((j, 0) for j in range(rank))


def values(arg):
    return tuple(base[j]*Q**e for j, e in arg)


def swap(seq, i, j):
    out = list(seq)
    out[i], out[j] = out[j], out[i]
    return tuple(out)


def shift(arg, i, n):
    j, e = arg[i]
    return arg[:i] + ((j, e+n),) + arg[i+1:]


def distance(a, b):
    return max(abs(a.get(k, 0)-b.get(k, 0))/(1+abs(b.get(k, 0)))
               for k in a.keys() | b.keys())


def report(label, err, nonzero=False):
    print(f"  {label:<56} {mp.nstr(err, 8)}")
    if not (err > mp.mpf("1e-8") if nonzero else err < mp.mpf("1e-52")):
        raise AssertionError((label, err))


class Braid:
    def __init__(self, p, kappa):
        self.p, self.k = p, kappa

    @lru_cache(None)
    def th(self, z, square=False):
        q = self.p**2 if square else self.p
        return mp.qp(z, q)*mp.qp(q/z, q) if q else 1-z

    def g(self, x):
        return self.th(-self.k*x*x, True)/x

    @lru_cache(None)
    def bare(self, u, h, A):
        th = self.th
        return th(A*u)/th(u), -th(A)*th(h*u)/(th(h)*th(u))

    def step(self, arg, lam, i, kind):
        """Evaluate one adjacent gate directly, including both shifted supports."""
        j = i+1
        d = lam[i]-lam[j]
        A = t**d
        xs = values(arg)
        direct, cross = arg, swap(arg, i, j)
        if kind == "shifted":
            # V_lam uses mu_r = -sum_{k>r} lam_k. After swapping the
            # arguments the exponents in slots i and j are lam_i, -lam_j.
            xs = tuple(x*Q**(-sum(lam[r+1:])) for r, x in enumerate(xs))
            direct = shift(arg, i, d)
            cross = shift(shift(cross, i, lam[i]), j, -lam[j])
        z = self.k*prod(xs)*t**(d if kind == "frozen" else sum(lam))
        a, b = self.bare(xs[i]/xs[j], 1/z, A)
        if kind != "raw":
            scale = self.th(z)/self.th(z/A)
            a *= scale
            b *= scale*self.g(xs[i])/self.g(xs[j])
        return {direct: a, cross: b}

    def word(self, lam, indices, kind):
        data = {start(len(lam)): mp.one}
        for i in indices:
            out = defaultdict(lambda: mp.zero)
            for arg, weight in data.items():
                for target, c in self.step(arg, lam, i, kind).items():
                    out[target] += weight*c
            data = out
            lam = swap(lam, i, i+1)
        return {(lam, arg): value for arg, value in data.items()}

    def rank_two(self, n):
        """Independent section formula for M_n T_1^n on row (n,0)."""
        def G(x):
            return self.th(-self.k*x*x, True)

        def v(x):
            return x*self.th(-self.k*self.p*x*x, True)/G(x)

        arg = start(2)
        x, y = values(arg)
        u, w = x*t**n, y*t**n
        a = (v(u)-v(y))*G(u)/((v(x)-v(y))*G(x))
        b = (v(y)-v(w))*G(w)/((v(x)-v(y))*G(y))
        expected = {shift(arg, 0, n): a, shift(swap(arg, 0, 1), 0, n): b}
        return distance(self.step(arg, (n, 0), 0, "shifted"), expected)

    def static(self, gates):
        data = {start(3): mp.one}
        for i, j, a, A in gates:
            out = defaultdict(lambda: mp.zero)
            for arg, weight in data.items():
                x = values(arg)
                f, g = self.bare(x[i]/x[j], a, A)
                out[arg] += weight*f
                out[swap(arg, i, j)] += weight*g
            data = out
        return data

    def witnesses(self):
        a, b = map(mp.mpf, (".381", ".761"))
        A, B, C = t, t**3, t**2
        x, y, z = values(start(3))
        u, v = x/y, y/z
        for middle, last in ((A, A), (B, C)):
            gates = ((0, 1, a, A), (0, 2, a*b, middle), (1, 2, b, last))
            lhs, rhs = self.static(gates), self.static(reversed(gates))
            if middle == A:
                report("Static 12/13/23 identity, common coupling", distance(lhs, rhs))
                continue
            report("Static 12/13/23 mixed defect (nonzero)", distance(lhs, rhs), True)
            key = swap(start(3), 0, 1)
            D = self.bare(u, a, A)[1]
            def f(w, T):
                return self.th(T*w)/self.th(w)
            expected = D*(f(v, B)*f(u*v, C)-f(v, C)*f(u*v, B))
            report("Static s12 coefficient vs. explicit formula",
                   distance({key: lhs[key]-rhs[key]}, {key: expected}))
            report("Absolute static s12 coefficient (nonzero)", abs(expected), True)

        # The frozen choice uses z=kappa*X*t**d independently at every step.
        lam = (3, 2, 0)
        left = self.word(lam, (0, 1, 0), "frozen")
        right = self.word(lam, (1, 0, 1), "frozen")
        report("Frozen flag h_d=(kappa X t^d)^(-1) defect (nonzero)",
               distance(left, right), True)

    def mode_condition(self):
        h = mp.mpf(".613")
        residuals = []
        gaps = []
        for n, k, m in product(modes, repeat=3):
            A, B, C = t**n, t**k, t**m
            left = self.static(((0, 1, h, A), (1, 2, h, B), (0, 1, h, C)))
            right = self.static(((1, 2, h, C), (0, 1, h, B), (1, 2, h, A)))
            (residuals if k == n+m else gaps).append(distance(left, right))
        report(f"Additive triples ({len(residuals)}), maximum discrepancy", max(residuals))
        report(f"Other triples ({len(gaps)}), minimum defect (nonzero)", min(gaps), True)

    def check(self):
        print(f"p={self.p}, kappa={self.k}")
        report("N=2, five shifted seed rows vs. M_n T_1^n",
               max(self.rank_two(n) for n in modes))
        for kind in ("raw", "framed", "shifted"):
            braid, inverse = [], []
            for lam in product(modes, repeat=3):
                left = self.word(lam, (0, 1, 0), kind)
                right = self.word(lam, (1, 0, 1), kind)
                braid.append(distance(left, right))
                factor = mp.one
                if kind == "raw":
                    A = t**(lam[0]-lam[1])
                    h = 1/(self.k*prod(base[:3])*t**sum(lam))
                    factor = self.th(h*A)*self.th(h/A)/self.th(h)**2
                expected = {(lam, start(3)): factor}
                inverse.append(distance(self.word(lam, (0, 0), kind), expected))
            report(f"N=3, {kind}, 125 braid tests", max(braid))
            report(f"N=3, {kind}, 125 inverse tests", max(inverse))

        lam = (1, -2, 0, 2)
        left = self.word(lam, (0, 1, 2, 0, 1, 0), "shifted")
        right = self.word(lam, (2, 1, 0, 2, 1, 2), "shifted")
        report("N=4, shifted longest permutation, two reduced words", distance(left, right))
        lam = (1, -2, 0, 2, -1)
        left = self.word(lam, (0, 3), "shifted")
        right = self.word(lam, (3, 0), "shifted")
        report("N=5, shifted distant commutation", distance(left, right))
        self.witnesses()
        self.mode_condition()


if __name__ == "__main__":
    for p, kappa in ((mp.mpc(".037", ".004"), mp.mpc(".173", ".06")),
                     (mp.mpf(".037"), mp.mpf(".173")),
                     (mp.zero, mp.mpf(".173"))):
        Braid(p, kappa).check()
