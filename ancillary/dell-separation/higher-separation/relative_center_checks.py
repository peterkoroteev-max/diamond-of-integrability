"""A finite test of the stronger, center-preserving kernel at N=4.

Requires energy_checks.py. Run with Python 3.10+, assertions enabled.
Chamber order (2,3,...,N,1) and odd weights are as in energy_checks.py.
Test M = W_K D W_H^{-1}, where K is the product wave, H the particle wave.
Preserving the retained total Fourier exponent would force all entries
with unequal last two cyclic degrees to vanish. An arbitrary spectral
diagonal D need not do this. We test a pairwise leading D at p=0, recover
its first correction from positive shifts and test the other equations.
The recursions use the cyclic box [0,2]^N, so every off-center degree
contains at most one full winding. No higher winding is needed here.
"""

from functools import lru_cache
from itertools import combinations, product
from energy_checks import Ring, e, below, grad, particle, separated, difference
from collections import defaultdict


def test(aa, W=3, prime=1000000007, Q=9, t=25):
    K = 2
    R = Ring(W, prime)
    N = len(aa)
    d = N - 1

    @lru_cache(None)
    def theta(x):
        a = [0] * (W + 1)
        for n in range(-W - 1, W + 3):
            if e(n) <= W:
                a[e(n)] = R.red(a[e(n)] + R.power(-x, n))
        return tuple(a)

    def ratio(x, y):
        return R.div(
            theta(R.red(x * R.power(y * t, -1))), theta(R.red(x * R.power(y * Q, -1)))
        )

    # G(n+1)/G(n) = Theta_omega(Q^n*x/y)/Theta_omega(Q^{n+1}*x/(ty)).
    @lru_cache(None)
    def G(x, y, n):
        if not n:
            return R.one
        if n > 0:
            return R.div(G(x, y, n - 1), ratio(R.red(x * R.power(Q, n)), y))
        return R.mul(G(x, y, n + 1), ratio(R.red(x * R.power(Q, n + 1)), y))

    @lru_cache(None)
    def D(l):
        """Leading diagonal D_l(0) in p, keeping omega."""
        t0 = R.power(
            R.red(Q * R.power(t, -1)), sum((N - i - 1) * l[i] for i in range(d))
        )
        a = (t0,) + R.zero[1:]
        for i, j in combinations(range(d), 2):
            a = R.mul(a, G(aa[i], aa[j], l[i] - l[j]))
        return a

    @lru_cache(None)
    def wave(l, K):
        a = tuple(R.red(x * R.power(Q, j)) for x, j in zip(aa, l))
        _, f = particle(R, K, Q, t, a)
        _, g = separated(R, K, Q, t, a)
        row = {(0,) * N: R.one}
        for i in range(d):
            nex = defaultdict(lambda: R.zero)
            for deg, v in row.items():
                for (z, w), b in g[i].items():
                    u = tuple(x + (z if i <= j < d else w) for j, x in enumerate(deg))
                    if below(u, K):
                        nex[u] = R.add(nex[u], R.mul(v, b))
            row = nex
        return f, row

    O = (0,) * N

    def shift(l, j, val=1):
        u = list(l)
        u[j] += val
        u[-1] -= val
        return tuple(u)

    def apply(l, deg):
        return tuple(x + y for x, y in zip(l, grad(deg)))

    def sub(deg):
        return product(*(range(i + 1) for i in deg))

    @lru_cache(None)
    def inv(l, deg):
        """Matrix element B_l(deg) of the inverse particle basis."""
        if deg == O:
            return R.one
        v = R.zero
        for eta in sub(deg):
            if eta == deg:
                continue
            diff = difference(deg, eta)
            inp = apply(l, eta)
            f = wave(inp, max(diff))[0][diff]
            v = R.add(v, R.mul(inv(l, eta), f), -1)
        return v

    def term(l, deg, eta):
        """Term c_l(deg,eta) of the uncorrected kernel."""
        inp = apply(l, eta)
        diff = difference(deg, eta)
        k = wave(inp, max(diff))[1][diff] if diff != O else R.one
        return R.mul(inv(l, eta), R.mul(D(inp), k))

    @lru_cache(None)
    def raw(l, deg):
        v = R.zero
        for eta in sub(deg):
            v = R.add(v, term(l, deg, eta))
        return v

    @lru_cache(None)
    def increment(l, j):
        """R_j(l)=r(l+e_j)-r(l) where D_l(p)/D_l(0)=1+p*r(l)+O(p^2).

        Kill the entry at 1+delta. In its p-linear correction only terms
        with eta equal to a prefix of the suffix delta contribute, since
        delta-eta must still be a suffix or zero. A nonempty prefix shifts
        l by e_j-e_k. Thus r(l+e_j-e_k)-r(l)=R_j(l)-R_k(l+e_j-e_k).
        The lower equation raw(l,delta)=0 gives the pivot -term(l,delta,0).
        """
        if j == d:
            return R.zero
        delta = tuple(int(j <= i < d) for i in range(N))
        shiftdeg = tuple(x + 1 for x in delta)
        assert raw(l, delta) == R.zero
        v = raw(l, shiftdeg)
        den = term(l, delta, O)
        check = den
        for k in range(j + 1, N):
            eta = tuple(int(j <= i < k) for i in range(N))
            c = term(l, delta, eta)
            check = R.add(check, c)
            v = R.add(v, R.mul(c, increment(apply(l, eta), k)), -1)
        assert check == R.zero
        return R.div(v, den)

    @lru_cache(None)
    def r(l):
        """Integrate the increments along a fixed coordinate path from zero."""
        v = R.zero
        h = O
        for i in range(d):
            if l[i] > 0:
                for _ in range(l[i]):
                    v = R.add(v, increment(h, i))
                    h = shift(h, i)
            else:
                for _ in range(-l[i]):
                    h = shift(h, i, -1)
                    v = R.add(v, increment(h, i), -1)
        assert h == l
        return v

    for i, j in combinations(range(d), 2):
        a = R.add(increment(O, i), increment(shift(O, i), j))
        b = R.add(increment(O, j), increment(shift(O, j), i))
        assert a == b, ("curl", i, j, a, b)
    entries = {}
    off = [0, 0]
    failures = 0
    for degree in product(range(K + 1), repeat=N):
        if min(degree) > 1:
            continue
        v = raw(O, degree)
        if min(degree):
            if degree[-1] != degree[-2] and v != R.zero:
                failures += 1
            delta = tuple(x - 1 for x in degree)
            for eta in sub(delta):
                v = R.add(v, R.mul(term(O, delta, eta), r(grad(eta))))
        entries[degree] = v
        if degree[-1] != degree[-2]:
            assert v == R.zero, ("center changed", degree, v)
            off[min(degree)] += 1
    print(
        "  Full winding zero, one. Off-center entries zero:",
        off,
        "through omega^",
        W,
        flush=True,
    )
    print(
        "  Nonzero before the first correction:",
        failures,
        ". Zero curls:",
        d * (d - 1) // 2,
        flush=True,
    )
    assert failures > 0
    scale = entries[(1,) * N]
    for deg in entries:
        if min(deg) == 1:
            entries[deg] = R.add(
                entries[deg], R.mul(scale, entries[tuple(i - 1 for i in deg)]), -1
            )
    return entries


if __name__ == "__main__":
    prime = 1000000007
    alpha = (2, 7, 11, 915584422)
    assert 2 * 7 * 11 * alpha[-1] % prime == 1
    print("N=4, Q=9, t=25, field", prime, "alpha", alpha, flush=True)
    vals = test(alpha)
    s = 13
    lifted = tuple(
        x * pow(s, 1 if i < 3 else -3, prime) % prime for i, x in enumerate(alpha)
    )
    print("Common retained rescaling by", s, "alpha", lifted, flush=True)
    other = test(lifted)
    for deg in vals:
        assert vals[deg] == other[deg], ("retained scaling", deg, vals[deg], other[deg])
    print("Normalized kernel agrees on", len(vals), "entries under common rescaling.")
