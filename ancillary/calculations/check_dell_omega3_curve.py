"""Test full rank-three DELL shift coefficients on a marked elliptic curve.

Use a normalized sigma net on a smooth Weierstrass curve. Q and t are
the two marked points. Position ratios are specified as integer combinations
of them. This exact finite-field test leaves the elliptic curve nonsingular
but samples its moduli, so it does not prove meromorphic identities.
The omitted monomial and sigma-normalization factors are common at each
net shift and winding by the linear and Gram computations in Section 1.
"""

from argparse import ArgumentParser
from collections import defaultdict
from functools import cache
from itertools import product
from math import isqrt
from check_dual_four_tail_two_box import FiniteCurve


def check(limit, prime, shape, spectrum):
    curve = FiniteCurve(prime, *shape)
    # Logs of x1/x2, x2/x3, and x1/x3 in the basis log Q, log t.
    a, b, c, d = spectrum
    positions = (a, b), (a+c, b+d), (c, d)
    pairs = (0, 1), (0, 2), (1, 2)
    modes = defaultdict(list)
    bound = isqrt(2*limit)+2
    for n in product(range(-bound, bound+2), repeat=3):
        degree = sum(v*(v-1)//2 for v in n)
        if degree <= limit and 0 <= sum(n) <= 2:
            modes[sum(n), degree].append(n)

    @cache
    def coefficient(l, n):
        r = 1
        for (i, j), (x, y) in zip(pairs, positions):
            a, b = l[i]-l[j], n[i]-n[j]
            if b:
                r = r*curve.net(x+a, y+b)*curve.inv(curve.net(x+a, y)) % prime
        return r

    def multiply(left, right, out, sign):
        for l, w in left.items():
            for n in right:
                m = tuple(a+b for a, b in zip(l, n))
                out[m] = (out[m] + sign*w*coefficient(l,n)) % prime

    zero = (0, 0, 0)
    # Left prefixes of D_r D_0^{-1}; solve (D_r D_0^{-1})D_0=D_r.
    prefixes = {}
    for k in range(limit+1):
        for r in (1, 2):
            s = defaultdict(int)
            multiply({zero:1}, modes[r,k], s, 1)
            for j in range(1,k+1):
                multiply(prefixes[r,k-j], modes[0,j], s,-1)
            prefixes[r,k] = {m:v for m,v in s.items() if v}
        residual = defaultdict(int)
        for j in range(k+1):
            multiply(prefixes[1,k-j], modes[2,j], residual, 1)
            multiply(prefixes[2,k-j], modes[1,j], residual,-1)
        assert not any(residual.values()), (k, {m:v for m,v in residual.items() if v})
        print(f'omega^{k}: {len(residual)} ordered shifts, '
              f'{len({tuple(sorted(m, reverse=True)) for m in residual})} orbits', flush=True)


if __name__ == '__main__':
    if not __debug__:
        raise SystemExit('Run without -O.')
    p = ArgumentParser(description=__doc__)
    p.add_argument('--order', type=int, default=8)
    p.add_argument('--prime', type=int, default=1000003)
    p.add_argument('--curve', type=int, nargs=3, default=(3,7,11), metavar=('b','c','d'))
    p.add_argument('--positions', type=int, nargs=4, default=(7,11,13,-3),
                   metavar=('A','B','C','D'))
    o = p.parse_args()
    if o.order < 0:
        p.error('order must be nonnegative')
    check(o.order, o.prime, o.curve, o.positions)
