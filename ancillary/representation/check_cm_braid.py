"""Chamber braids and the auxiliary elliptic matrix on distinct colors.

Rows encode the input color word. The elliptic formula is the transpose
of P R(-z,lambda) in Felder and Varchenko, arXiv:q-alg/9704005, Section 2.
The two limits use first theta to sine and then Im(z) to either infinity.
The separate affine tests use the chamber wall and cyclic translation.
Run with Python 3 and mpmath. Numerical checks only.
"""
from functools import lru_cache
from itertools import permutations

from mpmath import mp

mp.dps = 75
k = mp.mpc("0.263", "0.047")
labels = tuple(mp.mpc(x, y) for x, y in (
    ("0.59", "0.08"), ("0.21", "-0.04"), ("-0.16", "0.11")))
x = mp.mpc("0.135", "0.053")
y = mp.mpc("0.209", "-0.087")
words = tuple(permutations(range(3)))


def theta(tau):
    q = mp.expjpi(tau)  # omega = exp(2 pi i tau) = q^2

    @lru_cache(None)
    def bracket(u):
        return mp.jtheta(1, mp.pi*u, q)

    return bracket


def spectral(t, z, d):
    return mp.matrix([[t(k)*t(d+z), t(z)*t(d+k)],
                      [t(z)*t(d-k), t(k)*t(d-z)]])/(t(z+k)*t(d))


def felder(t, z, d):
    # Column convention, gamma=k.
    def alpha(u):
        return t(z)*t(u+k)/(t(z-k)*t(u))

    def beta(u):
        return -t(z+u)*t(k)/(t(z-k)*t(u))

    return mp.matrix([[alpha(d), beta(d)], [beta(-d), alpha(-d)]])


def wall(d, sign):
    # sign=+1 for upper continuation of the adjacent ratio.
    def a(u):
        return mp.sinpi(u+k)/mp.sinpi(u)

    def b(u):
        return mp.expjpi(-sign*u)*mp.sinpi(k)/mp.sinpi(u)

    return mp.matrix([[b(d), a(d)], [a(-d), b(-d)]])


def braid(slot, block, scale=1):
    M = mp.matrix(len(words))
    for index, word in enumerate(words):
        i, j = word[slot:slot+2]
        if i > j:
            continue
        swapped = word[:slot] + (j, i) + word[slot+2:]
        indices = (index, words.index(swapped))
        B = block((labels[i]-labels[j])/abs(scale))
        for a, s in enumerate(indices):
            for b, r in enumerate(indices):
                M[s, r] = B[a, b]
    return M


def check():
    errors = []
    limits = []

    def compare(A, B):
        e = mp.norm(A-B)
        assert e < mp.mpf("1e-62"), e
        errors.append(e)

    flip = mp.matrix([[0, 1], [1, 0]])
    I = mp.eye(2)
    u = labels[0]-labels[1]
    for tau in (mp.mpc("0.18", "0.85"), mp.mpc("-0.27", "1.19")):
        t = theta(tau)
        for n in (1, -2, 3):
            d = u/abs(n)
            B = spectral(t, x, d)
            compare(B, (flip*felder(t, -x, d)).T)
            compare(B*spectral(t, -x, d), I)
            compare(mp.det(B), t(k-x)/t(k+x))
            compare(spectral(t, x, d+1), B)
            compare(spectral(t, x+1, d), B)
            # A negative dilation also reverses the order of the two slots.
            scaled = spectral(t, x, u/n)
            compare(B, flip*scaled*flip if n < 0 else scaled)
            # Theta ratios have distinct multipliers under the second period.
            twisted = mp.matrix([
                [B[0, 0]*mp.expjpi(-2*x), B[0, 1]*mp.expjpi(-2*k)],
                [B[1, 0]*mp.expjpi(2*k), B[1, 1]*mp.expjpi(2*x)]])
            compare(spectral(t, x, d+tau), twisted)
            if abs(n) > 1:
                assert mp.norm(spectral(t, x, d+1/abs(n))-B) > mp.mpf("1e-5")

            def S(slot, z, scale=n):
                return braid(slot, lambda v: spectral(t, z, v), scale)

            compare(S(0, x)*S(1, x+y)*S(0, y),
                    S(1, y)*S(0, x+y)*S(1, x))
            compare(S(0, x)*S(0, -x), mp.eye(6))
        # One should not assign three independent dilations to one braid.
        defect = (S(0, x, 1)*S(1, x+y, 2)*S(0, y, 3)
                  - S(1, y, 3)*S(0, x+y, 2)*S(1, x, 1))
        assert mp.norm(defect) > mp.mpf("1e-5")

    for n in (1, 2, 3):
        d = u/n
        compare(wall(d, 1)*wall(d, -1), I)
        compare(spectral(theta(28j), x, d), spectral(mp.sinpi, x, d))
        for s in (-1, 1):
            W = wall(d, s)
            compare((W-mp.expjpi(-s*k)*I)*(W+mp.expjpi(s*k)*I), mp.zeros(2))
            L, R = (braid(j, lambda v: wall(v, s), n) for j in (0, 1))
            compare(L*R*L, R*L*R)
            err = mp.norm(spectral(mp.sinpi, x+s*20j, d)-mp.expjpi(s*k)*W)
            assert err < mp.mpf("1e-50"), err
            limits.append(err)
    print(f"{len(errors)} finite matrix comparisons, max residual "
          f"{mp.nstr(max(errors), 4)}")
    print(f"{len(limits)} signed trigonometric limits, max error "
          f"{mp.nstr(max(limits), 4)}")
    print("The tested unequal scales (1,2,3) violate the common-scale braid.")


def check_affine(N, sign):
    """Compare every coefficient of the resulting affine substitutions."""
    base = (labels + (mp.mpc("-0.415", "-0.29"),))[:N]
    b = k-1
    start = tuple((i, 0) for i in range(N))
    residuals = []

    # A point is a tuple of pairs (i,m), representing base[i] + b*m.
    # This makes the permutation and translation labels exact.
    def move(p, step):
        return p[0], p[1]+step

    def diff(p, q):
        return base[p[0]]-base[q[0]] + b*(p[1]-q[1])

    @lru_cache(None)
    def r(u):
        return mp.fprod(mp.sinpi(diff(u[0], v))/mp.sinpi(diff(u[0], v)+k)
                        for v in u[1:])

    @lru_cache(None)
    def step(op, u):
        if op == "L":
            v = (move(u[-1], -1),) + u[:-1]
            return ((v, r(v)),)
        if op == "inv":
            v = u[1:] + (move(u[0], 1),)
            return ((v, 1/r(u)),)
        assert 1 <= op < N
        i, j = u[op-1:op+1]
        w = u[:op-1] + (j, i) + u[op+1:]
        B = wall(diff(i, j), sign)
        return ((u, B[0, 0]), (w, B[0, 1]))

    def coefficients(word):
        terms = {start: mp.mpf(1)}
        for generator in word:
            # B_0 = L^{-1} B_{N-1} L.
            for op in (("inv", N-1, "L") if generator == 0 else (generator,)):
                out = {}
                for u, coeff in terms.items():
                    for v, weight in step(op, u):
                        out[v] = out.get(v, 0) + coeff*weight
                terms = out
        return terms

    def compare(left, right):
        A = coefficients(left)
        B = right if isinstance(right, dict) else coefficients(right)
        error = max(abs(A.get(v, 0)-B.get(v, 0)) for v in A.keys() | B.keys())
        assert error < mp.mpf("1e-62"), (N, sign, left, right, error)
        residuals.append(error)

    central = ("L",)*N
    compare(central, {tuple(move(i, -1) for i in start): 1})
    compare(("inv", "L"), ())
    compare(("L", "inv"), ())
    for i in range(N):
        compare(("inv", i, "L"), ((i+1) % N,))
        compare(central+(i,), (i,)+central)
        for j in range(i+1, N):
            if j-i in (1, N-1):
                compare((i, j, i), (j, i, j))
            else:
                compare((i, j), (j, i))
    print(f"N={N}, sign={sign:+d}, {len(residuals)} affine comparisons, "
          f"max residual {mp.nstr(max(residuals), 4)}")


if __name__ == "__main__":
    check()
    for rank in (3, 4):
        for orientation in (-1, 1):
            check_affine(rank, orientation)
