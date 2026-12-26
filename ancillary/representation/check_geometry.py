"""Elliptic stable envelopes and the correction on a subset shift.

Run python3 check_geometry.py with mpmath installed.  AO refers to
Aganagic and Okounkov, arXiv:1604.00423.  We use positive real arguments
for the odd theta function, so square roots use the positive branch.
The elliptic parameter is omega.  The difference shift is Q.
"""
from functools import lru_cache
from itertools import combinations

from mpmath import mp


mp.dps = 55
Q, t, omega = map(mp.mpf, ("0.73", "0.84", "0.0027"))
positions = tuple(map(mp.mpf, ("0.82", "1.02", "1.27", "1.54", "1.80", "2.09")))
tol = mp.mpf("1e-43")


@lru_cache(None)
def odd(u, p):
    # The overall sign and argument-independent factor cancel from all ratios.
    return ((1 - u) / mp.sqrt(u) *
            mp.fprod((1 - p**k * u) * (1 - p**k / u) for k in range(1, 28)))


def check(a, b, case):
    err = abs(a - b) / max(1, abs(a), abs(b))
    if not mp.isfinite(err) or err > tol:
        raise AssertionError((case, a, b, err))
    return err


def ao_block(u, z, p):
    # AO (85), in its spectral variable u.  Cotangent weight hbar^{-1} = t.
    h = 1 / t
    th = lambda v: odd(v, p)
    upper = mp.matrix([[th(u), th(h) * th(z * u) / th(z)], [0, th(h / u)]])
    lower = mp.matrix([[th(u * h), 0], [th(h) * th(z / u) / th(z), th(1 / u)]])
    block = upper**-1 * lower
    formula = mp.matrix([
        [th(z * h) * th(z / h) * th(u) / th(z)**2, -th(h) * th(z * u) / th(z)],
        [-th(h) * th(z / u) / th(z), th(u)]
    ]) / th(u / h)
    worst = max(check(block[i, j], formula[i, j], ("AO (85)", u, z, p, i, j))
                for i in range(2) for j in range(2))
    return block[1, 1], worst


def diagonal_ratio(x, chosen, p):
    # AO (45).  Choose the block chamber in which the base is attracting.
    # The opposite chamber interchanges the repelling and attracting weights.
    base = [x[j] / x[i] for i in chosen for j in range(len(x)) if j not in chosen]
    d_plus = (-1)**len(base) * mp.fprod(odd(t / w, p) for w in base)
    d_minus = mp.fprod(odd(w, p) for w in base)
    return d_plus / d_minus


def local_genus(x, chosen, p):
    # Second description.  Here the cotangent weight is Q, flavor t^{-1}.
    # T_I(T*Gr) = W_I + Q W_I^dual, W_I = Hom(S, V/S).
    weights = [x[j] / x[i] for i in chosen for j in range(len(x)) if j not in chosen]
    tangent = weights + [Q / w for w in weights]
    return mp.fprod(odd(w / t, p) / odd(w, p) for w in tangent)


def correction(x, y):
    # Evaluate E via Cartan power sums on the source and target of the shift.
    def term(m):
        def insert(k):
            source = mp.fsum(u**k for u in x)
            target = mp.fsum(u**k for u in y)
            shifted = (target - source) / (Q**k - 1)
            return shifted, source - shifted
        a, b = insert(m)
        c, d = insert(-m)
        dm = omega**m / (m * (1 - omega**m))
        bm = t**m + (Q / t)**m - 1 - Q**m
        return -dm * bm * (a * d + Q**(-m) * c * b) / 2
    return mp.exp(mp.fsum(term(m) for m in range(1, 38)))


def run(n):
    x = positions[:n]
    count = blocks = 0
    worst = mp.zero
    for r in range(n + 1):
        for chosen in combinations(range(n), r):
            other = tuple(i for i in range(n) if i not in chosen)
            y = tuple(v * Q if i in chosen else v for i, v in enumerate(x))
            density = {}
            for p in (mp.zero, omega):
                out = diagonal_ratio(x, chosen, p)
                back = diagonal_ratio(y, other, p)
                density[p] = local_genus(x, chosen, p)
                worst = max(worst, check(out * back, density[p], ("genus", n, chosen, p)))
                if n == 2 and r == 1:
                    s = x[chosen[0]] / x[other[0]]
                    for z in map(mp.mpf, ("0.56", "1.37")):
                        for u, ratio in ((s, out), (1 / (Q * s), back)):
                            channel, err = ao_block(u, z, p)
                            worst = max(worst, err, check(channel * ratio, 1,
                                                         ("AO channel", u, p, z)))
                            blocks += 1
            relative = density[omega] / density[mp.zero]
            worst = max(worst, check(correction(x, y), mp.sqrt(relative), ("E", n, chosen)),
                        check(correction(y, tuple(Q * v for v in x)), mp.sqrt(relative),
                              ("reverse E", n, other)))
            count += 1
    print(f"N={n}  subsets={count}  AO blocks={blocks}  max scaled error={mp.nstr(worst, 4)}")


if __name__ == "__main__":
    for rank in range(2, 7):
        run(rank)
    print("All stable-envelope, elliptic-genus and Cartan checks passed.")
