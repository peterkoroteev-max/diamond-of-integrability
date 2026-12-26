"""Numerical tests of the two gauges for the elliptic Miki rotation.

Run python3 check_rotation.py with mpmath installed. The current tests
evaluate the undressing exponentials on the appropriate side of the shift
and compare the resulting edge with an independently computed gauge ratio.
We also test the common factor L for both signs, the higher shift
coefficients for all subsets, and the symmetrized pairing at each weight
against its value at zero. These are finite tests of the formal identities.
"""
from functools import lru_cache
from itertools import combinations, combinations_with_replacement

from mpmath import mp


mp.dps = 65
Q, t, omega = map(mp.mpf, ("0.69", "0.81", "0.0023"))
tol = mp.mpf("1e-52")
modes = range(1, 51)


def d(m):
    return omega**m / (m * (1 - omega**m))


def c(m):
    return (1 - t**(-m)) * (1 - (t / Q)**m) / m


def poch(v):
    # (omega v; omega)_infinity
    return mp.fprod(1 - omega**k * v for k in range(1, 30))


@lru_cache(None)
def theta(z, elliptic):
    return (1 - z) * (poch(z) * poch(1 / z) if elliptic else 1)


def a(sign, elliptic):
    if not elliptic:
        return 1 - t**sign
    return ((1 - t**sign) * poch((t / Q)**sign)
            * poch(t**(-sign)) / (poch(1) * poch(Q**(-sign))))


def moved(v, i, step):
    return tuple(x * Q**step if i == j else x for j, x in enumerate(v))


@lru_cache(None)
def power(v, m):
    return mp.fsum(x**m for x in v)


def undress(sign, v, w):
    # X+ = exp(sum m d_m alpha_{-m} w^m) x+
    # X- = x- exp(-sum m d_m alpha_m w^{-m}).
    return mp.exp(mp.fsum(
        sign * m * d(m) * c(-sign * m) * power(v, -sign * m)
        * w**(sign * m) for m in modes))


@lru_cache(None)
def G(v):
    return mp.exp(-mp.fsum(
        d(m) * (t**m - 1) / (Q**m - 1)
        * (power(v, m) * power(v, -m) - len(v)) for m in modes))


def b(m):
    return t**m + (Q / t)**m - 1 - Q**m


def r(m):
    return d(m) * b(m) / (Q**m - 1)


@lru_cache(None)
def J(v):
    return mp.exp(mp.fsum(
        r(m) * mp.fsum((x / y)**m for x, y in combinations(v, 2))
        for m in modes))


@lru_cache(None)
def B(v):
    return mp.exp(-mp.fsum(
        r(m) * power(v, m) * power(v, -m) / 2 for m in modes))


def J_sym(v):
    return J(v) * B(v)


def G_sym(v):
    return G(v) / B(v)


def L(v, w):
    # This factor acts on the left for x+ and on the right for x-.
    return mp.exp(-mp.fsum(
        d(m) * b(m) * (w**m * power(v, -m) - 1
                       + Q**(-m) * (w**(-m) * power(v, m) - 1)) / 2
        for m in modes))


def shift_coefficient(v, chosen, elliptic):
    k = len(chosen)
    return t**(k * (k - 1) // 2) * mp.fprod(
        theta(t * v[i] / v[j], elliptic) / theta(v[i] / v[j], elliptic)
        for i in chosen for j in range(len(v)) if j not in chosen)


@lru_cache(None)
def cross_pair(s):
    return mp.exp(-mp.fsum(
        d(m) * b(m) * (s**m + (Q * s)**(-m)) / 2 for m in modes))


def cross_correction(v, chosen):
    return mp.fprod(cross_pair(v[i] / v[j])
                    for i in chosen for j in range(len(v)) if j not in chosen)


def g(mu, elliptic):
    ans = t**(-sum(i * x for i, x in enumerate(mu)))
    for i, j in combinations(range(len(mu)), 2):
        for k in range(mu[i] - mu[j]):
            z = t**(j - i) * Q**k
            ans *= theta(z, elliptic) / theta(t * z, elliptic)
    return ans


def V(mu):
    return tuple(Q**x * t**(len(mu) - 1 - i) for i, x in enumerate(mu))


def pairing_ratio(mu):
    v = V(mu)
    return J_sym(v) / (G_sym(v) * g(mu, True) / g(mu, False))


def edge2(v, i, sign, elliptic):
    value = a(sign, elliptic)
    for j in range(len(v)):
        if (i - j) * sign > 0:
            s = (v[i] / v[j])**sign
            value *= (theta(t * s, elliptic) * theta(Q * s / t, elliptic)
                      / (theta(s, elliptic) * theta(Q * s, elliptic)))
    return value


def edge3(v, i, sign, elliptic):
    return a(sign, elliptic) * mp.fprod(
        theta(t**(-sign) * v[i] / y, elliptic) / theta(v[i] / y, elliptic)
        for j, y in enumerate(v) if i != j)


def error(lhs, rhs, case):
    err = abs(lhs - rhs) / max(1, abs(lhs), abs(rhs))
    if not mp.isfinite(err) or err > tol:
        raise AssertionError((case, lhs, rhs, err))
    return err


def run(n):
    # Ordinary eRS on functions. Check generic points off the weight lattice.
    ordinary, dual, symmetry, dressing, subsets = [], [], [], [], []
    for sample in ("0.27", "-0.19"):
        x = tuple(mp.exp(mp.mpf(sample) * i + mp.mpf("0.013") * i**2)
                  for i in range(n))
        for i in range(n):
            for sign in (1, -1):
                y = moved(x, i, -sign)
                w = x[i] / Q if sign > 0 else x[i]
                lhs = edge3(x, i, sign, True) * undress(
                    sign, x if sign > 0 else y, w)
                rhs = edge3(x, i, sign, False) * G(y) / G(x)
                ordinary.append(error(lhs, rhs, ("oval 3", x, i, sign)))
                lhs = edge3(x, i, sign, True) * G_sym(x) / (a(sign, True) * G_sym(y))
                rhs = (edge3(x, i, sign, False) / a(sign, False)
                       * L(x if sign > 0 else y, w))
                dressing.append(error(lhs, rhs, ("oval 3 L", x, i, sign)))
        for size in range(1, n + 1):
            for chosen in combinations(range(n), size):
                y = tuple(v * Q if j in chosen else v for j, v in enumerate(x))
                lhs = shift_coefficient(x, chosen, True) * G_sym(x) / G_sym(y)
                rhs = shift_coefficient(x, chosen, False) * cross_correction(x, chosen)
                subsets.append(error(lhs, rhs, ("oval 3 subset", x, chosen)))

    # Dual eRS on the Laurent basis. Both signs include determinant twists.
    base = pairing_ratio((0,) * n)
    for parts in combinations_with_replacement(range(-1, 2), n):
        mu = parts[::-1]
        v = V(mu)
        symmetry.append(error(pairing_ratio(mu), base, ("pairing", mu)))
        for i in range(n):
            for sign in (1, -1):
                step = tuple(a + sign * (i == j) for j, a in enumerate(mu))
                if step != tuple(sorted(step, reverse=True)):
                    continue
                y = moved(v, i, sign)
                w = v[i] if sign > 0 else v[i] / Q
                lhs = edge2(v, i, sign, True) * undress(
                    sign, y if sign > 0 else v, w)
                rhs = edge2(v, i, sign, False) * J(y) / J(v)
                dual.append(error(lhs, rhs, ("oval 2", mu, i, sign)))
                lhs = edge2(v, i, sign, True) * J_sym(v) / (a(sign, True) * J_sym(y))
                rhs = (edge2(v, i, sign, False) / a(sign, False)
                       * L(y if sign > 0 else v, w))
                dressing.append(error(lhs, rhs, ("oval 2 L", mu, i, sign)))
    worst = max(dual + ordinary + dressing + subsets + symmetry)
    print(f"N={n}  oval 2 edges={len(dual)}  oval 3 edges={len(ordinary)}  "
          f"L={len(dressing)}  subsets={len(subsets)}  pairings={len(symmetry)}  "
          f"max scaled error={mp.nstr(worst, 4)}")


if __name__ == "__main__":
    for rank in range(1, 6):
        run(rank)
    print("All checks passed.")
