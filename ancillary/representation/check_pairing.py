"""Run with python3 check_pairing.py and mpmath installed.

Test every nonempty strip on all dominant signatures in [-2, 2]^N,
1 <= N <= 5. The spectral points are V_i = t^(N-i) q^mu_i (one-based).
The normalized left currents x^- and x^+ shift the function argument
forward and backward, respectively. Scalar current prefactors cancel
in the two Cartan commutators, so we omit them.
"""

from functools import lru_cache
from itertools import combinations, combinations_with_replacement

from mpmath import mp


mp.dps = 60
q, t, p = map(mp.mpf, ("0.73", "0.59", "0.013"))
tolerance = mp.mpf("1e-47")


@lru_cache(None)
def theta(a, b):
    """Multiplicative theta at q^a t^b with elliptic parameter p."""
    z = q**a * t**b
    value = 1 - z
    power = p
    while power * max(z, 1 / z) > mp.eps:
        value *= (1 - power * z) * (1 - power / z)
        power *= p
    return value


@lru_cache(None)
def gauge(mu):
    value = t ** (-sum(i * part for i, part in enumerate(mu)))
    for i, j in combinations(range(len(mu)), 2):
        for k in range(mu[i] - mu[j]):
            value *= theta(k, j - i) / theta(k, j - i + 1)
    return value


@lru_cache(None)
def kernel(a, b):
    """K(s) at s = q^a t^b."""
    return (theta(a, b + 1) * theta(a + 1, b - 1)
            / (theta(a, b) * theta(a + 1, b)))


def strip(mu, chosen, step):
    # P is the product across the cut, with no overall t power.
    # A is the ordered product in the signature basis.
    P = A = mp.one
    for i in chosen:
        for j in range(len(mu)):
            if j in chosen:
                continue
            a, b = mu[i] - mu[j], j - i
            P *= theta(a, b + step) / theta(a, b)
            if step == 1 and j < i:
                A *= kernel(a, b)
            if step == -1 and j > i:
                A *= kernel(-a, -b)
    return P, A


@lru_cache(None)
def points(mu):
    return tuple(t ** (len(mu) - 1 - i) * q**part
                 for i, part in enumerate(mu))


@lru_cache(None)
def alpha(mu, m):
    c = (1 - t**(-m)) * (1 - (t / q)**m) / m
    return c * mp.fsum(v**m for v in points(mu))


def check(lhs, rhs, case):
    error = abs(lhs - rhs) / max(1, abs(lhs), abs(rhs))
    if error > tolerance or not mp.isfinite(error):
        raise AssertionError((case, lhs, rhs, error))
    return error


def run(rank):
    signatures = allowed = walls = commutators = 0
    worst = mp.zero
    for parts in combinations_with_replacement(range(-2, 3), rank):
        mu = parts[::-1]
        signatures += 1
        for r in range(1, rank + 1):
            for chosen in combinations(range(rank), r):
                for step in (1, -1):
                    nu = tuple(v + step if i in chosen else v
                               for i, v in enumerate(mu))
                    case = (mu, chosen, step)
                    P, A = strip(mu, chosen, step)
                    if any(a < b for a, b in zip(nu, nu[1:])):
                        # No gauge is evaluated outside the dominant chamber.
                        if P != 0 or A != 0:
                            raise AssertionError(("wall", case, P, A))
                        walls += 1
                        continue
                    allowed += 1
                    power = step * (r * (r - 1) // 2)
                    lhs = t**power * gauge(nu) / gauge(mu) * P
                    worst = max(worst, check(lhs, A, case))
                    if r != 1:
                        continue

                    # The delta support is v for x^- and v/q for x^+.
                    # Comparing its coefficient checks every current mode.
                    v = points(mu)[chosen[0]]
                    support = v if step == 1 else v / q
                    for m in (1, -1):
                        kappa = (1 - q**m) * (1 - t**(-m)) * (1 - (t / q)**m)
                        lhs = (alpha(mu, m) - alpha(nu, m)) * P
                        rhs = step * kappa / m * support**m * P
                        worst = max(worst, check(lhs, rhs, (case, m)))
                        commutators += 1

    print(f"N={rank}  signatures={signatures}  allowed={allowed}  "
          f"walls={walls}  commutators={commutators}  "
          f"max scaled error={mp.nstr(worst, 4)}")


if __name__ == "__main__":
    for rank in range(1, 6):
        run(rank)
    print("All checks passed.")
