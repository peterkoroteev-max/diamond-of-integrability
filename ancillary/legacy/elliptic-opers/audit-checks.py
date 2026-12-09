"""Numerical transcription checks for the elliptic-oper audit; no dependencies."""
import cmath
import itertools
import json
import math

OMEGA = 0.037
Q = 1.31
TERMS = range(-12, 13)


def theta(x):
    return sum((-x) ** n * OMEGA ** (n * (n - 1) // 2) for n in TERMS)


def determinant(a):
    n = len(a)
    total = 0j
    for p in itertools.permutations(range(n)):
        inversions = sum(p[i] > p[j] for i in range(n) for j in range(i + 1, n))
        total += (-1) ** inversions * math.prod(a[i][p[i]] for i in range(n))
    return total


def wronskian(twists, momenta, z):
    return determinant([[x ** r * theta(p / (Q ** r * z))
                         for x, p in zip(twists, momenta)]
                        for r in range(len(twists))])


def relative_error(a, b):
    return abs(a - b) / max(1, abs(a), abs(b))


checks = {}
z = 1.71 + 0.23j
a = 0.73 + 0.11j
checks['theta_automorphy'] = relative_error(theta(a / (OMEGA * z)),
                                           -a / (OMEGA * z) * theta(a / z))

sites = [(0.71 + 0.05j, 1), (1.07 + 0.16j, 3)]


def rho(v):
    return math.prod(theta(Q ** (-j) * site / v)
                     for site, weight in sites for j in range(weight))


ratio = rho(z) / rho(z / Q)
telescoped = math.prod(theta(Q ** (1 - weight) * site / z) / theta(Q * site / z)
                       for site, weight in sites)
checks['rho_telescope'] = relative_error(ratio, telescoped)

# Direct elimination from the displayed 2x2 companion matrix.
rho0, rho1, t1 = rho(z), rho(Q * z), 2.3 + 0.17j
f1, f2 = 0.8 - 0.2j, 0.6 + 0.1j
f1_next = rho0 * f2
f2_next = -f1 / rho0 + t1 / rho1 * f2
f1_twice = rho1 * f2_next
checks['scalar_elimination'] = abs(f1_twice - t1 / rho0 * f1_next + rho1 / rho0 * f1)

twists = [0.79 + 0.07j, 1.52 - 0.04j, 2.11 + 0.09j]
momenta = [0.61 + 0.12j, 1.13 + 0.08j, 1.81 - 0.05j]
for j in (1, 2):
    def d(r, v):
        return wronskian(twists[:r], momenta[:r], v) if r else 1

    def e(v):
        ix = list(range(j - 1)) + [j]
        return wronskian([twists[k] for k in ix], [momenta[k] for k in ix], v)

    lhs = d(j + 1, z) * d(j - 1, Q * z)
    rhs = twists[j] * d(j, z) * e(Q * z) - twists[j - 1] * d(j, Q * z) * e(z)
    checks[f'Desnanot_Jacobi_j{j}'] = relative_error(lhs, rhs)

vandermonde = math.prod(twists[b] - twists[a]
                       for a in range(3) for b in range(a + 1, 3))
series = 0j
for ns in itertools.product(range(-6, 7), repeat=3):
    pair = math.prod((twists[b] * Q ** (-ns[b]) - twists[a] * Q ** (-ns[a])) /
                     (twists[b] - twists[a])
                     for a in range(3) for b in range(a + 1, 3))
    series += (OMEGA ** sum(n * (n - 1) // 2 for n in ns)
               * (-z) ** (-sum(ns)) * pair
               * math.prod(p ** n for p, n in zip(momenta, ns)))
checks['theta_Vandermonde_N3'] = relative_error(wronskian(twists, momenta, z) / vandermonde,
                                              series)

multiplier = ((-1) ** 3 * math.prod(momenta) * Q ** (-3)
              * OMEGA ** (-3) * z ** (-3))
checks['top_Wronskian_automorphy'] = relative_error(wronskian(twists, momenta, OMEGA * z),
                                                  multiplier * wronskian(twists, momenta, z))

print(json.dumps({'relative_or_absolute_errors': checks,
                  'tolerance': 1e-10,
                  'all_pass': all(error < 1e-10 for error in checks.values())}, indent=2))
assert all(error < 1e-10 for error in checks.values())
