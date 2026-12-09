#!/usr/bin/env python3
"""Independent numerical checks accompanying the v5 elliptic SL(2) draft.

Uses only Python's standard library. Run: python3 sl2-v5-checks.py
These checks validate formulas at separated generic points; they do not
prove reconstruction, rigidity, descent, or the open Hecke comparison.
"""

import cmath
import math
from collections import Counter

PI = math.pi
TAU = 0.21 + 1.13j
GAMMA = 0.137 + 0.023j
TOL = 1e-10
TERMS = 22
COUNTS = Counter()


def theta(v, tau=TAU):
    return 2 * sum(
        (-1) ** n * cmath.exp(1j * PI * tau * (n + 0.5) ** 2)
        * cmath.sin(2 * PI * (n + 0.5) * v)
        for n in range(TERMS)
    )


def theta_prime_zero(tau=TAU):
    return 4 * PI * sum(
        (-1) ** n * (n + 0.5)
        * cmath.exp(1j * PI * tau * (n + 0.5) ** 2)
        for n in range(TERMS)
    )


def theta4(v, tau):
    return 1 + 2 * sum(
        (-1) ** n * cmath.exp(1j * PI * tau * n * n)
        * cmath.cos(2 * PI * n * v)
        for n in range(1, TERMS)
    )


def check(group, name, actual, expected):
    if isinstance(actual, list):
        a = [x for row in actual for x in row]
        b = [x for row in expected for x in row]
        error = max(abs(x - y) / max(1, abs(x), abs(y))
                    for x, y in zip(a, b))
    else:
        error = abs(actual - expected) / max(1, abs(actual), abs(expected))
    if error > TOL:
        raise AssertionError(f"{group}: {name}: relative error {error:.3e}")
    COUNTS[group] += 1


def identity(n):
    return [[complex(i == j) for j in range(n)] for i in range(n)]


def multiply(a, b):
    return [[sum(a[i][k] * b[k][j] for k in range(len(b)))
             for j in range(len(b[0]))] for i in range(len(a))]


def phi(v, lam):
    return theta_prime_zero() * theta(v + lam) / (theta(v) * theta(lam))


def alpha(v, lam):
    return theta(lam + GAMMA) * theta(v) / (theta(lam) * theta(v - GAMMA))


def beta(v, lam):
    return -theta(v + lam) * theta(GAMMA) / (theta(lam) * theta(v - GAMMA))


def r_fv(v, lam):
    return [
        [1, 0, 0, 0],
        [0, alpha(v, lam), beta(v, lam), 0],
        [0, beta(v, -lam), alpha(v, -lam), 0],
        [0, 0, 0, 1],
    ]


def embed_r(i, j, v, lam, spectator=None):
    """Embed R_ij; spectator supplies the shift lambda-gamma*h_k."""
    result = [[0j] * 8 for _ in range(8)]
    for source in range(8):
        bits = [(source >> (2 - k)) & 1 for k in range(3)]
        effective = lam if spectator is None else (
            lam - GAMMA * (1 if bits[spectator] == 0 else -1)
        )
        block = r_fv(v, effective)
        local_source = 2 * bits[i] + bits[j]
        for local_target in range(4):
            out = bits.copy()
            out[i], out[j] = divmod(local_target, 2)
            target = 4 * out[0] + 2 * out[1] + out[2]
            result[target][source] += block[local_target][local_source]
    return result


def g_d(lam, d, c=0):
    return cmath.exp(c * lam) * math.prod(
        theta(lam - r * GAMMA) for r in range(1, d + 1)
    )


def r_vertex(x):
    h = lambda t: theta(t, 2 * TAU)
    k = lambda t: theta4(t, 2 * TAU)
    a = k(x) * k(GAMMA) / (k(x - GAMMA) * k(0))
    b = h(x) * k(GAMMA) / (h(x - GAMMA) * k(0))
    c = -k(x) * h(GAMMA) / (h(x - GAMMA) * k(0))
    d = -h(x) * h(GAMMA) / (k(x - GAMMA) * k(0))
    return [[a, 0, 0, d], [0, b, c, 0],
            [0, c, b, 0], [d, 0, 0, a]]


def transfer_two_site(v, xi1, xi2):
    r1, r2 = r_vertex(v - xi1), r_vertex(v - xi2)
    t = [[0j] * 4 for _ in range(4)]
    for i1 in range(2):
        for i2 in range(2):
            for j1 in range(2):
                for j2 in range(2):
                    t[2 * i1 + i2][2 * j1 + j2] = sum(
                        r2[2 * a + i2][2 * b + j2]
                        * r1[2 * b + i1][2 * a + j1]
                        for a in range(2) for b in range(2)
                    )
    return t


def main():
    v, lam = 0.327 + 0.091j, 0.413 + 0.161j
    check("theta conventions", "period one", theta(v + 1), -theta(v))
    check("theta conventions", "period tau", theta(v + TAU),
          -cmath.exp(-1j * PI * TAU - 2j * PI * v) * theta(v))
    check("theta conventions", "oddness", theta(-v), -theta(v))

    cv = theta(GAMMA) * theta(v) / (theta_prime_zero() * theta(v - GAMMA))
    check("Poincare kernel", "alpha", cv * phi(GAMMA, lam), alpha(v, lam))
    check("Poincare kernel", "beta", -cv * phi(v, lam), beta(v, lam))
    check("Poincare kernel", "spectral factor", phi(v + TAU, lam),
          cmath.exp(-2j * PI * lam) * phi(v, lam))
    check("Poincare kernel", "base factor", phi(v, lam + TAU),
          cmath.exp(-2j * PI * v) * phi(v, lam))
    eps = 1e-6
    finite_part = (phi(v, eps) + phi(v, -eps)) / 2
    step = 1e-5
    derivative = (theta(v + step) - theta(v - step)) / (2 * step)
    # Central differences cancel the pole and fourth-order differencing
    # avoids conflating truncation error with the claimed theta tolerance.
    derivative_half = (theta(v + step / 2) - theta(v - step / 2)) / step
    derivative = (4 * derivative_half - derivative) / 3
    check("Poincare kernel", "finite part", finite_part, derivative / theta(v))

    c = 0.27 - 0.14j
    zeta = cmath.exp(GAMMA * c)
    for d in range(1, 5):
        check("determinant dressing", f"translation d={d}",
              g_d(lam + GAMMA, d, c) / g_d(lam, d, c),
              zeta * theta(lam) / theta(lam - d * GAMMA))
        ag = (theta(lam + (d - 1) * GAMMA) * theta(lam + d * GAMMA)
              * g_d(lam + (d - 1) * GAMMA, d, c)
              / (theta(lam) * theta(lam - GAMMA)
                 * g_d(lam + (d + 1) * GAMMA, d, c)))
        check("determinant dressing", f"uncancelled factor d={d}", ag, zeta ** -2)
        check("determinant dressing", f"first Bloch factor d={d}",
              g_d(lam + 1, d, c) / g_d(lam, d, c), (-1) ** d * cmath.exp(c))
        check("determinant dressing", f"second Bloch factor d={d}",
              g_d(lam + TAU, d, c) / g_d(lam, d, c),
              (-1) ** d * cmath.exp(c * TAU - 1j * PI * d * TAU
                  - 2j * PI * d * lam + 1j * PI * GAMMA * d * (d + 1)))

    z, w = 0.281 + 0.033j, -0.193 + 0.071j
    for x in (0.119 + 0.137j, -0.231 + 0.193j):
        fp = theta(x - z + GAMMA) * theta(x - w + lam)
        fm = theta(x - w) * theta(x - z + lam + GAMMA)
        gp = theta(x - z) * theta(x - w + lam + GAMMA)
        gm = theta(x - w + GAMMA) * theta(x - z + lam)
        check("theta incidence", "first row", gp,
              alpha(z - w, lam) * fp + beta(z - w, lam) * fm)
        check("theta incidence", "second row", gm,
              beta(z - w, -lam) * fp + alpha(z - w, -lam) * fm)
    det = alpha(v, lam) * alpha(v, -lam) - beta(v, lam) * beta(v, -lam)
    check("theta incidence", "exchange determinant", det,
          theta(v + GAMMA) / theta(v - GAMMA))
    permutation = [[1, 0, 0, 0], [0, 0, 1, 0],
                   [0, 1, 0, 0], [0, 0, 0, 1]]
    r21 = multiply(multiply(permutation, r_fv(-v, lam)), permutation)
    check("theta incidence", "inversion", multiply(r_fv(v, lam), r21), identity(4))
    check("theta incidence", "alpha base descent", alpha(v, lam + TAU),
          cmath.exp(-2j * PI * GAMMA) * alpha(v, lam))
    check("theta incidence", "beta base descent", beta(v, lam + TAU),
          cmath.exp(-2j * PI * v) * beta(v, lam))

    for u, vv in ((0.217 + 0.037j, -0.163 + 0.083j),
                  (0.183 + 0.119j, 0.271 - 0.041j)):
        left = multiply(multiply(embed_r(0, 1, u, lam, 2),
                                 embed_r(0, 2, u + vv, lam)),
                        embed_r(1, 2, vv, lam, 0))
        right = multiply(multiply(embed_r(1, 2, vv, lam),
                                  embed_r(0, 2, u + vv, lam, 1)),
                         embed_r(0, 1, u, lam))
        check("dynamical Yang-Baxter", "full eight dimensional identity", left, right)

    for a, delta, epsilon in ((0.31 + 0.08j, 0.07 + 0.03j, -0.04 + 0.02j),):
        transport = lambda v, a, delta: (
            theta(v + a + delta) * theta(a)
            / (theta(v + a) * theta(a + delta)))
        check("normalized transport", "composition",
              transport(v, a + delta, epsilon) * transport(v, a, delta),
              transport(v, a, delta + epsilon))
        check("normalized transport", "normalization", transport(0, a, delta), 1)

    xi1, xi2 = 0.071 + 0.019j, 0.359 + 0.047j
    bells = {(0, 0): [0, 1, -1, 0], (1, 0): [0, 1, 1, 0],
             (0, 1): [1, 0, 0, -1], (1, 1): [1, 0, 0, 1]}
    for (a, b), bell in bells.items():
        t = (xi1 + xi2 + GAMMA + a + b * TAU) / 2
        zeta_b = cmath.exp(1j * PI * b * GAMMA)
        lhs = math.prod(theta(t - xi - GAMMA) / theta(t - xi)
                        for xi in (xi1, xi2))
        check("periodic two-site", f"Bethe equation {a,b}", lhs, zeta_b ** 2)
        for spectral in (0.227 + 0.121j, -0.139 + 0.093j):
            qfun = lambda x: theta(t - x)
            d = math.prod(theta(spectral - xi) / theta(spectral - xi - GAMMA)
                          for xi in (xi1, xi2))
            eigenvalue = (qfun(spectral + GAMMA) / (zeta_b * qfun(spectral))
                          + zeta_b * d * qfun(spectral - GAMMA) / qfun(spectral))
            matrix = transfer_two_site(spectral, xi1, xi2)
            actual = [[sum(matrix[i][j] * bell[j] for j in range(4))]
                      for i in range(4)]
            expected = [[eigenvalue * component] for component in bell]
            check("periodic two-site", f"direct transfer eigenline {a,b}", actual, expected)

    for group, count in COUNTS.items():
        print(f"PASS {group}: {count} checks")
    print(f"PASS all {sum(COUNTS.values())} checks at relative tolerance {TOL:g}")


if __name__ == "__main__":
    main()
