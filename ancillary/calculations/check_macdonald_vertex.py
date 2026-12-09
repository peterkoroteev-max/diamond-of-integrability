"""Exact checks for the Macdonald/vertex normalization at oval 5.

Only the Python standard library is required.  The JSON stdout contract is
consumed by ancillary/verify.py; assertion failures terminate with a nonzero
status.  These rational evaluations accompany the termwise analytic proof.

Conventions: Q is the source rotation, H is the parameter called hbar in
KPSZ, arXiv:1705.10419, Proposition 3.2, and A is the character of V_1 at
the chosen T*P1 fixed point.  B is the other framing character.  We use
the effective Novikov variable Z in

  V_A^H(Z) = sum_d (Q Z/H)^d
      (H;Q)_d (H B/A;Q)_d / ((Q;Q)_d (Q B/A;Q)_d).

In the displayed KPSZ Proposition 3.2, N(d)=2d and the extra polarization
factor is Q^d, so this convention has Z=Q*z_raw.  In the normalization
of arXiv:1805.00986, Corollary 2.8, Z is its displayed zeta_1/zeta_2.
The latter source's auxiliary t=Q/H is not our Macdonald coupling H.

The Macdonald ordered spectral pair is (B,A), with character shifts
T_1 C=B C, T_2 C=(A/H) C.  For H'=Q/H, the scalar gauge is
G_H(Z)=(H Z;Q)_infinity / (H' Z;Q)_infinity, and
V_A^H=G_H V_A^{H'}.  No geometric mirror theorem is assumed here.
"""

from collections import Counter
from fractions import Fraction as F
from itertools import combinations
from math import prod
import json


COUNTS = Counter()
CASES = (
    (F(2, 3), F(3, 5), F(4), F(7)),
    (F(3, 4), F(2, 7), F(5), F(11)),
    (F(5, 7), F(4, 9), F(3), F(8)),
)
POSITIONS = (F(2, 11), F(3, 7), F(5, 4), F(13, 3))
DEGREE = 8


def equal(group, actual, expected):
    if actual != expected:
        raise AssertionError((group, actual, expected))
    COUNTS[group] += 1


def different(group, actual, excluded):
    if actual == excluded:
        raise AssertionError((group, "negative control did not separate"))
    COUNTS[group] += 1


def pochhammer(value, q, degree):
    return prod((1 - value*q**j for j in range(degree)), start=F(1))


def vertex_coefficients(q, h, a, b, degree):
    return [
        (q/h)**d * pochhammer(h, q, d) * pochhammer(h*b/a, q, d)
        / (pochhammer(q, q, d) * pochhammer(q*b/a, q, d))
        for d in range(degree + 1)
    ]


def macdonald_coefficients(q, t, spectral_a, spectral_b, degree):
    """Obtain coefficients independently from the cleared D_1 equation."""
    values = [F(1)]
    for d in range(1, degree + 1):
        denominator = spectral_a*q**d + spectral_b*q**(-d) - spectral_a - spectral_b
        numerator = (spectral_a*t*q**(d-1)
                     + spectral_b/t*q**(1-d) - spectral_a - spectral_b)
        values.append(values[-1] * numerator / denominator)
    return values


def check_fixed_point_and_recurrence():
    for q, h, a, b in CASES:
        vertex = vertex_coefficients(q, h, a, b, DEGREE)
        macdonald = macdonald_coefficients(q, h, b, a, DEGREE)
        for d in range(DEGREE + 1):
            equal("fixed-point vertex equals reversed-label Macdonald series",
                  vertex[d], macdonald[d])
        for d in range(1, DEGREE + 1):
            wanted = (q/h * (1-h*q**(d-1)) * (1-h*b/a*q**(d-1))
                      / ((1-q**d) * (1-b/a*q**d)))
            equal("displayed coefficient recurrence", macdonald[d]/macdonald[d-1], wanted)
        # q^{N(d)/2}=q^d and the two brace signs give (q/h)^d.
        for d in range(DEGREE + 1):
            raw_coefficient = q**d * vertex[d]
            equal("KPSZ raw Novikov rescaling Z=Q*z_raw", raw_coefficient,
                  (q*q/h)**d * pochhammer(h, q, d) * pochhammer(h*b/a, q, d)
                  / (pochhammer(q, q, d) * pochhammer(q*b/a, q, d)))
        different("omitting fixed-point reversal is detected", vertex[1],
                  macdonald_coefficients(q, h, a, b, 1)[1])
        equal("full-cycle eigenvalue", h*b*(a/h), a*b)


def gauge_coefficients(q, h, degree):
    """G=(hZ;q)_inf/((q/h)Z;q)_inf, via its shift equation."""
    hp = q/h
    values = [F(1)]
    for d in range(1, degree + 1):
        values.append(values[-1] * (h*q**(d-1)-hp) / (q**d-1))
    return values


def check_q_euler():
    for q, h, a, b in CASES:
        hp = q/h
        original = vertex_coefficients(q, h, a, b, DEGREE)
        transformed = vertex_coefficients(q, hp, a, b, DEGREE)
        gauge = gauge_coefficients(q, h, DEGREE)
        for d in range(DEGREE + 1):
            equal("q-Euler coefficient convolution", original[d],
                  sum(gauge[j]*transformed[d-j] for j in range(d+1)))
        for d in range(1, DEGREE + 1):
            equal("q-Euler gauge shift equation",
                  q**d*gauge[d] - h*q**(d-1)*gauge[d-1],
                  gauge[d] - hp*gauge[d-1])
        different("finite-Q coupling is Q/H rather than 1/H",
                  transformed[1], vertex_coefficients(q, 1/h, a, b, 1)[1])


def macdonald_subset_coefficient(x, t, selected):
    r = len(selected)
    return t**(r*(r-1)//2) * prod(
        ((t*x[i]-x[j])/(x[i]-x[j])
         for i in selected for j in range(len(x)) if j not in selected),
        start=F(1),
    )


def scalar_gauge_shift_ratio(x, q, t, selected):
    """Compute T_I S/S without logarithms or infinite products.

    S=prod_i X_i^((i-1)log(t/t')/log(q))
      *prod_{i<j} (t'X_i/X_j;q)_inf/(tX_i/X_j;q)_inf, t'=q/t.
    Indices in this function start at zero.
    """
    tp = q/t
    ratio = (t/tp)**sum(selected)
    for i, j in combinations(range(len(x)), 2):
        z = x[i]/x[j]
        if i in selected and j not in selected:
            ratio *= (1-t*z)/(1-tp*z)
        elif i not in selected and j in selected:
            ratio *= (1-tp*z/q)/(1-t*z/q)
    return ratio


def check_full_family_gauge():
    for q, t, _, _ in CASES:
        tp = q/t
        for rank in (2, 3, 4):
            x = POSITIONS[:rank]
            for r in range(1, rank+1):
                for subset in combinations(range(rank), r):
                    selected = set(subset)
                    equal("all-subset monic Macdonald scalar gauge",
                          macdonald_subset_coefficient(x, tp, selected)
                          * scalar_gauge_shift_ratio(x, q, t, selected),
                          macdonald_subset_coefficient(x, t, selected))


def main():
    check_fixed_point_and_recurrence()
    check_q_euler()
    check_full_family_gauge()
    print(json.dumps({
        "status": "passed",
        "arithmetic": "fractions.Fraction (exact)",
        "parameter_sets": len(CASES),
        "series_degree": DEGREE,
        "gauge_ranks": [2, 3, 4],
        "checks": dict(COUNTS),
        "total_checks": sum(COUNTS.values()),
    }, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
