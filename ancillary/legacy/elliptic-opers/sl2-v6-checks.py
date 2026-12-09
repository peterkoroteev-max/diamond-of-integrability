#!/usr/bin/env python3
"""Reproducible numerical formula checks for elliptic-opers-sl2-v6.tex.

Only the Python standard library is required. Run ``python3 sl2-v6-checks.py``
or add ``--json results.json`` to save the complete parameters and errors.
These checks test formulas at the recorded separated complex points. They
are not proofs of reconstruction, genericity, or the open oper--FV comparison.
"""

import argparse
import cmath
import json
import math
from pathlib import Path

PI = math.pi
I = 1j
TERMS = 20
TOLERANCE = 1e-10
TAU = 0.19 + 0.87j
GAMMA = 0.173 + 0.037j
SPECTRAL = 0.233 + 0.091j
LAMBDA = 0.29 + 0.11j
CHECKS = []


def theta(x, tau=TAU, kind=1):
    """Canonical Jacobi theta_j(pi*x | tau), j=1,2,3,4."""
    if kind in (1, 2):
        return 2 * sum(
            cmath.exp(PI * I * tau * (n + 0.5) ** 2)
            * ((-1) ** n * cmath.sin((2*n + 1) * PI * x)
               if kind == 1 else cmath.cos((2*n + 1) * PI * x))
            for n in range(TERMS)
        )
    if kind in (3, 4):
        return 1 + 2 * sum(
            ((-1) ** n if kind == 4 else 1)
            * cmath.exp(PI * I * tau * n*n) * cmath.cos(2*n*PI*x)
            for n in range(1, TERMS)
        )
    raise ValueError("Jacobi theta kind must be 1, 2, 3, or 4")


def theta_prime(x, tau=TAU):
    return 2 * PI * sum(
        (-1) ** n * (2*n + 1)
        * cmath.exp(PI * I * tau * (n + 0.5) ** 2)
        * cmath.cos((2*n + 1) * PI * x)
        for n in range(TERMS)
    )


def theta_mult(x, tau=TAU):
    omega = cmath.exp(2*PI*I*tau)
    return sum((-x) ** n * omega ** (n*(n-1)//2)
               for n in range(-TERMS, TERMS + 1))


def phi(v, ell, tau=TAU):
    return theta_prime(0, tau) * theta(v + ell, tau) / (
        theta(v, tau) * theta(ell, tau))


def alpha(v, ell, gamma=GAMMA, tau=TAU):
    return theta(ell + gamma, tau) * theta(v, tau) / (
        theta(ell, tau) * theta(v - gamma, tau))


def beta(v, ell, gamma=GAMMA, tau=TAU):
    return -theta(v + ell, tau) * theta(gamma, tau) / (
        theta(ell, tau) * theta(v - gamma, tau))


def fv_matrix(v, ell, gamma=GAMMA, tau=TAU):
    return [[1, 0, 0, 0],
            [0, alpha(v, ell, gamma, tau), beta(v, ell, gamma, tau), 0],
            [0, beta(v, -ell, gamma, tau), alpha(v, -ell, gamma, tau), 0],
            [0, 0, 0, 1]]


def flatten(value):
    if isinstance(value, (list, tuple)):
        return [x for item in value for x in flatten(item)]
    return [value]


def check(name, lhs, rhs):
    a, b = flatten(lhs), flatten(rhs)
    if len(a) != len(b):
        raise ValueError("Mismatched shapes in " + name)
    scale = max([1.0] + [abs(x) for x in a] + [abs(x) for x in b])
    error = max(abs(x-y) for x, y in zip(a, b)) / scale
    CHECKS.append({"name": name, "error": error,
                   "pass": math.isfinite(error) and error <= TOLERANCE})


def eye(n):
    return [[int(i == j) for j in range(n)] for i in range(n)]


def matmul(a, b):
    return [[sum(a[i][k] * b[k][j] for k in range(len(b)))
             for j in range(len(b[0]))] for i in range(len(a))]


def matvec(a, v):
    return [sum(x*y for x, y in zip(row, v)) for row in a]


def embed_pair(matrix_for_bits, pair):
    """Embed a two-factor map into three factors, basis (+,-) on each.

    matrix_for_bits sees the input three-bit word; this permits a dynamical
    argument shifted by the weight of the unaffected factor.
    """
    out = [[0j for _ in range(8)] for _ in range(8)]
    for column in range(8):
        bits = [(column >> (2-k)) & 1 for k in range(3)]
        local = matrix_for_bits(bits)
        local_column = 2*bits[pair[0]] + bits[pair[1]]
        for local_row in range(4):
            target = list(bits)
            target[pair[0]], target[pair[1]] = divmod(local_row, 2)
            row = 4*target[0] + 2*target[1] + target[2]
            out[row][column] += local[local_row][local_column]
    return out


def embed_fv(v, ell, pair, gamma=GAMMA, shift_leg=None, tau=TAU):
    def local(bits):
        shifted = ell if shift_leg is None else ell-gamma*(1-2*bits[shift_leg])
        return fv_matrix(v, shifted, gamma, tau)
    return embed_pair(local, pair)


def vertex_matrix(v, gamma=GAMMA, tau=TAU):
    h = lambda x: theta(x, 2*tau, 1)
    k = lambda x: theta(x, 2*tau, 4)
    a = k(v)*k(gamma)/(k(v-gamma)*k(0))
    b = h(v)*k(gamma)/(h(v-gamma)*k(0))
    c = -k(v)*h(gamma)/(h(v-gamma)*k(0))
    d = -h(v)*h(gamma)/(k(v-gamma)*k(0))
    return [[a, 0, 0, d], [0, b, c, 0],
            [0, c, b, 0], [d, 0, 0, a]]


def two_site_transfer(v, sites):
    """Direct 8x8 auxiliary monodromy and auxiliary partial trace."""
    r01 = embed_pair(lambda _: vertex_matrix(v-sites[0]), (0, 1))
    r02 = embed_pair(lambda _: vertex_matrix(v-sites[1]), (0, 2))
    monodromy = matmul(r02, r01)
    return [[sum(monodromy[4*aux+i][4*aux+j] for aux in range(2))
             for j in range(4)] for i in range(4)]


def determinant_section(ell, degree):
    return math.prod(theta(ell-r*GAMMA) for r in range(1, degree+1))


def dressing(ell, degree, c):
    return cmath.exp(c*ell) * determinant_section(ell, degree)


def transport(v, a, delta):
    return theta(v+a+delta)*theta(a)/(theta(v+a)*theta(a+delta))


def run_checks():
    CHECKS.clear()
    v, ell, gamma = SPECTRAL, LAMBDA, GAMMA
    check("theta: oddness", theta(-v), -theta(v))
    check("theta: first period", theta(v+1), -theta(v))
    check("theta: second period", theta(v+TAU),
          -cmath.exp(-PI*I*TAU-2*PI*I*v)*theta(v))
    x2 = -0.183 + 0.057j
    conversion = lambda x: theta_mult(cmath.exp(2*PI*I*x)) / (
        cmath.exp(PI*I*x)*theta(x))
    check("theta: additive/multiplicative normalization", conversion(v), conversion(x2))
    x = 0.71 + 0.13j
    omega = cmath.exp(2*PI*I*TAU)
    check("theta: multiplicative automorphy", theta_mult(x/omega),
          -x/omega*theta_mult(x))
    prefactor = theta(gamma)*theta(v)/(theta_prime(0)*theta(v-gamma))
    check("Poincare: alpha kernel", alpha(v, ell), prefactor*phi(gamma, ell))
    check("Poincare: beta kernel", beta(v, ell), -prefactor*phi(v, ell))
    # Symmetrization removes the simple pole and odd powers; Richardson
    # extrapolation removes the h^2 term. No large 1/h is subtracted by hand.
    step = 0.0003
    even = lambda h: (phi(v, h)+phi(v, -h))/2
    finite_part = (4*even(step/2)-even(step))/3
    check("Poincare: finite part at trivial line", finite_part,
          theta_prime(v)/theta(v))

    c = 0.21 - 0.16j
    zeta = cmath.exp(gamma*c)
    for degree in range(1, 5):
        g = lambda x, degree=degree: dressing(x, degree, c)
        check("determinant d=%d: translation quotient" % degree,
              g(ell+gamma)/g(ell),
              zeta*theta(ell)/theta(ell-degree*gamma))
        check("determinant d=%d: first Bloch factor" % degree,
              g(ell+1), (-1)**degree*cmath.exp(c)*g(ell))
        factor = (-1)**degree * cmath.exp(
            c*TAU-PI*I*degree*TAU-2*PI*I*degree*ell
            +PI*I*gamma*degree*(degree+1))
        check("determinant d=%d: second Bloch factor" % degree,
              g(ell+TAU), factor*g(ell))
        ag = theta(ell+(degree-1)*gamma)*theta(ell+degree*gamma) * (
            g(ell+(degree-1)*gamma)) / (
            theta(ell)*theta(ell-gamma)*g(ell+(degree+1)*gamma))
        check("scalar d=%d: uncancelled factor" % degree, ag, zeta**-2)

    z, w, x = 0.37+0.09j, -0.16+0.04j, 0.13+0.07j
    spectral_difference = z-w
    f = [theta(x-z+gamma)*theta(x-w+ell),
         theta(x-w)*theta(x-z+ell+gamma)]
    target = [theta(x-z)*theta(x-w+ell+gamma),
              theta(x-w+gamma)*theta(x-z+ell)]
    mixed = [row[1:3] for row in fv_matrix(spectral_difference, ell)[1:3]]
    check("incidence: two-point interpolation", matvec(mixed, f), target)
    check("exchange: mixed determinant",
          mixed[0][0]*mixed[1][1]-mixed[0][1]*mixed[1][0],
          theta(spectral_difference+gamma)/theta(spectral_difference-gamma))
    swap = [0, 2, 1, 3]
    rnegative = fv_matrix(-spectral_difference, ell)
    r21 = [[rnegative[swap[i]][swap[j]] for j in range(4)] for i in range(4)]
    check("exchange: inversion", matmul(fv_matrix(spectral_difference, ell), r21), eye(4))
    check("coefficient line: alpha lambda-period", alpha(v, ell+TAU),
          cmath.exp(-2*PI*I*gamma)*alpha(v, ell))
    check("coefficient line: beta lambda-period", beta(v, ell+TAU),
          cmath.exp(-2*PI*I*v)*beta(v, ell))
    check("coefficient line: alpha spectral-period", alpha(v+TAU, ell),
          cmath.exp(-2*PI*I*gamma)*alpha(v, ell))
    check("coefficient line: beta spectral-period", beta(v+TAU, ell),
          cmath.exp(-2*PI*I*(ell+gamma))*beta(v, ell))
    df = [cmath.exp(2*PI*I*w), cmath.exp(2*PI*I*(z-gamma))]
    dg = [cmath.exp(2*PI*I*(w-gamma)), cmath.exp(2*PI*I*z)]
    shifted = [row[1:3] for row in fv_matrix(spectral_difference, ell+TAU)[1:3]]
    check("coefficient line: mixed-block Poincare descent", shifted,
          [[dg[i]*mixed[i][j]/df[j] for j in range(2)] for i in range(2)])

    for index, (u, v2, ell2, gamma2) in enumerate([
        (0.251+0.031j, -0.183+0.073j, LAMBDA, GAMMA),
        (-0.141+0.052j, 0.326+0.021j, 0.371-0.043j, 0.127+0.029j),
    ], 1):
        left = matmul(matmul(embed_fv(u, ell2, (0, 1), gamma2, 2),
                            embed_fv(u+v2, ell2, (0, 2), gamma2)),
                      embed_fv(v2, ell2, (1, 2), gamma2, 0))
        right = matmul(matmul(embed_fv(v2, ell2, (1, 2), gamma2),
                             embed_fv(u+v2, ell2, (0, 2), gamma2, 1)),
                       embed_fv(u, ell2, (0, 1), gamma2))
        check("exchange: full 8x8 DYBE set %d" % index, left, right)

    a, delta, epsilon = 0.21+0.08j, 0.13-0.02j, -0.07+0.05j
    check("transport: normalized Poincare composition",
          transport(v, a+delta, epsilon)*transport(v, a, delta),
          transport(v, a, delta+epsilon))
    check("transport: origin normalization", transport(0, a, delta), 1)

    sites = [-0.13+0.02j, 0.29-0.08j]
    spectral_points = [0.41+0.12j, -0.28+0.21j]
    bell = {(0, 0): [0, 1, -1, 0], (1, 0): [0, 1, 1, 0],
            (0, 1): [1, 0, 0, -1], (1, 1): [1, 0, 0, 1]}
    transfers = [two_site_transfer(point, sites) for point in spectral_points]
    for a_bit, b_bit in [(0, 0), (1, 0), (0, 1), (1, 1)]:
        root = (sum(sites)+gamma+a_bit+b_bit*TAU)/2
        sector_zeta = cmath.exp(PI*I*b_bit*gamma)
        prefix = "two-site (%d,%d)" % (a_bit, b_bit)
        check(prefix+": scalar Bethe equation",
              math.prod(theta(root-site-gamma)/theta(root-site) for site in sites),
              sector_zeta**2)
        for number, (point, transfer_matrix) in enumerate(zip(spectral_points, transfers), 1):
            q_section = lambda x: theta(root-x)
            d_ratio = math.prod(theta(point-site)/theta(point-site-gamma) for site in sites)
            eigenvalue = (q_section(point+gamma)/(sector_zeta*q_section(point))
                          +sector_zeta*d_ratio*q_section(point-gamma)/q_section(point))
            vector = bell[(a_bit, b_bit)]
            check(prefix+": direct auxiliary-trace eigenline at point %d" % number,
                  matvec(transfer_matrix, vector), [eigenvalue*x for x in vector])
    return CHECKS


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--json", type=Path, help="also write full JSON results to this path")
    args = parser.parse_args()
    checks = run_checks()
    report = {
        "description": "Numerical transcription checks for elliptic-opers-sl2-v6.tex",
        "tolerance": TOLERANCE,
        "error_metric": "maximum entrywise error divided by max(1, maximum entry size of either side)",
        "theta_terms": TERMS,
        "parameters": {"tau": str(TAU), "gamma": str(GAMMA),
                       "spectral": str(SPECTRAL), "lambda": str(LAMBDA),
                       "conversion_second_point": str(-0.183+0.057j),
                       "multiplicative_theta_argument": str(0.71+0.13j),
                       "finite_part_step": 0.0003,
                       "dressing_bloch_exponent": str(0.21-0.16j),
                       "dressing_degrees": [1, 2, 3, 4],
                       "incidence_z_w_x": [str(0.37+0.09j), str(-0.16+0.04j),
                                             str(0.13+0.07j)],
                       "DYBE_set_1": [str(x) for x in
                           (0.251+0.031j, -0.183+0.073j, LAMBDA, GAMMA)],
                       "DYBE_set_2": [str(x) for x in
                           (-0.141+0.052j, 0.326+0.021j, 0.371-0.043j, 0.127+0.029j)],
                       "transport_a_delta_epsilon": [str(0.21+0.08j),
                                                       str(0.13-0.02j), str(-0.07+0.05j)],
                       "two_site_sites": [str(-0.13+0.02j), str(0.29-0.08j)],
                       "two_site_spectral_points": [str(0.41+0.12j), str(-0.28+0.21j)]},
        "count": len(checks), "all_pass": all(x["pass"] for x in checks),
        "maximum_error": max(x["error"] for x in checks), "checks": checks,
    }
    for item in checks:
        print("%s  %.3e  %s" % ("PASS" if item["pass"] else "FAIL", item["error"], item["name"]))
    print("%d/%d checks pass at tolerance %.1e; maximum error %.3e" % (
        sum(item["pass"] for item in checks), len(checks), TOLERANCE, report["maximum_error"]))
    if args.json:
        args.json.write_text(json.dumps(report, indent=2)+"\n", encoding="utf-8")
    raise SystemExit(0 if report["all_pass"] else 1)


if __name__ == "__main__":
    main()
