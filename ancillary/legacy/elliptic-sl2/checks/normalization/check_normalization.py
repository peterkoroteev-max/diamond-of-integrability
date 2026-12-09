#!/usr/bin/env python3
"""Check the spin-string normalization and FV's scalar unwanted terms.

Usage: python3 check_normalization.py [--json OUTPUT]
The parameter point below is new. The Nov 5 archival report records
residuals only and is preserved separately in archived-normalization-checks.json.
"""
import argparse
import cmath
import json
from math import isfinite, pi, prod
from pathlib import Path
from runpy import run_path

theta = run_path(str(Path(__file__).resolve().parents[2] / "sl2-v5-checks.py"))["theta"]
tau = 0.17 + 0.91j
gamma = 0.123 + 0.017j
c = 0.29 - 0.18j
sites = [(0.08 + 0.03j, 3), (0.32 - 0.06j, 2), (-0.21 + 0.09j, 1)]
roots = [0.14 + 0.12j, -0.28 - 0.04j, 0.41 + 0.14j]
d = len(roots)
K = sum(k for xi, k in sites)
assert K == 2 * d


def exp2pi(v):
    return cmath.exp(2j * pi * v)


omega, q = exp2pi(tau), exp2pi(gamma)
zeta = cmath.exp(gamma * c)
poles = [(xi - gamma*(k-1)/2, xi + gamma*(k+1)/2) for xi, k in sites]
strings = [xi + gamma*((k-1)/2-r) for xi, k in sites for r in range(k)]


def theta_m(x):
    """Bilateral theta series, accumulated independently of the additive theta."""
    return sum((-x)**n * omega**(n*(n-1)//2) for n in range(-12, 13))


def th(v):
    return theta(v, tau)


def q_m(z, ts):
    return prod(theta_m(exp2pi(t)/z) for t in ts)


def q_a(v, ts):
    return prod(th(t-v) for t in ts)


def rho(z):
    return prod(theta_m(exp2pi(s)/z) for s in strings)


def site_factor(v):
    return prod(th(v-p)/th(v-r) for p, r in poles)


def bethe(i, ts):
    t = ts[i]
    return prod(th(s-t-gamma)/th(s-t+gamma) for j, s in enumerate(ts) if j != i) / site_factor(t)


def epsilon_add(v, ts, twist):
    return (q_a(v+gamma, ts)/twist + twist*site_factor(v)*q_a(v-gamma, ts)) / q_a(v, ts)


def commutation_r(t, lam):
    return th(t-gamma)*th(lam)/(th(t)*th(lam-gamma))


def determinant_dressing(lam):
    return cmath.exp(c*lam) * prod(th(lam-j*gamma) for j in range(1, d+1))


def displaced_dressing(lam):
    return cmath.exp(c*lam) * prod(th(lam-j*gamma+0.047) for j in range(1, d+1))


def dressing_factor(lam, g):
    return (th(lam+(d-1)*gamma)*th(lam+d*gamma)*g(lam+(d-1)*gamma)
            / (th(lam)*th(lam-gamma)*g(lam+(d+1)*gamma)))


def unwanted_ratio(i, lam, g):
    """Ratio of the two unwanted terms after canceling their common coefficient."""
    t = roots[i]
    others = [s for j,s in enumerate(roots) if j != i]
    upper = prod(commutation_r(s-t, lam+j*gamma) for j,s in enumerate(others,1))
    lower = prod(commutation_r(t-s, lam-j*gamma) for j,s in enumerate(others,1))
    highest_weight = th(lam+(d-K)*gamma) / th(lam+d*gamma) * site_factor(t)
    return upper*g(lam+(d-1)*gamma) / (lower*highest_weight*g(lam+(d+1)*gamma))


def run_checks():
    errors = {}

    def check(name, observed, expected):
        discrepancy = abs(observed-expected) / max(1, abs(observed), abs(expected))
        if not isfinite(discrepancy):
            raise ArithmeticError(name)
        errors[name] = discrepancy

    shifted = roots.copy()
    shifted[1] += tau
    # theta_m(omega*x) = -theta_m(x)/x gives Q = -u_2 z^{-1} Q_shift.
    n = -1
    twist = zeta*q**(-n)
    characteristic = (-1)**d * omega**(-d) * prod(exp2pi(t) for t in roots)
    for j,v in enumerate([0.235+0.047j, -0.091+0.105j],1):
        z = exp2pi(v)
        check(f"adapted characteristic {j}", q_m(omega*z, roots)/q_m(z, roots)*z**d,
              characteristic)
        for sign in [-1, 1]:
            check(f"Q conversion {j} shift {sign}", q_m(q**sign*z, roots)/q_m(z, roots),
                  cmath.exp(-1j*pi*d*sign*gamma)*q_a(v+sign*gamma,roots)/q_a(v,roots))
        tail = prod(theta_m(exp2pi(xi-gamma*(k-1)/2)/z) /
                    theta_m(exp2pi(xi+gamma*(k+1)/2)/z) for xi,k in sites)
        check(f"spin string telescoping {j}", rho(z)/rho(z/q), tail)
        check(f"rho conversion {j}", rho(z)/rho(z/q),
              cmath.exp(-1j*pi*K*gamma)*site_factor(v))
        t_mult = (rho(z/q)*q_m(q*z, roots)/zeta + zeta*rho(z)*q_m(z/q,roots))/q_m(z,roots)
        normalized = cmath.exp(1j*pi*d*gamma) * t_mult/rho(z/q)
        check(f"Baxter coefficient {j}", normalized, epsilon_add(v,roots,zeta))
        check(f"lift monomial {j}", q_m(z,roots), -exp2pi(roots[1])*z**n*q_m(z,shifted))
        check(f"compensated twist in Baxter coefficient {j}", normalized,
              epsilon_add(v,shifted,twist))

    for i,t in enumerate(roots):
        u = exp2pi(t)
        mult_ratio = -q_m(q*u,roots)*rho(u/q)/(q_m(u/q,roots)*rho(u)*zeta**2)
        check(f"off-shell root residual {i+1}", mult_ratio-1, bethe(i,roots)/zeta**2-1)
        check(f"compensated off-shell root residual {i+1}", mult_ratio-1,
              bethe(i,shifted)/twist**2-1)
    for j,lam in enumerate([0.27+0.08j, -0.19+0.13j],1):
        check(f"determinant translation {j}", determinant_dressing(lam+gamma)/determinant_dressing(lam),
              zeta*th(lam)/th(lam-d*gamma))
        check(f"determinant cancellation {j}", dressing_factor(lam,determinant_dressing), zeta**-2)
        for period, delta in [("one",1), ("tau",tau)]:
            check(f"general factor ellipticity {j} period {period}",
                  dressing_factor(lam+delta,displaced_dressing), dressing_factor(lam,displaced_dressing))
        for i in range(d):
            for name, g in [("determinant",determinant_dressing), ("displaced",displaced_dressing)]:
                check(f"FV unwanted ratio {j} root {i+1} {name}", unwanted_ratio(i,lam,g),
                      bethe(i,roots)*dressing_factor(lam,g))
    tolerance = 1e-10
    return {"origin":"New test points for the consolidated manuscript; archival residuals are separate.",
            "weights":[k for xi,k in sites], "degrees":{"K":K, "d":d},
            "tolerance":tolerance, "count":len(errors), "errors":errors,
            "max_scaled_residual":max(errors.values()),
            "all_pass":all(e <= tolerance for e in errors.values())}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--json", type=Path)
    args = parser.parse_args()
    report = run_checks()
    if args.json:
        args.json.write_text(json.dumps(report, indent=2)+"\n")
    print(f"{report['count']} checks, maximum scaled residual {report['max_scaled_residual']:.3g}, "
          f"tolerance {report['tolerance']:.0e}")
    if not report["all_pass"]:
        raise SystemExit({n:e for n,e in report["errors"].items() if e > report["tolerance"]})
