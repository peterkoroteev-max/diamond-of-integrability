"""Local pullback on fixed-center charts. Requires NumPy and check_dual_new.py."""
import json
import numpy as np
from check_dual_new import (ADDITIVE_C, DIVISORS, H, TAU, jacobi,
                            lattice_distance, reduce_period)


def rows(z, t, logs):
    j = np.arange(len(t))[:, None]
    factors = np.exp(j*logs)
    args = z+j*H-t
    return factors*jacobi(args), factors*jacobi(args, True)


def site(t, logs, u, wrapping=False):
    for _ in range(70):
        mat, dp = rows(u, t, logs)
        det = np.linalg.det(mat)
        derivative = 0j
        for j in range(len(t)):
            single = mat.copy()
            single[j] = dp[j]
            derivative += np.linalg.det(single)
        if abs(derivative) < 1e-16:
            break
        inc = det/derivative
        u -= inc
        if abs(inc) < 5e-15:
            return u
        if wrapping:
            u = reduce_period(u)
    raise ArithmeticError("root failed to converge")


def initial(t, logs):
    roots = []
    for i in range(8):
        for j in range(9):
            start = (i+.13)/8 + (j+.24)*TAU/9
            try:
                z = site(t, logs, start, wrapping=True)
            except ArithmeticError:
                continue
            if all(lattice_distance(z-u)>1e-7 for u in roots):
                roots.append(z)
            if len(roots) == len(t):
                roots = np.array(roots)
                delta = sum(t)-H*len(t)*(len(t)-1)/2-sum(roots)
                b = np.rint(delta.imag/TAU.imag)
                roots[-1] += np.rint((delta-b*TAU).real)+b*TAU
                return roots
    raise ArithmeticError("failed to find all sites")


def electric(t, logs, seeds, w):
    n = len(t)
    z = np.array([site(t, logs, u) for u in seeds])
    kernels = np.array([np.linalg.svd(rows(u, t, logs)[0])[2][-1].conj() for u in z])
    u = w+(n-1)*H
    # Cancel the common right exponential analytically in M(u+h)M(u)^(-1).
    mat = kernels*jacobi(z[:,None]+u-t)
    shifted = kernels*jacobi(z[:,None]+u+H-t)*np.exp(logs)
    transfer = np.linalg.solve(mat.T, shifted.T).T
    deltas = z[:,None]-z[None,:]
    np.fill_diagonal(deltas, .31)
    factor = jacobi(deltas-H)/jacobi(deltas)
    np.fill_diagonal(factor, 1)
    momenta = np.diag(transfer)*jacobi(w)/jacobi(w+H)/factor.prod(axis=1)
    return z, momenta


def pullback(t, logs, eps, w, direction=1):
    n = len(t)
    roots = initial(t, logs)
    d = n-1
    basis = np.vstack((np.eye(d), -np.ones(d)))
    zeros = np.zeros_like(basis)
    npairs = np.block([[basis, zeros], [zeros, basis]])
    dz = np.empty((n, 2*d), dtype=complex)
    dy = np.empty_like(dz)
    for j in range(2*d):
        step = npairs[:,j]*eps*direction
        zp, yp = electric(t+step[:n], logs+step[n:], roots, w)
        zm, ym = electric(t-step[:n], logs-step[n:], roots, w)
        dz[:,j] = (zp-zm)/(2*eps*direction)
        dy[:,j] = np.log(yp/ym)/(2*eps*direction)
    form = dz.T@dy-dy.T@dz
    g = basis.T@basis
    source = np.block([[np.zeros_like(g),g],[-g,np.zeros_like(g)]])
    return form, source


def example(rank, variant):
    t = DIVISORS[:rank].copy()
    logs = H*ADDITIVE_C[:rank].copy()
    if variant:
        t += np.array([.033+.042j,-.062+.021j,.073-.016j][:rank])
        logs += np.array([.25+.055j,-.15+.21j,-.13-.33j][:rank])
    t -= np.mean(t)
    logs -= np.mean(logs)
    record = {"tests":[]}
    if rank == 2:
        seeds = initial(t, logs)
        z, momenta = electric(t, logs, seeds, .18+.27j)
        s, t0 = z[0]+H/2, t[0]
        def fexp(v):
            return jacobi(v+H/2)/jacobi(v-H/2)
        k_ratio = fexp(s+t0)/fexp(s-t0)
        l_ratio = (jacobi(2*s+H)/jacobi(2*s-H))**2/(fexp(s+t0)*fexp(s-t0))
        record["rank_two_twist_formula_error"] = float(abs(np.exp(2*logs[0])/k_ratio-1))
        record["rank_two_momentum_formula_error"] = float(abs(momenta[0]/momenta[1]/l_ratio-1))
    last = None
    for eps, w, direction in [(2e-4,.18+.27j,1), (1e-4,.18+.27j,1),
                               (5e-5,.18+.27j,1), (2e-5,-.11+.31j,1j),
                               (1e-5,-.11+.31j,1j)]:
        form, target = pullback(t, logs, eps, w, direction)
        record["tests"].append({"step":eps,"imaginary_step":bool(direction==1j),
                                "max_positive_error":float(np.max(abs(form-target))),
                                "max_negative_error":float(np.max(abs(form+target)))})
        if last is not None and eps==1e-5:
            extrap = (4*form-last)/3
            record["extrapolated_positive_error"] = float(np.max(abs(extrap-target)))
            record["extrapolated_negative_error"] = float(np.max(abs(extrap+target)))
            record["extrapolated_form_real"] = extrap.real.tolist()
            record["extrapolated_form_imag"] = extrap.imag.tolist()
        last = form
    return record


if __name__ == "__main__":
    result = {f"N={n}, configuration {k+1}":example(n,k)
              for n in (2,3) for k in (0,1)}
    for check in result.values():
        assert check["extrapolated_positive_error"] < 1.e-7
        assert check["extrapolated_negative_error"] > 3.9
        if "rank_two_momentum_formula_error" in check:
            assert max(check["rank_two_twist_formula_error"],
                       check["rank_two_momentum_formula_error"]) < 1.e-9
    print(json.dumps(result, indent=2))
