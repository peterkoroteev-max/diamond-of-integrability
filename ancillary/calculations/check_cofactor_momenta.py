"""Check the normalized Wronskian cofactors, adjacent momenta and two-forms."""
import json
import numpy as np
from check_dual_new import ADDITIVE_C, DIVISORS, H, jacobi
from check_mirror_poisson import electric, initial, rows


def determinant(rank, t, logs, z):
    if not rank:
        return 1.
    return np.linalg.det(rows(z, t[:rank], logs[:rank])[0])


def determinant_derivative(t, logs, z):
    mat, dp = rows(z, t, logs)
    total = 0j
    for i in range(len(t)):
        derivative = mat.copy()
        derivative[i] = dp[i]
        total += np.linalg.det(derivative)
    return total


def f(v):
    return jacobi(v)/jacobi(v+H)


def g(v):
    return jacobi(v+H)/jacobi(v-H)


def max_relative(actual, expected):
    return float(np.max(np.abs(actual/expected-1)))


def check(n, variant):
    t = DIVISORS[:n].copy()
    logs = H*ADDITIVE_C[:n].copy()
    if variant:
        t += [.026+.019j,-.042+.053j,.064-.012j,-.011+.02j][:n]
        logs += [.22-.03j,-.31+.05j,.12-.17j,.23+.04j][:n]
    t -= t.mean()
    logs -= logs.mean()
    z = initial(t, logs)
    y = initial(t[:-1], logs[:-1]) if n>2 else t[:1]
    z, upper = electric(t, logs, z, .18+.27j)
    if n>2:
        y, lower = electric(t[:-1], logs[:-1], y, -.11+.31j)
    else:
        lower = np.exp(logs[:1])
    yfromlower = np.exp(logs[-1])*np.prod(f(z[:,None]-y),axis=0)
    gaps = z[:,None]-z[None,:]
    np.fill_diagonal(gaps, .29-.04j)
    upperfactors = g(gaps)
    np.fill_diagonal(upperfactors, 1)
    yfromupper = np.exp(logs[-1])*np.prod(f(z[:,None]-y),axis=1)*upperfactors.prod(axis=1)
    raw = jacobi(gaps-H)/jacobi(gaps)
    np.fill_diagonal(raw,1)
    measured_residue = jacobi(H)/jacobi(0,True)*upper*raw.prod(axis=1)
    dm = np.array([determinant(n-1,t,logs,zi) for zi in z])
    dmt = np.array([determinant(n-1,t,logs,zi+H) for zi in z])
    dt = np.array([determinant(n,t,logs,zi+H) for zi in z])
    dp = np.array([determinant_derivative(t,logs,zi) for zi in z])
    cofactor_residue = np.exp(logs[-1])*dt*dm/(dp*dmt)
    # Evaluate the derivative normalization in the cofactor frame itself.
    kernels = []
    for zi in z:
        mat = rows(zi,t,logs)[0][:-1,:]
        kernel = np.array([(-1)**(n-1+a)*np.linalg.det(np.delete(mat,a,axis=1))
                           for a in range(n)])
        kernels.append(kernel/kernel[-1])
    kernels = np.array(kernels)
    u = (n-1)*H
    evals = (z[:,None]+u-t)
    m = kernels*np.exp((n-1)*logs)*jacobi(evals)
    mp = kernels*np.exp((n-1)*logs)*(jacobi(evals,True)+logs/H*jacobi(evals))
    ell = dm/dp
    return {"cofactor_residue_error":max_relative(cofactor_residue, measured_residue),
            "upper_momentum_error":max_relative(yfromupper,upper),
            "lower_momentum_error":max_relative(yfromlower,lower),
            "left_kernel_error":float(np.max(abs(ell@m))),
            "residue_normalizer_error":float(abs(np.sum(ell@mp)-1)),
            "abel_error":float(abs(sum(z)-sum(y)-t[-1]+(n-1)*H))}


if __name__ == "__main__":
    result = {f"N={n}, configuration {k+1}":check(n,k)
              for n in (2,3,4) for k in (0,1)}
    assert max(max(v.values()) for v in result.values()) < 5e-9
    print(json.dumps(result, indent=2))
