"""Split theta inversions and the reflected elliptic face. Requires NumPy."""
import json
import numpy as np

OMEGA = .081 + .009j
FREQ = 2j*np.pi
C = np.array([-.93+.05j, -.13-.17j, .72+.12j, 1.51-.07j])
X = np.array([.77+.04j, 1.19-.23j, .86+.51j, 1.47+.09j])
Q = .94+.24j
POINTS = np.array([[.75+.22j, .91-.25j], [1.13-.25j, .73+.47j],
                   [.85-.52j, .96+.43j], [1.24+.26j, 1.04-.16j]])
SPECTRAL = np.array([.87+.65j, .44-.79j, 1.06+.26j, -.85+.47j])


def normerr(actual, expected):
    return float(np.max(np.abs(actual-expected))/max(1, np.max(np.abs(expected))))


def laurent_column(points):
    n = np.arange(-9, 10)
    coeff = [1.]
    for p in points:
        coeff = np.convolve(coeff, (-1/p)**n * OMEGA**(n*(n-1)//2))
    powers = np.arange(-9*len(points), 9*len(points)+1)
    return powers, np.array(coeff)


def evaluate(data, z, c=0, jet=0, additional_derivative=False):
    powers, coeff = data
    coeff = coeff*(powers+c)**jet
    if additional_derivative:
        coeff = coeff*powers
    return np.asarray(z)[:, None]**powers @ coeff


def minor(columns, indices, z, mode, derivative=False):
    z = np.asarray(z)
    r = len(indices)
    if not r:
        return np.zeros(len(z)) if derivative else np.ones(len(z))
    def row(j, differentiating):
        if mode == "difference":
            return [X[a]**j*evaluate(columns[a], Q**j*z) for a in indices]
        return [evaluate(columns[a], z, C[a], j, differentiating) for a in indices]
    rows = np.array([row(j, False) for j in range(r)])
    if not derivative:
        return np.linalg.det(rows.transpose(2, 0, 1))
    total = np.zeros(len(z), dtype=complex)
    for j in range(r):
        mixed = rows.copy()
        mixed[j] = row(j, True)
        total += np.linalg.det(mixed.transpose(2, 0, 1))
    return total


def theta_basis(m, multiplier, z, derivative=False):
    """Basis of f(omega*z)=multiplier*z**(-m)*f(z), optional z*d/dz."""
    values = []
    k = np.arange(-9, 10)
    for i in range(m):
        n = i + m*k
        coeff = multiplier**(-k)*OMEGA**(i*k+m*k*(k-1)//2)
        if derivative:
            coeff = coeff*n
        values.append(np.asarray(z)[:, None]**n @ coeff)
    return np.column_stack(values)


def reconstruct(rank, degree, mode):
    columns = [laurent_column(points[:degree]) for points in POINTS[:rank]]
    gamma = (-1)**degree*np.prod(POINTS[:rank,:degree], axis=1)
    errors = []
    for k in range(1, rank):
        def next_minor(z, k=k):
            return minor(columns, range(k+1), z, mode)
        for r in range(k, 0, -1):
            m = r*degree
            gamma_r = np.prod(gamma[:r]) * gamma[k]/gamma[r-1]
            if mode == "difference":
                gamma_r *= Q**(-degree*r*(r-1)//2)
            z = 1.02*np.exp(2j*np.pi*(np.arange(3*m+4)+.31)/(3*m+4))
            d = minor(columns, range(r), z, mode)
            base = theta_basis(m, gamma_r, z)
            if mode == "difference":
                dt = minor(columns, range(r), Q*z, mode)
                dt0 = minor(columns, range(r-1), Q*z, mode)
                op = (X[k]*d[:, None]*theta_basis(m, gamma_r, Q*z)
                      - X[r-1]*dt[:, None]*base)
            else:
                dt0 = minor(columns, range(r-1), z, mode)
                dp = minor(columns, range(r), z, mode, derivative=True)
                op = d[:, None]*theta_basis(m, gamma_r, z, derivative=True)
                op += ((C[k]-C[r-1])*d-dp)[:, None]*base
            coeff, _, recovered_rank, _ = np.linalg.lstsq(op, next_minor(z)*dt0,
                                                            rcond=None)
            assert recovered_rank == m
            def next_minor(z, m=m, g=gamma_r, coeff=coeff):
                return theta_basis(m, g, z) @ coeff
            target = minor(columns, [*range(r-1), k], SPECTRAL, mode)
            errors.append(normerr(next_minor(SPECTRAL), target))
    return max(errors)


def interpolation(nodes, transformed):
    values = np.ones((len(nodes),len(transformed)), dtype=complex)
    for i, ci in enumerate(nodes):
        for j, cj in enumerate(nodes):
            if i != j:
                values[i] *= (transformed-cj)/(ci-cj)
    return values


def face_current(rank, eps, omega, z=.82+.45j):
    c, p = C[:rank], POINTS[:rank,0]
    y = np.expm1(eps*c)/eps if eps else c
    result = np.zeros((rank,rank), dtype=complex)
    for n in range(-8,9):
        if eps:
            shifted = np.exp(-FREQ*n*eps)*y + np.expm1(-FREQ*n*eps)/eps
        else:
            shifted = c-FREQ*n
        result += ((-z)**(-n) * omega**(n*(n-1)//2)
                   * interpolation(y, shifted) * p**n)
    return result


def ordinary_current(rank, z=.82+.45j):
    c, p = C[:rank], POINTS[:rank,0]
    v = np.vander(c, rank, increasing=True).T
    raw = np.zeros((rank,rank), dtype=complex)
    for n in range(-8,9):
        for j in range(rank):
            raw[j] += ((c-FREQ*n)**j * (-z)**(-n)*OMEGA**(n*(n-1)//2)*p**n)
    return np.linalg.solve(v, raw)


def check_face(rank):
    values = {}
    oracle = ordinary_current(rank)
    values["differential_current_at_nonzero_nome"] = normerr(
        face_current(rank, 0, OMEGA), oracle)
    eps = 2.e-5
    central = (face_current(rank, eps, OMEGA)+face_current(rank,-eps,OMEGA))/2
    values["symmetric_small_step_error"] = normerr(central, oracle)
    c, p = C[:rank], POINTS[:rank,0]
    z = .82+.45j
    rational = np.eye(rank)-interpolation(c,c-FREQ)*p/z
    values["common_nodal_matrix"] = normerr(face_current(rank,0,0),rational)
    near = (face_current(rank,eps,1e-12)+face_current(rank,-eps,1e-12))/2
    values["simultaneous_near_corner_error"] = normerr(near,rational)
    return values


TAU = .14+.94j
NOME_A = np.exp(FREQ*TAU)
H = .113+.017j
ADDITIVE_C = np.array([-19.7+.2j, -6.1-1.3j, 5.7+.7j, 19.1-.3j])
DIVISORS = np.array([.07+.16j, .31+.39j, .67+.12j, .80+.54j])


def jacobi(v, differentiated=False):
    n = np.arange(-9,11)
    v = np.asarray(v)
    coeff = (-1.)**n * NOME_A**(n*(n-1)//2)
    rates = FREQ*(.5-n)
    if differentiated:
        coeff = rates*coeff
    return np.sum(np.exp(v[...,None]*rates)*coeff, axis=-1)


def reduce_period(u):
    b = u.imag/TAU.imag
    a = u.real-TAU.real*b
    return (a-np.floor(a))+(b-np.floor(b))*TAU


def lattice_distance(u):
    a = np.rint(u.imag/TAU.imag)
    return abs(u-a*TAU-np.rint((u-a*TAU).real))


def electric(rank):
    c, sites = ADDITIVE_C[:rank], DIVISORS[:rank]
    j = np.arange(rank)[:,None]
    twist = np.exp(H*j*c)
    def matrices(u):
        v = u+j*H-sites
        return twist*jacobi(v), twist*jacobi(v,True)
    roots = []
    for i in range(6):
        for k in range(7):
            u = (i+.26)/6 + TAU*(k+.13)/7
            for _ in range(75):
                mat, dp = matrices(u)
                det = np.linalg.det(mat)
                deriv = 0j
                for row in range(rank):
                    derivative = mat.copy()
                    derivative[row] = dp[row]
                    deriv += np.linalg.det(derivative)
                if abs(deriv) < 1.e-16:
                    break
                step = det/deriv
                if abs(step) < 1.e-13:
                    if all(lattice_distance(s-u)>1.e-7 for s in roots):
                        roots.append(u)
                    break
                u = reduce_period(u-step)
            if len(roots) == rank:
                break
        if len(roots) == rank:
            break
    assert len(roots) == rank
    roots = np.array(roots, dtype=complex)
    delta = sum(sites)-H*rank*(rank-1)/2-sum(roots)
    bperiod = np.rint(delta.imag/TAU.imag)
    roots[-1] += np.rint((delta-bperiod*TAU).real)+bperiod*TAU
    kernels = np.array([np.linalg.svd(matrices(z)[0])[2][-1].conj() for z in roots])
    def fundamental(u):
        return kernels * np.exp(c*u) * jacobi(roots[:,None]+u-sites)
    def transfer(w):
        u = w+(rank-1)*H
        return fundamental(u+H) @ np.linalg.inv(fundamental(u))
    relative = roots[:,None]-roots[None,:]+H
    def phi(w):
        return jacobi(0,True)*jacobi(w+relative)/(jacobi(w)*jacobi(relative))
    ws = [.18+.27j, -.11+.31j, .36-.21j]
    R = transfer(ws[0])/phi(ws[0])
    svals = np.linalg.svd(R, compute_uv=False)
    residuals = [normerr(transfer(w)/phi(w),R) for w in ws[1:]]
    determinant = [normerr(np.linalg.det(transfer(w)),
                           np.exp(H*sum(c))*jacobi(w+rank*H)/jacobi(w)) for w in ws]
    return {"residue_rank_one_ratio":float(svals[1]/svals[0]),
            "electric_kernel_ratio_error":max(residuals),
            "electric_determinant_error":max(determinant)}


if __name__ == "__main__":
    data = {}
    for rank, degree in [(2,1), (3,1), (3,2), (4,1), (4,2)]:
        key = f"N={rank},d={degree}"
        data[key] = {}
        for mode in ("difference", "differential"):
            err = reconstruct(rank, degree, mode)
            data[key][mode+"_mixed_minors"] = err
            assert err < 5.e-8, (key, mode, err)
    for rank in (2,3,4):
        vals = check_face(rank)
        data[f"face N={rank}"] = vals
        assert max(vals.values()) < 5.e-7, vals
        e = electric(rank)
        data[f"electric N={rank}"] = e
        assert max(e.values()) < 1.e-8, e
    print(json.dumps(data, indent=2))
