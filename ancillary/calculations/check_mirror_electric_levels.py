"""Compare Section 10's magnetic-variable contour formulas with the electric transfer.

Requires NumPy. Checks every coefficient in ranks two, three, and four.
The circle centers are frozen at a neighboring configuration throughout
each quadrature. The rank-two period integral uses no site roots.
"""
import numpy as np
from check_dual_new import H, TAU, DIVISORS, ADDITIVE_C, jacobi, lattice_distance
from check_mirror_poisson import initial, rows, site
from check_cofactor_momenta import determinant_derivative


def W(v, t, logs):
    n = len(t)
    j = np.arange(n)[:, None]
    entries = np.exp(j*logs)*jacobi(np.asarray(v)[..., None, None]+j*H-t)
    return np.linalg.det(entries)


def integrand(v, t, logs):
    return (W(v+H,t,logs)*W(v,t[:-1],logs[:-1])
            /(W(v,t,logs)*W(v+H,t[:-1],logs[:-1])))


def elementary(A, rank):
    # Newton identities avoid computing nearly zero eigenvalues of the
    # quadrature matrix. Matrices are in general complex and nonsymmetric.
    powers, P = [], np.eye(len(A), dtype=complex)
    for _ in range(rank):
        P = P @ A
        powers.append(np.trace(P))
    e = [1.]
    for k in range(1,rank+1):
        e.append(sum((-1)**j*e[k-j-1]*powers[j] for j in range(k))/k)
    return np.array(e[1:])


def run(n):
    t=DIVISORS[:n].copy(); logs=H*ADDITIVE_C[:n].copy()
    centers=initial(t,logs)
    lower=initial(t[:-1],logs[:-1]) if n>2 else t[:1]
    # At each shifted pole of F_n the residue is minus the preceding
    # cofactor residue even when the lifts do not lie in a common strip.
    for y in lower:
        a=np.exp(logs[-1])*W(y,t,logs)*W(y-H,t[:-1],logs[:-1])/W(y-H,t,logs)
        b=np.exp(logs[-2])*W(y+H,t[:-1],logs[:-1])
        if n>2:
            b*=W(y,t[:-2],logs[:-2])/W(y+H,t[:-2],logs[:-2])
        assert abs((a+b)/determinant_derivative(t[:-1],logs[:-1],y))<1e-8
    separations=[lattice_distance(a-b+s) for a in centers for b in centers
                 for s in (0,H,-H) if a!=b or s!=0]
    separations.extend(lattice_distance(a-b+H) for a in centers for b in lower)
    radius=min(.01,min(separations)/6)
    t=t+radius*.005*np.arange(1,n+1)
    z=np.array([site(t,logs,c) for c in centers])
    assert max(abs(z-centers))<radius/4
    kernels=np.array([np.linalg.svd(rows(u,t,logs)[0])[2][-1].conj() for u in z])
    w=.173+.213j; u=w+(n-1)*H
    mat=kernels*jacobi(z[:,None]+u-t)
    shift=kernels*jacobi(z[:,None]+u+H-t)*np.exp(logs)
    transfer=np.linalg.solve(mat.T,shift.T).T
    c=elementary(transfer,n)
    factor=jacobi(w+np.arange(1,n+1)*H)/jacobi(w)
    expected=c/factor
    assert abs(expected[-1]/np.exp(logs.sum())-1)<1e-8

    # Frobenius converts the multiple quadrature into principal minors
    # of one weighted Cauchy matrix.
    m=12
    d=radius*np.exp(2j*np.pi*(np.arange(m)+.17)/m)
    v=(centers[:,None]+d).ravel()
    mu=np.tile(d/m,n)*np.exp(logs[-1])*integrand(v,t,logs)
    delta=v[:,None]-v[None,:]+H
    kernel=jacobi(0,True)*jacobi(delta+w)/(jacobi(delta)*jacobi(w))
    approx=elementary(kernel*mu,n)/factor
    err=max(abs(approx-expected)/np.maximum(1,abs(expected)))
    assert err<3e-8,(n,err)
    return err


def rank_two_period():
    T=.11+.15j; t=np.array([T,-T]); logs=np.array([.49+.12j,-.49-.12j])
    # These lifts (including t_1-h) lie in the displayed parallelogram.
    v0=-(1+TAU)/2
    n=128
    trace=(np.exp(logs[0])+np.exp(logs[1])*jacobi(0,True)/jacobi(H)
           *(1-np.exp(-2j*np.pi*H))/(2j*np.pi)
           *np.mean(integrand(v0+np.arange(n)/n,t,logs)))
    z1=site(t,logs,T-H/2)
    z=np.array([z1,-H-z1])
    # Compare against the transfer in the independently selected lift.
    for v in (*z,t[0]-H):
        y=(v-v0).imag/TAU.imag
        x=(v-v0-y*TAU).real
        assert 0<x<1 and 0<y<1
    w=.14+.23j
    kernels=np.array([np.linalg.svd(rows(u,t,logs)[0])[2][-1].conj() for u in z])
    A=kernels*jacobi(z[:,None]+w+H-t)
    B=kernels*jacobi(z[:,None]+w+2*H-t)*np.exp(logs)
    expected=np.trace(np.linalg.solve(A.T,B.T))*jacobi(w)/jacobi(w+H)
    assert abs(trace-expected)<3e-11
    return abs(trace-expected)


if __name__=='__main__':
    import json
    print(json.dumps({"maximum_relative_error": {n: float(run(n)) for n in (2,3,4)},
                      "two_particle_period_error": float(rank_two_period())}, indent=2))
