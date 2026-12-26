#!/usr/bin/env python3
"""Actual individual period blocks in the marked frame, N=2,3.

The sum is kept split by the terminal shift. The generic theta frames
are computed separately from the real/complex period block algebra.
Run next to check_marks.py and check_integral.py. Requires NumPy,
SciPy and mpmath.
"""
from itertools import product, permutations
import numpy as np
import check_marks as mk
from check_integral import block, turns

k, b = map(float, (mk.k, mk.b))
L = 2j*np.pi*complex(mk.tau)
K = np.exp(np.pi*1j*k)


def numeric(x):
    return np.array(x.tolist(), dtype=complex)


def frames(u, z):
    if len(u) == 3:
        return list(map(numeric, mk.frames(u,z)))
    a, w, v = (u[0]+u[1])/2, (u[0]-u[1])/2, z[0]-z[1]
    center = mk.mp.diag([1,mk.exp(mk.I*a)])
    return [numeric(mk.covariant_B(w,t)*center) for t in (v,-v)]


def marked(u,z,i):
    if len(u) == 3:
        return numeric(mk.exchange(u,z,i))
    return numeric(mk.A(u[0]-u[1],z[0]-z[1]))


def detour(t,i,eps,basis):
    # Interpolate the divided-difference polynomial in the turn basis.
    Z = np.exp(2j*np.pi*t)
    orbit = np.array(list(permutations(Z)))
    def values(x):
        return np.prod(x[None,:,:]**np.array(basis)[:,None,:],axis=2)
    p = values(orbit)
    sw = orbit.copy()
    sw[:,[i,i+1]] = sw[:,[i+1,i]]
    a, c = orbit[:,i],orbit[:,i+1]
    shifted = K**(-eps)*p+(a/K-K*c)/(a-c)*(values(sw)-p)
    return shifted @ np.linalg.inv(p)


def run(n):
    u = [mk.mp.mpc(x,y) for x,y in [('0.08','0.011'),('0.32','-0.024'),
                                    ('0.67','0.002')]][:n]
    z = [mk.mp.mpc(x,y) for x,y in [('0.04','0.018'),('0.2','0.013'),
                                    ('0.4','0.027')]][:n]
    basis = list(product(*(range(j+1) for j in range(n))))
    U = np.array(u,dtype=complex)
    F = frames(u,z)
    errors,wrong = [],[]
    def compare(R,v,G):
        A = F[0] @ R @ np.linalg.inv(G[0])
        for i in range(n-1):
            B = F[i+1] @ R @ np.linalg.inv(G[i+1])
            X = marked(u,z,i)
            Y = marked(v,z,i)
            scale = max(1,np.linalg.norm(X@A),np.linalg.norm(B@Y))
            errors.append(np.linalg.norm(X@A-B@Y)/scale)
            wrong.append(np.linalg.norm(X@A-B@X)/scale)
    for T in turns(np.exp(2j*np.pi*U)):
        compare(T,u,F)
    for j in range(n):
        v = u[:]
        v[j] -= mk.b
        V = np.array(v,dtype=complex)
        G = frames(v,z)
        C = K**(n-1)*np.exp(L*U[j])*block(U,b,j,1,basis)
        for l in range(n):
            for eps in (1,-1):
                R = C.copy()
                for i in reversed(range(l,n-1)):
                    R = detour(U,i,eps,basis) @ R
                for i in range(l):
                    R = R @ detour(V,i,-eps,basis)
                compare(R,v,G)
    assert max(errors)<1e-9 and max(wrong)>1e-2
    print(f'N={n}: {len(errors)} squares, max scaled residual {max(errors):.4g}, '
          f'max residual with unshifted exchange {max(wrong):.4g}')


def scalar_and_winding():
    """Recover the original scalar multiplier and test the label shift."""
    u = [mk.mp.mpc('0.21','0.013'),mk.mp.mpc('0.25','-0.031')]
    z = [mk.mp.mpc('0.15','0.017'),mk.mp.mpc('0.09','0.011')]
    v, w = z[0]-z[1], (u[0]-u[1])/2
    T = sum(u)-sum(z)-mk.k
    point = lambda x,y: (mk.theta(mk.k+v) * mk.theta(x-z[0],3)
                         * mk.theta(y-z[1]-mk.k,3))
    P = mk.covariant_B(w,v)*mk.mp.diag([1,mk.exp(mk.I*sum(u)/2)])
    g = mk.mat([mk.theta(T,3,mk.q**2),
                mk.exp(-mk.I*sum(u)/2)*mk.theta(T,2,mk.q**2)])
    mismatch = max(map(abs,P*g-mk.mat([point(*u),point(*u[::-1])])))
    assert mismatch < mk.mp.mpf('1e-65')
    print('N=2 product multiplier absolute residual',mk.mp.nstr(mismatch,5))
    xi = mk.mp.mpc('0.11','0.04')
    w0 = lambda n,t: mk.exp(mk.I*(mk.tau*n*n/2-n*t))
    def wave(n):
        x,y = u[0]+n*mk.b,u[1]
        return point(x,y)*mk.exp((x+y)*mk.mp.mpf('0.73'))
    grid = range(-10,11)
    lhs = sum(w0(n,xi)*wave(n-1) for n in grid)
    rhs = mk.exp(mk.I*(mk.tau/2-xi))*sum(w0(n,xi-mk.tau)*wave(n) for n in grid)
    err = abs(lhs-rhs)/max(1,abs(lhs),abs(rhs))
    assert err < mk.mp.mpf('1e-65')
    print('N=2 winding translation scaled residual',mk.mp.nstr(err,5))


if __name__ == '__main__':
    scalar_and_winding()
    for rank in (2,3):
        run(rank)
