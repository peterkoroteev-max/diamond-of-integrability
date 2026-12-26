#!/usr/bin/env python3
"""Check the two Gaussian-transformed equations on actual interlacing waves.

Use h=1, L=log(omega), k=0.68 and b=k-1 as in check_biextension.py.
The note pairs eta with -xi. Its Gaussian wave equals the positive-phase
wave of check_biextension.py evaluated at -xi. Thus D=-(2 pi i)^(-1)d/dxi.
The heat equation is evaluated by Cauchy differentiation in x,L,xi.
The dual pencil uses independently integrated modes at translated u.
Numerical checks on regular charts, without relying on a branch recursion.
"""
from itertools import combinations, product
import numpy as np
import check_biextension as cb


def wave(x,u,xi,L,order):
    save = cb.L, cb.omega
    try:
        cb.L, cb.omega = L, np.exp(L)
        return cb.theta_integral(cb.grid(order,x),u,-xi,degree=6)
    finally:
        cb.L, cb.omega = save


def derivatives(f):
    # First and second holomorphic derivatives at zero.
    rot = np.exp(cb.i2pi*np.arange(16)/16)
    r = .08
    samples = np.array([f(r*t) for t in rot])
    return (np.mean(samples/rot)/r,2*np.mean(samples/rot**2)/r**2)


def potential(t):
    # Minus the second log derivative of the normalized odd theta.
    def v(a):
        return a/(1-a)**2
    return v(np.exp(-t))+sum(v(np.exp(j*cb.L+t))+v(np.exp(j*cb.L-t))
                           for j in range(1,8))


def heat(x,u,xi,order):
    n = len(x)
    f = wave(x,u,xi,cb.L,order)
    Hf = cb.k*cb.b*f*sum(potential(x[i]-x[j]) for i,j in combinations(range(n),2))
    Lf,_ = derivatives(lambda t: wave(x,u,xi,cb.L+t,order))
    correction = np.dot(u,u)*f/2
    for j,e in enumerate(np.eye(n)):
        _,xx = derivatives(lambda t: wave(x+t*e,u,xi,cb.L,order))
        Hf -= xx/2
        d,dd = derivatives(lambda t: wave(x,u,xi+t*e,cb.L,order))
        Df,DDf = -d/cb.i2pi,dd/cb.i2pi**2
        correction += cb.b*u[j]*Df + (cb.b**2+cb.b)*DDf/2
    return abs(Hf+correction-cb.b*Lf)/max(1,abs(Hf),abs(correction),abs(cb.b*Lf))


def pencil(x,u,xi,order):
    # Compare the rth mode against the full zero mode, keeping the
    # Vandermonde in W+k*n to the left of integer shifts in u.
    n = len(x)
    modes = np.arange(-5,6)
    eta = np.asarray(np.meshgrid(*([modes]*n),indexing='ij'))
    phase = np.exp(-cb.i2pi*np.tensordot(xi,eta,axes=1))
    G = cb.grid(order,x)
    C = np.zeros(n+1,dtype=complex)
    E = np.zeros_like(C)
    for shift in product(range(-2,4),repeat=n):
        r = sum(shift)
        depth = sum(i*(i-1)//2 for i in shift)
        if not 0<=r<=n or depth>4:
            continue
        w = np.exp(cb.L*depth)
        V = u + cb.k*np.array(shift)
        delta = np.prod([V[i]-V[j]+cb.b*(eta[i]-eta[j])
                         for i,j in combinations(range(n),2)],axis=0)
        C[r] += w*np.sum(delta*phase*cb.coefficients(G,u+shift,modes))
        E[r] += w*np.exp(np.dot(shift,x))
    assert abs(C[0])>1e-6 and abs(E[0])>1e-6
    observed,target = C[1:]/C[0],E[1:]/E[0]
    return np.abs(observed-target)/np.maximum(1,np.abs(target))


def check(n,order):
    x = np.linspace(1.8,-1.8,n).astype(complex)
    u = np.array([.11,-.13,.34][:n])
    xi = np.array([.13+.025j,-.21-.07j,.21+.02j][:n])
    h,c = heat(x,u,xi,order),pencil(x,u,xi,order)
    print('N=%d order=%d heat %.3g, pencil residuals' % (n,order,h),
          *['%.3g'%r for r in c],flush=True)
    assert max(h,*c)<1e-9


if __name__=='__main__':
    for n in (2,3):
        check(n,20)
