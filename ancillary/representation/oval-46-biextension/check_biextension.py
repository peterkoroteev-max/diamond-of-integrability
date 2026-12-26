#!/usr/bin/env python3
"""Gaussian transform of the interlacing integral, with its two affine identities.

Standalone checks in ranks 2 and 3. Mixed biextension cocycles use exact
integer cancellation (also in rank 4). The remaining checks use SciPy
Gauss-Jacobi quadrature and NumPy complex doubles. h=1. Common constants
in each rank are omitted on both sides. This tests the actual shifted
waves by quadrature, independently of the Gamma branch recursion.
The phase is +2 pi i eta.xi. Replace xi by -xi to obtain the inverse
Poincare convention of the note and of check_gaussian_equations.py.
"""
from itertools import combinations, permutations, product
from random import Random
import numpy as np
from scipy.special import roots_jacobi

i2pi = 2j*np.pi
k = .68
b = k-1
L = -8.8
omega = np.exp(L)
tau = L/i2pi


def cocycle(rank):
    # For Biextension factor exp(-2pi i[n·v + n'·t + n' Π n])
    # the composition defect is n_2·m'_1+n'_2·m_1. Verify the
    # coefficients in the exponent for each slot without exponentiating.
    import sympy as sp
    r = Random(67+rank)
    a, d = sp.symbols('tau b')
    P = sp.Matrix([[a,0],[d,a]])
    t = sp.Matrix(sp.symbols('X u'))
    v = sp.Matrix(sp.symbols('xi z'))
    def step(t,v,g):
        m,n,h,l = g
        return t+m+P*n, v+h+P.T*l, n.dot(v)+l.dot(t)+l.dot(P*n)
    for _ in range(12):
        defect = 0
        for _ in range(rank):
            g,G = [tuple(sp.Matrix([r.randint(-4,4),r.randint(-4,4)]) for j in range(4))
                   for _ in range(2)]
            T,V,c = step(t,v,g)
            T2,V2,c2 = step(T,V,G)
            T3,V3,c3 = step(t,v,tuple(x+y for x,y in zip(g,G)))
            assert (T2-T3).expand().is_zero_matrix and (V2-V3).expand().is_zero_matrix
            defect += c+c2-c3-G[1].dot(g[2])-G[3].dot(g[0])
        assert defect.expand()==0
    print('N=%d mixed Poincare cocycle passed (exact)' % rank,flush=True)


def gamma_gauge(n):
    # Product of sine ratios is a coboundary and the exponential
    # automorphy is exactly the rotated/free exponential ratio.
    u = np.array([.13, -.11, .36, -.49][:n])
    x = np.linspace(2.6,-2.6,n)
    def rot(a,delta):
        return np.r_[a[1:],a[0]+delta]
    def discr(a):
        return np.prod([np.sin(np.pi*(a[j]-a[l])) for j,l in combinations(range(n),2)])
    r = np.prod(np.sin(np.pi*(u[0]-u[1:]))/np.sin(np.pi*(u[0]-u[1:]+k)))
    assert abs(discr(rot(u,b))*r/discr(u)-1)<1e-12
    assert abs(np.dot(rot(x,L),rot(u,b))-np.dot(x,u)-L*(u[0]+b)-x[0]*b)<1e-13


def logb(t):
    # Right half-strip branch of log b_omega propagated along a turn.
    z = np.exp(t)
    out = t/2 + np.log(1-1/z)-np.log(t)
    for r in range(1,8):
        out = out + np.log(1-z*omega**r)+np.log(1-omega**r/z)-2*np.log(1-omega**r)
    return out


def grid(order, x):
    n = len(x)
    nodes, weights = roots_jacobi(order,k-1,k-1)
    t,weights = (nodes+1)/2,weights/weights.sum()
    a = x[0]-x[1]
    if n==2:
        tilt = logb(a*t)+logb(a*(1-t))-logb(a)
        density = weights*np.exp(k*np.log(a)+b*tilt)
        return density,(x[0]-a*t, x[1]+a*t)
    # Three rows, first child y1=x2+r*a and y2=x2-s*c.
    c = x[1]-x[2]
    r,s,w = t[:,None,None],t[None,:,None],t[None,None,:]
    y1,y2 = x[1]+a*r,x[1]-c*s
    gap = y1-y2
    z = y2+w*gap
    def logT(v):
        return np.log(v)+logb(v)
    tilt = (2*np.log(a)+2*np.log(c)+logb(a*(1-r))+logb(a*r)
            + logb(c*(1-s))+logb(c*s)+logT(c+a*r)+logT(a+c*s)
            - logT(a)-logT(c)-logT(a+c)-logb(gap))
    tilt = tilt+logb(w*gap)+logb((1-w)*gap)-logb(gap)
    density = (a*c*gap * np.exp(b*tilt) * weights[:,None,None] *
               weights[None,:,None] * weights[None,None,:])
    return density,(x.sum()-y1-y2, y1+y2-z, z)


def coefficients(grid_data, u, modes):
    # Direct integration of all damped Fourier coefficients.
    density,args = grid_data
    def column(j):
        return np.exp(args[j][...,None]*(u[j]+b*modes)+L*modes**2/2)
    if len(u)==2:
        return column(0).T @ (density[...,None]*column(1))
    # Contract the final child first, then sum over the intermediate row.
    last = column(1).swapaxes(-2,-1) @ (density[...,None]*column(2))
    return np.tensordot(np.moveaxis(column(0)[:,:,0],-1,0),last,axes=([1,2],[0,1]))


def theta_integral(grid_data, u, xi, degree):
    # Direct multiplication of independent theta factors at each node.
    density,args = grid_data
    weight = density.copy()
    for j,a in enumerate(args):
        t = b*a+i2pi*xi[j]
        f = np.ones_like(t)
        for m in range(1,degree+1):
            f += np.exp(L*m*m/2+m*t)+np.exp(L*m*m/2-m*t)
        weight *= f*np.exp(u[j]*a)
    return weight.sum()


class Series:
    def __init__(self,u,modes,grids):
        self.u = u
        self.modes = modes
        self.wave = [coefficients(g,u,modes) for g in grids]
    def value(self,q,turn=0):
        t = self.wave[turn]
        for y in q:
            t = np.tensordot(np.exp(i2pi*y*self.modes),t,axes=(0,0))
        return t


def vandermonde(indices, f, q, z):
    # Apply prod_{i<j}(Z_i T_i(b)-Z_j T_j(b)) as a determinant.
    r = 0j
    for perm in permutations(range(len(indices))):
        sign = (-1)**sum(perm[i]>perm[j] for i,j in combinations(range(len(perm)),2))
        p = q.copy()
        coeff = sign
        for i,j in zip(indices,perm):
            d = len(perm)-j-1
            p[i] += b*d
            coeff *= z[i]**d
        r += coeff*f(p)
    return r


def relation(src,dest,x,xi,sign):
    # Compute both sides at actual translated xi, not via the mode identity.
    u = src.u
    n = len(u)
    z = np.exp(i2pi*u)
    lhs = vandermonde(range(n),dest.value,xi,z)
    result = 0j
    for j in range(n):
        tail = [t for t in range(n) if t!=j]
        def right(q):
            # Q_j^{sign} U_j^{-sign}. Rightmost acts first.
            y = q.copy()
            y[j] += sign*b*tau
            c = np.exp(sign*L*u[j]+L/2+sign*i2pi*y[j])
            y[j] += sign*tau
            value = 0j
            for mask in product([0,1],repeat=n-1):
                yp = y.copy()
                factor = 1.
                for l,a in zip(tail,mask):
                    if a:
                        yp[l] += b
                        factor *= -z[l]
                value += factor*src.value(yp,n-1-sum(mask))
            return c*value
        result += (-1)**j * vandermonde(tail,right,xi,z)
    result *= np.exp(sign*(1j*np.pi*k*(n-1)+b*x[0])-(sign<0)*L*b)
    return abs(lhs-result)/max(1,abs(lhs),abs(result))


def check(n,order,width):
    x = np.linspace(2.6,-2.6,n).astype(complex)
    rotated = np.r_[x[1:],x[0]+L]
    xi = np.array([.13+.025j,-.21-.07j,.21+.02j][:n])
    e = np.eye(n)
    modes = np.arange(-width,width+1)
    grid0 = [grid(order,x+e[0]*l*i2pi) for l in range(n)]
    grid1 = [grid(order,rotated+e[-1]*l*i2pi) for l in range(n)]
    for name,u in [('distinct',np.array([.11,-.13,.34][:n])),
                   ('equal',np.full(n,.17))]:
        f = Series(u,modes,grid0)
        g = Series(u,modes,grid1)
        target = theta_integral(grid0[0],u,xi,width+2)
        err_theta = abs(f.value(xi)-target)/max(1,abs(target))
        shifted = theta_integral(grid0[0],u+b*e[0],xi+tau*e[0],width+2)
        err_deck = abs(np.exp(L/2+i2pi*xi[0])*shifted-target)/max(1,abs(target))
        # Independent constant-term extraction by a tensor DFT.
        constant = np.fft.fftn(np.fft.ifftshift(f.wave[0])).mean()
        density,args = grid0[0]
        base = (density*np.exp(sum(a*y for a,y in zip(args,u)))).sum()
        err_inv = abs(base-constant)/max(1,abs(base))
        err_plus = relation(f,g,x,xi,1)
        err_minus = relation(g,f,x,xi,-1)
        print('N=%d %s degree=%d width=%d, theta, deck, inverse Fourier, forward, backward'
              % (n,name,order,width), *['%.3g'%v for v in
                (err_theta,err_deck,err_inv,err_plus,err_minus)],flush=True)
        assert max(err_theta,err_deck,err_inv)<1e-10
        if order>=52:
            assert max(err_plus,err_minus)<1e-9


if __name__=='__main__':
    for rank in (2,3,4):
        cocycle(rank)
        gamma_gauge(rank)
    for rank in (2,3):
        check(rank,30,5)
        check(rank,72,6)
