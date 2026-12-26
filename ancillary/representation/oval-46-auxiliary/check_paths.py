#!/usr/bin/env python3
"""Integrate each single-particle path at rank two, including both detours.

The left side uses continued interlacing integrals, never a reduction to
the starting alcove via a chamber crossing or cyclic lift. The second
channel uses the positive or negative turn avoiding interior zeros along
the detour. The right side uses the proposed ordered products at shifted
spectral labels. Requires mpmath.
"""
from functools import lru_cache
import mpmath as mp

mp.mp.dps = 48
I = mp.j*mp.pi
D = mp.mpf('4.81')  # L = -D
k = mp.mpf('0.371')
b = k-1
X = (mp.mpf('1.37'), mp.mpf('-0.94'))
K = mp.exp(I*k)
gamma = K**2


def Z(a):
    return mp.exp(2*I*a)


@lru_cache(None)
def nodes(n):
    roots, weights = mp.gauss_quadrature(n,'jacobi',b,b)
    mass = sum(weights)
    return [((1+y)/2, w/mass) for y,w in zip(roots,weights)]


def logB(s,remove=False,rim=0):
    """Even theta factor, or log(B(s)/(D-s)) for positive real s.

    Follow |Im s| < 2 pi. At s real beyond D use rim=+1 for a
    negative imaginary approach. At s with Im s=+2 pi use rim=+1
    for the approach from inside the strip (likewise -1).
    """
    if mp.re(s)<0:
        return logB(-s)
    p = mp.exp(s)
    out = s/2+mp.log(1-1/p)-mp.log(s)
    for r in range(1,27):
        q = mp.exp(-D*r)
        if r==1 and remove:
            factor = mp.log(mp.expm1(s-D)/(s-D))
        elif r==1 and rim and mp.re(s)>D:
            factor = mp.log(mp.expm1(mp.re(s)-D))+rim*I
        else:
            factor = mp.log(1-p*q)
        out += factor+mp.log(1-q/p)-2*mp.log(1-q)
    return out


@lru_cache(None)
def contour(n,path,eps,turn):
    """eps=+1 follows delta=x1-x2 below the wall, eps=-1 above.

    For the turned contour choose turn=-eps. Then delta starts at
    d+eps*2*pi*i, detours toward the interior of the strip and returns
    to its edge. All proper multiples t*delta avoid theta zeros.
    """
    a = X[0]-D*(path==1)
    c = X[1]-D*(path==2)+2*I*turn
    delta = a-c
    if path==2 and turn==0:
        # At the endpoint d+D, factors B(t*delta) and B((1-t)*delta)
        # change sign at two interior points. Remove their simple zeros.
        # The only net phase is on the middle segment. Since k>0, the
        # small arcs at either integrable zero contribute zero in the limit.
        delta = mp.re(delta)
        cut = (0,1-D/delta,D/delta,1)
        base = 2*mp.log(delta)-mp.log(delta-D)-logB(delta,remove=True)
        out = []
        for r in range(3):
            width = cut[r+1]-cut[r]
            scale = delta**k*width**(2*k-1)
            phase = -eps*I if r==1 else 0
            for y,w in nodes(n):
                t = cut[r]+width*y
                residual = sum(mp.log(abs(t-h)) for j,h in enumerate(cut)
                               if j not in (r,r+1))
                logratio = (base+phase+residual+logB(t*delta,remove=True)
                            +logB((1-t)*delta,remove=True))
                out.append((a-t*delta,c+t*delta,scale*w*mp.exp(b*logratio)))
        return out
    # For path 1 with no turn, the power of delta records the detour.
    logdelta = (mp.log(-delta)-eps*I if path==1 and turn==0
                else mp.log(delta))
    logtop = logB(delta,rim=eps if path==2 else 0)
    out = []
    for t,w in nodes(n):
        logratio = logB(t*delta)+logB((1-t)*delta)-logtop
        out.append((a-t*delta,c+t*delta,w*mp.exp(k*logdelta+b*logratio)))
    return out


def integrate(grid,u):
    return mp.fsum(w*mp.exp(u[0]*a+u[1]*c) for a,c,w in grid)


def B(eps,u):
    return mp.matrix([[K**(-eps),0],[(Z(u[0])+Z(u[1]))/K,-K**eps]])


def prediction(n,path,eps,u):
    def summand(a,d):
        v = (a-b,d)
        f = mp.matrix([integrate(contour(n,0,1,r),v) for r in (0,1)])
        if path==2:
            f = B(-eps,v)*f
        amp = mp.exp(-D*a)*(Z(a)/gamma*f[0]-f[1])
        return amp*mp.matrix([1,Z(a)])
    if u[0]!=u[1]:
        total = (summand(*u)-summand(*u[::-1]))/(Z(u[0])-Z(u[1]))
    else:
        # Antisymmetric divided difference, differentiated at equality.
        a = u[0]
        total = mp.matrix([mp.diff(lambda t: summand(a+t,a-t)[j],0)
                           for j in range(2)])/(2*I*Z(a))
    if path==1:
        total = B(eps,u)*total
    return K*mp.exp(b*X[path-1])*total


def compare(n,path,eps,u):
    pred = prediction(n,path,eps,u)
    # For the lower detour compare directly in (Psi,M_2^{-1} Psi).
    # The upper detour uses (Psi,M_2 Psi). Only the prediction changes
    # basis, never the independently integrated endpoint.
    if eps==1:
        z,w = map(Z,u)
        pred[1] = ((z+w)*pred[0]-pred[1])/(z*w)
    actual = [integrate(contour(n,path,eps,r),u) for r in (0,-eps)]
    return [abs(actual[i]-pred[i])/abs(actual[i]) for i in range(2)]


if __name__=='__main__':
    print('nodes labels path detour in delta | scalar and turned relative errors')
    for n in (36,96):
        for name,pair in [('regular',('.17','-.11')),('equal',('.17','.17')),
                          ('shifted',('0.371','0'))]:
            u = tuple(map(mp.mpf,pair))
            for path in (1,2):
                for eps in (1,-1):
                    err = compare(n,path,eps,u)
                    print(n,name,path,'below' if eps==1 else 'above',
                          *(mp.nstr(e,6) for e in err),flush=True)
                    if n==96:
                        assert max(err)<mp.mpf('1e-30')
