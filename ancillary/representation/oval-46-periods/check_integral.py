#!/usr/bin/env python3
"""Check the position turns on *all* interlacing channels for N=2,3.

NumPy and SciPy. The quadrature follows the scalar tests in
../oval-46-poincare but turns each parent slot independently. The cyclic
connection is computed by monic polynomial reduction. At a total label
collision we use differentiated integrands, with the Laurent constant
term of the connection evaluated by a small circle. No branch series.
"""
from itertools import product
from functools import lru_cache
import numpy as np
from scipy.special import roots_jacobi

T = 2j*np.pi


def logb(s, omega):
    # Holomorphic on 0 < Re s < -log |omega|, even at zero.
    p = np.exp(s)
    ans = s/2 + np.log(-np.expm1(-s)) - np.log(s)
    j = 1
    while abs(omega)**(j-1) > 1e-19:
        a = omega**j
        ans += np.log(1-a*p) + np.log(1-a/p) - 2*np.log(1-a)
        j += 1
    return ans


@lru_cache(None)
def jacobi(n,k):
    y,w = roots_jacobi(n,k-1,k-1)
    return (1+y)/2, w/w.sum()


def array(n,k,L,X):
    """Scaled interlacing measure and logarithmic increments, h=1."""
    omega = np.exp(L)
    B = lambda s: logb(s,omega)
    t,w = jacobi(n,k)
    a = X[0]-X[1]
    if len(X)==2:
        tilt = B(a*t)+B(a*(1-t))-B(a)
        return w*np.exp(k*np.log(a)+(k-1)*tilt), (X[0]-a*t,X[1]+a*t)
    c = X[1]-X[2]
    r,s,v = t[:,None,None],t[None,:,None],t[None,None,:]
    y1,y2 = X[1]+a*r,X[1]-c*s
    d = y1-y2
    z = y2+v*d
    H = lambda u: np.log(u)+B(u)
    # The constant normalization of the top link cancels.
    tilt = (2*np.log(a)+2*np.log(c)+B(a*(1-r))+B(a*r)+B(c*(1-s))+B(c*s)
            +H(c+a*r)+H(a+c*s)-H(a)-H(c)-H(a+c)-2*B(d))
    tilt = tilt+B(v*d)+B((1-v)*d)
    weight = a*c*d*np.exp((k-1)*tilt)*w[:,None,None]*w[None,:,None]*w[None,None,:]
    return weight, (X.sum()-y1-y2,y1+y2-z,z)


def moments(grid,u,velocity=None):
    weights,ell = grid
    dot = lambda a: sum(t*v for t,v in zip(a,ell))
    a = weights*np.exp(dot(u))
    if velocity is None:
        return a.sum()
    s = dot(velocity)
    # Taylor coefficients through pole order N-1, by moments.
    return np.array([a.sum(), (a*s).sum(), (a*s*s).sum()/2][:len(u)])


def turns(Z):
    """Row matrices of multiplication in the ordered splitting algebra."""
    S = sum(Z)
    if len(Z)==2:
        M = np.array([[0,1],[-np.prod(Z),S]])
        return S*np.eye(2)-M, M
    e2 = Z[0]*Z[1]+Z[0]*Z[2]+Z[1]*Z[2]
    C = np.array([[0,1,0],[0,0,1],[np.prod(Z),-e2,S]])
    M3 = np.kron(np.eye(2), C)
    I = np.eye(3)
    M2 = np.block([[0*I,I],[-e2*I+S*C-C@C,S*I-C]])
    return S*np.eye(6)-M2-M3,M2,M3


def block(u,b,j,sign,basis):
    """Rows of the forward (+) or inverse (-) cyclic block."""
    Z = np.exp(T*u)
    shifted = Z.copy()
    shifted[j] *= np.exp(-sign*T*b)
    M = turns(shifted)
    U = M[0] if sign==1 else M[-1]
    permuted = (M[1:]+(np.exp(T*b)*U,) if sign==1
                else (np.exp(-T*b)*U,)+M[:-1])
    I = np.eye(len(basis))
    row = I[0]
    for i,z in enumerate(Z):
        if i!=j:
            row = row@(U-z*I)/(Z[j]-z)
    result = []
    for m in basis:
        v = row.copy()
        for a,H in zip(m,permuted):
            for _ in range(a):
                v = v@H
        result.append(v)
    return np.array(result)


def check(n,N):
    if N==2:
        k,L,x = .371,-4.81,np.array([1.37,-.94])
        cases = {'regular':[.17,-.11],'collision':[.17]*2,'shifted':[k,0.]}
    else:
        k,L,x = .68,-8.8,np.array([2.6,0.,-2.6])
        cases = {'regular':[.11,-.13,.34],'collision':[.15]*3}
    b = k-1
    y = np.roll(x,-1)
    y[-1] += L
    basis = list(product(*(range(j+1) for j in range(N))))
    E = np.eye(N)
    velocity = np.linspace(-1.,1.,N)
    rows = {}
    for sign,src in [(1,x),(-1,y)]:
        for m in basis:
            grid = array(n,k,L,src+T*np.array(m))
            for label,values in cases.items():
                u = np.array(values)
                rows[sign,m,label] = moments(grid,u)
                for j in range(N):
                    vel = velocity if label=='collision' else None
                    rows[sign,m,label,j] = moments(grid,u-sign*b*E[j],vel)
            del grid
    # Directly integrate all extra first-period translates in the source.
    further = {tuple(np.array(m)+e) for m in basis for e in E}-set(basis)
    for m in sorted(further):
        grid = array(n,k,L,x+T*np.array(m))
        for label,values in cases.items():
            rows[1,m,label] = moments(grid,np.array(values))
        del grid
    norm = lambda y: np.max(abs(y))
    for label,values in cases.items():
        u = np.array(values)
        f = lambda sign: np.array([rows[sign,m,label] for m in basis])
        first = 0.
        for e,M in zip(E,turns(np.exp(T*u))):
            direct = np.array([rows[1,tuple(np.array(m)+e),label] for m in basis])
            first = max(first,norm(M@f(1)-direct)/norm(direct))
        def cyclic(sign):
            def evaluate(t):
                v = u+t*velocity
                total = np.zeros(len(basis),complex)
                for j in range(N):
                    w = np.array([rows[sign,m,label,j] for m in basis])
                    if label=='collision':
                        w = w@np.power(t,np.arange(N))
                    coeff = np.exp(sign*L*v[j]-(sign<0)*L*b)
                    total += coeff*(block(v,b,j,sign,basis)@w)
                return total*np.exp(sign*(T*k*(N-1)/2+b*x[0]))
            if label=='collision':
                # The terms have poles of order <= N-1. The constant
                # term only uses the first N Taylor coefficients above.
                contour = .02*np.exp(T*np.arange(24)/24)
                transported = np.mean([evaluate(t) for t in contour],axis=0)
            else:
                transported = evaluate(0.)
            return norm(transported-f(-sign))/norm(f(-sign))
        errors = [first,cyclic(1),cyclic(-1)]
        print(N,n,label,*('%.4g'%e for e in errors),flush=True)
        if n>=76:
            assert max(errors)<(1.e-10 if N==2 else 1.e-8)


if __name__=='__main__':
    print('N nodes case first forward inverse (relative sup norm)')
    for rank in (2,3):
        for degree in (36,76 if rank==2 else 108):
            check(degree,rank)
