#!/usr/bin/env python3
"""Direct three-particle test from the complete interlacing integral.

Gauss-Jacobi product quadrature with h=1. The common normalization of
the top link is omitted from both sides. The triple point is evaluated
by second order Taylor coefficients, never by taking nearby distinct
labels. Dependencies are NumPy and SciPy.
"""
import numpy as np
from scipy.special import roots_jacobi

k = 0.68
b = k-1
L = -8.8
tau2 = 2j*np.pi
x = (2.6, 0., -2.6)
rotated = (x[1], x[2], x[0]+L)
omega = np.exp(L)

def logb(t):
    # Continue in the right half-strip, including two complete turns.
    pos = np.exp(t)
    ans = t/2+np.log(1-1/pos)-np.log(t)
    for j in range(1, 7):
        ans = ans+np.log(1-pos*omega**j)+np.log(1-omega**j/pos)-2*np.log(1-omega**j)
    return ans

def logT(t):
    return np.log(t)+logb(t)

def grid(order, xx, turns=0, last=False):
    # Parent in decreasing real parts, y1=x2+r*a and y2=x2-s*c.
    Y = np.array(xx, dtype=complex)
    Y[-1 if last else 0] += tau2*turns
    a, c = Y[0]-Y[1], Y[1]-Y[2]
    t, weights = roots_jacobi(order,k-1,k-1)
    t, weights = (t+1)/2, weights/weights.sum()
    r, s, w = t[:,None,None],t[None,:,None],t[None,None,:]
    y1, y2 = Y[1]+a*r, Y[1]-c*s
    delta = y1-y2
    z = y2+w*delta
    # All oriented cross differences of the two rows. Strip off
    # [r(1-r)s(1-s)]^(k-1) in the first link and the analogous
    # factor for w in the second link.
    tilt = (2*np.log(a)+2*np.log(c)+logb(a*(1-r))+logb(a*r)
            +logb(c*(1-s))+logb(c*s)+logT(c+a*r)+logT(a+c*s)
            -logT(a)-logT(c)-logT(a+c)-logb(delta))
    tilt = tilt+logb(w*delta)+logb((1-w)*delta)-logb(delta)
    factors = (a*c*delta*np.exp((k-1)*tilt) *
               weights[:,None,None]*weights[None,:,None]*weights[None,None,:])
    return factors, (Y.sum()-y1-y2,y1+y2-z,z)

def wave(quad,u,vel=None):
    f, args = quad
    y = f*np.exp(sum(u[i]*args[i] for i in range(3)))
    if vel is None:
        return y.sum()
    t = sum(vel[i]*args[i] for i in range(3))
    return np.array([y.sum(), (y*t).sum(), (y*t*t).sum()/2])

def poly(*f):
    a = np.array([1.])
    for v in f:
        a = np.convolve(a,v)[:3]
    return a

def power(a):
    return np.array([1,a,a*a/2])

def compare(quads,dest,u,sign,coincident):
    z = np.exp(tau2*u)
    target = wave(dest,u)
    result = np.zeros(3,dtype=complex) if coincident else 0.
    for j in range(3):
        l,m = [i for i in range(3) if i!=j]
        shifted = u.copy()
        shifted[j] -= sign*b
        if coincident:
            vel = np.array([-1.,0.,1.])
            alpha = tau2*vel
            # Denominator after removing a double zero in the parameter.
            denom = []
            for i in (l,m):
                a,c = alpha[j],alpha[i]
                denom.append(z[j]*(a-c)*np.array([1,(a+c)/2,(a*a+a*c+c*c)/6]))
            d0,d1,d2 = poly(*denom)
            inverse = [1/d0,-d1/d0**2,d1**2/d0**3-d2/d0**2]
            W0,W1,W2 = (wave(q,shifted,vel) for q in quads)
            p = z[l]*power(alpha[l])
            q = z[m]*power(alpha[m])
            num = W2-poly(p+q,W1)+poly(p,q,W0)
            result += np.exp(sign*L*u[j])*poly(inverse,power(sign*L*vel[j]),num)
        else:
            W0,W1,W2 = (wave(q,shifted) for q in quads)
            result += (np.exp(sign*L*u[j])*(W2-(z[l]+z[m])*W1+z[l]*z[m]*W0)
                       /((z[j]-z[l])*(z[j]-z[m])))
    if coincident:
        if len(quads[0][0])==76:
            assert max(abs(result[:2])) < 1.e-9 * max(1,abs(result[2]))
        result = result[2]
    ratio = np.exp(sign*(tau2*k+b*x[0])-(sign<0)*L*b)
    return abs(result*ratio-target)/abs(target)

if __name__=='__main__':
    for n in (20,36,52,76):
        Q = [grid(n,x,t) for t in range(3)]
        R = [grid(n,rotated,t,True) for t in range(3)]
        for labels, u in [('regular',[.11,-.13,.34]),('triple',[.15]*3)]:
            errs = [compare(Q,R[0],np.array(u),1,labels=='triple'),
                    compare(R,Q[0],np.array(u),-1,labels=='triple')]
            print(n,labels,'forward, inverse',*['%.5g' % v for v in errs],flush=True)
            if n==76:
                assert max(errs)<1e-10
