#!/usr/bin/env python3
"""Two-particle second period from direct quadrature, no branch series.
The approach path for the first winding stays in 0 < Re(t) < -L.
At repeated labels the quotient uses the derivative of the integrand.
"""
import mpmath as mp
from functools import lru_cache

mp.mp.dps = 55
pi_i = mp.pi*mp.j
L = mp.mpf('-4.81')
omega = mp.exp(L)
k = mp.mpf('0.371')
b = k-1
x = (mp.mpf('1.37'),mp.mpf('-0.94'))
rot = (x[1],x[0]+L)

def log_even(t):
    r = mp.exp(t)
    return (t/2 + mp.log(1-1/r)-mp.log(t) +
            sum(mp.log((1-omega**j*r)*(1-omega**j/r)/(1-omega**j)**2)
                for j in range(1,28)))

@lru_cache(None)
def moments(degree, pair, turn):
    a, c = pair
    a += 2*pi_i*(turn==1)
    c += 2*pi_i*(turn==2)
    t = a-c
    ys, ws = mp.gauss_quadrature(degree,'jacobi',k-1,k-1)
    scale = mp.exp(k*mp.log(t))/sum(ws)
    lt = log_even(t)
    entries = []
    for y, wt in zip(ys,ws):
        m = (1+y)/2
        phi = (k-1)*(log_even(m*t)+log_even((1-m)*t)-lt)
        entries.append((a-m*t,c+m*t,scale*wt*mp.exp(phi)))
    return entries

def value(order, pair, u, turn=0, deriv=0):
    return sum(a**deriv * wt*mp.exp(a*u[0]+c*u[1])
               for a,c,wt in moments(order,pair,turn))

def compare(order, u, reverse):
    src, dst, turn, sign = (rot,x,2,-1) if reverse else (x,rot,1,1)
    def z(a):
        return mp.exp(2*pi_i*a)
    def g(a, d, deriv=False):
        v = (a-sign*b,d)
        power = mp.exp(sign*L*a)
        def wave(w,j):
            return value(order, src, v, w, j)
        ans = wave(turn,0)-z(d)*wave(0,0)
        if deriv:
            # ∂a−∂d.  ∂u1+∂u2 on a winding gives the translated center.
            ans = ((sign*L-sum(src))*ans-2*pi_i*wave(turn,0)
                   +2*(wave(turn,1)-z(d)*wave(0,1))
                   +2*pi_i*z(d)*wave(0,0))
        return power*ans
    if u[0]==u[1]:
        fraction = g(*u,deriv=True)/(2*pi_i*z(u[0]))
    else:
        fraction = (g(*u)-g(*u[::-1]))/(z(u[0])-z(u[1]))
    factor = mp.exp(pi_i*k+b*x[0]) if not reverse else mp.exp(-pi_i*k-b*x[0]-L*b)
    lhs = value(order,dst,u)
    return abs(lhs-factor*fraction)/abs(lhs)

if __name__=='__main__':
    for order in (36,76):
        for label, u in [('distinct',('.17','-.11')), ('equal',('.17','.17')),
                         ('resonant',('0.371','0'))]:
            u = tuple(map(mp.mpf,u))
            errors = [compare(order,u,rev) for rev in (False,True)]
            print(order,label,'forward, inverse',*[mp.nstr(x,7) for x in errors],flush=True)
            if order==76:
                assert max(errors)<mp.mpf('1e-28')
