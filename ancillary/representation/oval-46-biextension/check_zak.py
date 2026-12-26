#!/usr/bin/env python3
"""Two-particle compactly supported Zak packets on the mixed torus.

Run with Python 3 and mpmath. The grid integrates the finite Fourier series
exactly up to rounding. The source is a smooth compact packet in X times
a meromorphic Poincare section in y,z, tested away from its own poles.
A symmetric cutoff away from those poles can be inserted without changing
the finite samples. Both regular and confluent marked exchanges are checked.
No eigenfunction or holomorphic descent assumption is made.
"""
from functools import lru_cache
from itertools import product
import mpmath as mp

mp.mp.dps = 78
I = 2 * mp.pi * mp.j
tau = mp.mpc('0.137','0.84')
k = mp.sqrt(2) / 4
b = k - 1
radius = mp.mpf('1.23')
N = 2
idx = range(N)
zero = (0, 0)
X = (mp.mpc('0.21','0.19'), mp.mpc('-0.14','-0.3'))
s = (mp.mpf('.28'), mp.mpf('.17'))
t = (mp.mpf('.23'), mp.mpf('.37'))
z = (mp.mpc('.27','.016'), mp.mpc('.083','-.026'))
step = mp.mpf('1e-25')
grid = 5

def phase(v):
    return mp.exp(I*v)

def dot(a,c):
    return sum(a[i]*c[i] for i in idx)

@lru_cache(None)
def theta(v):
    return mp.jtheta(1,mp.pi*v,mp.exp(I*tau/2))

@lru_cache(None)
def logder(v):
    return mp.diff(theta,v)/theta(v)

prime = mp.diff(theta,0)

def phi(d,v):
    return prime*theta(d+v)/(theta(d)*theta(v))

@lru_cache(None)
def line(y,marks):
    a,c = marks
    u,v = y
    return phi(u,-a)*phi(v,-c)*phi(v+c,-k)

@lru_cache(None)
def crossed(y,marks):
    v,d = marks[0]-marks[1],y[0]-y[1]
    lift = int(mp.nint(d.imag/tau.imag))
    remainder = d-lift*tau
    horizontal = int(mp.nint(remainder.real))
    if abs(remainder-horizontal)<mp.mpf('1e-65'):
        # Expand both numerators at the translated pole, varying y[0].
        a,c = marks
        w = y[0]
        direct = phase(-lift*v)*line(y,marks)
        reflected = phase(-lift*k)*line(y[::-1],marks)
        assert abs(direct-reflected)<mp.mpf('1e-62')*max(1,abs(direct))
        deriv1 = logder(w-a)-logder(w)
        deriv2 = logder(w-c)-logder(w)+logder(w+c-k)-logder(w+c)
        return ((logder(v)+deriv1)*direct
                -(logder(k)+deriv2)*reflected)/phi(v,k)
    return (phi(d,v)*line(y,marks)-phi(d,k)*line(y[::-1],marks))/phi(v,k)

def bump(x):
    if abs(x)>=radius:
        return mp.mpf(0)
    return mp.exp(1-1/(1-abs(x/radius)**2))

@lru_cache(None)
def support(x):
    # All integers m,n with |x+m-tau*n| < radius.
    channels = []
    for a in x:
        choices = []
        for n in range(int(mp.ceil((a.imag-radius)/tau.imag)),
                       int(mp.floor((a.imag+radius)/tau.imag))+1):
            c = tau.real*n-a.real
            for m in range(int(mp.ceil(c-radius)),int(mp.floor(c+radius))+1):
                p = a+m-tau*n
                if abs(p)<radius:
                    choices.append((n,m,p,bump(p)))
        channels.append(choices)
    out = []
    for pair in product(*channels):
        n,m,p,weights = zip(*pair)
        amp = mp.fprod(weights)*(1+p[0]/9+p[1]/11+p[0]*p[1]/7)
        out.append((n,m,amp))
    return out

@lru_cache(None)
def modes(x,u,marks,apply=False):
    # Factor out exp(2 pi i X.t).
    h = crossed if apply else line
    return tuple((n,m,amp*h(tuple(u[i]-b*n[i] for i in idx),marks))
                 for n,m,amp in support(x))

@lru_cache(None)
def basis(a,freq):
    return phase(dot(a,freq))

def zak(x,u,ss,tt,marks,apply=False):
    return phase(dot(x,tt))*sum(h*basis(ss,n)*basis(tt,m)
                               for n,m,h in modes(x,u,marks,apply))

nodes = list(product([mp.mpf(i)/grid for i in range(grid)],repeat=N))

def inverse(u,apply):
    assert all(all(abs(i)<grid for i in n+m) for n,m,_ in support(X))
    # Integrate exp(-2 pi i X.t) Z h ds dt.
    val = sum(phase(-dot(X,tt))*zak(X,u,ss,tt,z,apply)
              for ss in nodes for tt in nodes)/grid**(2*N)
    amp = mp.fprod(bump(a) for a in X)*(1+X[0]/9+X[1]/11+X[0]*X[1]/7)
    expected = amp*(crossed(u,z) if apply else line(u,z))
    return rel(val,expected)

def fourier(u,n):
    return sum(phase(-dot(ss,n))*zak(X,u,ss,t,z)
               for ss in nodes)/grid**N

def exchanged_zak(u):
    # Act on the nth Fourier coefficient extracted from values of Z h.
    # The swap works on y=u-b*n, so in u it is a translated swap.
    v = z[0]-z[1]
    total = 0
    frequencies = {n for n,_,_ in support(X)}
    assert all(all(abs(i-j)<grid for i,j in zip(a,c))
               for a,c in product(frequencies, repeat=2))
    for n in sorted(frequencies):
        y = tuple(u[i]-b*n[i] for i in idx)
        d = y[0]-y[1]
        f = fourier(u,n)
        if abs(d)<mp.mpf('1e-65'):
            fp = fourier((u[0]+step,u[1]-step),n)
            fm = fourier((u[0]-step,u[1]+step),n)
            val = (logder(v)-logder(k))*f+(fp-fm)/(2*step)
        else:
            swapped = tuple(y[1-i]+b*n[i] for i in idx)
            val = phi(d,v)*f-phi(d,k)*fourier(swapped,n)
        total += phase(dot(s,n))*val/phi(v,k)
    return total

def rel(a,c):
    return abs(a-c)/max(1,abs(a),abs(c))

def deck_test(u,apply):
    # Periods for X,u,s,z, followed by the four second cycles.
    tests = []
    for i in range(8):
        for e in ((1,0),(0,1)):
            v = [zero]*8
            v[i] = e
            tests.append(v)
    tests += [[(1,0),(0,-1),(0,1),(-1,0),(1,-1),(-1,1),(0,1),(1,-1)]]
    original = zak(X,u,s,t,z,apply)
    # On the target use the permuted mark increments in the mixed deck.
    marks = z[::-1] if apply else z
    worst = 0
    for p,r,a,c,l,d,j,g in tests:
        xx = tuple(X[i]+p[i]+tau*l[i] for i in idx)
        uu = tuple(u[i]+r[i]+b*l[i]+tau*d[i] for i in idx)
        ss = tuple(s[i]+a[i]+b*g[i] for i in idx)
        tt = tuple(t[i]+j[i] for i in idx)
        zz = tuple(marks[i]+c[i]+tau*g[i] for i in idx)
        multiplier = phase(sum(
            l[i]*(s[i]+tau*t[i])+d[i]*marks[i]+j[i]*X[i]+g[i]*u[i]
            +tau*(l[i]*j[i]+d[i]*g[i])+b*l[i]*g[i]+i*k*(d[i]+g[i])
            for i in idx))
        val = zak(xx,uu,ss,tt,zz[::-1] if apply else zz,apply)
        worst = max(worst,rel(val,original*multiplier))
    return worst

if __name__=='__main__':
    a = mp.mpc('.25','.061')
    for name,u in [('distinct',(mp.mpc('.11','-.018'),a)),
                   ('double',(a,a)),('mixed',(a+b,a))]:
        errors = (inverse(u,False),inverse(u,True),deck_test(u,False),
                  deck_test(u,True),rel(exchanged_zak(u),zak(X,u,s,t,z,True)))
        print(name,'packet count',len(support(X)),'inverse, crossed inverse, '
               'deck, crossed deck, exchange',*[mp.nstr(e,4) for e in errors],flush=True)
        assert max(errors)<mp.mpf('1e-41')
