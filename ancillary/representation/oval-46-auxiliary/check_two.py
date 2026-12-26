#!/usr/bin/env python3
"""Independent rank-two tests of the ordered auxiliary kernel (h=1).

Uses mpmath. Optional second-period quadrature imports check_paths.py from
this directory or an adjacent oval-46-periods directory. The checks of the
initial frame, radial series, differential equations, Cherednik reflections,
the first elliptic coefficient and the exact interlacing integral run alone.
"""
from functools import lru_cache
from pathlib import Path
import sys
import mpmath as mp

mp.mp.dps = 48
I, D = mp.j*mp.pi, mp.mpf('4.81')
k = mp.mpf('0.371')
b = k-1
L, omega = -D, mp.exp(-D)
J, gamma = mp.gamma(2*k)/mp.gamma(k), mp.exp(2*I*k)
X = (mp.mpf('1.37'),mp.mpf('-0.94'))
center, gap = sum(X)/2, X[0]-X[1]
u0 = (mp.mpf('.17'),mp.mpf('-.11'))
errors = {}


def compare(tag, x, y, tol='1e-23'):
    err = abs(x-y)/max(1,abs(x),abs(y))
    errors[tag] = max(errors.get(tag,0),err)
    if err > mp.mpf(tol):
        raise AssertionError((tag, x, y, err))


def Z(u):
    return mp.exp(2*I*u)


def frame(u,sig):
    d = u[0]-u[1]
    if sig==1:
        return mp.mpf(1)
    return (4*I*J**2*mp.exp(I*sum(u))*(d-k)
            *mp.rgamma(1-d+k)*mp.rgamma(1+d+k))


def rotate(u):
    return u[1],u[0]+1


def reflect(f,u):
    return f(u[::-1])+k/(u[0]-u[1])*(f(u)-f(u[::-1]))


def average(f,u):
    return (f(u)+reflect(f,u))/2


def Wfirst(f,u):
    """The first coefficient of W_hat from the two-particle shift formula."""
    d = u[0]-u[1]
    def RTinv(a,c):
        return ((1+k/(a-c))*average(f,(a,c-1))
                +(1-k/(a-c))*average(f,(a-1,c)))
    return b*k/d*(RTinv(u[0]+1,u[1])-RTinv(u[0],u[1]+1))


# Independently solve the two Cherednik equations in the P=+/-1 eigenspaces.
# a_j is the coefficient of t^j of G^0 after dividing out the center.
degree = 132
bern = [(1,mp.mpf('.5'))]+[(j,mp.bernfrac(j)) for j in range(2,degree+1,2)]
bern = [bern[0]]+[(j,mp.mpf(a)/b0/mp.factorial(j)) for j,(a,b0) in bern[1:]]


@lru_cache(None)
def radial(u,sig):
    d = u[0]-u[1]
    a = [mp.mpf(1)]
    for n in range(1,degree+1):
        term = mp.fsum(c*(-1)**(n-j)*a[n-j] for j,c in bern if j<=n)
        a.append((-d*a[-1]/2+sig*k*term)/(n+sig*k*(1-(-1)**n)))
    return a


@lru_cache(None)
def raw(u,sig,t=gap):
    a = radial(u,sig)
    amp = mp.exp(sum(u)*center)*frame(u,sig)
    return (amp*mp.polyval(a[::-1],t),
            amp*mp.polyval([n*a[n] for n in range(degree,0,-1)],t))


def spherical(u,sig,t=gap):
    return (raw(u,sig,t)[0]+sig*raw(u,sig,-t)[0])/2


def D1(u,sig,t,value,deriv,reflected):
    return (sum(u)/2-sig*k/t)*value-deriv+sig*k*reflected/(1-mp.exp(-t))


def D2(u,sig,t,value,deriv,reflected):
    return (sum(u)/2+sig*k/t)*value+deriv-sig*k*reflected/(1-mp.exp(-t))


# Independent normalized Frobenius branch of the trigonometric spherical
# equation, with its derivative in delta at fixed center.
@lru_cache(None)
def frobenius(u,sig,t=gap,s=center,rim=0):
    d = u[0]-u[1]
    alpha = k if sig==1 else 1-k
    weight = 1 if sig==1 else frame(u,sig)*(d+k)/(2*(2*k-1))
    y = -mp.sinh(t/4)**2
    shape = mp.hyp2f1(alpha+d,alpha-d,alpha+mp.mpf('.5'),y)
    prime = -mp.sinh(t/2)/4*(alpha**2-d**2)/(alpha+mp.mpf('.5'))*mp.hyp2f1(
        alpha+d+1,alpha-d+1,alpha+mp.mpf('1.5'),y)
    top = mp.log(abs(2*mp.sinh(t/2)))+rim*I
    scale = mp.exp(s*sum(u)+alpha*top)*weight
    return scale*shape,scale*(prime+alpha*mp.coth(t/2)*shape/2)


def local_projector(u,t,F,Fprime):
    d = u[0]-u[1]
    return ((d+k+k*mp.coth(t/2))*F-2*Fprime)/(d+k)


@lru_cache(None)
def measure(n,turn):
    roots, weights = mp.gauss_quadrature(n,'jacobi',b,b)
    mass = sum(weights)
    out = []
    t = gap-turn*2*I
    def logB0(a):
        return a/2+mp.log(1-mp.exp(-a))-mp.log(a)
    def correction(a):
        return mp.fsum(mp.log((1-omega**j*mp.exp(a))*(1-omega**j*mp.exp(-a))
                               /(1-omega**j)**2) for j in range(1,26))
    c0,c1 = logB0(t),correction(t)
    for y,w in zip(roots,weights):
        r = (1+y)/2
        x = X[0]-r*t
        z = X[1]+turn*2*I+r*t
        logtilt = logB0(r*t)+logB0((1-r)*t)-c0
        inc = correction(r*t)+correction((1-r)*t)-c1
        wt = w/mass*mp.exp(k*mp.log(t)+b*logtilt)
        out.append((x,z,wt,wt*mp.exp(b*inc)))
    return out


@lru_cache(None)
def integral(u,turn,n=86):
    ans = [0,0]
    for x,z,w0,w1 in measure(n,turn):
        f = mp.exp(x*u[0]+z*u[1])
        ans[0] += w0*f
        ans[1] += w1*f
    return ans


def combine(u,sig,vals):
    if sig==1:
        return vals[0]
    return vals[1]-(Z(u[0])+Z(u[1]))*vals[0]/(1+gamma)


# Exact W_2 on the spherical kernel via Fourier expansion of
# K_2(Y,Z) on |Z|=exp(center). This does not use any interlacing contour.
@lru_cache(None)
def fourier(t=gap,r=29):
    size = 2*r+1
    coefs = [(b*omega**m/(m*(1-omega**m)),mp.cosh(m*t/2))
             for m in range(1,27)]
    values = []
    for a in range(r+1):
        phase = 2*mp.pi*a/size
        values.append(mp.exp(mp.fsum(4*q*c*(c-mp.cos(m*phase))
                                     for m,(q,c) in enumerate(coefs,1))))
    return [(values[0]+2*mp.fsum(values[a]*mp.cos(2*mp.pi*a*j/size)
                                 for a in range(1,r+1)))/size for j in range(r+1)]


def dressed(u,sig):
    coeff = fourier()
    r = len(coeff)-1
    return mp.fsum(coeff[abs(j)]*mp.exp(-center*j)*
                   frobenius((u[0],u[1]+j),sig)[0] for j in range(-r,r+1))


def algebra(u,sig):
    d = u[0]-u[1]
    compare('initial swap',frame(u[::-1],sig),(d*sig-k)/(d-k)*frame(u,sig))
    compare('initial cyclic',frame(rotate(u),sig),sig*frame(u,sig))
    t = gap
    g,gp = raw(u,sig)
    reflected = raw(u,sig,-t)[0]
    G = lambda v: raw(v,sig)[0]
    compare('Cherednik D1',D1(u,sig,t,g,gp,reflected),u[0]*g)
    compare('Cherednik D2',D2(u,sig,t,g,gp,reflected),u[1]*g)
    compare('Cherednik reflection',reflect(G,u),sig*reflected)
    compare('affine rotation',G(rotate(u)),sig*mp.exp(X[0])*reflected)
    compare('two symmetrizers',spherical(u,sig),average(G,u))
    F,Fp = frobenius(u,sig)
    H = t**(-sig*k)
    compare('spherical normalization',H*F,spherical(u,sig))
    compare('differential projector',H*local_projector(u,t,F,Fp),g)
    w = Wfirst(G,u)
    wp = Wfirst(lambda v:raw(v,sig)[1],u)
    wr = Wfirst(lambda v:raw(v,sig,-t)[0],u)
    compare('dressed reflection (first order)',sig*wr,reflect(lambda v:Wfirst(G,v),u))
    compare('dressed rotation (first order)',sig*mp.exp(X[0])*wr,
            Wfirst(lambda v:G(rotate(v)),u))
    for j,op in enumerate((D1,D2)):
        compare('dressed D'+str(j+1)+' (first order)',op(u,sig,t,w,wp,wr),
                Wfirst(lambda v:v[j]*G(v),u))


def resonance(sig):
    """A removable projector pole and a rank-deficient initial matrix."""
    for d in (-k,k):
        quadrature((d/2,-d/2),sig)
    def numerator(d):
        f,fp = frobenius((d/2,-d/2),sig)
        return (d+k+k*mp.coth(gap/2))*f-2*fp
    compare('projector pole numerator',numerator(-k),0)
    compare('projector pole limit',gap**(-sig*k)*mp.diff(numerator,-k),
            raw((-k/2,k/2),sig)[0])
    compare('initial rank loss',frame((k/2,-k/2),-1),0)


def quadrature(u,sig):
    vals = [integral(u,n) for n in (0,1)]
    H = gap**(-sig*k)
    F0,Fw = [combine(u,sig,[pair[j] for pair in vals]) for j in range(2)]
    compare('turn normalization',H*F0,spherical(u,sig))
    actual = raw(u,sig)[0]+H*(dressed(u,sig)-frobenius(u,sig)[0])
    expected = raw(u,sig)[0]+H*(Fw-F0)
    compare('ordered elliptic kernel',actual,expected)


@lru_cache(None)
def outward(u,sig,t):
    """Forward ODE for the raw Cherednik kernel beyond its initial radius.

    Continue the two entries r^(sig*k) G(±r), after taking out the center.
    Their first-order ODE is multiplied by 1-exp(-r) before Taylor expansion.
    This uses neither the Frobenius formula nor the projector.
    """
    d = u[0]-u[1]
    start = gap
    A,C = (start**(sig*k)*raw(u,sig,v)[0] for v in (start,-start))
    while start < t:
        end = min(mp.mpf('1.5')*start,t)
        q = [-mp.exp(-start)*(-1)**n/mp.factorial(n) for n in range(degree)]
        q[0] += 1
        a,c = [A],[C]
        for n in range(degree):
            qa,qc = [mp.fsum(q[j]*row[n-j] for j in range(n+1)) for row in (a,c)]
            pa,pc = [mp.fsum(q[j]*(n+1-j)*row[n+1-j] for j in range(1,n+1))
                     for row in (a,c)]
            a.append((-d*qa/2+sig*k*c[n]-pa)/(q[0]*(n+1)))
            c.append((d*qc/2+sig*k*(a[n]-qa)-pc)/(q[0]*(n+1)))
        A,C = (mp.polyval(row[::-1],end-start) for row in (a,c))
        start = end
    return t**(-sig*k)*(A-sig*C)/2


def paths():
    try:
        import check_paths as contour
    except ImportError:
        path = Path(__file__).resolve().parents[1]/'oval-46-periods'
        if not (path/'check_paths.py').exists():
            print('Optional second-period checks skipped (check_paths.py unavailable).')
            return
        sys.path.insert(0,str(path))
        import check_paths as contour
    assert contour.X == X and contour.k == k and contour.D == D
    for j in (1,2):
        t = gap+D*(2*j-3)
        s = center-D/2
        for eps in (1,-1):
            q = u0
            pred = contour.prediction(92,j,eps,q)
            direct = [contour.integrate(contour.contour(92,j,eps,r),q)
                      for r in (0,-eps)]
            if eps==1:
                z,w = map(Z,q)
                direct[1] = (z+w)*direct[0]-z*w*direct[1]
            for sig in (1,-1):
                # Compute the undressed part at the translated endpoint
                # by Frobenius continuation and independent local Taylor data.
                rim = -eps if j==1 else 0
                H = mp.exp(-sig*k*(mp.log(abs(t))+rim*I))
                F,Fp = frobenius(q,sig,t,s,rim)
                predicted = H*(local_projector(q,t,F,Fp)-F+combine(q,sig,pred))
                # Taylor solution used on the first path (inside its radius).
                # Beyond 2*pi on path 2 use scalar radial reduction directly.
                if j==1:
                    amp = mp.exp((s-center)*sum(q))
                    un = amp*(raw(q,sig,t)[0]-spherical(q,sig,t))
                else:
                    un = mp.exp((s-center)*sum(q))*outward(q,sig,t)
                compare('second period '+str(j),predicted,
                        un+H*combine(q,sig,direct),tol='1e-22')


if __name__=='__main__':
    for sig in (1,-1):
        algebra(u0,sig)
        resonance(sig)
        for labels in (u0,(u0[0],u0[0])):
            quadrature(labels,sig)
    paths()
    for key,val in errors.items():
        print(key,mp.nstr(val,7))
