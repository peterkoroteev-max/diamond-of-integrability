"""Check the elliptic label heat equation and the free mirror correspondence.

Run with Python 3 and mpmath. The rank-three to rank-two differential identity
is tested by differentiating the defining theta series and link independently.
The free joint equations in ranks 2, 3 and 4 use exact rational arithmetic.
"""
from fractions import Fraction
from itertools import combinations, permutations, product
from math import prod
import mpmath as mp


def elliptic_link_test(k, h, omega, upper, lower):
    """Use the positive real chamber for nonintegral powers of T."""
    mp.mp.dps = 60
    k,h,omega = map(mp.mpf,(k,h,omega))
    upper,lower = [tuple(map(mp.mpf,row)) for row in (upper,lower)]
    z, sig = upper+lower, [1]*len(upper)+[-1]*len(lower)
    pairs = list(combinations(range(len(z)),2))
    # Symmetric truncation of the odd Fourier series; the first discarded
    # elliptic degree exceeds 100 for this choice.
    modes = list(range(-15,17))

    def T(s,w):
        pieces = [(-1)**n * w**(n*(n-1)//2) for n in modes]
        den = sum(-h*(n-mp.mpf('.5'))*y for n,y in zip(modes,pieces))
        return sum(y*mp.exp(-h*(n-mp.mpf('.5'))*s)
                   for n,y in zip(modes,pieces))/den

    def link(row,w):
        return mp.fprod(T(abs(row[i]-row[j]),w)**((1-k)*sig[i]*sig[j])
                        for i,j in pairs)

    value = link(z,omega)
    kinetic = sum(sign*mp.diff(lambda x:link(z[:i]+(x,)+z[i+1:],omega), z[i], 2)
                  for i,sign in enumerate(sig))
    potential = sum((sig[i]+sig[j]) *
                    (-mp.diff(lambda s:mp.log(T(s,omega)),abs(z[i]-z[j]),2))
                    for i,j in pairs if sig[i] == sig[j])
    heat = 2*h**2*(1-k)*omega*mp.diff(lambda w:link(z,w),omega)
    assert abs(heat/value) > mp.mpf('1e-4')
    error = abs((kinetic-k*(k-1)*potential*value-heat)/value)
    assert error < mp.mpf('1e-47')
    print('rank 3->2, k=%s: |elliptic link residual/K|=%s' % (k,mp.nstr(error,5)))


def integrated_two_body(k):
    """Differentiate the interlacing integral itself by Gauss-Jacobi quadrature."""
    mp.mp.dps = 50
    k = mp.mpf(k)
    m = k-1
    h, w, x, s = map(mp.mpf, ('.73', '.075', '1.3', '1.8'))
    nodes, weights = mp.gauss_quadrature(32, 'jacobi', m, m)

    def theta_factor(u, omega):
        q = mp.sqrt(omega)
        return mp.re(mp.jtheta(1, 1j*h*u/2, q) /
                     ((1j*h/2)*mp.jtheta(1, 0, q, 1)))

    def wave(gap, omega):
        result = mp.mpf(0)
        for y, weight in zip(nodes, weights):
            u, v = gap*(1+y)/2, gap*(1-y)/2
            result += (weight * mp.exp(s*gap*y/2)
                       * ((theta_factor(u, omega)/u)*(theta_factor(v, omega)/v))**m)
        return gap/2 * ((gap**2/4)/theta_factor(gap, omega))**m * result

    value = wave(x,w)
    shifted_wp = -mp.diff(lambda u: mp.log(theta_factor(u,w)), x, 2)
    fixed = -mp.diff(lambda u: wave(u,w),x,2) + k*m*shifted_wp*value
    heat = -m*h**2*w*mp.diff(lambda omega: wave(x,omega),w)
    error = abs((fixed + heat)/value + s**2/4)
    assert error < mp.mpf('1e-38') and abs(heat/value) > mp.mpf('1e-5')
    print('integrated two-body wave, k=%s: heat residual=%s; modulus term/wave=%s'
          % (k,mp.nstr(error,5),mp.nstr(heat/value,6)))


def alternant(columns):
    size=len(columns)
    return sum((-1)**sum(p[i]>p[j] for i in range(size) for j in range(i+1,size))
               *prod(columns[j][p[j]] for j in range(size))
               for p in permutations(range(size)))


def free_test(size):
    # h=1, x_j=exp(-a_j), fixed noncolliding particles c. After multiplication
    # by the spectral Vandermonde the centered-normalized wave is proportional
    # to the exponential determinant divided by the particle Vandermonde.
    x=list(map(Fraction,(2,3,5,7)[:size]))
    c=(0,5,11,17)[:size]
    def columns(coordinates):
        return [[a**v for v in coordinates] for a in x]
    base=columns(c)
    wave=alternant(base)
    assert wave
    for r in range(1,size+1):
        differential=0
        for subset in combinations(range(size),r):
            derivatives=[[-v*t for v,t in zip(c,col)] if j in subset else col
                         for j,col in enumerate(base)]
            differential+=alternant(derivatives)
        eig=sum(prod(-c[i] for i in S) for S in combinations(range(size),r))
        assert differential==eig*wave
    # Undoing the particle Vandermonde in the shifted wave cancels the raw
    # C(z) Vandermonde ratio exactly at k=1. Extract each signed Laurent mode
    # at each winding <=2; this also tests the zero mode before normalization.
    lhs,rhs={},{}
    for shift in product(range(-1,3), repeat=size):
        degree=sum(n*(n-1)//2 for n in shift)
        if degree>2:continue
        key=degree,sum(shift)
        term=alternant(columns([v+n for v,n in zip(c,shift)]))
        lhs[key]=lhs.get(key,0)+term
        energy=prod(a**n for a,n in zip(x,shift))
        rhs[key]=rhs.get(key,0)+wave*energy
    assert lhs==rhs
    print('rank %d, k=1: all free differential modes and elliptic degrees 0,1,2 passed' % size)


if __name__=='__main__':
    for k in ('.7','1.6'):
        integrated_two_body(k)
        elliptic_link_test(k,'.73','.075',('1.7','.8','-.4'),('1.2','.1'))
    for r in (2,3,4): free_test(r)
