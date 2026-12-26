#!/usr/bin/env python3
"""Independent validation of the two-particle branch change, h=1.

Compare the Harish-Chandra series continued by one turn in x_2 with
two regular interlacing integrals. Use the confluent derivative at u1=u2.
"""
import mpmath as mp
mp.mp.dps = 62
t, b = mp.mpf('0.83'), mp.mpf('0.26')
center = mp.mpf('0.13')
z = mp.exp(-t)
j = mp.j

def interlace(d, k):
    # r = (1+tanh(w))/2, truncated far beyond the precision target.
    # Use ratios of sinhc rather than a difference of almost equal numbers.
    def sinhc(x):
        return mp.sinh(x)/x if x else 1
    def integrand(w):
        r = 1/(1+mp.exp(-2*w))
        s = 1/(1+mp.exp(2*w))
        return (2*(r*s)**k * mp.exp((mp.mpf('0.5')-r)*t*d)
                * (sinhc(t*r/2)*sinhc(t*s/2)/sinhc(t/2))**(k-1))
    end = 85/min(k, 1-k)
    integral = mp.quad(integrand, [-end, -12, 0, 12, end])
    return mp.exp(2*b*center)*integral/mp.beta(k, k)

def continued(d, k):
    def scaled(a):
        return (mp.exp(2*b*center+a*t/2 + 2*mp.pi*j*(center-a/2))
                *mp.gamma(1+a)/mp.gamma(k+a) * (1-z)**k
                *mp.hyp2f1(k, k-a, 1-a, z))
    return (scaled(d)-scaled(-d))/d if d else 2*mp.diff(scaled, 0)

def compare(d, k):
    q = mp.exp(-mp.pi*j*k)
    Zsum = 2*mp.exp(2*mp.pi*j*center)*mp.cos(mp.pi*d)
    a = q*Zsum/(q+1/q)*mp.gamma(k)/mp.gamma(2*k)
    c = (-2*mp.pi*j*mp.exp(2*mp.pi*j*center)*mp.gamma(2*k-1) /
         (mp.gamma(k)*mp.gamma(k+d)*mp.gamma(k-d)))
    rhs = a*t**k*interlace(d,k) + c*t**(1-k)*interlace(d,1-k)
    err = abs(continued(d,k)-rhs)
    print('k=%s d=%s error %s' % (k, d, mp.nstr(err, 5)))
    assert err < mp.mpf('1e-51')

if __name__ == '__main__':
    for k in (mp.mpf('0.37'), mp.mpf('0.63')):
        for d in (mp.mpf('0.22'), mp.mpf(0)):
            compare(d,k)
