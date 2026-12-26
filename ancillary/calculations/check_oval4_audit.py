"""Independent checks for the electric connection in §4 and the nodal Baxter equation in Appendix D.

Run with Python 3, mpmath and SymPy. The connection test is numerical.
The polynomial calculation is exact and conditional on the stated normalization.
"""
from math import comb
from mpmath import mp
import sympy as sp


def baxter():
    a, c, w, u, x = sp.symbols("a c w u x")
    # x = exp(az), a = pi*i. Keep them independent for this identity.
    def P(y):
        return y*y-c*c
    B0 = -(x+1/x)*(P(w)-3*a*a)+2*a*u*(x-1/x)
    cleared = x*P(w+a)*(w-u-2*a)+B0*(w-u)+P(w-a)*(w-u+2*a)/x
    assert sp.expand(cleared-2*a*(P(u-a)/x-x*P(u+a))) == 0
    def residue(sign):
        return (c+sign*a-u)/(2*c*P(c+sign*2*a))
    quotient = -(c+a-u)*(c-a)/((c-a-u)*(c+a))
    assert sp.cancel(residue(1)/residue(-1)-quotient) == 0
    print("Baxter polynomial residual and the two-pole residue ratio: exact")


def electric(n):
    # Derivatives with respect to the period-one argument.
    q = mp.exp(-mp.pi*mp.mpf('1.17'))
    terms = [(mp.pi*(2*j+1), 2*(-1)**j*q**((j+mp.mpf('0.5'))**2)) for j in range(10)]
    def jets(x, d):
        a = [mp.mpf(0)]*(d+1)
        for freq, coeff in terms:
            sine, cosine = mp.sin(freq*x), mp.cos(freq*x)
            for k in range(d+1):
                a[k] += coeff*sine
                sine, cosine = cosine, -sine
                coeff *= freq
        return a
    def rho(x):
        a, b = jets(x, 1)
        return b/a

    t = [mp.mpf(i+1)/(n+1) for i in range(n)]
    c = [mp.mpf(140)*(i+1) for i in range(n)]
    def rows(x, k):
        theta = [jets(x-t[i], k-1) for i in range(k)]
        return mp.matrix([[sum(comb(j,r)*c[i]**(j-r)*theta[i][r]
                               for r in range(j+1))/mp.mpf(140)**j
                           for i in range(k)] for j in range(k)])
    def zeros(k):
        def det(x):
            return mp.det(rows(x,k))
        result = []
        for i in range(k):
            guess = t[i]-sum(1/(c[i]-c[l]) for l in range(k) if l!=i)
            result.append(mp.findroot(det,(guess,guess+mp.mpf('0.00002'))))
        return result

    z, y = zeros(n), zeros(n-1)
    assert abs(sum(z)-sum(t)) < mp.mpf('1e-50')
    # Compute K by differentiating each matrix entry, with exp(c_j u)
    # canceled on the right of both matrices. No Wronskian momentum is used.
    probe = mp.mpf('0.071')
    psi, dpsi = mp.matrix(n), mp.matrix(n)
    for i in range(n):
        M = rows(z[i],n)
        for j in range(n):
            M[n-1,j] = int(i==j)
        b = mp.lu_solve(M,mp.eye(n)[:,n-1])
        for j in range(n):
            arg = z[i]+probe-t[j]
            psi[i,j] = b[j]*jets(arg,0)[0]/jets(probe,0)[0]
            dpsi[i,j] = psi[i,j]*(c[j]+rho(arg)-rho(probe))
    K = dpsi*psi**(-1)
    expected = [c[-1]-sum(rho(z[i]-v) for v in y)
                +sum(rho(z[i]-v) for j,v in enumerate(z) if i!=j) for i in range(n)]
    error = max(abs(K[i,i]-expected[i]) for i in range(n))
    print("rank %d: max electric diagonal error %s" % (n, mp.nstr(error,4)))
    assert error < mp.mpf('1e-42')


if __name__ == "__main__":
    baxter()
    mp.dps = 75
    for n in range(2,7):
        electric(n)
