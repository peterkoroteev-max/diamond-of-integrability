"""Local tests of the N=3 marked separation map, with particle 1 omitted.

Run with Python 3 and mpmath (tested with 1.3.0). All coordinates in the code
are multiplicative. X=x2/x1, Y=x3/x1, Z_i=exp(2*pi*i*z_i), u=lambda_1*P2.
Theta sums are truncated. These numerical tests do not establish convergence
or existence of a global transform. No network calls or data files are used.
"""
import mpmath as mp
from functools import lru_cache
from itertools import product

mp.mp.dps = 56
m = mp.mpf
band = range(-6, 8)


def e(n):
    return n*(n-1)//2


def theta(x, p):
    # Jacobi triple product up to a factor depending on p only.
    if not p:
        return 1-x
    return mp.fsum((-x)**n * p**e(n) for n in band)


def G(S3, u, p, omega, t):
    # S3 = S^3. Strip S^(j-3/2) from the theta column at each j.
    return [mp.fsum((-1)**k * p**(j*k+3*e(k)) * S3**k *
                    theta(u * t**(j+3*k-m('1.5')), omega)
                    for k in (band if p else ([0, 1] if j == 0 else [0])))
            for j in range(3)]


def columns(X, Y, P2, P3, Z, lam, p, omega, t):
    A3, B3 = X**2/(Y*Z), Y**2/(X*Z)
    a = G(A3, lam*P2, p, omega, t)
    b = G(B3, lam*P3, p, omega, t)
    # Remove one scalar from each column and the common row factor B^j.
    return [(X/Y)**j*a[j] for j in range(3)], b


def boundary(P2, P3, omega, t):
    r = t*P3/P2
    return mp.sqrt(t), theta(t*r, omega)/theta(r, omega)


def marked(X, Y, P2, P3, p, omega, t):
    R = X/Y
    def eq(u, c):
        a = G(R/(t*c), u, p, omega, t)
        b = G(1/(R**2*t*c), u*P3/P2, p, omega, t)
        return tuple(a[j]*b[2] - R**(2-j)*a[2]*b[j] for j in (1,0))
    u, c = mp.findroot(eq, boundary(P2, P3, omega, t), tol=m('1e-46'))
    return t*c*X, t**2*Y/c, u/P2, 1/(P3*u)


def residual_cols(a, b):
    return max(abs(a[i]*b[j]-a[j]*b[i]) for i,j in ((0,1),(0,2),(1,2))) / (
        max(map(abs,a))*max(map(abs,b)))


def hamiltonians(X, Y, P2, P3, p, omega, t):
    # Independent direct KS sum, with odd theta normalization.
    x, P = [m(1), X, Y], [1/(P2*P3), P2, P3]
    @lru_cache(None)
    def ratio(i,j,k):
        arg = x[i]/x[j]
        return t**(-m(k)/2)*theta(arg*t**k,p)/theta(arg,p)
    D = [m(0) for _ in range(3)]
    for n in product(band, repeat=3):
        s = sum(n)
        if not 0 <= s < 3:
            continue
        D[s] += (omega**sum(map(e,n)) * mp.fprod(P[i]**n[i] for i in range(3)) *
                 mp.fprod(ratio(i,j,n[i]-n[j]) for i,j in ((0,1),(0,2),(1,2))))
    return D[1]/D[0], D[2]/D[0]


def row(Z, lam, p, omega, t):
    # The common Z^(-1/2) factor can be dropped in each equation.
    return [mp.fsum((-lam)**(j+3*k)*omega**(j*k+3*e(k)) *
                    t**(m(j+3*k)/2)*theta(Z/t**(j+3*k),p) for k in band)
            for j in range(3)]


def symplectic_residual(x, p, omega, t):
    # Coordinates are (log X, log Y, log P2, log P3) and
    # (log Z1, log Z2, log lambda_1^-1, log lambda_2^-1).
    J = mp.matrix(4)
    h = m('1e-14')
    for j in range(4):
        def val(eps):
            xs = [v*mp.exp(eps) if i == j else v for i,v in enumerate(x)]
            return marked(*xs,p,omega,t)
        left, right = val(-h), val(h)
        for i in range(4):
            J[i,j] = (1 if i < 2 else -1)*mp.log(right[i]/left[i])/(2*h)
    form = mp.matrix([[0,0,1,0],[0,0,0,1],[-1,0,0,0],[0,-1,0,0]])
    return max(map(abs,J.T*form*J-form))


def show(x):
    return mp.nstr(x, 6)


def check(x, p, omega, t):
    Z1,Z2,l1,l2 = marked(*x,p,omega,t)
    cols = [residual_cols(*columns(*x,Z,l,p,omega,t)) for Z,l in ((Z1,l1),(Z2,l2))]
    f, g = row(Z1,l1,p,omega,t),row(Z2,l2,p,omega,t)
    H = mp.lu_solve(mp.matrix([f[1:],g[1:]]),mp.matrix([-f[0],-g[0]]))
    D = hamiltonians(*x,p,omega,t)
    err = max(abs(H[i]-D[i]) / max(1,abs(D[i])) for i in (0,1))
    symp = symplectic_residual(x,p,omega,t)
    print("p, omega, t =",*(show(v) for v in (p,omega,t)))
    print("  marked points (Z, lambda) =",*[tuple(show(v) for v in pair) for pair in ((Z1,l1),(Z2,l2))])
    print("  relative minor residuals =",*(show(v) for v in cols))
    print("  interpolation residual =",show(err))
    print("  symplectic residual =",show(symp))
    assert max(cols+[err,symp]) < m("1e-23")


def main():
    x = list(map(m, ['0.013','0.21','1.37','0.71']))
    for params in [('0.000031','0.0025','1.17'), ('0.00012','0.004','1.12')]:
        check(x,*map(m,params))
    for omega in (m(0),m('0.0025')):
        t = m('1.17')
        X,Y,P2,P3 = m('1e-31'), m('1e-5'),x[2],x[3]
        Z1,Z2,l1,l2 = marked(X,Y,P2,P3,m(0),omega,t)
        u,c = boundary(P2,P3,omega,t)
        err = max(abs(v-1) for v in (Z1/(t*c*X),Z2*c/(t**2*Y),l1*P2/u,l2*P3*u))
        print("p=0, omega =",show(omega)," R=1e-26, leading ratio error =",show(err))
        assert err < m('1e-23')


if __name__ == '__main__':
    main()
