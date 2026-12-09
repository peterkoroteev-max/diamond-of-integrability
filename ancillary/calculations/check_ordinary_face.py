"""Independent theta, Cauchy, difference-quotient and finite-line checks."""
from itertools import combinations
import json
import mpmath as mp

mp.mp.dps = 63
pi, I = mp.pi, mp.j
nu = mp.mpf('.19')
u = mp.mpc('.183', '.17')
a = mp.mpc('.72', '.36')
eps = mp.mpf('1e-10')
results = []


def theta(x, q, derivative=False):
    terms = []
    for k in range(13):
        w = (2*k + 1)*pi
        trig = w*mp.cos(w*x) if derivative else mp.sin(w*x)
        terms.append((-1)**k * q**(k*(k+1)//2) * trig)
    return sum(terms)


def zeta(x, q):
    return theta(x, q, True) / theta(x, q)


def phi(v, w, q):
    return theta(0, q, True)*theta(v+w, q)/(theta(v, q)*theta(w, q))


def pref(j, z, eta, q):
    return mp.fprod(theta(z[j]-x+eta, q)/theta(z[j]-x, q)
                    for k, x in enumerate(z) if j != k)


def rs(z, y, eta, w, q):
    units = [pref(j, z, eta, q)*v for j, v in enumerate(y)]
    return mp.matrix([
        [theta(-eta,q)/theta(0,q,True)*phi(x-zz-eta,w,q)*units[j]
         for j,zz in enumerate(z)] for x in z])


def cm(z, p, w, q):
    return mp.matrix([[p[i] if i == j else nu*phi(x-zz, w, q)
                       for j,zz in enumerate(z)] for i,x in enumerate(z)])


def record(name, n, value, tol):
    value = abs(value)
    results.append(dict(test=name, N=n, residual=float(value), tolerance=float(tol)))
    if not value < tol:
        raise ArithmeticError(results[-1])


def difference_norm(x):
    return max(map(abs, x))


def run_pencils(n):
    z = [mp.mpc(x) for x in ['.06','.25','.51','.79'][:n]]
    p = [mp.mpf(x) for x in ['.48','-.16','.24','-.62'][:n]]
    y = [mp.exp(v) for v in p]
    eye = mp.eye(n)
    eta = mp.mpf('.047')
    q = mp.mpf('.011')
    total = 0
    for k in range(n+1):
        weight = 0
        for subset in combinations(range(n), k):
            term = mp.fprod(y[i] for i in subset)
            for i in subset:
                for j in set(range(n)) - set(subset):
                    term *= theta(z[i]-z[j]+eta,q)/theta(z[i]-z[j],q)
            weight += term
        total += (-1)**k * a**(n-k)*theta(u-k*eta,q)/theta(u,q)*weight
    record('elliptic Cauchy subset sum', n, mp.det(a*eye-rs(z,y,eta,u,q))-total, 1e-45)
    U, t = mp.exp(2*pi*I*u), mp.exp(2*pi*I*eta)
    endpoint = mp.matrix([[-mp.sin(pi*eta)*(mp.cot(pi*(x-zz-eta))-I)
                            *pref(j,z,eta,0)*y[j] for j,zz in enumerate(z)] for x in z])
    nodal_polynomial = (mp.det(a*eye-endpoint)-U*t**(-n)*mp.det(t*a*eye-endpoint))/(1-U)
    record('nodal RS endpoint interpolation', n,
           mp.det(a*eye-rs(z,y,eta,u,0))-nodal_polynomial, 1e-45)
    X = [mp.exp(2*pi*I*x) for x in z]
    c = 2*pi*I*nu
    s = c*U/(U-1)
    end = mp.matrix([[p[i] if i==j else c/(X[i]/X[j]-1) for j in range(n)]
                     for i in range(n)])
    predicted = (mp.det(a*eye-end)-U*mp.det((a-c)*eye-end))/(1-U)
    # Independently build the canonical Zoo pencils in interpolation coordinates.
    weights = [mp.fprod(x-xx for j,xx in enumerate(X) if j!=i) for i,x in enumerate(X)]
    W = mp.diag(weights)
    def cardinal(j,x):
        return mp.fprod(x-X[k] for k in range(n) if k!=j)/weights[j]
    rs_lower=mp.matrix([[mp.exp(2*pi*I*eta*(1-mp.mpf(n)/2))*y[i]*cardinal(j,t*x)
                         for j in range(n)] for i,x in enumerate(X)])
    record('RS endpoint gauge to oval 5',n,difference_norm(endpoint-W*rs_lower.T*W**-1),1e-45)
    momentum=[p[i]+c*x*sum(1/(x-xx) for j,xx in enumerate(X) if i!=j) for i,x in enumerate(X)]
    cm_lower=mp.matrix([[int(i==j)*momentum[i]-c*x*mp.diff(lambda y:cardinal(j,y),x)
                         for j in range(n)] for i,x in enumerate(X)])
    record('CM endpoint gauge to oval 8',n,difference_norm(end-(W**-1*cm_lower*W).T),1e-45)
    record('nodal CM rank-one interpolation', n,
           mp.det((a-s)*eye-cm(z,p,u,0))-predicted, 1e-45)
    for nome in [q, mp.mpf(0)]:
        A = cm(z,p,u,nome)
        spectral_shift = nu*zeta(u,nome)
        site = [sum(zeta(x-zz,nome) for j,zz in enumerate(z) if j!=i) for i,x in enumerate(z)]
        def positive(e):
            momenta = [mp.exp(e*(v-nu*v0)) for v,v0 in zip(p,site)]
            return rs(z,momenta,nu*e,-u,nome)
        plus,minus = positive(eps),positive(-eps)
        label = 'elliptic' if nome else 'trigonometric'
        record(label+' matrix derivative', n,
               difference_norm((plus-minus)/(2*eps)-A.T-spectral_shift*eye),1e-16)
        def normalized(e, m):
            return mp.det(((1+e*(a+spectral_shift))*eye-m)/e)
        record(label+' normalized pencil', n,
               (normalized(eps,plus)+normalized(-eps,minus))/2-mp.det(a*eye-A),1e-15)


def run_projector():
    z = [mp.mpf('.11'),mp.mpf('.36')]
    t = [mp.mpf('.14'),mp.mpf('.62')]
    h = [mp.mpf('1.35'),mp.mpf('-.41')]
    v = z[0]-z[1]
    def transported(q,e):
        if not e:
            return mp.matrix([[h[i] if i==j else nu*phi(v,t[i]-t[1-i],q)
                               for j in range(2)] for i in range(2)])
        crossing = mp.matrix(2)
        for i in range(2):
            d=t[i]-t[1-i]
            crossing[i,i]=phi(-d,nu*e,q)/phi(v,nu*e,q)
            crossing[i,1-i]=-phi(-d,-v,q)/phi(v,nu*e,q)
        twist=mp.diag([mp.exp(e*(h[i]+nu*zeta(t[i]-t[1-i],q))) for i in range(2)])
        return (mp.exp(e*nu*zeta(v,q))*crossing*twist-mp.eye(2))/e
    def projector(m):
        trace=m[0,0]+m[1,1]
        gap=mp.sqrt(trace**2-4*mp.det(m))
        return (m-(trace-gap)/2*mp.eye(2))/gap
    corner=projector(transported(0,0))
    for nome,step,label in [(eps,0,'nome axis'),(0,eps,'step axis'),(eps,eps,'interior')]:
        m=transported(nome,step)
        line=projector(m)
        record('finite projector '+label,2,difference_norm(line-corner),1e-8)
        record('finite invariant line '+label,2,difference_norm((mp.eye(2)-line)*m*line),1e-45)


if __name__ == '__main__':
    for rank in (2,3,4):
        run_pencils(rank)
    run_projector()
    print(json.dumps(results, indent=2))
