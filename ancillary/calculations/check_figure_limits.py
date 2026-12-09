"""Run with Python 3. Numerical checks for Figures 1 and 2, at regular two-body points.

The spin tests compare scalar equations, characteristic pencils and the indicated
root coordinates. They do not assert that the microscopic state spaces or flags agree.
Only the standard library is needed. All additive theta arguments have period one.
"""

import cmath
import json
from collections import defaultdict
from math import pi, prod

exp, log, sin, cos, sqrt = cmath.exp, cmath.log, cmath.sin, cmath.cos, cmath.sqrt
turn = 2j * pi
modes = range(-12, 13)
errors = defaultdict(float)


def check(key, computed, expected):
    error = abs(computed - expected) / max(1, abs(expected))
    errors[key] = max(errors[key], error)
    if not error < 3e-7:
        raise AssertionError(f"{key}: got {computed}, expected {expected}, error {error:.3g}")


def limit(f, h=0.001):
    """Extrapolate a removable singularity without evaluating at zero."""
    coarse = (f(h) + f(-h)) / 2
    fine = (f(h / 2) + f(-h / 2)) / 2
    return (4 * fine - coarse) / 3


def tri(n):
    return n * (n - 1) // 2


def theta(v, nome):
    # Triple product, including the scalar which gives the Fourier normalization.
    return (1 - v) * prod((1 - nome**j) * (1 - v * nome**j) * (1 - nome**j / v)
                          for j in range(1, 22))


def odd(x, p, derivative=0):
    # theta_1 and its derivatives, divided by 2*p^(1/4); regular even at p=0.
    return sum((-1)**j * p**(j * (j + 1)) * ((2*j + 1)*pi)**derivative
               * sin((2*j + 1)*pi*x + derivative*pi/2) for j in range(9))


def zeta(x, p):
    return odd(x, p, 1) / odd(x, p)


def wp(x, p):
    # Independent Weierstrass lattice sum, summing each horizontal row first.
    tau = log(p) / (pi * 1j)
    base = 1 / sin(pi*x)**2 - 1/3
    tail = sum(1 / sin(pi*(x + j*tau))**2 - 1 / sin(pi*j*tau)**2
               for j in modes if j)
    return pi*pi*(base + tail)


def dell(r, X, t, y, p, w):
    return sum(w**(tri(m) + tri(r-m)) * y[0]**m * y[1]**(r-m)
               * theta(t**(2*m-r)*X, p*p) for m in modes)


def dual_rs(r, X, t, y, w):
    def product_mode(a, b):
        return sum(w**(tri(m) + tri(r-m)) * a**m * b**(r-m) for m in modes)
    return product_mode(*y) - X * product_mode(t*y[0], y[1]/t)


def characteristic_theta(a, b, X, Y, p, t, w):
    # The squared multiplicative argument convention of KS (3.10).
    return sum(p**((i+a)**2-a*a) * w**((j+b)**2-b*b)
               * t**(2*(i+a)*(j+b)) * complex(-X)**(i+a) * Y**(j+b)
               for i in modes for j in modes)


def dual_cm(r, d, g, y, w):
    return sum(w**(tri(m) + tri(r-m)) * y[0]**m * y[1]**(r-m)
               * (1 + g*(2*m-r)/d) for m in modes)


def ers(X, t, y, p):
    return (theta(t*X, p*p)*y[0] + theta(X/t, p*p)*y[1]) / theta(X, p*p)


def check_odd_ers(x, eta, p):
    """Check each printed weight against the ordered multiplicative current."""
    X = exp(turn*x)
    for sign in (1, -1):
        shift = sign*eta
        phase = exp(turn*shift/2)
        weight = phase*odd(x+shift, p)/odd(x, p)
        check("eRS odd Jacobi weights", weight, theta(X*exp(turn*shift), p*p)/theta(X, p*p))
        nodal_weight = phase*odd(x+shift, 0)/odd(x, 0)
        check("eRS nodal sine weights", nodal_weight, (1-X*exp(turn*shift))/(1-X))


def trs(s, q, y):
    return ((s/q-1)*y[0] + (s-1/q)*y[1])/(s-1), prod(y)/q


def rrs(delta, h, y):
    return sum(y) - h*(y[1]-y[0])/delta, prod(y)


def tcm(s, epsilon, y):
    return sum(y)-epsilon, prod(y) + epsilon*(y[0]-s*y[1])/(s-1)


def rcm(delta, h, y):
    return sum(y), prod(y) + h*(y[1]-y[0])/delta


def polynomial(coefficients, u):
    trace, determinant = coefficients
    return u*u-trace*u+determinant


def quadratic_energy(coefficients):
    trace, determinant = coefficients
    return trace**2 / 2 - determinant


def momentum_theta(beta, ratio, w, derivative=False):
    total = 0
    for index in modes:
        ell = index + beta
        term = w**(ell*ell-beta*beta) * ratio**ell
        total += ell*term if derivative else term
    return total


def relative_particle(X, t, y, p, w, d, g):
    # Compare the reciprocal relative-coordinate plate to the ordered
    # current on the same logarithmic lifts, including a non-unit center.
    U, V = 1/X, y[1]/y[0]
    center = exp((log(y[0])+log(y[1]))/2)

    def surface(beta, nome):
        return characteristic_theta(.5,beta,U,V/t,nome,t,w)

    def position_node(beta, u, shift):
        return u*momentum_theta(beta,V,w) - momentum_theta(beta,V/shift**2,w)

    def additive_position(beta):
        return -d*momentum_theta(beta,V,w) + 2*g*momentum_theta(beta,V,w,derivative=True)

    apex = surface(.5,p)/surface(0,p)
    rs = position_node(.5,U,t)/position_node(0,U,t)
    cm = additive_position(.5)/additive_position(0)
    check("relative DELL: reciprocal theta", center*apex, dell(1,X,t,y,p,w)/dell(0,X,t,y,p,w))
    check("relative dual eRS: restored center", center*rs, dual_rs(1,X,t,y,w)/dual_rs(0,X,t,y,w))
    check("relative dual eCM: restored center", center*cm, dual_cm(1,d,g,y,w)/dual_cm(0,d,g,y,w))
    check("relative 1-2 theta specialization", surface(.5,0)/surface(0,0), rs)

    def approach(b):
        u, shift = 1/(1+b*d), 1/(1-b*g)
        return position_node(.5,u,shift)/position_node(0,u,shift)
    check("relative 2-4 theta specialization", limit(approach), cm)


def particle(X, t, y, x):
    p, w, d, g = .07, .035, 1.3, -.26
    h, delta = -g, -d
    small = 1e-11
    c1, c2 = .35, .35+delta
    def site_ratio(b):
        return (1+b*c1)/(1+b*c2)
    nodal = trs(X, 1/t, (y[0], y[1]/t))
    R = y[0]/y[1]
    def ks(b):
        return characteristic_theta(.5, b, X, t*R, p, t, w)
    check("DELL theta ratio", sqrt(prod(y))*ks(.5)/ks(0),
          dell(1,X,t,y,p,w)/dell(0,X,t,y,p,w))
    closed = y[1]*(theta(-R,w*w) - X/t*theta(-t*t*R,w*w))
    closed /= theta(-w*R,w*w) - X*theta(-w*t*t*R,w*w)
    check("dual eRS theta ratio", closed, dual_rs(1,X,t,y,w)/dual_rs(0,X,t,y,w))
    def half_mode(beta):
        return momentum_theta(beta,R,w) - X*momentum_theta(beta,t*t*R,w)
    check("dual eRS half-characteristics", sqrt(prod(y))*half_mode(.5)/half_mode(0), closed)
    def differentiated_mode(beta):
        return d*momentum_theta(beta,R,w) + 2*g*momentum_theta(beta,R,w,derivative=True)
    check("dual eCM differentiated theta", sqrt(prod(y))*differentiated_mode(.5)/differentiated_mode(0),
          dual_cm(1,d,g,y,w)/dual_cm(0,d,g,y,w))
    check("DELL degree-two mode", dell(2,X,t,y,p,w)/dell(0,X,t,y,p,w), prod(y))
    symmetric_ers = y[0]*theta(t*X,p*p)/theta(X,p*p) + y[1]/t*theta(t/X,p*p)/theta(1/X,p*p)
    check("eRS two ordered momenta", symmetric_ers, ers(X,t,y,p))

    # Direct multiplication of the rank-two matrix in Zoo (3.46).
    L11, L12 = y[0]*(1+h/delta), -y[0]*h/delta
    L21, L22 = y[1]*h/delta, y[1]*(1-h/delta)
    rrs_coefficients = rrs(delta,h,y)
    check("Zoo rRS diagonal", L11+L22, rrs_coefficients[0])
    check("Zoo rRS determinant", L11*L22-L12*L21, rrs_coefficients[1])
    for r in range(3):
        dual = dual_rs(r, X, t, y, w)
        check("1-2", dell(r, X, t, y, small, w), dual)
        check("2-4", limit(lambda b: dual_rs(r, site_ratio(b), 1/(1-b*g), y, w)/(1-site_ratio(b))),
              dual_cm(r, d, g, y, w))
    for r in (1, 2):
        check("1-3", dell(r, X, t, y, p, small)/dell(0, X, t, y, p, small),
              (ers(X, t, y, p), prod(y))[r-1])
        check("2-5", dual_rs(r, X, t, y, small)/dual_rs(0, X, t, y, small), nodal[r-1])
        check("3-5", (ers(X, t, y, small), prod(y))[r-1], nodal[r-1])
        check("4-7", dual_cm(r, d, g, y, small)/dual_cm(0, d, g, y, small),
              rrs(delta, h, y)[r-1])
        check("5-7", limit(lambda b: trs(site_ratio(b), 1+b*h, y)[r-1]), rrs(delta, h, y)[r-1])
        check("8-9", limit(lambda b: tcm(site_ratio(b), b*h, y)[r-1]), rcm(delta, h, y)[r-1])

    nu, momentum, center, epsilon = .23, .64, -.28, .37
    kappa = 1j*nu
    ratio = exp(turn*x)
    total = 2*center
    velocities = (center+momentum, center-momentum)
    def kinetic_coefficient(a, quadratic=False):
        t = 1/(1-a*turn*kappa)
        eta = log(t)/turn
        shift = eta*(zeta(x, p) + pi*1j)
        momenta = (exp(a*velocities[0]-shift), exp(a*velocities[1]+shift))
        first = ers(ratio, t, momenta, p)
        if quadratic:
            return (quadratic_energy((first,prod(momenta)))-1-a*total)/(2*a*a)
        return (first-2-a*total)/a**2
    constant = odd(0, p, 3)/(3*odd(0, p, 1))
    kinetic = sum(v*v for v in velocities)/2
    check("3-6", limit(kinetic_coefficient) + nu**2*constant, kinetic + nu**2*wp(x, p))
    check("3-6 quadratic observable", limit(lambda a: kinetic_coefficient(a,quadratic=True))
          + nu**2*constant, kinetic + nu**2*wp(x,p))
    B1 = velocities[0] - pi*1j*kappa - kappa*zeta(x, 0)
    B2 = velocities[1] - pi*1j*kappa + kappa*zeta(x, 0)
    trace, determinant = tcm(ratio, -turn*kappa, (B1, B2))
    check("6-8", trace, total)
    check("6-8", determinant, total**2/2-kinetic-nu**2*wp(x, small)-pi**2*nu**2/3)
    nodal_energy = kinetic - (-turn*kappa)**2 * ratio/(ratio-1)**2
    check("6-8 energy", quadratic_energy((trace,determinant)), nodal_energy)
    check("6-8 scalar shift", kinetic+nu**2*(wp(x,small)+pi*pi/3), nodal_energy)

    # Hold the additive particle momenta fixed, undoing the shifts to obtain
    # the oper-component parameters for each characteristic polynomial.
    v1, v2 = velocities
    B8 = (v1+epsilon*X/(X-1), v2-epsilon/(X-1))
    B9 = (v1-h/delta, v2+h/delta)
    target8 = kinetic-epsilon**2*X/(X-1)**2
    target9 = kinetic-h*h/delta**2
    check("8 physical kinetic and potential", quadratic_energy(tcm(X,epsilon,B8)), target8)
    check("9 physical kinetic and potential", quadratic_energy(rcm(delta,h,B9)), target9)

    def centered_power(coefficients, a):
        trace, determinant = coefficients
        return ((trace-2)**2/2 - (1-trace+determinant))/a**2

    def additive_energy(a, source):
        affine = B8 if source == 5 else B9
        momenta = tuple(1+a*b for b in affine)
        coefficients = trs(X,1+a*epsilon,momenta) if source == 5 else rrs(delta,a*h,momenta)
        return centered_power(coefficients,a)

    check("5-8 physical energy", limit(lambda a: additive_energy(a,5)), target8)
    check("7-9 physical energy", limit(lambda a: additive_energy(a,7)), target9)
    check("8-9 physical energy", limit(lambda b: kinetic-(b*h)**2*site_ratio(b)/(site_ratio(b)-1)**2),
          target9)

    for u in (.37, 1.22):
        def rescaled(a, which):
            lifted = tuple(1+a*v for v in y)
            coeffs = trs(X, 1+a*epsilon, lifted) if which == 5 else rrs(delta, a*h, lifted)
            return polynomial(coeffs, 1+a*u)/a**2
        check("5-8", limit(lambda a: rescaled(a, 5)), polynomial(tcm(X, epsilon, y), u))
        check("7-9", limit(lambda a: rescaled(a, 7)), polynomial(rcm(delta, h, y), u))
        def full_chart(a, b):
            lifted = tuple(1+a*v for v in y)
            coeffs = trs(site_ratio(b), 1+a*b*h, lifted)
            return polynomial(coeffs, 1+a*u)/a**2
        # Two non-axis approaches check the same finite coefficient.
        for slope in (.77, -1.09):
            check("lower affine square", limit(lambda a: full_chart(a, slope*a), h=.01),
                  polynomial(rcm(delta,h,y), u))


def roots(A, B, C):
    radical = sqrt(B*B-4*A*C)
    return ((-B+radical)/(2*A), (-B-radical)/(2*A))


def newton(f, v):
    for _ in range(25):
        derivative = (f(v+1e-6)-f(v-1e-6))/2e-6
        step = f(v)/derivative
        v -= step
        if abs(step) < 1e-13:
            return v
    raise ValueError("Wedge zero did not converge")


def surface_sites(xi, y, t, w):
    # Follow the two independent simple zeros of the nodal quadratic to finite w.
    def wedge(v, nome):
        return (xi[1]*theta(y[0]*v, nome)*theta(y[1]*t*v, nome)
                -xi[0]*theta(y[0]*t*v, nome)*theta(y[1]*v, nome))
    A = (xi[1]-xi[0])*t*prod(y)
    B = xi[0]*(t*y[0]+y[1])-xi[1]*(y[0]+t*y[1])
    starts = roots(A, B, xi[1]-xi[0])
    sites = [1/newton(lambda v: wedge(v, w), start) for start in starts]
    check("1-2 Abel product", prod(sites), t*prod(y))
    s = log(y[1])/turn
    gamma = -log(t)/turn
    site_ratio = prod(odd(s-log(u)/turn-gamma, sqrt(w))/odd(s-log(u)/turn, sqrt(w)) for u in sites)
    check("1-2 surface twist ratio", site_ratio, xi[0]/xi[1])


def surface_pencil(q1, eta, y, v, p):
    # The two surface columns in the momentum-nome boundary. This checks the
    # characteristic pencil prior to Abel reconstruction of the marked divisor.
    z = .23+.13j
    def column(q, alpha, momentum, w):
        def basis(arg):
            return sum(p**(2*(k+alpha)**2)*exp(turn*(k+alpha)*(arg+1)) for k in modes)
        return sum((-v*momentum)**n*w**tri(n)*basis(z-2*q-2*n*eta) for n in range(-3, 5))
    matrix = [[column(q, alpha, momentum, 1e-12) for q, momentum in zip((q1, -q1), y)]
              for alpha in (0, -.5)]
    surface_det = matrix[0][0]*matrix[1][1]-matrix[0][1]*matrix[1][0]
    # det Xi is obtained directly at zero tilt of the second row argument.
    def xi(q, alpha):
        return sum(p**(2*(k+alpha)**2)*exp(turn*(k+alpha)*(z-2*q+1)) for k in modes)
    det_xi = xi(q1, 0)*xi(-q1, -.5)-xi(q1, -.5)*xi(-q1, 0)
    H = (y[0]*odd(2*q1+eta,p)+y[1]*odd(2*q1-eta,p))/odd(2*q1,p)
    expected = 1-v*odd(z-eta,p)*H/odd(z,p)+v*v*prod(y)*odd(z-2*eta,p)/odd(z,p)
    check("1-3 spectral pencil", surface_det/det_xi, expected)


def spin(x, sites, p):
    def xyz(gamma, nome):
        return prod(odd(x-a-gamma, nome)/odd(x-a, nome) for a in sites)
    c = -.5*sum(zeta(x-a,p) for a in sites)
    check("2-4", limit(lambda g: log(xyz(g,p))/g), 2*c)
    gamma, small = .067, 1e-10
    S, q = exp(turn*x), exp(turn*gamma)
    A = [exp(turn*v) for v in sites]
    k = prod((1-S/a)/(1-S/(q*a)) for a in A)/q
    check("2-5", 1/xyz(gamma,small), k)
    delta = -sum(zeta(x-a,small) for a in sites)/turn
    check("4-7", (delta-1)/S + sum(1/(S-a) for a in A), 0)

    other = -.28+.06j
    ends = (.11, .63)
    def Q(v):
        return odd(v-x,p)*odd(v-other,p)
    # Use the reflected evaluation and site frame of the spin plate.
    def exponent(eta):
        rhs = prod(odd(x-u,p)*odd(x-eta-v,p)/(odd(x+eta-u,p)*odd(x-v,p))
                   for u,v in zip(ends,sites))
        return log(-rhs*Q(x+eta)/Q(x-eta))/eta
    source = sum(zeta(x-a,p) for a in (*ends,*sites))
    check("3-6 source and twist", limit(exponent), 2*zeta(x-other,p)-source)


def spin_nodal(X, t, Y):
    q = 1/t
    A = lambda u: polynomial(trs(X,q,Y),u)
    check("3-5 reconstructed root", A(Y[0])/A(Y[0]/q), q*X)
    d = .29
    C = (sum(Y), prod(Y)+d*d*X/(X-1)**2)
    s_plus = Y[0]+d*X/(X-1)
    s_minus = Y[0]-d*X/(X-1)
    reflected_C = (-C[0], C[1])
    for u in (.41, -.22+.13j):
        check("ordinary reflected sites", polynomial(reflected_C, -u), polynomial(C, u))
    check("ordinary reflected root", polynomial(reflected_C,-s_minus) /
          polynomial(reflected_C,-s_minus-d), X)
    original = trs(X,q,Y)
    reversed_chart = trs(1/X,q,Y[::-1])
    for a, b in zip(original, reversed_chart):
        check("top Weyl permutation", a, b)
    check("top Weyl root", polynomial(reversed_chart,Y[1]) /
          polynomial(reversed_chart,Y[1]/q), q/X)
    for s, step in [(s_plus,d),(s_minus,-d)]:
        check("6-8 reconstructed root", polynomial(C,s)/polynomial(C,s-step), X)


def spin_lower(u, sites, is_root=False):
    h, c1, c2 = .91, .39, -.31
    Delta = c2-c1
    def xxz(a,b):
        # Log of LHS/RHS of the XXZ equation in the resolved chart.
        left = prod((u-v)/(u-v-b*h*(1+a*v)) for v in sites)
        right = (1+b*c1)/((1+b*c2)*(1+a*b*h))
        return log(left/right)
    rational = sum(1/(u-v) for v in sites) + Delta/h
    if is_root:
        check("9 both rational branches", rational, 0)
    def trig(a):
        return (1+a*u)*sum(1/(u-v) for v in sites) - a + Delta/h
    def xxx(b):
        return log(prod((u-v)/(u-v-b*h) for v in sites)*(1+b*c2)/(1+b*c1))
    check("5-7", limit(lambda b: xxz(.42,b)/(b*h)), trig(.42))
    check("5-8", limit(lambda a: xxz(a,.16)), xxx(.16))
    check("7-9", limit(trig), rational)
    check("8-9", limit(lambda b: xxx(b)/(b*h)), rational)


if __name__ == "__main__":
    for x, eta, p in [(.31+.12j, .09-.04j, .08+.02j), (.42-.07j, -.13+.03j, .11)]:
        check_odd_ers(x, eta, p)
    for ratio, t, y, x in [(1.42,1.28,(.55,.84),.32+.09j),(2.31,1.09,(1.71,.51),.42-.07j)]:
        particle(ratio,t,y,x)
        relative_particle(ratio,t,y,.07,.035,1.3,-.26)
    relative_particle(1.4-.3j,1.17+.09j,(.71+.12j,1.8-.15j),.08+.006j,.04-.002j,1.2,-.23)
    report = {"particle": dict(errors)}
    assert {"1-2","1-3","2-4","2-5","3-5","3-6","4-7","5-7","5-8","6-8","7-9","8-9"} <= errors.keys()
    errors.clear()
    for x in (.32+.09j,.42-.07j):
        spin(x,(-.13,.51),.058)
        spin_lower(x,(-.47,.73))
        surface_pencil(.105,.043,(.77,1/.77),x,.06)
    sites = (-.47, .73)
    D = (-.31-.39)/.91
    for u in roots(D, 2-D*sum(sites), D*prod(sites)-sum(sites)):
        spin_lower(u, sites, is_root=True)
    for xi,y,t,w in [((1.4,1/1.4),(.72,1/.72),1.17,.008),((1.15,1/1.15),(.87,1/.87),1.22,.014)]:
        surface_sites(xi,y,t,w)
        spin_nodal(xi[0]/xi[1],t,y)
    report["Bethe"] = dict(errors)
    print(json.dumps(report, sort_keys=True, indent=2))
