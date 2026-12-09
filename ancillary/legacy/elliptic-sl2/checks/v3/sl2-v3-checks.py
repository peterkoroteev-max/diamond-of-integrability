"""Reproducible algebra/analytic checks for the SL(2) v3 working draft.

Python standard library only. Numerical checks are not proofs of theorems.
Run: python3 sl2-v3-checks.py
"""
import cmath
import itertools
import json
import math

TAU = 0.14 + 0.91j
GAMMA = 0.173 + 0.027j
MODES = range(-18, 19)
PI = math.pi


def theta(v, tau=TAU):
    return -1j * sum((-1) ** n * cmath.exp(
        1j * PI * tau * (n + .5) ** 2 + 2j * PI * (n + .5) * v)
        for n in MODES)


def theta_prime(v, tau=TAU):
    return -1j * sum((-1) ** n * 2j * PI * (n + .5) * cmath.exp(
        1j * PI * tau * (n + .5) ** 2 + 2j * PI * (n + .5) * v)
        for n in MODES)


def theta2(v, tau=TAU):
    return sum(cmath.exp(1j * PI * tau * (n + .5) ** 2
                         + 2j * PI * (n + .5) * v) for n in MODES)


def theta4(v, tau=TAU):
    return sum((-1) ** n * cmath.exp(1j * PI * tau * n*n
                                     + 2j * PI * n * v) for n in MODES)


def logtheta(v):
    return theta_prime(v) / theta(v)


def exp2(v):
    return cmath.exp(2j * PI * v)


def phi(v, lam):
    return theta_prime(0) * theta(v + lam) / (theta(v) * theta(lam))


def rel(a, b):
    if isinstance(a, list):
        return max(rel(x, y) for row, row2 in zip(a, b) for x, y in zip(row, row2))
    return abs(a-b) / max(1, abs(a), abs(b))


def matmul(a, b):
    n = len(a)
    c = [[0j] * n for _ in range(n)]
    for i in range(n):
        for k in range(n):
            if a[i][k]:
                for j in range(n):
                    c[i][j] += a[i][k] * b[k][j]
    return c


checks = {}
v = .317 + .186j
q = exp2(GAMMA)
omega = exp2(TAU)
for m in [0, 1, -2]:
    zeta = cmath.exp(-1j * PI * GAMMA * m)
    alpha = zeta ** -1
    residues = [.31 + .08j, -.12 + .17j]
    roots = [.11 + .03j, .54 + .07j]
    s_total = 2j * PI * sum(residues)
    c0 = .17 - .07j
    beta = -zeta * c0 / GAMMA
    delta1, deltat = beta, beta * TAU - s_total
    bplus, bminus = cmath.exp(1j * PI * TAU * m), cmath.exp(-1j * PI * TAU * m)

    def h0(x):
        return sum(a * logtheta(x-t) for a, t in zip(residues, roots))

    def h(x):
        return h0(x) + beta*x

    def lower(x):
        return math.prod(cmath.exp(1j * PI * (t-x)) * theta(t-x) for t in roots)

    def rhs(x):
        return alpha * (h0(x)-h0(x+GAMMA)) + c0

    def rho(x):
        return exp2(x) ** m * lower(x) * lower(x+GAMMA) * rhs(x)

    def b1(x):
        return [[1, delta1 * exp2(x)**m], [0, 1]]

    def bt(x):
        return [[bplus, bplus * deltat * exp2(x)**m], [0, bminus]]

    adiag = [[alpha, 0], [0, zeta]]
    aj = [[alpha, c0*exp2(v)**m], [0, zeta]]
    bj = [[bplus, -bplus*s_total*exp2(v)**m], [0, bminus]]
    aj_tau = [[alpha, c0*exp2(v+TAU)**m], [0, zeta]]
    bj_gamma = [[bplus, -bplus*s_total*exp2(v+GAMMA)**m], [0, bminus]]
    p0 = exp2(v)**m * lower(v) * h(v)
    p1 = exp2(v+GAMMA)**m * lower(v+GAMMA) * h(v+GAMMA)
    checks[f'resonance_difference_m{m}'] = rel(alpha*(h(v)-h(v+GAMMA)), rhs(v))
    checks[f'affine_period_1_m{m}'] = rel(h(v+1)-h(v), delta1)
    checks[f'affine_period_tau_m{m}'] = rel(h(v+TAU)-h(v), deltat)
    checks[f'QQ_wedge_m{m}'] = rel(alpha*p0*lower(v+GAMMA)-zeta*p1*lower(v), rho(v))
    checks[f'period_cocycle_m{m}'] = rel(matmul(b1(v+TAU), bt(v)), matmul(bt(v+1), b1(v)))
    checks[f'connection_descent_m{m}'] = rel(matmul(adiag, bt(v)), matmul(bt(v+GAMMA), adiag))
    checks[f'Jordan_descent_m{m}'] = rel(matmul(aj_tau, bj), matmul(bj_gamma, aj))
    checks[f'extension_class_m{m}'] = rel(deltat-TAU*delta1, -s_total)

lam = .23 + .09j
c_factor = theta(GAMMA) * theta(v) / (theta_prime(0) * theta(v-GAMMA))
checks['FV_alpha_kernel'] = rel(c_factor*phi(GAMMA,lam),
    theta(lam+GAMMA)*theta(v)/(theta(lam)*theta(v-GAMMA)))
checks['FV_beta_kernel'] = rel(-c_factor*phi(v,lam),
    -theta(v+lam)*theta(GAMMA)/(theta(lam)*theta(v-GAMMA)))
checks['Poincare_period_v'] = rel(phi(v+TAU,lam), exp2(-lam)*phi(v,lam))
checks['Poincare_period_lambda'] = rel(phi(v,lam+TAU), exp2(-v)*phi(v,lam))
# A central finite part removes the leading pole and the odd-order error.
eps = 1e-5
checks['Kronecker_finite_part'] = rel((phi(v,eps)+phi(v,-eps))/2, logtheta(v))
reference = .211 + .063j
factor = theta(reference) / (cmath.exp(-1j*PI*reference)
    * theta(reference,2*TAU)*theta(reference-TAU,2*TAU))
checks['doubled_curve_factorization'] = rel(theta(v), factor*cmath.exp(-1j*PI*v)
    *theta(v,2*TAU)*theta(v-TAU,2*TAU))
physical_sites = [.09+.013j,.39+.047j]
cover_sites = physical_sites + [x+TAU for x in physical_sites]
dcov = math.prod(theta(v-s,2*TAU)/theta(v-s-GAMMA,2*TAU) for s in cover_sites)
dphys = math.prod(theta(v-s)/theta(v-s-GAMMA) for s in physical_sites)
checks['sigma_z_coefficient_dictionary'] = rel(dcov, cmath.exp(1j*PI*len(physical_sites)*GAMMA)*dphys)
for name,modulus in [('x',TAU/2),('y',(1+TAU)/2)]:
    def native(x):
        return theta(x/2,modulus)
    multiplication_factor=theta(reference)/(native(reference)*native(reference-1))
    checks[f'sigma_{name}_theta_factorization']=rel(theta(v),multiplication_factor*native(v)*native(v-1))
    dcover=math.prod(native(v-s)/native(v-s-GAMMA)
                    *native(v-s-1)/native(v-s-1-GAMMA) for s in physical_sites)
    checks[f'sigma_{name}_coefficient_dictionary']=rel(dcover,dphys)


def r_weights(x):
    eta = -GAMMA
    den = theta2(0)*theta4(0,2*TAU)
    a = 2*theta4(eta,2*TAU)*theta(x+eta,2*TAU)*theta4(x,2*TAU)/den
    b = 2*theta4(eta,2*TAU)*theta(x,2*TAU)*theta4(x+eta,2*TAU)/den
    c = 2*theta(eta,2*TAU)*theta4(x,2*TAU)*theta4(x+eta,2*TAU)/den
    d = 2*theta(eta,2*TAU)*theta(x+eta,2*TAU)*theta(x,2*TAU)/den
    return a,b,c,d


def transfer(x, sites, twist='z'):
    n = len(sites)
    size = 2**(n+1)
    identity = [[int(i==j) for j in range(size)] for i in range(size)]
    monodromy = identity
    for site, position in zip(sites,range(n)):
        a,b,c,d = r_weights(x-site)
        r = [[a,0,0,d],[0,b,c,0],[0,c,b,0],[d,0,0,a]]
        embedded = [[0j]*size for _ in range(size)]
        bitpos = n-1-position
        for old in range(size):
            aux = old >> n
            spin = (old >> bitpos)&1
            for au,sp in itertools.product(range(2),repeat=2):
                new = (old & ~(1<<n) & ~(1<<bitpos)) | (au<<n) | (sp<<bitpos)
                embedded[new][old] = r[2*au+sp][2*aux+spin]
        monodromy = matmul(embedded,monodromy)
    dim = 2**n
    sign=-1 if twist=='z' else 1
    return [[monodromy[i][j]+sign*monodromy[dim+i][dim+j] for j in range(dim)] for i in range(dim)]


for n,sites in [(2,physical_sites),(4,physical_sites+[.57+.021j,.78+.052j])]:
    tv=transfer(v,sites)
    tw=transfer(.271+.117j,sites)
    checks[f'XYZ_commutation_N{n}'] = rel(matmul(tv,tw),matmul(tw,tv))
    aphys=math.prod(theta(v-s-GAMMA) for s in sites)
    mult = -cmath.exp(-1j*PI*n*TAU-2j*PI*n*v+2j*PI*sum(sites)+1j*PI*n*GAMMA)
    checks[f'XYZ_period_1_N{n}'] = rel(transfer(v+1,sites),tv)
    checks[f'XYZ_period_tau_N{n}'] = rel(transfer(v+TAU,sites),[[mult*x for x in row] for row in tv])
    if n==2:
        a1,b1,c1,d1 = r_weights(v-sites[0])
        a2,b2,c2,d2 = r_weights(v-sites[1])
        aa,cc = a1*a2-b1*b2,c1*d2-d1*c2
        bb,dd = a1*b2-b1*a2,c1*c2-d1*d2
        expected = [[aa,0,0,cc],[0,bb,dd,0],[0,-dd,-bb,0],[-cc,0,0,-aa]]
        checks['XYZ_N2_block_formula'] = rel(tv,expected)

periodic=transfer(v,physical_sites,twist='I')
norm=math.prod(theta(v-s-GAMMA) for s in physical_sites)
bell_vectors={'Psi-':[0,1,-1,0],'Psi+':[0,1,1,0],
              'Phi-':[1,0,0,-1],'Phi+':[1,0,0,1]}
for (a,b),name in zip(itertools.product(range(2),repeat=2),['Psi-','Phi-','Psi+','Phi+']):
    t=(sum(physical_sites)+GAMMA+a+b*TAU)/2
    zeta=cmath.exp(GAMMA*1j*PI*b)
    epsilon=(zeta**-1*theta(t-v-GAMMA)/theta(t-v)
              +zeta*dphys*theta(t-v+GAMMA)/theta(t-v))
    vec=bell_vectors[name]
    action=[sum(periodic[i][j]*vec[j] for j in range(4))/norm for i in range(4)]
    checks[f'periodic_N2_FV_Bell_{a}{b}']=max(rel(x,epsilon*y) for x,y in zip(action,vec))

ordinary = {k:v for k,v in checks.items() if k != 'Kronecker_finite_part'}
result = {'errors': checks, 'ordinary_tolerance':1e-10,
          'finite_part_tolerance':1e-7,
          'all_pass': all(x<1e-10 for x in ordinary.values())
             and checks['Kronecker_finite_part']<1e-7,
          'scope':'algebra, kernels, and direct transfer matrices; no numerical completeness claim'}
print(json.dumps(result,indent=2))
assert result['all_pass']
