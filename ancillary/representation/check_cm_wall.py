"""Check chamber transitions of the ordered Calogero-Moser kernel.

The source branch comes from the quadratic recurrence and Taylor continuation
of its differential equation. Only the target branch uses a hypergeometric
function. Positive and negative crossings go above and below q=1, respectively.
The cyclic tests use the affine recurrence through total degree ten.
The tests use mpmath and the Python standard library.
"""
from functools import lru_cache
from itertools import permutations

from mpmath import mp

mp.dps = 60
k = mp.mpf(7)/19
d = mp.mpc('0.613','0.124')
qend = mp.mpf(3)/2
swap = mp.matrix([[0,1],[1,0]])
errors = {}


def check(label, lhs, rhs):
    norm = lambda x: mp.norm(x, mp.inf) if isinstance(x, mp.matrix) else abs(x)
    error = norm(lhs-rhs)/max(1, norm(lhs), norm(rhs))
    assert error < mp.mpf('1.e-37'), (label, error)
    errors[label] = max(errors.get(label, 0), error)


def A(u):
    return mp.sinpi(u+k)/mp.sinpi(u)


def B(u, eps):
    return mp.exp(-eps*mp.pi*mp.j*u)*mp.sinpi(k)/mp.sinpi(u)


def connection(u, eps):
    return mp.matrix([[A(u), B(u, eps)], [B(-u, eps), A(-u)]])


def initial(u, q):
    # q=Y_2/Y_1, u=(c_1-c_2)/h. Remove the center of mass.
    # a_m = k(k-1) sum_{i<m} (m-i)a_i / (m(m-u)).
    a = mp.gamma(u)/mp.gamma(u+k)
    partial = y = a
    weighted = deriv = mp.mpc(0)
    for m in range(1, 212):
        weighted += partial
        a = k*(k-1)*weighted/(m*(m-u))
        partial += a
        term = a*q**m
        y += term
        deriv += m*term
    return q**(-u/2)*y, q**(-u/2-1)*(deriv-u*y/2)


def step(u, x, y, dy, z):
    # Taylor expansion at x. The equation is
    # q^2 (1-q)^2 y'' + q(1-q)^2 y' - (u^2(1-q)^2/4 + k(k-1)q)y = 0.
    assert abs(z-x) < mp.mpf('.4')*min(abs(x),abs(1-x))
    r, t, b = 1-x, u*u/4, k*(k-1)
    c = [x*x*r*r, 2*x*r*(1-2*x), 1-6*x*r, 4*x-2, 1]
    p = [x*r*r, r*(1-3*x), 3*x-2, 1]
    w = [-t*r*r-b*x, 2*t*r-b, -t]
    terms = [y, dy]
    for m in range(136):
        value = sum(c[j]*(m+2-j)*(m+1-j)*terms[m+2-j]
                    for j in range(1, min(m,4)+1))
        value += sum(p[j]*(m+1-j)*terms[m+1-j] for j in range(min(m,3)+1))
        value += sum(w[j]*terms[m-j] for j in range(min(m,2)+1))
        terms.append(-value/(c[0]*(m+1)*(m+2)))
    return mp.polyval(terms[::-1], z-x, derivative=True)


@lru_cache(None)
def continued(u, eps):
    x = mp.mpf(1)/2
    y, dy = initial(u,x)
    for j in range(1,9):
        z = 1-mp.expjpi(-eps*mp.mpf(j)/8)/2
        y, dy = step(u,x,y,dy,z)
        x = z
    return y, dy


@lru_cache(None)
def target(u):
    # Keeping the same labels in the opposite chamber replaces u by -u.
    q = 1/qend
    a,b,c = k,k+u,1+u
    f = mp.gamma(-u)/mp.gamma(k-u)*q**(u/2)*(1-q)**k
    H = mp.hyp2f1(a,b,c,q)
    deriv = (u/(2*q)-k/(1-q))*H+a*b/c*mp.hyp2f1(a+1,b+1,c+1,q)
    return f*H, -q*q*f*deriv


def ordered(F, u):
    # Normal symbol of the rank-two intertwiner acting on the free exponential.
    first = F(u)
    return mp.matrix([[first,mp.sqrt(qend)*F(u+1)],
                      [first,mp.sqrt(qend)*F(u-1)]]) * mp.matrix([[1,1],[1,qend]])**-1


def correction(F, u):
    # [omega] Lambda(W_2-hat) M. The averaging idempotent has equal rows.
    # (R-U_1-U_2) R T^{-1} preserves the total label.
    def averaged(x):
        return mp.matrix([[(1+k/x)/2,(1-k/x)/2]]) * ordered(F,x)
    def R(x):
        return (1+k/x)*averaged(x+1)+(1-k/x)*averaged(x-1)
    return mp.matrix([[1],[1]])*((k-1)*k/u)*(R(u+1)-R(u-1))


def frame(M,u):
    # Row sigma uses c permuted by sigma so the differential character is fixed.
    return mp.matrix([list(M(u)[0,:]),list(M(-u)[1,:])])


def rank_two():
    for eps in (1,-1):
        for n in (1,2,3):
            # After the reversal for negative n, the active ratio is q^|n|.
            # Continue in that ratio from 1/2 to 3/2 and rescale the label.
            u = d/n
            R = connection(u,eps)
            for idx in (0,1):
                source = mp.matrix([continued(u,eps)[idx],continued(-u,eps)[idx]])
                dest = mp.matrix([target(u)[idx],target(-u)[idx]])
                check("continued value and derivative",source,R*dest)
            left = lambda x: continued(x,eps)[0]
            right = lambda x: target(x)[0]
            for fun in ([ordered,correction] if n==1 else [ordered]):
                M, N = lambda x: fun(left,x), lambda x: fun(right,x)
                check(fun.__name__,M(u),A(u)*N(u)+B(u,eps)*swap*N(-u))
                check("ordered frame",frame(M,u),R*frame(N,u))
            braid = R*swap
            check("inverse path",braid*connection(u,-eps)*swap,mp.eye(2))
            t = mp.expjpi(-eps*k)
            check("quadratic relation",(braid-t*mp.eye(2))*(braid+mp.eye(2)/t),mp.zeros(2))
            check("shift periodicity",connection((d+n)/n,eps),R)
            if n>1:
                assert mp.norm(connection((d+1)/n,eps)-R,mp.inf)>mp.mpf('.01')



def gamma_lead(u):
    return mp.gamma(u)/mp.gamma(u+k)


def trigonometric(u, z, coupling=k):
    return (1-z)**coupling*mp.hyp2f1(coupling,coupling-u,1-u,z)


def bare(u, z):
    # Divide the ordered rank-two kernel by Gamma(u)/Gamma(u+k) and Y^lambda.
    f = trigonometric(u,z)
    upper = gamma_lead(u+1)/gamma_lead(u)*trigonometric(u+1,z)
    lower = z*gamma_lead(u-1)/gamma_lead(u)*trigonometric(u-1,z)
    return mp.matrix([[f,upper],[f,lower]])*mp.matrix([[1,1],[1,z]])**-1


@lru_cache(None)
def affine(u, i, j):
    # Coefficient of z_0^i z^j. Positive real roots in rank two have
    # coordinates (t,t+1) or (t+1,t), and i is the position winding.
    if i == j == 0:
        return mp.mpc(1)
    rhs = mp.mpc(0)
    for t in range(min(i,j)+1):
        for a,b in ((t,t+1),(t+1,t)):
            m = 1
            while m*a <= i and m*b <= j:
                rhs += m*affine(u,i-m*a,j-m*b)
                m += 1
    return k*(k-1)*rhs/((j-i)**2-u*(j-i)+(k-1)*i)


def cyclic():
    # Two positive variables keep the logarithmic lifts fixed and independent.
    z, z0 = mp.mpf('.113'), mp.mpf('.179')
    omega = z*z0
    Y = (mp.mpf('1.7'),mp.mpf('1.7')*z)
    labels = (d+mp.mpf('.218'),mp.mpf('.218'))
    E = mp.matrix([[1,1],[1,1]])/2
    I = mp.eye(2)
    v = mp.matrix([1,1])
    b = k-1

    def chart(u, y):
        x = u[0]-u[1]
        t = y[1]/y[0]
        t0 = omega/t
        # A symmetric truncation in the two affine degrees is rotation invariant.
        chi = mp.fsum(affine(x,i,j)*t0**i*t**j
                      for i in range(11) for j in range(11-i))
        L = bare(x,t)
        Q = L*(I-E)+E
        check("normalized row sum",L*v,trigonometric(x,t)*v)
        check("cyclic lift on ones",Q*v,v)
        check("contiguous determinant",mp.det(Q),x/(x+k)*trigonometric(x,t,k+1))
        D = L+(chi-trigonometric(x,t))*E
        check("dressed factorization",D,Q*(I-E+chi*E))
        scale = gamma_lead(x)*y[0]**u[0]*y[1]**u[1]
        return chi, Q, scale*D, scale

    values = []
    for _ in range(3):
        values.append(chart(labels,Y))
        labels = labels[1],labels[0]+b
        Y = Y[1],omega*Y[0]

    lifts = []
    for i in (0,1):
        chi, Q, M, c = values[i]
        other, R, N, e = values[i+1]
        L = R*Q**-1
        lifts.append(L)
        check("affine rotation",other,chi)
        check("cyclic transition on ones",L*v,v)
        x = d if i==0 else -d-b
        y = mp.mpf('1.7')*(1 if i==0 else z)
        first = mp.mpf('.218')+(d if i==0 else 0)
        ratio = omega**(first+b)*y**b/A(x)
        check("Gamma reflection",gamma_lead(-x-b)/gamma_lead(x),1/A(x))
        check("scalar rotation",e/c,ratio)
        check("ordered rotation",N,ratio*L*M)
    check("cyclic telescoping",lifts[1]*lifts[0],I)
    expected = omega**(d+2*mp.mpf('.218')+2*b)*(mp.mpf('1.7')**2*z)**b
    check("double rotation",values[2][2],expected*values[0][2])
    # Extract the first Taylor coefficient on a small circle.
    circle = [mp.mpf('1.e-5')*mp.expjpi(mp.mpf(j)/6) for j in range(12)]
    det = lambda x: mp.det(bare(d,x)*(I-E)+E)
    check("linear determinant coefficient",mp.fsum(det(w)/w for w in circle)/12,
          d/(d+k)*k*(k+1)/(1-d))


def rank_three():
    for eps in (1,-1):
        for n in (1,2,-3):
            labels = (d,-mp.mpf('0.27'),mp.mpf('0.14'))
            if n<0:
                labels = labels[::-1]
            states = list(permutations([x/n for x in labels]))

            def R(i,j):
                result = mp.zeros(6)
                for a,state in enumerate(states):
                    u = state[i]-state[j]
                    swapped = list(state)
                    swapped[i],swapped[j] = state[j],state[i]
                    b = states.index(tuple(swapped))
                    result[a,a] = A(u)
                    result[a,b] = B(u,eps)
                return result

            X,Y,Z = R(0,1),R(0,2),R(1,2)
            check("Yang-Baxter",X*Y*Z,Z*Y*X)


if __name__ == '__main__':
    rank_two()
    cyclic()
    rank_three()
    for name,error in errors.items():
        print(name, mp.nstr(error,5))
