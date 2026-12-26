"""Exact checks for Section 6.19. Python 3.10+ and SymPy, no numerical tolerances.

Test collision projectors, substitutions and the normal differential equation.
Check the generators, the spherical double commutator, and the scalar cubic
commutator on a triple with an arbitrary formal interaction on the first pair.
"""
from itertools import combinations, product
import sympy as s


def partitions(n):
    if n == 0:
        yield ()
        return
    for prev in partitions(n-1):
        for i in range(max(prev, default=-1)+2):
            yield prev + (i,)


def check_strata():
    total = substitutions = 0
    for n in range(1, 7):
        parts = list(partitions(n))
        edges = list(combinations(range(n), 2))
        for pi in parts:
            # Operate on independent nonzero variables even on equal-center charts.
            x = [s.Integer(i+2) for i in range(n)]
            W = {(i, j): x[i]*x[j]/(x[i]-x[j])**2 if pi[i]!=pi[j] else 0
                 for i, j in edges}
            B = {(i, j): (x[i]-x[j])*v/(x[i]*x[j]) for (i, j), v in W.items()}
            projector = {e: 1-(x[e[0]]-x[e[1]])*v for e, v in B.items()}
            for tau in parts:
                assert all(projector[i, j] == int(tau[i] == tau[j])
                           for i, j in edges) == (pi == tau)
                total += 1
            for alpha in product(range(n), repeat=3):
                for i, j in combinations(alpha, 2):
                    if i == j:
                        assert pi[i] == pi[j]
                    else:
                        b = B[i, j] if i < j else -B[j, i]
                        assert b == (0 if pi[i] == pi[j] else 1/(x[i]-x[j]))
                substitutions += 1
    print(f'Projectors through six slots: {total} pairs of partitions, '
          f'{substitutions} substitutions of three variables.')


def check_generators():
    z, t = s.symbols('z t')
    W = z/(1-z)**2
    def D(f):
        return s.cancel(z*s.diff(f, z))
    assert s.cancel((1-z)*D(W)-(1+z)*W) == 0
    for n in range(12):
        f = t**n
        assert s.expand(-t*(1+t)*s.diff(f, t)-(2+t)*f).coeff(t, n) == -(n+2)
    second, third = D(D(W)), D(D(D(W)))
    u = s.cancel(second*(1-z)**4/z)
    v = s.cancel(third*(1-z)**5/z)
    a, b, gcd = s.gcdex(u, v, z)
    assert gcd == 1
    assert s.cancel((a*(1-z)**4*second+b*(1-z)**5*third)/z) == 1
    # Order raising and joining tested on t^j with f=t^m.
    j, m = s.symbols('j m')
    for r in range(9):
        P = lambda v: s.bernoulli(r+1, v+1)/(r+1)
        lhs = P(j+m)-P(j-1) - (P(j+m)-P(j))
        assert s.expand(lhs-j**r) == 0
    print('Singular pair equation: 12 normal orders. Bezout and nine order-raising identities exact.')


def check_spherical():
    x, y, a, b = s.symbols('x y a b')
    W = x*y/(x-y)**2
    def L(m, f):
        return s.cancel(x**(m+1)*s.diff(f, x)+y**(m+1)*s.diff(f, y))
    assert s.cancel(L(1,L(1,W)) + L(2,W)/2 + x*y/2) == 0
    assert s.cancel((x-y)**4*x*y*s.diff(W,x,y)+x*y*(x*x+4*x*y+y*y)) == 0
    # Kinetic term evaluated on a monomial with an indeterminate exponent.
    def comm(n, j):
        return j*((j+n)**2-j**2)/2
    def double(m, n, j):
        return comm(n, j)*(j+n) - j*comm(n, j+m)
    assert s.expand(double(1,1,a)+comm(2,a)/2) == 0
    assert s.expand(sum((-1)**i*s.binomial(4,i)*double(a+4-i,b+i,x)
                        for i in range(5))) == 0
    count = 0
    for points in [(2,2), (2,2,5), (5,3,3,5), (2,2,2,5,7), (2,2,3,3,5,5)]:
        for c in set(points):
            mult = points.count(c)
            if mult == 1:
                continue
            def P(z):
                return z*s.prod((z-d)**4 for d in set(points)-{c})
            coeff = s.Poly((x-y)**4*P(x)*P(y), x,y).terms()
            assert all(m>0 and n>0 for (m,n), _ in coeff)
            for i,j in product(set(points),repeat=2):
                for p,q in product(range(4),repeat=2):
                    if p+q <= 3:
                        assert sum(v*m**p*n**q*i**m*j**n for (m,n),v in coeff) == 0
                        count += 1
            def power(k):
                return sum(P(i)*i**k for i in points)
            rhs = 2*power(1)*power(3) + 4*power(2)**2 - 6*sum(i**4*P(i)**2 for i in points)
            assert rhs == 6*mult*(mult-1)*c**4*P(c)**2 != 0
    print(f'Spherical commutators exact, {count} mixed derivative tests and nonzero collision values.')


def check_cubic():
    # Compose differential operators in the logarithmic coordinates directly.
    # The three pair functions are arbitrary here. Set h=1.
    t = s.symbols('t1:4')
    e = [(1,0,0),(0,1,0),(0,0,1)]
    zero = (0,0,0)
    def multiply(P,Q):
        out = {}
        for u, f in P.items():
            for v, g in Q.items():
                for w in product(*(range(i+1) for i in u)):
                    der = g
                    for z,r in zip(t,w):
                        if r:
                            der = s.diff(der,z,r)
                    idx = tuple(i+j-k for i,j,k in zip(u,v,w))
                    val = f*der*s.prod(s.binomial(i,k) for i,k in zip(u,w))
                    out[idx] = out.get(idx,0)+val
        return out
    F = [s.Function(name)(t[j]-t[i]) for name,(i,j) in
         zip('ugf',[(1,2),(0,2),(0,1)])]
    H = {tuple(2*i for i in row):-s.Rational(1,2) for row in e}
    H[zero] = sum(F)
    cubic = {(1,1,1):1, **dict(zip(e,F))}
    left, right = multiply(H,cubic), multiply(cubic,H)
    for idx in left.keys()|right.keys():
        val = left.get(idx,0)-right.get(idx,0)
        if idx == zero:
            val += sum(F[i]*s.diff(sum(F),t[i]) for i in range(3))
        assert s.expand(val) == 0
    z, w, f0, f1, c = s.symbols('z w f0 f1 c')
    G = c*z/(1-z)**2
    dG = z*s.diff(G,z)
    # Triple evaluated on t1=t2. The first derivative f1 cancels.
    residual = -f0*2*dG-G*(f1-dG)-G*(-f1-dG)
    assert s.cancel(residual - 2*(G-f0)*dG) == 0
    assert s.limit(w**5*residual.subs(z,1+w), w,0) == -4*c**2
    print('Cubic commutator for three arbitrary pair functions exact. Fifth-order coefficient -4 c^2 at h=1.')


if __name__ == '__main__':
    check_strata()
    check_generators()
    check_spherical()
    check_cubic()
