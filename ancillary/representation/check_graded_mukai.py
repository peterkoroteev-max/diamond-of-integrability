"""Graded Fourier-Mukai transform of the finite Laumon index, N=2,...,5.

Run with Python 3 and mpmath in the same directory as check_laumon_branch
and check_sheaf_actions. All equalities tested here are numerical.
"""
from collections import defaultdict
from functools import lru_cache
from itertools import product
from mpmath import mp
from check_sheaf_actions import Q, t, omega, mac, G, g, J, roots
from check_laumon_branch import genus

mp.dps = 70
s = t / Q
errors = []


def verify(a, b):
    e = abs(a-b) / max(1, abs(a), abs(b))
    assert e < mp.mpf("1e-50"), (a, b, e)
    errors.append(e)


@lru_cache(None)
def theta(x):
    return mp.qp(x, omega) * mp.qp(omega/x, omega)


@lru_cache(None)
def b(x):
    return theta(Q*x)/theta(x)


def degree_arrays(mu, top):
    row = tuple(v-u for v, u in zip(reversed(top), reversed(mu)))
    if len(top) == 1:
        yield (row,)
        return
    for below in product(*(range(j, i+1) for i, j in zip(top, top[1:]))):
        for partial in degree_arrays(mu, below):
            yield partial + (row,)


def numerator(mu, p=mp.zero):
    out = defaultdict(lambda: mp.zero)
    for rows in degree_arrays(mu, mu):
        d = (0,) + tuple(map(sum, rows))
        m = tuple(k + d[i+1]-d[i] for i, k in enumerate(reversed(mu)))
        assert sum(m) == sum(mu)
        out[m] += genus(mu, rows, p)
    return out


def frame(m, x):
    return mp.fprod(b(z)**u for u, z in zip(m, x))


def translate(x, p, n):
    return tuple(z*p**v for z, v in zip(x, n))


def add(m, n):
    return tuple(i+j for i, j in zip(m, n))


def twisted(m, x):
    # Product over consecutive translates, with inverse factors for negative m.
    return mp.fprod((b(z*s**k)/theta(Q))**(1 if u > 0 else -1)
                    for z,u in zip(x,m) for k in range(min(u,0),max(u,0)))


def check_rank(n):
    x = tuple(mp.mpf("0.51")+mp.mpf("0.062")*i for i in range(n))
    signatures = [(1,)+(0,)*(n-1), (2,)+(0,)*(n-1), (1,)*n,
                  tuple(range(n-1,-1,-1)), tuple(i//2-1 for i in range(n-1,-1,-1))]
    count = 0
    for mu in signatures:
        coeff = numerator(mu)
        count += len(coeff)
        value = mp.fsum(c*frame(m, x) for m,c in coeff.items())
        verify(value, mac(mu, tuple(map(b,x))))
        # Holonomy on the auxiliary framing line and n particle lines.
        # Compare the full point normalization with the transposed
        # Macdonald evaluation, including the two formal boundary factors.
        vacuum = roots((0,)*n)
        for nu in ((0,)*n, tuple(1-i//2 for i in range(n)), (1,)+(0,)*(n-1)):
            def hol(m):
                inverse_framing = t**(-sum((n-1-i)*u for i,u in enumerate(m)))
                inverse_particles = mp.fprod(Q**(-a*u) for a,u in zip(nu,m))
                return 1/(inverse_framing*inverse_particles)
            num = mp.fsum(c*hol(m) for m,c in coeff.items())
            verify(num, mac(mu,roots(nu)))
            kernel = num*g(mu)/(J(mu)*G(roots(nu)))
            verify(kernel, G(vacuum)*mac(nu,roots(mu)) /
                   (G(roots(nu))*G(roots(mu))*mac(nu,vacuum)))
        for i in range(n):
            e = tuple(int(i==j) for j in range(n))
            y = translate(x,Q,e)
            z = translate(x,omega,e)
            verify(b(z[i]), b(x[i])/Q)
            shifted = []
            for m,c in coeff.items():
                verify(frame(m,z), frame(m,x)*Q**(-m[i]))
                # One operator is a shift followed by a frame adjustment.
                ratio = (b(x[i])/b(y[i]))**m[i]
                verify(ratio, (b(z[i])/b(Q*z[i]))**m[i])
                shifted.append(c*Q**m[i]*ratio*frame(m,y))
            verify(mp.fsum(shifted), mac(mu,tuple(q*Q**a for q,a in zip(map(b,x),e))))
        v = tuple(i%3-1 for i in range(n))
        verify(twisted(add(mu,v),x), twisted(v,x)*twisted(mu,translate(x,s,v)))
    # The Springer cross ratio cannot be absorbed by endpoint rescalings.
    def vacuum(q):
        return 1+(q-1)*t**(n-1)/sum(t**j for j in range(n))
    assert abs(vacuum(Q)-vacuum(omega*Q)) > mp.mpf("1e-3")
    print(f"N={n}  signatures={len(signatures)}  nonzero graded terms={count}")


def check_cross():
    def cross(mass, f):
        return (f(mass)*f(mass*Q**2)*f(Q**2)**2 /
                (f(Q)*f(Q**3)*f(mass*Q)**2))
    a, c = numerator((4,0)), numerator((3,1))
    value = a[3,1]*c[2,2]/(a[2,2]*c[3,1])
    verify(value, cross(t,lambda u: 1-u))
    assert abs(value-cross(t*omega,lambda u: 1-u)) > mp.mpf("1e-4")
    verify(cross(t,theta),cross(t*omega,theta))
    f, g = numerator((4,0),omega), numerator((3,1),omega)
    verify(cross(t,theta), f[3,1]*g[2,2]/(f[2,2]*g[3,1]))
    for r in range(1,6):
        # Determinant after a centered specialization, using the relative waves.
        z = tuple(omega**j for j in range(r+1))
        # The unscaled entries grow as omega**(-2*j*m). Rescale rows
        # and columns to leave leading terms of order omega**((j-m)**2).
        mat = mp.matrix([[omega**(j*j+m*m)*mac((m,-m),(u,1/u))
                          for m in range(r+1)] for j,u in enumerate(z)])
        assert abs(mp.det(mat)) > mp.mpf("1e-20")


if __name__ == "__main__":
    for rank in range(2,6):
        check_rank(rank)
    check_cross()
    print(f"Checks={len(errors)}  max normalized error={mp.nstr(max(errors),5)}")
