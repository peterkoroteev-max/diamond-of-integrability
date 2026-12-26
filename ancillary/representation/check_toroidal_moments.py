"""Two moment maps on the particle modules, N=2,...,5.

Run python3 check_toroidal_moments.py with mpmath. The inputs include
determinant translates, equal parts and negative signatures. Charge is
positive for raising. An exponent j on the translation T means evaluation
at Q^j times the incoming auxiliary argument.

Each moment check is made on a single matrix entry. Its scalar coefficient
is independent of the auxiliary coordinate, so it cancels. For the one-row
Laumon waves and the reflection we include the scalar as well.
"""
from collections import Counter, defaultdict
from functools import lru_cache
from itertools import combinations, combinations_with_replacement

from mpmath import mp


mp.dps = 90
omega, Q, t, xi, z = map(mp.mpf, ("0.003", "0.61", "0.83", "0.72", "0.47"))
s = t/Q
alpha, beta = map(mp.mpf, ("0.57", "1.32"))
cache = lru_cache(None)
counts = Counter()
worst = defaultdict(lambda: mp.zero)


@cache
def theta(u):
    return mp.qp(u, omega)*mp.qp(omega/u, omega)


def verify(name, a, b):
    error = abs(a-b)/max(1, abs(a), abs(b))
    assert mp.isfinite(error) and error < mp.mpf("1e-65"), (name, a, b, error)
    counts[name] += 1
    worst[name] = max(worst[name], error)


@cache
def section(x):
    return theta(s*x)/(theta(x)*theta(s))


@cache
def elliptic(x, p):
    return theta(p*x)*theta(x/p)/theta(x)**2


def kinetic(mu):
    return sum(a*(a-1)//2 for a in mu)


def reflect(mu):
    return tuple(-a for a in reversed(mu))


def translate(mu, steps):
    return tuple(a+steps for a in mu)


def y(mu, x):
    return x*Q**(-kinetic(mu))


def moments(mu, x):
    origin = y(mu,x)
    return origin*Q**sum(mu), origin/Q**sum(mu)


def tests(pair):
    p, m = pair
    a, b = elliptic(p,alpha), elliptic(m,beta)
    return a, b, a*b, a+2*b-a*b


def check_entry(tag, mu, nu, shift, charge, weight=1):
    """Test W A = sigma^charge(A) W, separately on each factor and products."""
    assert shift == kinetic(mu)-kinetic(nu)
    assert charge == sum(nu)-sum(mu)
    x_in = xi*Q**shift
    verify("transport of y", y(mu,x_in), y(nu,xi))
    left = tests(moments(mu,x_in))
    p, m = moments(nu,xi)
    right = tests((p/Q**charge, m*Q**charge))
    wave = weight*section(x_in)
    assert wave and mp.isfinite(wave)
    for a, b in zip(left,right):
        verify(tag, wave*a, b*wave)


def check_neighbors(mu):
    d, n = sum(mu), len(mu)
    prev, nxt = translate(mu,-1), translate(mu,1)
    assert kinetic(nxt) == kinetic(mu)+d
    assert kinetic(prev) == kinetic(mu)-d+n
    p, m = moments(mu,xi)
    verify("next determinant", m, y(nxt,xi))
    verify("previous determinant", p, Q**n*y(prev,xi))
    verify("moment ratio", p/m, Q**(2*d))
    if d == 0:
        verify("degree zero", p, m)
    for x, a in ((p,alpha), (m,beta)):
        verify("ellipticity", elliptic(omega*x,a), elliptic(x,a))
    # Vary the lift of Q while fixing s. Only period translates of the
    # two arguments occur, even when one or more parts are negative.
    for power, a in ((d-kinetic(mu),alpha), (-d-kinetic(mu),beta)):
        verify("Q period", elliptic(xi*(omega*Q)**power,a),
               elliptic(xi*Q**power,a))


def check_reflection(mu):
    n, d = len(mu), sum(mu)
    other = reflect(mu)
    assert reflect(other) == mu and kinetic(other) == kinetic(mu)+d
    zp = 1/(z*t**n)

    def b(u):
        return theta(t*u)/theta(Q*u)

    ell = theta(t)*theta(Q/t)/theta(Q)
    h = s/(b(z)*b(zp)*ell**(n-1))
    x_in = xi/Q**d
    j_wave = h**(-d)*section(x_in)
    p, m = moments(other,xi)
    left = tests(moments(mu,x_in))
    right = tests((m,p))
    for a, b0 in zip(left,right):
        verify("reflection swaps moments", j_wave*a, b0*j_wave)
    verify("reflection squared", h**d*h**(-d)*section(x_in*Q**d), section(xi))


def edges(mu, sign):
    # Upper strips shift xi by -sum_{i in I} mu_i. The reverse full
    # determinant followed in operator order by the complementary strip
    # produces sum_{i in I}(mu_i-1) on lowering.
    n = len(mu)
    for r in range(1,n+1):
        for I in combinations(range(n), r):
            nu = tuple(a+sign*(i in I) for i,a in enumerate(mu))
            if any(a < b for a,b in zip(nu,nu[1:])):
                continue
            if sign == 1:
                shift = -sum(mu[i] for i in I)
            else:
                shift = sum(nu)-sum(mu[i] for i in range(n) if i not in I)
            yield nu, shift, sign*r


@cache
def pochhammer(v, r):
    return mp.fprod(theta(v*Q**i) for i in range(r))


def check_laumon(n):
    # The coefficient at a monomial of weight m in a one-row wave
    # telescopes from the two-letter theta branching coefficients.
    for r in (2,3,4):
        for rev in combinations_with_replacement(range(r+1),n):
            if sum(rev) != r:
                continue
            m = rev[::-1]
            c = (pochhammer(Q,r)/pochhammer(t,r)
                 *mp.fprod(pochhammer(t,a)/pochhammer(Q,a) for a in m))
            # The exponent of T is independently obtained by adding k(r-k)
            # each time a single letter of multiplicity k is removed.
            shift = sum(a*sum(m[i+1:]) for i,a in enumerate(m))
            for j in (-1,0,1):
                mu = translate((r,)+(0,)*(n-1),j)
                nu = translate(m,j)
                check_entry("Laumon commutation", mu, nu, shift, 0, c)
                check_entry("reflected Laumon", reflect(mu), reflect(nu), shift, 0, c)


def run(n):
    states = {tuple(reversed(row)) for row in
              combinations_with_replacement((-1,0,1),n)}
    states.update({tuple(n-1-2*i+j for i in range(n)) for j in (-1,0,1)})
    before = sum(counts.values())
    for mu in sorted(states):
        check_neighbors(mu)
        check_reflection(mu)
        check_entry("Cartan commutation", mu, mu, 0, 0)
        for sign, tag in ((1,"upper strips"), (-1,"lower strips")):
            for nu, exponent, charge in edges(mu,sign):
                check_entry(tag, mu, nu, exponent, charge)
                # Compose with the opposite one-box current, including
                # paths returning to the initial degree.
                for target, more, extra in edges(nu,-sign):
                    if abs(extra) != 1:
                        break
                    check_entry("mixed words", mu, target,
                                exponent+more, charge+extra)
    check_laumon(n)
    print(f"N={n}  signatures={len(states)}  checks={sum(counts.values())-before}")


if __name__ == "__main__":
    verify("section period", section(omega*xi), section(xi)/s)
    for rank in range(2,6):
        run(rank)
    for name in sorted(counts):
        print(f"{name:<26} {counts[name]:5}  max error {mp.nstr(worst[name],5)}")
    print(f"All {sum(counts.values())} checks passed.")
