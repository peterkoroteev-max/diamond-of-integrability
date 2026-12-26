"""Exact tests for the spectral framing and the finite Laumon specialization.

Run python3 check_spectral_framing.py. Only the standard library is needed.
Fraction arithmetic tests scalar weights. For elliptic factors we compare
products of theta symbols without truncating the elliptic parameter.
The quarter-turn tests isolate the new gradings and free scalar units,
taking the unframed intertwiner as an input.
"""
from collections import Counter
from fractions import Fraction as F
from functools import lru_cache
from itertools import combinations, combinations_with_replacement, product
from math import prod

Q, t, x, y, a, xi, eta, b = map(F, (2, 3, 5, 7, 11, 13, 17, 19))


def bar(mu):
    return tuple(-v for v in reversed(mu))


def roots(mu):
    return tuple(t**(len(mu)-1-i) * Q**v for i, v in enumerate(mu))


def ratio_terms(s):
    """Arguments with exponents in R(s), including zeros at the walls."""
    return ((t*s, 1), (Q*s/t, 1), (s, -1), (Q*s, -1))


def edge(V, i, d, m):
    """Scalar and theta exponents for a single term of the point action."""
    if d == 0:
        return sum(v**m for v in V), {}
    if d == 1:
        z = V[i]
        ratios = (V[i]/v for v in V[:i])
    else:
        z = V[i]/Q
        ratios = (v/V[i] for v in V[i+1:])
    terms = Counter()
    for s in ratios:
        for u, sign in ratio_terms(s):
            terms[u] += sign
    assert terms[1] >= 0
    if terms[1]:
        return F(0), {}
    return z**m, {u: e for u, e in terms.items() if e}


def normalization(mu):
    """The scalar and the theta exponents of g_mu in v_mu=epsilon_mu/g_mu."""
    terms = Counter()
    for i, v in enumerate(mu):
        for j in range(i+1, len(mu)):
            for k in range(v-mu[j]):
                u = t**(j-i) * Q**k
                terms[u] += 1
                terms[t*u] -= 1
    return t**(-sum(i*v for i, v in enumerate(mu))), terms


def pair(z, k):
    return (z*Q**k, z/Q**k)


def rotate(d, m):
    return -m, d


def factor(d, m):
    return x**d * y**m


def check_grading(d, m, k, j):
    # The argument pairs of a coefficient function recover the incoming
    # pairs after the two moment translations at the outgoing state.
    for z, start, step in ((xi, k, d), (eta, j, m)):
        plus, minus = pair(z, start+step)
        assert (plus / Q**step, minus * Q**step) == pair(z, start)
    # Source state (k,j) goes to (-j,k), with auxiliary arguments swapped.
    u, v = rotate(k, j)
    assert pair(eta, u)[::-1] == pair(eta, j) and pair(xi, v) == pair(xi, k)
    assert rotate(k+d, j+m) == (u-m, v+d)
    assert factor(k+d, j+m) == factor(k, j)*factor(d, m)
    assert factor(d, m)*factor(-m, d) == (x*y)**d * (y/x)**m
    assert factor(d, m)*factor(-m, d)*factor(-d, -m)*factor(m, -d) == 1


@lru_cache(None)
def f(p, k):
    # Branch factor f(t^p Q^k)/f(t^p) at omega=0 for k>=0.
    assert k >= 0
    return prod((1-t**p*Q**(j+1))/(1-t**(p+1)*Q**j) for j in range(k))


@lru_cache(None)
def branch(mu):
    n = len(mu)-1
    rows = []
    for nu in product(*(range(mu[i+1], mu[i]+1) for i in range(n))):
        c = F(1)
        for i in range(n):
            for j in range(i, n):
                c *= f(j-i, nu[i]-nu[j])*f(j-i, mu[i]-mu[j+1])
                c /= f(j-i, mu[i]-nu[j])*f(j-i, nu[i]-mu[j+1])
        rows.append((nu, c))
    return rows


@lru_cache(None)
def macdonald(mu, V):
    if len(mu) == 1:
        return V[0]**mu[0]
    return sum(c*V[-1]**(sum(mu)-sum(nu))*macdonald(nu, V[:-1])
               for nu, c in branch(mu))


def check_kernel(mu, j):
    # The neutral kernel on a normalized point gives P_mu^0(V)/(J_mu G(V)).
    # Check both line weights, the component cut and the target duality.
    n, l = len(mu), sum(mu)
    tau = t**(n-1)
    support = []
    for k in range(-4, 5):
        # Kernel x^l y^{-k} A^k B^l, applied to input A^j.
        if j+k == 0:
            support.append((k, x**l * y**(-k) * b**l))
    assert support == [(-j, factor(l, j) * b**l)]
    k = -j
    nu = tuple((k+n-1-i)//n for i in range(n))
    assert sum(nu) == k and sum(bar(nu)) == -k
    V = roots(nu)
    X, dual = tuple(b*v for v in V), tuple(v/b for v in roots(bar(nu)))
    # J_mu is unchanged by row reversal, G by inversion of all roots.
    def J_args(label):
        return Counter(t**(i-r)*Q**(-h) for i, r in combinations(range(n), 2)
                       for h in range(1, label[i]-label[r]+1))
    assert J_args(mu) == J_args(bar(mu))
    assert Counter(u/v for u in X for v in X) == Counter(u/v for u in dual for v in dual)
    assert macdonald(mu, X) == b**l * macdonald(mu, V)
    assert macdonald(mu, dual) == tau**l * macdonald(bar(mu), X)


def target_edge(V, i, d, m):
    """Scalar and formal theta factors for the tautological action."""
    if not d:
        return sum(v**m for v in V), {}
    value = (V[i]/Q if d == 1 else V[i])**m
    terms = Counter()
    for j, v in enumerate(V):
        if j == i:
            continue
        s = V[i]/v
        for u, e in ((t**(-d)*s, 1), (s, -1)):
            if u == 1:
                assert e == 1
                return F(0), {}
            # theta(u)=-u theta(1/u), with a common orientation.
            if u > 1:
                value *= (-u)**e
                u = 1/u
            terms[u] += e
    return value, {u: e for u, e in terms.items() if e}


def check_target(mu):
    # T_I f evaluated at V_mu pulls from V_{mu+e_I}. Support on the
    # component c=k changes by -|I| for the upper pullback.
    count = 0
    for r in range(1, len(mu)+1):
        for I in combinations(range(len(mu)), r):
            for direction in (-1, 1):
                nu = tuple(v+direction*(i in I) for i, v in enumerate(mu))
                if tuple(sorted(nu, reverse=True)) != nu:
                    continue
                degree = -direction*r
                assert sum(mu) == sum(nu)+degree
                # The pullback changes the arguments but preserves the degree
                # of every homogeneous test. A mode of index m adds m.
                V = roots(nu)
                for m in (-2, 0, 1):
                    value = sum(v**m for v in V) * sum(v**3 for v in V)
                    scaled = [a*v for v in V]
                    test = sum(v**m for v in scaled) * sum(v**3 for v in scaled)
                    assert test == a**(3+m)*value
                count += 1
    n, tau = len(mu), t**(len(mu)-1)
    V = tuple(b*v for v in roots(mu))
    dual = tuple(v/b for v in roots(bar(mu)))

    def target_weight(k, l):
        return (x*y*tau)**k * (y/x/tau)**l

    checks = 0
    for d, m in product((-1, 0, 1), range(-3, 4)):
        if d == m == 0:
            continue
        for i in range(n if d else 1):
            w, terms = target_edge(V, i, d, m)
            z, reflected_terms = target_edge(dual, n-1-i, -d, -m)
            assert terms == reflected_terms
            # k is the input component, mu is on the output component.
            k = sum(mu)-d
            l = 3
            unframed = Q**(-m) if d else F(1)
            assert w * target_weight(k+d, l+m) == (
                z * target_weight(k, l) * (x*y)**d * (y/x)**m * unframed)
            checks += 1
    return count, checks


def check_frame(n):
    tau = t**(n-1)

    def square(mu, j):
        return (x*y)**sum(mu) * (y/x/tau)**j

    def turn(state):
        # In the target the basis entry is 1_{c=-j} U_N(v_mu)(B W). The return
        # map is the involution composed with the inverse forward transform.
        side, mu, j, coeff = state
        if side == 2:
            return 3, mu, -j, coeff*factor(sum(mu), j)
        return 2, bar(mu), j, coeff*square(mu, -j)/factor(sum(mu), -j)

    walls = checked = turns = target = modes = 0
    labels = [v[::-1] for v in combinations_with_replacement((-1, 0, 1), n)]
    labels.append(tuple(range(n-1, -1, -1)))
    for mu in labels:
        shifts, terms_checked = check_target(mu)
        target += shifts
        modes += terms_checked
        V, dual = roots(mu), roots(bar(mu))
        assert dual == tuple(tau/z for z in reversed(V))
        scaled = tuple(a*z for z in V)
        assert tuple(z/a for z in dual) == tuple(tau/z for z in reversed(scaled))
        g, terms = normalization(mu)
        dual_g, dual_terms = normalization(bar(mu))
        assert terms == dual_terms and dual_g/g == tau**sum(mu)
        for j in (-2, 0, 3):
            # Geometric duality on epsilon_mu has coefficient one.
            # The g-ratio is needed on the normalized point classes.
            assert dual_g/g * (x*y/tau)**sum(mu) * (y/x/tau)**j == square(mu, j)
            start = (2, mu, j, F(1))
            half = turn(turn(start))
            assert half == (2, bar(mu), -j, square(mu, j))
            assert turn(turn(half)) == start
            check_kernel(mu, j)
            k, l = -j, sum(mu)
            target_start = (3, mu, k, F(1))
            target_half = turn(turn(target_start))
            target_scalar = tau**l * (x*y*tau)**k * (y/x/tau)**l
            assert target_half == (3, bar(mu), -k, target_scalar)
            assert turn(turn(target_half)) == target_start
            turns += 1
        for d, m in product((-1, 0, 1), range(-3, 4)):
            if d == m == 0:
                continue
            for i in range(n if d else 1):
                nu = tuple(v + d*(k == i) for k, v in enumerate(mu))
                coeff, terms = edge(V, i, d, m)
                reflected, dual_terms = edge(dual, n-1-i, -d, -m)
                assert edge(scaled, i, d, m) == (a**m*coeff, terms)
                assert terms == dual_terms
                if coeff == 0:
                    assert reflected == 0 and tuple(sorted(nu, reverse=True)) != nu
                    walls += 1
                    continue
                assert tuple(sorted(nu, reverse=True)) == nu
                # S^2 adds Q^{-m} on roots only.
                unframed = Q**(-m) if d else F(1)
                for j in (-2, 0, 3):
                    check_grading(d, m, sum(mu), j)
                    lhs = coeff*square(nu, j+m)
                    rhs = square(mu, j)*(x*y)**d*(y/x)**m*unframed*reflected
                    assert lhs == rhs, (mu, j, d, m, i)
                    checked += 1
    return turns, checked, walls, target, modes


def diagonal_order(mu, rows):
    """Count numerator theta(1)'s after pairing all diagonal factors."""
    zeros = 0
    top = mu
    for row in reversed(rows[:-1]):
        bottom = tuple(u+k for u, k in zip(mu[-len(row):], reversed(row)))
        for v, upper, lower in zip(bottom, top, top[1:]):
            d, exponent = v-lower, upper-v
            assert d >= 0
            # f(1)/f(Q^d) is regular. The other denominators have positive
            # t degree. Even when upper < lower count every numerator.
            factors = [exponent+r+1 for r in range(d)]
            zeros += factors.count(0)
            # Independent check via the signed order of f(Q^k)/f(1).
            assert factors.count(0) == int(exponent < 0)-int(exponent+d < 0)
        top = bottom
    return zeros


def cotangent_order(mu, rows):
    """Use the fixed-point character, independent of diagonal pairing.

    A cotangent monomial A_i/A_j * Q^k has t degree i-j. A genus
    numerator theta(t/Q * A_i/A_j * Q^k) can therefore vanish only
    at j=i+1, k=1+mu[-1-j]-mu[-1-i]. Count this exponent in the signed
    sum (Q^hi-Q^lo)/(1-Q^{-1}) separately for all adjacent pairs.
    """
    degree = 0
    for r, row in enumerate(rows[:-1]):
        for i, v in enumerate(row):
            k = 1 + mu[-2-i] - mu[-1-i]
            hi = v-rows[r+1][i+1]
            lo = v-row[i+1] if i+1 < len(row) else 0
            degree += int(k <= hi)-int(k <= lo)
    return degree


def check_laumon(n):
    # Include the N=3 example with lambda^2=(0,1) and lambda^1=(1).
    if n == 3:
        rows = [(1,), (1, 0), (0, 0, 0)]
        assert diagonal_order((0, 0, 0), rows) == cotangent_order((0, 0, 0), rows) == 1
    cap = {2: 6, 3: 4, 4: 2, 5: 1, 6: 1}[n]
    columns = [list(combinations_with_replacement(range(cap+1), k))
               for k in range(n-1, 0, -1)]
    counts = Counter()
    for columns_fixed in product(*columns):
        rows = [tuple(columns_fixed[i][n-r-1] for i in range(r))
                for r in range(1, n)] + [(0,)*n]
        for mu in [(0,)*n, tuple(range(n-1, -1, -1)),
                   tuple(i//2-1 for i in reversed(range(n)))]:
            z = diagonal_order(mu, rows)
            assert z == cotangent_order(mu, rows), (mu, rows)
            top = mu
            legal = True
            for row in reversed(rows[:-1]):
                bottom = tuple(u+k for u, k in zip(mu[-len(row):], reversed(row)))
                legal &= all(a >= b >= c for a, b, c in zip(top, bottom, top[1:]))
                top = bottom
            assert legal == (z == 0)
            counts[legal] += 1
    return counts[True], counts[False]


if __name__ == '__main__':
    for rank in range(2, 7):
        turns, checks, walls, target, modes = check_frame(rank)
        legal, failed = check_laumon(rank)
        print(f'N={rank}: kernel and paired fourth powers {turns}, point modes {checks}, walls {walls}, '
              f'target shifts {target}, target modes {modes}, interlacing flags {legal}, vanishing flags {failed}')
