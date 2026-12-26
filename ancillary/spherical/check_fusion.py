"""Exact checks of the two elliptic strip formulas. Run python3 -B check_fusion.py.

The cutoff A_r is solved and checked as a Laurent polynomial for r=1,2,3.
We apply the root currents from right to left, evaluating each formal delta
on its incoming signature. One-body f factors are compared as multisets of
arguments, so v remains formal. All remaining weights are rational triples
of coefficients modulo omega^3. No series in the position parameter is used.
"""
from collections import Counter, defaultdict
from functools import lru_cache
from itertools import combinations, permutations, product
from math import factorial, prod
from sympy import Integer, Matrix, Rational

ONE = (Integer(1), 0, 0)
ZERO = (Integer(0), 0, 0)


def cutoff(r):
    """Solve sum_permutations A(z) prod_{a<b} F(z_b/z_a) = 1 by orbits."""
    center = tuple(r-1-2*i for i in range(r))
    poly = {center: 1}
    for i, j in combinations(range(r), 2):
        new = defaultdict(int)
        for ex, c in poly.items():
            for k, f in enumerate((1, -t-Q/t, Q)):
                power = list(ex)
                power[i] -= k
                power[j] += k
                new[tuple(power)] += c*f
        poly = new
    shifts = [s for s in product(range(1-r, r), repeat=r) if sum(s) == 0]
    cols = []
    for shift in shifts:
        col = defaultdict(int)
        for ex, c in poly.items():
            col[tuple(sorted(i+j for i, j in zip(ex, shift)))] += c
        cols.append(col)
    rows = sorted(set().union(*cols))
    matrix = Matrix([[col[k] for col in cols] for k in rows])
    # Each nonconstant orbit sum must vanish. The constant occurs r! times.
    rhs = Matrix([Rational(1, factorial(r)) if not any(k) else 0 for k in rows])
    sol, free = matrix.gauss_jordan_solve(rhs)
    sol = sol.subs(dict.fromkeys(free, 0))
    assert matrix*sol == rhs
    support = [(tuple(i+j for i, j in zip(center, s)), c)
               for s, c in zip(shifts, sol) if c]
    return lambda z: sum(c*prod(x**m for x, m in zip(z, ex)) for ex, c in support)


def F(u):
    return (1-t*u)*(1-Q*u/t)


def D(u):
    return (1-u)*(1-Q*u)


def mul(*terms):
    a, b, c = ONE
    for x, y, z in terms:
        a, b, c = a*x, a*y+b*x, a*z+b*y+c*x
    return a, b, c


def inv(term):
    a, b, c = term
    return 1/a, -b/a**2, b**2/a**3-c/a**2


@lru_cache(None)
def S(u):
    """Direct theta expansion, canceling (1-x) even on the walls."""
    def theta(x):
        return Integer(1), -x-1-1/x, 0
    a, b, c = mul(theta(t*u), theta(Q*u/t), inv(theta(u)), inv(theta(Q*u)))
    assert a == 1
    return a, b/2, c/2-b**2/8


def dressing(z, V):
    """G(z) from the two ordinary Cartan halves, acting on the input."""
    def cartan(m):
        return (1-t**(-m))*(1-(t/Q)**m)*sum((x/z)**m for x in V)/m
    first = (cartan(1)-cartan(-1))/2
    second = first + (cartan(2)-cartan(-2))/2
    return mul((1, first, second+first**2/2), inv(S(Integer(1))))


def pieri(V, I, eps):
    return prod(F(u)/D(u) for i in I for j in range(len(V)) if j not in I
                and (i-j)*eps > 0 for u in [(V[i]/V[j])**eps])


def check(mu, eps, r, counts):
    n = len(mu)
    V = tuple(t**(n-1-i)*Q**a for i, a in enumerate(mu))
    actual = defaultdict(lambda: ZERO)
    for path in product(range(n), repeat=r):
        state, z, amplitude = list(V), [None]*r, ONE
        for k in reversed(range(r)):
            i = path[k]
            z[k] = state[i] if eps == 1 else state[i]/Q
            amplitude = mul(amplitude, (pieri(state, (i,), eps), 0, 0),
                            dressing(z[k], state))
            state[i] *= Q**eps
        roots = tuple(x**eps for x in z)
        ratios = [y/x for x, y in combinations(roots, 2)]
        if len(set(path)) < r:
            # For r=N+1 this also checks vanishing without constructing A_4.
            assert any(D(u) == 0 for u in ratios)
            counts['repeated'] += 1
            continue
        I = tuple(sorted(path))
        # The exact factors f(v*z_a)^eps agree before expanding in omega.
        assert sorted(z) == sorted(V[i] if eps == 1 else V[i]/Q for i in I)
        weight = mul(amplitude, (A[r](roots)*prod(map(D, ratios)), 0, 0),
                     *(inv(mul(S(u), S(u))) for u in ratios))
        actual[I] = tuple(a+b for a, b in zip(actual[I], weight))
        counts['distinct'] += 1
        counts['blocked'] += int(amplitude[0] == 0)
    for I in combinations(range(n), r):
        expected = mul((pieri(V, I, eps), 0, 0),
                       *(S((V[i]/V[j])**eps) for i in I for j in range(n) if j not in I))
        assert actual[I] == expected, (Q, t, mu, eps, I, actual[I], expected)
        counts['strips'] += 1


if __name__ == '__main__':
    if not __debug__:
        raise RuntimeError('Enable assertions to run this check.')
    for Q, t in [(Integer(3), Integer(2)), (Integer(2), Integer(5))]:
        S.cache_clear()
        A = {r: cutoff(r) for r in (1, 2, 3)}
        for r in (2, 3):
            for sample in ((7, 11, 13), (2, 3, 5), (1, 1, 1)):
                assert sum(A[r](z)*prod(F(y/x) for x, y in combinations(z, 2))
                           for z in permutations(tuple(map(Integer, sample[:r])))) == 1
        print(f'Q={Q}, t={t}: Laurent cutoff identities r=1,2,3 and six samples pass.')
        for signatures in (((2, 0), (0, 0)), ((2, 1, 0), (1, 1, 0), (1, 0, 0), (0, 0, 0))):
            counts = Counter()
            n = len(signatures[0])
            for mu, eps, r in product(signatures, (1, -1), range(1, n+2)):
                check(mu, eps, r, counts)
            print(f'  N={n}, r=1..{n+1}: {counts["strips"]} strip coefficients, '
                  f'{counts["distinct"]} distinct-row paths ({counts["blocked"]} blocked), '
                  f'{counts["repeated"]} repeated-row zeros.')
    print('Both signs agree through omega^2, with v formal.')
