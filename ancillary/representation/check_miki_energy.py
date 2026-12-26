"""Independent finite tests of (10.35) in the representation-theory v2 draft.

Run with python3 check_miki_energy.py. Only standard-library exact arithmetic.
One side differentiates the eRS operator on symmetric Laurent monomials,
without using the Pieri rule. The other uses the claimed energy formula.
"""
from fractions import Fraction as F
from itertools import combinations_with_replacement, permutations
from functools import lru_cache

Q, t = F(1, 2), F(1, 3)


def dot(a, b):
    return sum(u*v for u, v in zip(a, b))


def add_entry(matrix, indices, exps, column, weight):
    row = indices.get(exps)
    if row is not None:
        matrix[row][column] += weight


@lru_cache(None)
def vandermonde_system(n, total, low, high):
    # One theta derivative moves at most one unit from one row to another.
    # For a target mu the strip [min(mu)-1,max(mu)+1] therefore suffices.
    basis = sorted(tuple(reversed(u)) for u in
                   combinations_with_replacement(range(low, high+1), n)
                   if sum(u) == total)
    delta = tuple(range(n-1, -1, -1))
    indices = {tuple(v+b for v, b in zip(u, delta)): i for i, u in enumerate(basis)}
    size = len(basis)
    B, D, dD = ([[F(0) for _ in basis] for _ in basis] for _ in range(3))
    for b in permutations(delta):
        sign = (-1)**sum(b[i] < b[j] for i in range(n) for j in range(i+1, n))
        for col, lam in enumerate(basis):
            for nu in set(permutations(lam)):
                exps = tuple(v+w for v, w in zip(nu, b))
                add_entry(B, indices, exps, col, sign)
                # Delta(X) prod_{j!=i} (1-tX_i/X_j)/(1-X_i/X_j)
                # is the Vandermonde with X_i replaced by tX_i.
                for i in range(n):
                    wt = sign * Q**nu[i] * t**b[i]
                    add_entry(D, indices, exps, col, wt)
                    for j in range(n):
                        if j == i:
                            continue
                        for s in (-1, 1):
                            changed = list(exps)
                            changed[i] += s
                            changed[j] -= s
                            add_entry(dD, indices, tuple(changed), col, wt*(1-t**s))
    assert all(B[i][i] == 1 for i in range(size))
    assert all(B[i][j] == D[i][j] == 0 for i in range(size) for j in range(i))
    return basis, B, D, dD


def direct(mu):
    basis, B, D, dD = vandermonde_system(len(mu), sum(mu), min(mu)-1, max(mu)+1)
    k = basis.index(mu)
    E = D[k][k]
    # Laurent coefficients of the monic right eigenvector and the dual
    # eigenfunctional of the triangular generalized eigenproblem D v = E B v.
    L = [[x-E*y for x, y in zip(a, b)] for a, b in zip(D, B)]
    v, w = [F(0)]*len(basis), [F(0)]*len(basis)
    v[k] = w[k] = F(1)
    for i in range(k-1, -1, -1):
        v[i] = -dot(L[i], v) / L[i][i]
    for i in range(k+1, len(basis)):
        w[i] = -dot(w, [row[i] for row in L]) / L[i][i]
    def element(M):
        return dot(w, [dot(row, v) for row in M])
    assert all(dot(row, v) == 0 for row in L)
    assert all(dot(w, col) == 0 for col in zip(*L))
    assert element(B) == 1
    return element(dD)


def formula(mu):
    V = [Q**k * t**(len(mu)-i-1) for i, k in enumerate(mu)]
    energy = F(0)
    for i, x in enumerate(V):
        for s in (1, -1):
            product = F(1)
            for j, y in enumerate(V):
                if j != i:
                    u = (x/y)**s
                    product *= (1-t*u)*(1-Q*u/t)/((1-u)*(1-Q*u))
            energy += x * (1-t**s) * (product-1)
    return energy


def square(mu, i, j):
    values = []
    for I in ((), (i,), (j,), (i, j)):
        label = tuple(a+int(k in I) for k, a in enumerate(mu))
        assert tuple(sorted(label, reverse=True)) == label
        value = direct(label)
        assert value == formula(label), (label, value, formula(label))
        values.append(value)
    diff = dot(values, (1, -1, -1, 1))
    assert diff != 0
    print('mu =', mu, ' rows =', (i+1, j+1), ' mixed difference =', diff)
    return diff


if __name__ == '__main__':
    assert square((1, 0), 0, 1) == F(-49, 506)
    square((1, 0, 0), 0, 1)
    square((2, 1, 0), 0, 2)
    square((1, 0, 0, 0), 0, 1)
    square((1, 1, 0, 0), 0, 2)
    print('All 20 evaluations agree with (10.35).')
