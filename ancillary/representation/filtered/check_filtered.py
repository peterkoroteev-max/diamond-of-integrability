"""Exact finite polynomial tests for the filtered intertwiner in Sections 7-9.

Use Python 3 with SymPy. Columns are coefficient vectors, and matrices
multiply in composition order. All tests use rational arithmetic.
"""
from itertools import product, combinations, permutations
from math import prod, factorial, comb
import sympy as sp


def check(n, degree, k, d):
    c = k*d
    w = sp.symbols(f'w0:{n}')
    exps = sorted((a for a in product(range(degree+1), repeat=n) if sum(a) <= degree),
                  key=lambda a: (sum(a), a))
    basis = [prod(x**m for x,m in zip(w,a)) for a in exps]
    m = len(basis)
    one = sp.eye(m)
    at_zero = one[0,:]

    def col(f):
        coefficients = sp.Poly(sp.cancel(f), *w).as_dict()
        assert all(sum(a) <= degree for a in coefficients)
        return sp.Matrix([coefficients.get(a,0) for a in exps])

    def matrix(f):
        return sp.Matrix.hstack(*(col(f(t)) for t in basis))

    def swap(f,i,j):
        return f.xreplace({w[i]:w[j], w[j]:w[i]})

    S, s, D = [], [], []
    for i in range(n):
        D.append(matrix(lambda f: sp.diff(f,w[i]) + k*sum(
            (f-swap(f,i,j))/(w[i]-w[j]) for j in range(n) if j != i)))
        if i+1 < n:
            s.append(matrix(lambda f: swap(f,i,i+1)))
            S.append(matrix(lambda f: swap(f,i,i+1)
                         + c*(f-swap(f,i,i+1))/(w[i]-w[i+1])))
    rotation = matrix(lambda f: f.xreplace(dict(zip(w,w[1:]+(w[0]+d,)))))
    U = [rotation*prod(reversed(S),start=one)]
    for a in S:
        U.append(a*U[-1]*a)
    diff = [(u-one)/d for u in U]
    # Average over the finite group using minimal coset representatives.
    e = one
    for j in range(1,n):
        r = y = one
        for i in reversed(range(j)):
            r = S[i]*r
            y += r
        e = y*e
    e /= factorial(n)
    assert e*e == e and all(e*a == e and a*e == e for a in S)

    def pairing(ops,ev):
        return sp.Matrix.vstack(*(ev*prod((op**a for op,a in zip(ops,E)), start=one)
                                  for E in exps))
    V = pairing(D, at_zero).inv()*pairing(diff, at_zero*e)
    assert all(V[i,j] == one[i,j] for i in range(m) for j in range(m)
               if sum(exps[i]) >= sum(exps[j]))
    assert all(V*a == b*V for a,b in zip(S+diff,s+D))
    q = sum((x-sum(w)/n)**2 for x in w)
    assert V*col(q) == col(q+sp.Rational(n-1,n)*(1+n*k)*d*sum(w))
    assert sum((op**2 for op in D),sp.zeros(m))*col(q) == col(2*(n-1)*(1+n*k))
    for i,x in enumerate(w):
        assert V*col(x) == col(x+c*(n-1-2*i)/2)
    # Joint polynomial eigenspaces of the elementary symmetric translations.
    equations = []
    for r in range(1,n+1):
        E = sum((prod(ops,start=one) for ops in combinations(U,r)),sp.zeros(m))
        equations.append(E-comb(n,r)*one)
    K = sp.Matrix.hstack(*sp.Matrix.vstack(*equations).nullspace())
    expected = sum(sum(i>j for i,j in combinations(perm,2)) <= degree
                   for perm in permutations(range(n)))
    assert K.cols == expected and (e*K).rank() == 1
    assert len(sp.Matrix.vstack(*diff).nullspace()) == 1
    if degree >= n*(n-1)//2:
        assert K.cols == factorial(n)
        delta = prod(w[i]-w[j] for i,j in combinations(range(n),2))
        sign = prod(w[i]-w[j]-c for i,j in combinations(range(n),2))
        assert V*col(sign) == col(delta)
        assert all(E*col(sign) == sp.zeros(m,1) for E in equations)
        assert all(A*col(sign) == -col(sign) for A in S)
    if n == 2:
        v = w[0]-w[1]
        scalar = (1+c/v)*(v+d-c)+(1-c/v)*(v-d-c)
        assert sp.cancel(scalar-2*(v-c)-2*c*d/v) == 0
    print(f'N={n}, degree <= {degree}: ordered dimension {K.cols}, invariant dimension 1')
    print(f'N={n}, degree <= {degree}, k={k}, d={d}, {m} basis vectors: '
          'pairings, permutation and translation intertwiners, linear and quadratic terms OK')


if __name__ == '__main__':
    for n in (2,3,4):
        check(n,3,sp.Rational(2,3),sp.Rational(5,4))
