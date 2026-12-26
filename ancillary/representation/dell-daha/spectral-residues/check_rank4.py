"""Exact rank-four crossing certificates for Appendix F.

Run python3 -B check_rank4.py with SymPy and assertions enabled. We use
the filtered orthogonal finite Hecke section of Section 1.13. The code
uses only matrices over the rationals. Each nonzero value certifies
nonvanishing over the generic parameter field.

We take Q = 3, t = 2, omega = 0, u descending by color in the active
slots, y = (Q u_1,u_2,u_3,u_4/Q), v = reverse(u). The input
  f(z) = product_i product_{d in u, d != v_i} (z_i-d)/(v_i-d)
retains multiplicities. It has value 1 on v and vanishes on the full
local rings of every other ordering, since each slot satisfies the
monic polynomial with root multiset u. Its derivatives at v are kept.

The transfer coefficient from y to the unordered target u is B_1^{14}.
The transfer functional phi applies b(y) to the coefficients of f in
the frozen b basis over e(u). D_i differentiates y_i and y_{i+1} with
opposite logarithmic velocities when u_i=u_{i+1}. This annihilates all
e_j(u) at that point, so the vector of frozen coefficients has zero
derivative. On the two repeated-color rows where phi=0 only D_i b(y) contributes.
"""

from functools import lru_cache
from itertools import combinations, combinations_with_replacement, permutations, product
from math import prod

import sympy as S

n = 4
t, Q = S.Integer(2), S.Integer(3)
art = list(product(*[range(i + 1) for i in range(n)]))
dim = len(art)
zero = (0,) * n
I = S.eye(dim)


def reducer(u):
    """Artin basis reduction modulo e(z)=e(u), including repeated letters.

    The coefficient of T^(i+1) in product_j (1-u_j T) divided by
    product_{j>=i}(1-z_j T) vanishes in the fiber algebra (zero-based
    i). These monic triangular equations give successive degrees i+1.
    """
    E = [sum(prod(v) for v in combinations(u, m)) for m in range(n + 1)]

    @lru_cache(None)
    def red(a):
        if a in art:
            return I[:, art.index(a)]
        i = next(j for j, x in enumerate(a) if x > j)
        out = S.zeros(dim, 1)
        for m in range(i + 2):
            if not E[m]:
                continue
            for tail in combinations_with_replacement(range(i, n), i + 1 - m):
                if m == 0 and tail[-1] == i:
                    continue
                z = list(a)
                z[i] -= i + 1
                for j in tail:
                    z[j] += 1
                out -= (-1)**m * E[m] * red(tuple(z))
        return out
    return red


def section():
    """Return polynomial coefficient dictionaries for an orthogonal lift.

    The reductions at zero compute I intersect F_{d,m} as a kernel.
    In the monomial basis of F_{d,m}, use the Gram matrix
    sum_w t^(-length(w)) L_w^T L_w. Take the orthogonal complement
    of that kernel plus all monomials of maximum exponent below m.
    """
    red = reducer(zero)
    basis = []
    for d in range(n * (n-1) // 2 + 1):
        for m in range(n):
            A = [a for a in product(range(m+1), repeat=n) if sum(a) == d]
            if not A:
                continue
            r = len(A)
            Id = S.eye(r)
            H = S.Matrix.hstack(*map(red, A))
            c = H.nullspace() + [Id[:, j] for j, a in enumerate(A) if max(a) < m]
            if len(c) >= r and S.Matrix.hstack(*c).rank() == r:
                continue
            L = []
            for i in range(n-1):
                M = t * Id
                for j, a in enumerate(A):
                    x, z = a[i:i+2]
                    for l in range(abs(x-z)):
                        b = list(a)
                        b[i], b[i+1] = max(x,z) - l, min(x,z) + l
                        M[A.index(tuple(b)), j] += -1 if x > z else 1
                        b[i] -= 1
                        b[i+1] += 1
                        M[A.index(tuple(b)), j] += t if x > z else -t
                assert M * M == (t-1) * M + t * Id
                L.append(M)
            gram = S.zeros(r, r)
            for w in permutations(range(n)):
                T = Id
                w = list(w)
                mult = S.Integer(1)
                while w != sorted(w):
                    i = next(i for i in range(n-1) if w[i] > w[i+1])
                    w[i], w[i+1] = w[i+1], w[i]
                    T = T * L[i]
                    mult /= t
                gram += mult * T.T * T
            assert all(gram * T == T.T * gram for T in L)
            null = (S.Matrix.hstack(*c).T * gram).nullspace() if c else Id.columnspace()
            for v in null:
                basis.append({a: b for a, b in zip(A,v) if b})
    assert len(basis) == dim
    def column(b):
        return sum((c * red(a) for a, c in b.items()), S.zeros(dim, 1))
    assert S.Matrix.hstack(*map(column, basis)).rank() == dim
    return basis


def beam(y):
    """Equation (E.3) with h=1, l=4, r=1 and omega=0."""
    u = list(y)
    u[0] /= Q
    u[-1] *= Q
    yp = list(y)
    yp[-1] *= Q
    c = t**(1-n) * prod((t*y[-1] - x)/(y[-1] - x) for x in y[:-1])
    c *= prod((yp[0] - t*x)/(yp[0] - x) for x in yp[1:])
    return -c * (1-t) * (1-Q**2*y[-1]/(t*y[0])) * (sum(y)-sum(u)) / (
        (1-Q) * (1-Q*y[-1]/y[0]))


def test(u, basis, expected_phi, slot=None, expected_derivative=None):
    y = list(u)
    y[0] *= Q
    y[-1] /= Q
    v = u[::-1]
    assert beam(y) != 0
    red = reducer(u)
    V = S.Matrix.hstack(*[
        sum((c * red(a) for a,c in b.items()), S.zeros(dim, 1)) for b in basis
    ])
    # Multiplication by each z_i on the complete, possibly nonreduced fiber.
    adj = []
    for i in range(n):
        mat = S.Matrix.hstack(*[
            red(tuple(k + int(i == j) for j,k in enumerate(a))) for a in art
        ])
        adj.append(mat)
        assert prod((mat - d*I for d in u), start=I) == S.zeros(dim)
    vector = I[:,0]
    for i,r in enumerate(v):
        for d in u:
            if d != r:
                vector = (adj[i] - d*I) * vector / (r-d)
    frozen = V.inv() * vector

    def transfer(weight):
        row = S.Matrix([[sum(
            c * prod(x**j for x,j in zip(y,a)) * weight(a)
            for a,c in b.items()) for b in basis]])
        return (row * frozen)[0]

    scalar = transfer(lambda a: 1)
    assert scalar == expected_phi
    print(f"u={u}, B={beam(y)}, phi={scalar}", end="")
    if slot is not None:
        j = slot-1
        assert scalar == 0 and u[j] == u[j+1]
        derivative = transfer(lambda a: a[j] - a[j+1])
        assert derivative == expected_derivative != 0
        print(f", D_{slot} phi={derivative}", end="")
    print()


if __name__ == '__main__':
    if not __debug__:
        raise SystemExit("Please enable Python assertions.")
    basis = section()
    print("Orthogonal filtered section, 24 independent coinvariant columns.")
    print("Six connected repeated-color profiles")
    for data, phi, slot, derivative in [
        ("2210", 0, 1, S.Rational(704,3645)),
        ("2110", S.Rational(-512,1215), None, None),
        ("2100", 0, 3, S.Rational(704,3645)),
        ("1110", S.Rational(-4,9), None, None),
        ("1100", S.Rational(80,4473), None, None),
        ("1000", S.Rational(-4,9), None, None)
    ]:
        test(tuple(t**int(c) for c in data), basis, phi, slot, derivative)
    print("Repeated triples with a separated spectator")
    test(tuple(map(S.Integer, (2,2,5,1))), basis, S.Rational(-796,729))
    test(tuple(map(S.Integer, (2,5,1,1))), basis, S.Rational(87097,120771))
    print("Distinct four-string, negative control")
    test(tuple(t**i for i in (3,2,1,0)), basis, 0)
    print("All exact identities passed.")
