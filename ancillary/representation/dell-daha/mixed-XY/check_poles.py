"""Exact checks of the pole filtration and residue normalization.

Use Python 3 and SymPy.  All finite Hecke calculations here are over the
rationals at t=2. The final alternation uses t=1. The script is independent
of the elliptic parameters because the residue pairing on the marked pencil
reduces to the ordinary constant term in the variables y_i.
"""
from itertools import combinations, permutations, product
from math import factorial

import sympy as sp


def basis(n, d):
    if n == 1:
        return [(d,)]
    return [(k,) + a for k in range(d+1) for a in basis(n-1, d-k)]


def hcat(cols, rows):
    return sp.Matrix.hstack(*cols) if cols else sp.zeros(rows, 0)


def hecke(mons, i, t):
    # T_i = t - (y_i-t y_{i+1})(1-s_i)/(y_i-y_{i+1}).
    index = {a: j for j, a in enumerate(mons)}
    T = t * sp.eye(len(mons))
    for j, a in enumerate(mons):
        r, s = a[i:i+2]
        sign = 1 if r > s else -1
        for k in range(abs(r-s)):
            b = list(a)
            b[i], b[i+1] = max(r, s)-k, min(r, s)+k
            T[index[tuple(b)], j] -= sign
            b[i] -= 1
            b[i+1] += 1
            T[index[tuple(b)], j] += t*sign
    return T


def mult_e(n, mons, k):
    # Matrix of multiplication by the kth elementary symmetric function.
    d = sum(mons[0])
    src = basis(n, d-k)
    M = sp.zeros(len(mons), len(src))
    index = {a: j for j, a in enumerate(mons)}
    for j, a in enumerate(src):
        for subset in combinations(range(n), k):
            b = tuple(u+int(i in subset) for i, u in enumerate(a))
            M[index[b], j] = 1
    return M


def gram(n, gens, t):
    # The monomial basis is orthonormal under CT f(y) h(y^{-1}).
    size = gens[0].rows
    G = sp.zeros(size)
    for w in permutations(range(n)):
        a = list(w)
        M = sp.eye(size)
        length = 0
        for j in range(n-1, 0, -1):
            k = a.index(j)
            while k < j:
                a[k], a[k+1] = a[k+1], a[k]
                M = gens[k]*M
                k += 1
                length += 1
        G += M.T*M/t**length
    for T in gens:
        assert T.T*G == G*T
    return G


def polynomial_columns(y, mons, polys):
    cols = []
    for f in polys:
        p = sp.Poly(f, *y)
        cols.append(sp.Matrix([p.coeff_monomial(a) for a in mons]))
    return hcat(cols, len(mons))


def n3_basis(y, t):
    S = 1+t+t**2
    e1 = sum(y)
    e2 = sum(a*b for a,b in combinations(y,2))
    return [[1], [y[i]-t**(2-i)*e1/S for i in range(2)],
            [sp.prod(y[j] for j in range(3) if j != i)-t**i*e2/S
             for i in range(2)],
            [sp.prod(a-t*b for a,b in combinations(y,2))]]


def action_on_span(L, T):
    # Use a square minor to find the action, then test the full inclusion.
    rows = list(L.T.rref()[1])
    A = L[rows, :].inv()*(T*L)[rows, :]
    assert T*L == L*A
    return A


def section(n, t):
    y = sp.symbols(f'y1:{n+1}')
    artin = list(product(*(range(i+1) for i in range(n))))
    total = 0
    blocks = {}
    print(f'N={n}, t={t}, exact rational arithmetic')
    for d in range(n*(n-1)//2 + 1):
        mons = basis(n, d)
        size = len(mons)
        gens = [hecke(mons, i, t) for i in range(n-1)]
        G = gram(n, gens, t)
        # Rows of Q span the annihilator of I_d, giving quotient coordinates.
        J = hcat([mult_e(n, mons, k) for k in range(1, min(n, d)+1)], size)
        Q = hcat(J.T.nullspace(), size).T
        assert Q.rows == sum(sum(a) == d for a in artin)
        prev = []
        lifts = []
        dims = []
        for m in range(min(n-1, d)+1):
            idx = [k for k,a in enumerate(mons) if max(a) <= m]
            if not idx:
                continue
            # Restricted Q has kernel F_{d,m} intersect I_d.
            kernel = Q[:, idx].nullspace()
            lower = [sp.eye(len(idx))[:, idx.index(k)] for k in prev]
            K = hcat(kernel+lower, len(idx))
            reduced = hcat((K.T*G[idx, idx]).nullspace(), len(idx))
            assert K.T*G[idx, idx]*reduced == sp.zeros(K.cols, reduced.cols)
            L = sp.eye(size)[:, idx]*reduced
            assert L.cols == Q[:, idx].rank()-Q[:, prev].rank()
            if L.cols:
                for T in gens:
                    action_on_span(L,T)
                lifts.append(L)
                dims.append(f'm={m}: {L.cols}')
                blocks[d,m] = (L, gens, mons, Q, G)
            prev = idx
        B = hcat(lifts,size)
        assert B.cols == Q.rows and (Q*B).det() != 0
        if n == 3:
            ref = polynomial_columns(y, mons, n3_basis(y,t)[d])
            assert ref.rank() == B.cols == B.row_join(ref).rank()
        print(f'  degree {d}: '+', '.join(dims))
        total += B.cols
    assert total == factorial(n)
    print(f'  PASS: self-adjoint generators, orthogonal lifts, Hecke stability, dimension {total}')
    if n == 3:
        print('  PASS: span agrees in every degree with 1, ell_1, ell_2, q_1, q_2, d_t')
    return blocks


def ambiguity(blocks):
    # Exhibit lifts differing by e2 times a Hecke map L_{4,2} -> L_{2,1}.
    L, gens, mons, Q, G = blocks[4,2]
    M, gens2, _, _, _ = blocks[2,1]
    A = [action_on_span(L, T) for T in gens]
    B = [action_on_span(M, U) for U in gens2]
    # Row-major vectorization of B_i C = C A_i.
    constraints = sp.Matrix.vstack(*[
        sp.kronecker_product(b,sp.eye(L.cols))
        -sp.kronecker_product(sp.eye(M.cols),a.T) for a,b in zip(A,B)])
    hom = constraints.nullspace()
    assert len(hom) == 1
    C = hom[0].reshape(M.cols, L.cols)
    shift = mult_e(4, mons, 2)*M*C
    assert shift.rank() == 2 and Q*shift == sp.zeros(Q.rows,L.cols)
    assert all(max(a) <= 2 for i,a in enumerate(mons) if any(shift[i,:]))
    for T,a in zip(gens,A):
        assert T*(L+shift) == (L+shift)*a
    assert Q*(L+shift) == Q*L
    assert L.T*G*shift == sp.zeros(L.cols)
    assert (L+shift).T*G*shift != sp.zeros(L.cols)
    print('  PASS: dim Hom_H(L_{4,2}, L_{2,1})=1, rank of e2 perturbation=2')
    print('  PASS: perturbed lifts keep pole bound, quotient and Hecke action, lose orthogonality')


def alternation():
    y = a,b,c,d = sp.symbols('a b c d')
    f = (a**2-b**2)*(c**2-d**2)
    g = (a-c)*(b-d)
    fg = sp.Poly(f*g,*y)
    ans = 0
    for w in permutations(range(4)):
        length = sum(w[i] < w[j] for i,j in combinations(range(4),2))
        ans += (-1)**length*fg.coeff_monomial(w)
    assert ans == -12
    print('N=4, t=1. PASS: Alt(f g)/Vandermonde = -12')


if __name__ == '__main__':
    section(3,sp.Integer(2))
    ambiguity(section(4,sp.Integer(2)))
    alternation()
