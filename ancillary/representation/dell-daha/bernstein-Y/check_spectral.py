#!/usr/bin/env python3
"""Exact rank-three verification of the spectral Bernstein construction.

Run with python3 check_spectral.py (requires SymPy).  The central variables
e1, e2, e3 are independent.  The computation verifies identities under any
commuting substitution, without assuming a particular joint eigenbasis.
"""
from functools import lru_cache
from itertools import combinations, permutations

import sympy as sp
from sympy.polys.matrices import DomainMatrix as DM


def check(condition, name):
    if not condition:
        raise AssertionError(name)
    print("PASS  " + name)


R = sp.QQ.poly_ring("t", "e1", "e2", "e3")
t, e1, e2, e3 = R.gens
S = 1 + t + t**2
I = DM.eye(6, R).to_dense()
powers = [(0, 0), (1, 0), (0, 1), (1, 1), (0, 2), (1, 2)]


@lru_cache(None)
def reduce_pair(i, j):
    """Coordinates of y2^i y3^j after eliminating y1 = e1 - y2 - y3."""
    if i >= 2:
        # y2^2 = (e1 - y3)y2 - e2 + e1 y3 - y3^2
        parts = [(e1, i-1, j), (-1, i-1, j+1), (-e2, i-2, j),
                 (e1, i-2, j+1), (-1, i-2, j+2)]
    elif j >= 3:
        parts = [(e1, i, j-1), (-e2, i, j-2), (e3, i, j-3)]
    else:
        return tuple(R.one if (i, j) == p else R.zero for p in powers)
    return tuple(sum(c * reduce_pair(a, b)[k] for c, a, b in parts)
                 for k in range(6))


def matrix_from_columns(columns):
    return DM.from_list([list(c) for c in columns], R).transpose().to_dense()


def center_ok(matrices, denominator):
    a, b, c = matrices
    return (a+b+c == I.scalarmul(denominator*e1)
            and a*b+a*c+b*c == I.scalarmul(denominator**2*e2)
            and a*b*c == I.scalarmul(denominator**3*e3))


print("N=3, exact identities over QQ[t,e1,e2,e3] with denominators cleared")
A2 = matrix_from_columns(reduce_pair(i+1, j) for i, j in powers)
A3 = matrix_from_columns(reduce_pair(i, j+1) for i, j in powers)
A1 = I.scalarmul(e1) - A2 - A3
A = (A1, A2, A3)
check(all(a*b == b*a for a, b in combinations(A, 2)) and center_ok(A, R.one),
      "Polynomial multiplication in the Artin basis and all elementary sums")

# B has the columns S times (1,l1,l2,q1,q2,d) in the Artin basis.
d = (A1-A2.scalarmul(t))*(A1-A3.scalarmul(t))*(A2-A3.scalarmul(t))
basis = (I.scalarmul(S), A1.scalarmul(S)-I.scalarmul(t**2*e1),
         A2.scalarmul(S)-I.scalarmul(t*e1), (A2*A3).scalarmul(S)-I.scalarmul(e2),
         (A1*A3).scalarmul(S)-I.scalarmul(t*e2), d.scalarmul(S))
B = matrix_from_columns((row[0] for row in h.to_list()) for h in basis)
adj, det = B.adj_det()
check(det == S**6*(1+t)*S,
      "det(1,l1,l2,q1,q2,d) = (1+t)(1+t+t^2) in the Artin basis")
# The following M_i are D times the actual multiplication matrices.
D = (1+t)*S**2
M = tuple((adj*a*B).applyfunc(lambda c: c.exquo(S**5)) for a in A)
check(all(B*m == (a*B).scalarmul(D) for m, a in zip(M, A)),
      "Clearing (1+t)(1+t+t^2)^2 gives polynomial multiplication matrices")
check(all(a*b == b*a for a, b in combinations(M, 2)),
      "All three pairwise commutators vanish")
check(center_ok(M, D), "Elementary symmetric functions are e1 I, e2 I, e3 I")

T1 = DM.from_list([[t,0,0,0,0,0], [0,t-1,1,0,0,0], [0,t,0,0,0,0],
                   [0,0,0,0,t,0], [0,0,0,1,t-1,0], [0,0,0,0,0,-1]], R)
T2 = DM.from_list([[t,0,0,0,0,0], [0,t,-t,0,0,0], [0,0,-1,0,0,0],
                   [0,0,0,t,-1,0], [0,0,0,0,-1,0], [0,0,0,0,0,-1]], R)
T = (T1, T2)

# Independent check on polynomials, before passing to the central quotient.
z = sp.symbols("y1:4")
u = sp.Symbol("t")
s = 1 + u + u**2
p1 = sum(z)
p2 = sum(a*b for a,b in combinations(z, 2))
hs = [s, s*z[0]-u**2*p1, s*z[1]-u*p1,
      s*z[1]*z[2]-p2, s*z[0]*z[2]-u*p2,
      s*sp.prod(a-u*b for a,b in combinations(z, 2))]
for i, op in enumerate(T):
    a, b = z[i:i+2]
    rhs = sp.Matrix([hs]) * op.to_Matrix()
    for j, h in enumerate(hs):
        lhs = (a-b)*u*h - (a-u*b)*(h-h.xreplace({a:b, b:a}))
        if sp.expand(lhs - (a-b)*rhs[j]) != 0:
            raise AssertionError((i, j, "spectral Hecke action"))
check(True, "Spectral Hecke action on every basis element for both generators")
check(all(op*op == op.scalarmul(t-1)+I.scalarmul(t) for op in T)
      and T1*T2*T1 == T2*T1*T2, "Hecke quadratic and braid relations")
sym = I+T1+T2+T1*T2+T2*T1+T1*T2*T1
check(sym.to_Matrix() == sp.diag((1+u)*s,0,0,0,0,0).applyfunc(sp.expand),
      "Finite Hecke symmetrizer projects onto the first basis vector")
check(all(op*M[i+1]*op == M[i].scalarmul(t) for i, op in enumerate(T)),
      "Second Bernstein relations T_i M_{i+1} T_i = t M_i")
check(T1*M[2] == M[2]*T1 and T2*M[0] == M[0]*T2,
      "Nonadjacent generators commute")

# Exact rational test in the position chart, independent of spectral labels.
v = sp.Rational(7,3)
orbit = list(permutations((sp.Integer(2), sp.Integer(3), sp.Integer(5))))
P = sp.Matrix([[h.subs(dict(zip(z, (1/x for x in point))) | {u:v}) for h in hs]
               for point in orbit])
Pinv = P.inv()
positions = []
for i, op in enumerate(T):
    L = sp.zeros(6)
    for k, point in enumerate(orbit):
        a, b = point[i:i+2]
        c = (v*a-b)/(a-b)
        swapped = point[:i]+(b,a)+point[i+2:]
        L[k,k], L[k,orbit.index(swapped)] = v-c, c
    positions.append(L)
    if L*P != P*op.to_Matrix().subs(u,v):
        raise AssertionError("position Hecke action")
check(True, "Reciprocal position chart intertwines the two Hecke actions")
X = [sp.diag(*(point[j] for point in orbit)) for j in range(3)]
check(all(L*X[i]*L == v*X[i+1] for i,L in enumerate(positions)),
      "First Bernstein relations for the ordinary position operators")
values = (11,31,17)
params = dict(zip(sp.symbols("e1:4"), values)) | {u:v}
Y = [P*m.to_Matrix().subs(params)*Pinv/((1+v)*(1+v+v**2)**2) for m in M]
check(all(L*Y[i+1]*L == v*Y[i] for i,L in enumerate(positions))
      and all(a*b == b*a for a,b in combinations(Y,2)),
      "Independent position and spectral data give commuting Bernstein operators")
spherical = sp.ones(6,1)
a,b,c = Y
check(all(H*spherical == val*spherical
          for H,val in zip((a+b+c, a*b+a*c+b*c, a*b*c),values)),
      "Spherical restriction in position coordinates gives all three prescribed values")
