#!/usr/bin/env python3
"""Exact tests for the ordered initial-value transport and the marked residue.

Requires Python 3 and SymPy. Run python3 check_transport.py (N=2,3) or
python3 check_transport.py --max-rank 4. We work with u_i = c_i/h and
column vectors. A path is written in chronological order. At each step
its matrix multiplies the previous matrix on the LEFT and is evaluated
at the current tuple. Products are in the integral group algebra of S_N
with a common scalar denominator, so testing coefficients is equivalent
to checking the entire left regular matrix.

These tests concern the transport at the spectral origin and the local
residue pairing. They do not check global convergence of an integral.
"""
import argparse
from functools import lru_cache
from itertools import combinations
from math import factorial

import sympy as sp
from sympy.polys.rings import ring


def require(ok, message):
    if not ok:
        raise AssertionError(message)


def compose(p, q):
    """Product p after q, with permutation tuples recording images."""
    return tuple(p[t] for t in q)


def swap(a, i, j):
    b = list(a)
    b[i], b[j] = b[j], b[i]
    return tuple(b)


def test_rank(n):
    R, *u, k = ring(",".join([f"u{i+1}" for i in range(n)] + ["k"]), sp.ZZ)
    u = tuple(u)
    e = tuple(range(n))
    # P[i] for s_{i+1} interchanges entries N-i-1 and N-i (one-based).
    P = [swap(e, n-2-i, n-1-i) for i in range(n-1)]
    Q = e
    for p in P:
        Q = compose(p, Q)
    back = tuple(Q.index(i) for i in e)
    pi, invpi = "+", "-"
    simple = tuple(range(n-1))

    def inverse(word):
        return tuple(invpi if a == pi else pi if a == invpi else a
                     for a in reversed(word))

    @lru_cache(None)
    def path(word, start=u):
        z, A, D = start, {e: R.one}, R.one
        for i in word:
            if i == pi or i == invpi:
                if i == pi:
                    z, w = z[1:] + (z[0]+1,), Q
                else:
                    z, w = (z[-1]-1,) + z[:-1], back
                A = {compose(w, a): b for a, b in A.items()}
                continue
            d = z[i]-z[i+1]
            # T_i(d)=(d P_i-k)/(d-k), with one denominator for all entries.
            z = swap(z, i, i+1)
            B = {}
            for a, b in A.items():
                c = compose(P[i], a)
                B[a] = B.get(a, R.zero) - k*b
                B[c] = B.get(c, R.zero) + d*b
            A = {a: b for a, b in B.items() if b}
            D *= d-k
        require(D, ("vanishing denominator", n, word))
        return z, A, D

    def equals(left, right=(), start=u, tag=""):
        x, A, d = path(left, start)
        y, B, f = path(right, start)
        require(x == y, (tag, "wrong endpoint", x, y))
        for a in A.keys() | B.keys():
            b, c = A.get(a, R.zero), B.get(a, R.zero)
            require(b == c if d == f else b*f == c*d,
                    (tag, "matrix mismatch", n, left, right, a))

    # Direct tests of the Demazure initial equation at every simple wall.
    for i in simple:
        d = u[i]-u[i+1]
        _, A, D = path((i,))
        for a in (e, P[i]):
            rhs = D*d if a == P[i] else R.zero
            require((d-k)*A[a]+(k*D if a == e else R.zero) == rhs,
                    ("Demazure relation", i))
        equals((i, i), tag="inversion")
        z = list(u)
        z[i] = z[i+1]
        equals((i,), start=tuple(z), tag="equal neighbors")
    for i, j in combinations(simple, 2):
        if j == i+1:
            equals((i, j, i), (j, i, j), tag="braid")
        else:
            equals((i, j), (j, i), tag="disjoint swaps")
    for i in range(n-2):
        equals((pi, i), (i+1, pi), tag="cyclic relation")
    # pi, then s_{N-1}, then pi^{-1} is the affine reflection.
    wall = (pi, n-2, invpi)
    equals(wall+wall, tag="affine involution")
    if n > 2:
        for i in simple:
            s = (i,)
            if i in (0, n-2):
                equals(wall+s+wall, s+wall+s, tag="affine braid")
            else:
                equals(wall+s, s+wall, tag="affine distant swaps")

    # Move particle i left, rotate, then return it to its original slot.
    translate = [tuple(reversed(simple[:i])) + (pi,) + tuple(reversed(simple[i:]))
                 for i in range(n)]
    for i, ti in enumerate(translate):
        z, A, D = path(ti)
        require(z == tuple(t + int(i == j) for j, t in enumerate(u)),
                ("translation endpoint", i))
        require(sum(A.values(), R.zero) == D, ("trivial channel", i))
        equals(ti + inverse(ti), tag="translation inverse")
    for a, b in combinations(translate, 2):
        equals(a+b, b+a, tag="translation commutation")
    equals(sum(translate, ()), (pi,)*n, tag="central translation")
    z, A, D = path((pi,)*n)
    require(A == {e: D} and z == tuple(t+1 for t in u),
            "central shift must act by identity on the initial values")
    print(f"N={n}: affine transport and commuting shifts passed "
          f"({factorial(n)} regular rows, symbolic u,k)", flush=True)

    count = 0
    for i, j in combinations(range(n), 2):
        lead = tuple(reversed(simple[i+1:j]))
        reflection = lead + (i,) + inverse(lead)
        for m in range(-2, 3):
            # On u_i-u_j=m, conjugate the swap by shifting i by -m.
            move = (inverse(translate[i]) if m > 0 else translate[i])*abs(m)
            word = move + reflection + inverse(move)
            z = list(u)
            z[i] = z[j]+m
            equals(word, start=tuple(z), tag=("translated stabilizer", i, j, m))
            count += 1
        # A simultaneous intersection, with all labels equal modulo Z.
        z = tuple(u[0]+(a % 3) for a in range(n))
        m = (i % 3)-(j % 3)
        move = (inverse(translate[i]) if m > 0 else translate[i])*abs(m)
        equals(move+reflection+inverse(move), start=z, tag="common repeated orbit")
    print(f"N={n}: {count} ordinary/translated stabilizers and their common "
          "intersection passed", flush=True)


def test_residue():
    """Right crossing on a ramified double fiber, including one base jet."""
    d, q, a, b, c, e, den = sp.symbols("d q a b c e den")
    v = sp.symbols("v0:4")
    k = sp.symbols("k0:4")
    # Φ(d,v)=1/d+v0+v1*d+v2*d²+v3*d³+..., and similarly with k.
    def phi(series):
        return 1/d+sum(s*d**i for i, s in enumerate(series))

    # Reduce in d²=q modulo q² after taking the divided difference.
    def coordinates(x):
        p = sp.Poly(sp.cancel(x), d)
        return sp.Matrix([p.nth(i) + q*p.nth(i+2) for i in range(2)])

    def act(f):
        return (phi(v)*f-phi(k)*f.subs(d, -d))/den

    def adj(g):
        return (phi(v)*g+phi(k).subs(d, -d)*g.subs(d, -d))/den

    def matrix(T):
        return sp.Matrix.hstack(*(coordinates(T(f)) for f in (sp.S.One, d)))

    A, B = matrix(act), matrix(adj)
    J = sp.Matrix([[0, 1], [1, 0]])  # λ(a+b*d)=b
    expected = sp.Matrix([[v[0]-k[0], 2], [v[1]-k[1], v[0]+k[0]]])
    require((den*A.subs(q, 0)-expected).applyfunc(sp.cancel).is_zero_matrix,
            "marked matrix on double fiber")
    require((B-J*A.T*J).applyfunc(sp.cancel).is_zero_matrix, "residue transpose")
    f, g = a+d*b, c+d*e
    require(sp.cancel(coordinates(act(f)*g-f*adj(g))[1]) == 0, "residue identity")
    print("N=2: marked residue transpose passed through the first base jet (q²=0)")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--max-rank", type=int, choices=(2, 3, 4), default=3)
    args = parser.parse_args()
    for N in range(2, args.max_rank+1):
        test_rank(N)
    test_residue()
