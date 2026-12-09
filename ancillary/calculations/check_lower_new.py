"""Exact canonical type-A pencils, Bethe normalizations and the four lower limits."""
from fractions import Fraction as F
from itertools import combinations
from collections import Counter
from math import prod
import json

ONE = F(1)
H = F(3, 7)
C = [F(1, 7), F(4, 3), F(-5, 8), F(17, 6)]
P = [F(2, 5), F(-7, 11), F(9, 4), F(14, 9)]
A, B = F(2, 9), F(3, 13)
POINTS = [F(13, 9), F(3, 7), F(-5, 11), F(-9, 8), F(23, 17)]
counts = Counter()


def equal(group, lhs, rhs):
    if lhs != rhs:
        raise AssertionError((group, lhs, rhs))
    counts[group] += 1


def det(matrix):
    a = [row[:] for row in matrix]
    value = ONE
    for j in range(len(a)):
        pivot = next((i for i in range(j, len(a)) if a[i][j]), None)
        if pivot is None:
            return F(0)
        if pivot != j:
            a[pivot], a[j] = a[j], a[pivot]
            value = -value
        value *= a[j][j]
        for i in range(j + 1, len(a)):
            factor = a[i][j] / a[j][j]
            for k in range(j + 1, len(a)):
                a[i][k] -= factor * a[j][k]
    return value


def vdm(nodes):
    return prod(y - x for x, y in combinations(nodes, 2))


def lagrange(x, j, u):
    return prod((u - t) / (x[j] - t) for k, t in enumerate(x) if k != j)


def derivative(x, j, u):
    return sum(prod(u - t for k, t in enumerate(x) if k not in (j, d))
               for d in range(len(x)) if d != j) / prod(
                   x[j] - t for k, t in enumerate(x) if k != j)


def square_matrix(c, p, a, b):
    q = 1 + a * b * H
    def entry(i, j):
        if a:
            arg = (c[i] - a * H) / q
            return ((1 + a*p[i]) * lagrange(c, j, arg) - int(i == j)) / a
        return int(i == j)*p[i] - H*(1+b*c[i])*derivative(c, j, c[i])
    return [[entry(i, j) for j in range(len(c))] for i in range(len(c))]


def char(matrix, u):
    return det([[u * int(i == j) - v for j, v in enumerate(row)]
                for i, row in enumerate(matrix)])


def transformed_minor(c, p, u, a, b):
    q = 1 + a*b*H
    k = len(c)
    rows = []
    for ci, pi in zip(c, p):
        slope, const = ONE, -pi
        vals = []
        for _ in range(k):
            vals.append(slope*u + const)
            slope, const = ((ci + a*H*(1+b*ci))*slope,
                            ci*const + H*(1+b*ci)*slope)
        rows.append(vals)
    return det(rows) / (vdm(c)*q**(k*(k-1)//2))


def native_minor(c, p, u, a, b):
    # Independent row expressions at 5, 7, 8 and 9.
    k = len(c)
    if a and b:
        q = 1 + a*b*H
        xi = [1+b*t for t in c]
        rows = [[xi[i]**j * (q**j*(1+a*u)-(1+a*p[i])) for j in range(k)]
                for i in range(k)]
        return det(rows) / (a**k*vdm([q*t for t in xi]))
    if a:
        x = [ci/(a*H) for ci in c]
        rows = [[(x[i]+1)**j*(1+a*u)-x[i]**j*(1+a*p[i]) for j in range(k)]
                for i in range(k)]
        return det(rows) / (a**k*vdm(x))
    if b:
        xi = [1+b*t for t in c]
        rows = [[xi[i]**j*(u-p[i]+j*b*H) for j in range(k)] for i in range(k)]
        return det(rows) / vdm(xi)
    rows = [[ci**j*(u-pi) + (j*H*ci**(j-1) if j else 0) for j in range(k)]
            for ci,pi in zip(c,p)]
    return det(rows) / vdm(c)


def check_pencils_and_minors():
    for rank in (2, 3, 4):
        c, p = C[:rank], P[:rank]
        for a,b in ((A,B), (A,0), (0,B), (0,0)):
            a,b=F(a),F(b)
            matrix = square_matrix(c,p,a,b)
            equal("characteristic polynomial via all coefficients",
                  [char(matrix,u) for u in POINTS[:rank+1]],
                  [native_minor(c,p,u,a,b) for u in POINTS[:rank+1]])
            for k in range(1,rank+1):
                for idx in combinations(range(rank), k):
                    nodes = [c[i] for i in idx]
                    momenta = [p[i] for i in idx]
                    equal("mixed difference and differential Wronskian minor polynomials",
                          [transformed_minor(nodes,momenta,u,a,b) for u in POINTS[:k+1]],
                          [native_minor(nodes,momenta,u,a,b) for u in POINTS[:k+1]])


def check_adjacent():
    # Raw unscaled normalized minors check both shift directions independently.
    q, eps = F(12,11), F(2,7)
    n = 4
    u = POINTS[0]

    def minor(indices, z, op):
        vals = []
        for i in indices:
            x, p = C[i], P[i]
            if op in ("XXZ","XXX"):
                shifts = [q**j*z if op=="XXZ" else z+j*eps for j in range(len(indices))]
                row = [x**j*(w-p) for j,w in enumerate(shifts)]
            elif op == "trigonometric Gaudin":
                row = [(x+1)**j*z-x**j*p for j in range(len(indices))]
            else:
                row = [x**j*(z-p)+(j*x**(j-1) if j else 0) for j in range(len(indices))]
            vals.append(row)
        return det(vals)/vdm([C[i] for i in indices])

    for op in ("XXZ","XXX","rational Gaudin","trigonometric Gaudin"):
        for i in range(1,n):
            first = list(range(i))
            swap = first[:-1] + [i]
            d = C[i]-C[i-1]
            m = lambda I,x: minor(I,x,op)
            if op in ("XXZ","XXX"):
                shift = q*u if op=="XXZ" else u+eps
                lhs = C[i]*m(first,u)*m(swap,shift)-C[i-1]*m(first,shift)*m(swap,u)
                rhs = d*m(list(range(i+1)),u)*m(first[:-1],shift)
            else:
                xs = POINTS[:i+1]
                def d_minor(I):
                    return sum(derivative(xs,j,u)*m(I,x) for j,x in enumerate(xs))
                v = u if op=="trigonometric Gaudin" else ONE
                lhs = (v*(m(first,u)*d_minor(swap)-m(swap,u)*d_minor(first))
                       +d*m(first,u)*m(swap,u))
                rhs = d*m(list(range(i+1)),u)*m(first[:-1],u)
            equal("adjacent normalized identities",lhs,rhs)
        root = P[0]
        lam = lambda z: m([0,1],z)
        if op=="XXZ":
            equal("two-particle Bethe conditions",lam(root)/lam(root/q),q*C[0]/C[1])
        elif op=="XXX":
            equal("two-particle Bethe conditions",lam(root)/lam(root-eps),C[0]/C[1])
        else:
            xs = POINTS[:3]
            dlog = sum(derivative(xs,j,root)*lam(x) for j,x in enumerate(xs))/lam(root)
            delta = C[1]-C[0]
            wanted = (1-delta)/root if op=="trigonometric Gaudin" else -delta
            equal("two-particle Bethe conditions",dlog,wanted)


if __name__ == "__main__":
    check_pencils_and_minors()
    check_adjacent()
    print(json.dumps({"arithmetic": "exact rational", "ranks": [2,3,4],
                      "total": sum(counts.values()), "comparisons": counts,
                      "maximum_error": 0}, indent=2))
