#!/usr/bin/env python3
"""Exact small-rank tests of the ordered collision kernel.

Run python3 check_ordered.py with SymPy. The differential scale is h=1.
We work at omega=0 in the logarithmic KZ frame, x_i=log Y_i. All
coefficients are rational. Truncation is by total degree in x.
Group algebra coefficients test the full regular representation at once.
The independent scalar check uses the Dirichlet interlacing recursion.
"""
from itertools import combinations, permutations
from math import factorial, prod

from sympy import QQ
from sympy.polys.rings import ring

R, X, Y, Z = ring("X,Y,Z", QQ)
K = QQ(2, 7)


def require(ok, message):
    if not ok:
        raise AssertionError(message)


def trunc(f, degree):
    return R.from_dict({a: v for a, v in f.items() if sum(a) <= degree})


def exchange(seq, i, j):
    a = list(seq)
    a[i], a[j] = a[j], a[i]
    return tuple(a)


def parity(p):
    return (-1)**sum(a > b for a, b in combinations(p, 2))


def combine(*terms):
    return {p: sum((f[p]*c for c, f in terms), R.zero) for p in terms[0][1]}


class Ordered:
    def __init__(self, n, k, degree):
        self.n, self.k, self.degree = n, k, degree
        self.x = (X, Y, Z)[:n]
        self.id = tuple(range(n))
        self.group = list(permutations(self.id))
        self.pairs = list(combinations(self.id, 2))
        # B_ij = [j<i] - 1/(1-exp(-(x_i-x_j))) + 1/(x_i-x_j).
        # For i<j the coefficients through degree 6 are as follows.
        require(0 <= degree <= 7, "increase B_ij expansion")
        self.B = {}
        for i, j in self.pairs:
            d = self.x[i]-self.x[j]
            self.B[i, j] = -R.one/2 - d/12 + d**3/720 - d**5/30240
        self.cache = {}

    def flip(self, f, i, j, coordinates=True, right=False):
        # P_ij on the left acts on values of the indexing permutation.
        # Right multiplication permutes positions instead.
        s = exchange(self.id, i, j)
        answer = {}
        for p, v in f.items():
            q = exchange(p, i, j) if right else tuple(s[t] for t in p)
            answer[q] = v.compose({self.x[i]: self.x[j], self.x[j]: self.x[i]}) if coordinates else v
        return answer

    def polar(self, f):
        # T = sum(P_ij - P_ij s_ij^x), the radial polar correction.
        terms = []
        for i, j in self.pairs:
            terms.extend([(1, self.flip(f, i, j, False)), (-1, self.flip(f, i, j))])
        return combine(*terms)

    def radial_inverse(self, m, rhs):
        # The class sum of transpositions commutes with the simultaneous
        # class sum. Their difference has these possible eigenvalues.
        spectrum = (-2, 0, 2) if self.n == 2 else (-6, -3, 0, 3, 6)
        # Neumann polynomial modulo prod_{a in spectrum}(T-a).
        # If P denotes this polynomial and b=-m/k, then
        # (m+kT)^(-1) = (P(b)-P(T))/((m+kT)P(b)).
        b = -QQ(m)/self.k
        coeff = [QQ.one]
        for a in spectrum:
            coeff = [(-a*(coeff[j] if j < len(coeff) else 0)
                      + (coeff[j-1] if j else 0)) for j in range(len(coeff)+1)]
        q = [coeff[-1]]
        for a in reversed(coeff[1:-1]):
            q.append(a+b*q[-1])
        current = rhs
        for a in q[1:]:
            current = combine((1, self.polar(current)), (a, rhs))
        return combine((-1/(self.k*(coeff[0]+b*q[-1])), current))

    def kernel(self, u):
        if u in self.cache:
            return self.cache[u]
        # Initial value is the identity matrix, before qKZ transport.
        g = {p: R.one if p == self.id else R.zero for p in self.group}
        linear = sum((v*x for v, x in zip(reversed(u), self.x)), R.zero)
        for m in range(1, self.degree+1):
            rhs = {p: linear*f for p, f in g.items()}
            for i, j in self.pairs:
                b = self.k*(self.x[i]-self.x[j])*self.B[i, j]
                for p, f in self.flip(g, i, j).items():
                    rhs[p] -= b*f
            rhs = {p: R.from_dict({a: v for a, v in f.items() if sum(a) == m})
                   for p, f in rhs.items()}
            g = combine((1, g), (1, self.radial_inverse(m, rhs)))
        self.cache[u] = g
        return g

    def w_minus(self, g, i, center, degree):
        i = self.n - 1 - i
        x = self.x[i]
        wg = {p: v.diff(x)-center*v for p, v in g.items()}
        for j, y in enumerate(self.x):
            if i == j:
                continue
            a, b = sorted((i, j))
            regular = self.B[a, b]*(1 if i < j else -1)
            Pf = self.flip(g, i, j, False)
            Sf = self.flip(g, i, j)
            for p in g:
                wg[p] += self.k*((Pf[p]-Sf[p]).exquo(x-y)+regular*Sf[p])
        return {p: trunc(f, degree) for p, f in wg.items()}

    def verify(self, u):
        g = self.kernel(u)
        # Check each first-order equation separately using polynomial
        # exact division. Only the radial sum was used for construction.
        for i in self.id:
            require(not any(self.w_minus(g, i, u[i], self.degree-1).values()), "w equation")

        # Invert the spherical projection even at a collision.
        projected = {p: R.zero for p in g}
        for r in self.group:
            swap = {x: self.x[r[i]] for i, x in enumerate(self.x)}
            for p, f in g.items():
                projected[tuple(r[i] for i in p)] += f.compose(swap)
        degree = self.degree
        for i, j in self.pairs:
            degree -= 1
            projected = self.w_minus(projected, i, u[j], degree)
        value = prod(u[i]-u[j]+self.k for i, j in self.pairs)
        require(value and projected == {p: value*trunc(f, degree) for p, f in g.items()},
                "inverse spherical projection")

        # G(su) (dP-k) = (d S^x-k) G(u), d = u_i-u_{i+1}.
        for i in range(self.n-1):
            a, b = self.n-2-i, self.n-1-i
            d = u[i]-u[i+1]
            gs = self.kernel(exchange(u, i, i+1))
            left = combine((d, self.flip(gs, a, b, False, True)), (-self.k, gs))
            right = combine((d, self.flip(g, a, b)), (-self.k, g))
            require(left == right, "finite transport")
        # pi^Y=S'_{N-1}...S'_1 Y_N, where S'_i reverses indices.
        left = self.kernel(u[1:]+(u[0]+1,))
        expx = sum((self.x[-1]**m/factorial(m) for m in range(self.degree+1)), R.zero)
        right = {p: trunc(expx*v, self.degree) for p, v in g.items()}
        for a in range(self.n-1):
            left = self.flip(left, a, a+1, False, True)
        for a in reversed(range(self.n-1)):
            right = self.flip(right, a, a+1)
        require(left == right, "cyclic transport")

    def projection(self, u, sign=False):
        f = sum((v*(parity(p) if sign else 1) for p, v in self.kernel(u).items()), R.zero)
        return sum((f.compose({x: self.x[p[i]] for i, x in enumerate(self.x)})
                    * (parity(p) if sign else 1) for p in self.group), R.zero)/factorial(self.n)


def rising(a, m):
    return prod((a+j for j in range(m)), start=QQ.one)


def dirichlet_child(top, child_poly, k):
    """Expected symmetric polynomial on child roots (one or two variables)."""
    n = len(top)
    weights = (X, Y, Z)[:n]
    e1 = sum((v*(sum(top)-top[i]) for i, v in enumerate(weights)), R.zero)
    if n == 2:
        f = child_poly.compose({X: e1})
    else:
        e2 = sum((v*prod(top[:i]+top[i+1:]) for i, v in enumerate(weights)), R.zero)
        # Descend a symmetric polynomial in X,Y via Newton's recursion.
        require(child_poly == child_poly.compose({X: Y, Y: X}), "child symmetry")
        p = [R(2), e1]
        f = R.zero
        for (a, b, _), c in child_poly.items():
            if a < b:
                continue
            while len(p) <= a-b:
                p.append(e1*p[-1]-e2*p[-2])
            f += c*(e2**b if b else R.one)*(p[a-b] if a > b else R.one)
    return sum((v*prod(rising(k, m) for m in exps)/rising(n*k, sum(exps))
                for exps, v in f.items()), QQ.zero)


def link(top, u, k, degree, child):
    """Row tilt and exponential as a series in a common scale on x."""
    bottom = (X, Y)[:len(top)-1]
    log = {1: u[0]*(sum(top)-sum(bottom))}
    for m, a in [(2, QQ(1, 24)), (4, QQ(-1, 2880)), (6, QQ(1, 181440))]:
        if m > degree:
            break
        log[m] = (k-1)*a*(sum((x-y)**m for x in top for y in bottom)
                            - sum((x-y)**m for x, y in combinations(top, 2))
                            - sum((x-y)**m for x, y in combinations(bottom, 2)))
    coeff = [R.one]
    for m in range(1, degree+1):
        coeff.append(sum((j*v*coeff[m-j] for j, v in log.items() if j <= m), R.zero)/m)
    return [dirichlet_child(top, sum((child[j]*coeff[m-j] for j in range(m+1)), R.zero), k)
            for m in range(degree+1)]


def interlacing(top, u, k, degree):
    child = [R.one] + [(X*u[-1])**m/factorial(m) for m in range(1, degree+1)]
    if len(u) == 3:
        # Recover homogeneous two-variable polynomials by interpolation.
        import sympy as sp
        vals = [link((QQ(j), QQ.one), u[-2:], k, degree, child) for j in range(degree+1)]
        child = []
        for m in range(degree+1):
            v = sp.Matrix([[i**j for j in range(m+1)] for i in range(m+1)])
            coeff = v.inv()*sp.Matrix([vals[i][m] for i in range(m+1)])
            child.append(sum((X**j*Y**(m-j)*QQ.convert(c) for j, c in enumerate(coeff)), R.zero))
    return link(top, u, k, degree, child)


def main():
    for n, degree in [(2, 7), (3, 7)]:
        model = Ordered(n, K, degree)
        alt = Ordered(n, 1-K, degree-len(model.pairs))
        delta = prod(model.x[i]-model.x[j] for i, j in model.pairs)
        constant = None
        points = [(QQ(1, 5), QQ(1, 13), QQ(-1, 4))[:n], (QQ.zero,)*n]
        if n == 3:
            points.append((QQ(1, 5), QQ(1, 5), QQ(-1, 4)))
        for u in points:
            model.verify(u)
            f = model.projection(u)
            for top in [(QQ.one, QQ(2), QQ(-1))[:n], (QQ.one, QQ.one, QQ(-2))[:n]]:
                # Compare terms of the scalar series on generic and collision rays.
                ray = {x: X*t for x, t in zip(model.x, top)}
                expected = interlacing(top, u, K, degree)
                require(f.compose(ray) == sum((X**j*v for j, v in enumerate(expected)), R.zero),
                        "Dirichlet integral")
            g = model.projection(u, sign=True).exquo(delta)
            g = g/prod(u[i]-u[j]+K for i, j in model.pairs)
            if constant is None:
                constant = g[(0, 0, 0)]
            require(constant and g == constant*alt.projection(u), "complementary channel")
            print(f"N={n}, u={u}: first-order equations through degree {degree-1}, "
                  f"transports and projections through degree {degree}, "
                  f"inverse projection through {degree-len(model.pairs)} passed")
        print(f"N={n}: sign coefficient divided by Delta(x) prod(d+k) = {constant}")


if __name__ == "__main__":
    main()
