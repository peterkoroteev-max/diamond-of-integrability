#!/usr/bin/env python3
"""Check the trigonometric winding Wronskian at ranks two and three.

Run with Python 3 and mpmath. All quantities use h=1 and the leading
Harish-Chandra factor prod Gamma(u_i-u_j)/Gamma(k+u_i-u_j), omitting
the common scalar for the probability normalization. Winding m means
x -> x+2*pi*i*m in the strict logarithmic chamber. The row and column
indices are Artin monomials, with 0 <= exponent_i < i (one-based).

For a complete collision use u=t*z and divide the alternating sum
by t^binom(N,2)*Delta(z), extracting the Taylor coefficient of exactly
that order. This evaluates the confluent determinant at u=0, with no
small separation substituted for t. Only the Harish-Chandra series in
exp(x_{i+1}-x_i) is truncated. Increasing its total height checks the
numerical stability of the resulting comparison.
"""

from itertools import combinations, permutations, product
from math import factorial
import mpmath as mp

mp.mp.dps = 80


class Jet:
    """Ordinary Taylor coefficients in a single variable (degree at most 3)."""
    def __init__(self, degree):
        self.d = degree
        self.zero = (mp.mpf(0),)*(degree+1)
        self.one = (mp.mpf(1),) + self.zero[1:]

    def scale(self, p, c):
        return tuple(c*a for a in p)

    def mul(self, p, q):
        return tuple(sum(p[j]*q[i-j] for j in range(i+1))
                     for i in range(self.d+1))

    def exp_linear(self, c):
        a = [mp.mpf(1)]
        for j in range(1, self.d+1):
            a.append(a[-1]*c/j)
        return tuple(a)

    def gamma_ratio(self, k, dz):
        # Gamma(1+t*dz) / Gamma(k+t*dz)
        a = [1/mp.gamma(k)]
        log_der = [(mp.psi(j, 1)-mp.psi(j, k))*dz**(j+1)/factorial(j)
                   for j in range(self.d)]
        for j in range(1, self.d+1):
            a.append(sum(log_der[i]*a[j-i-1] for i in range(j))/j)
        return tuple(a)

    def divide_linear(self, p, a, b):
        # p(t)/(a+b*t)
        q = [p[0]/a]
        for j in range(1, self.d+1):
            q.append((p[j]-b*q[j-1])/a)
        return tuple(q)


def dot(x, y):
    return sum(a*b for a, b in zip(x, y))


def matrix_at(n, k, x, u, height):
    """Compute the derivative-by-winding matrix from the HC recurrence."""
    confluent = all(v == 0 for v in u)
    if not confluent and len(set(u)) != n:
        raise ValueError("This test uses distinct labels or the full collision.")
    pairs = list(combinations(range(n), 2))
    jet = Jet(len(pairs) if confluent else 0)
    roots = [tuple(int(i <= r < j) for r in range(n-1)) for i, j in pairs]
    basis = list(product(*(range(i+1) for i in range(n))))
    rank = len(basis)
    W = mp.matrix(rank, rank)
    indices = [a for a in product(range(height+1), repeat=n-1) if sum(a) <= height]
    gamma = {i: jet.gamma_ratio(k, i) for i in range(-n+1, n) if i}
    for perm in permutations(range(n)):
        w = tuple(u[i] for i in perm)
        z = tuple(mp.mpf(i)-mp.mpf(n-1)/2 for i in perm) if confluent else (0,)*n
        lead = jet.one
        for i, j in pairs:
            if confluent:
                dz = int(z[i]-z[j])
                lead = jet.scale(jet.mul(lead, gamma[dz]), mp.mpf(1)/dz)
            else:
                d = w[i]-w[j]
                lead = jet.scale(lead, mp.gamma(d)/mp.gamma(k+d))
        lead = jet.scale(jet.mul(lead, jet.exp_linear(dot(z, x))), mp.exp(dot(w, x)))

        # HC recurrence. mu=sum_i a_i(e_i-e_{i+1}); each pair contributes
        # sum_{l>=1} l*f_{mu-l*root}. Its second difference is f_{mu-root}.
        coeff = {}
        terms = [{} for _ in roots]
        deriv = [jet.zero]*rank
        for a in indices:
            ext = (0,)+a+(0,)
            mu = tuple(ext[i+1]-ext[i] for i in range(n))
            if not any(a):
                coeff[a] = jet.one
            else:
                rhs = jet.zero
                for root, D in zip(roots, terms):
                    b = tuple(ai-ri for ai, ri in zip(a, root))
                    if min(b) < 0:
                        continue
                    c = tuple(bi-ri for bi, ri in zip(b, root))
                    D[a] = tuple(f+2*l-r for f,l,r in
                                 zip(coeff[b], D.get(b, jet.zero), D.get(c, jet.zero)))
                    rhs = tuple(i+j for i,j in zip(rhs, D[a]))
                coeff[a] = jet.divide_linear(jet.scale(rhs, k*(k-1)),
                                             mp.mpf(dot(mu, mu))/2-dot(w, mu),
                                             -dot(z, mu))
            term = jet.scale(coeff[a], mp.exp(-dot(x, mu)))
            for row, ell in enumerate(basis):
                q = term
                for i, e in enumerate(ell):
                    for _ in range(e):
                        A, B = w[i]-mu[i], z[i]
                        q = tuple(A*v+B*b for v,b in zip(q, (0,)+q))
                deriv[row] = tuple(i+j for i,j in zip(deriv[row], q))

        for col, m in enumerate(basis):
            winding = jet.exp_linear(2*mp.pi*mp.j*dot(z, m))
            factor = jet.scale(jet.mul(lead, winding), mp.exp(2*mp.pi*mp.j*dot(w, m)))
            for row, value in enumerate(deriv):
                W[row, col] += jet.mul(value, factor)[-1]
    return W


def expected(n, k, x, u):
    value = mp.exp(factorial(n-1)*sum(x)*sum(u))
    for i, j in combinations(range(n), 2):
        d = u[i]-u[j]
        pair = (-2*mp.pi*mp.j*mp.exp(mp.pi*mp.j*(u[i]+u[j]))
                / (mp.gamma(k+d)*mp.gamma(k-d)))
        value *= pair**(factorial(n)//2)
    return value


def main():
    k = mp.mpf('0.43')
    for n in (2, 3):
        x = tuple(map(mp.mpf, ('3.85', '-0.17', '-4.3')[:n]))
        for confluent in (False, True):
            u = ((mp.mpf(0),)*n if confluent else
                 tuple(map(mp.mpf, ('-0.135', '0.088', '0.214')[:n])))
            target = expected(n, k, x, u)
            errors = []
            for height in (10, 20):
                observed = mp.det(matrix_at(n, k, x, u, height))
                err = abs(observed/target-1)
                errors.append(err)
            case = "all coincident" if confluent else "distinct"
            print(f"N={n}, {case}: relative errors at heights 10 and 20 "
                  f"{mp.nstr(errors[0], 5)}, {mp.nstr(errors[1], 5)}", flush=True)
            if not (errors[1] < mp.mpf("1e-27") and errors[1] < errors[0]):
                raise AssertionError((n, case, errors))


if __name__ == "__main__":
    main()
