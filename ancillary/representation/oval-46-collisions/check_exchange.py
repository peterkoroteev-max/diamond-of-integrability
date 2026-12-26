#!/usr/bin/env python3
"""Check the marked elliptic exchange on the complete collision fiber in ranks 2, 3.

Requires Python 3 and SymPy. Run 'python3 check_exchange.py --order 4'.
All checks are exact in V = exp(2 pi i v), W = exp(2 pi i w), K = exp(2 pi i k).
The elliptic series is truncated only in omega. This is a check, not a proof.

In a local additive coordinate t (scaled by 2 pi i), the fiber at N copies
of one point has ring Q[t_1,...,t_N]/(e_1,...,e_N). On this ring the
checked exchange has numerator

    (F(d,V) - F(d,K)) + d F(d,K) partial_i,     d = t_i - t_{i+1},
    partial_i = (1 - s_i)/d,

where F(d,V) = Phi(d/(2 pi i), v)/(2 pi i). The denominator is F(log V,K).
The formula uses regular Taylor coefficients after removal of the common
simple pole. One must divide the polynomial difference before reducing
modulo the elementary symmetric functions. Division by d inside the
nonreduced fiber would be ambiguous.
"""

import argparse
from itertools import product
from math import factorial

import sympy as sp
from sympy.polys.domains import QQ
from sympy.polys.rings import ring

R, V, W, K = ring("V,W,K", QQ)


def check(condition, name):
    if not condition:
        raise AssertionError(name)


def collision_fiber(n):
    """Return multiplication by d and the divided difference in the Artin basis."""
    t = sp.symbols(f"t1:{n+1}")
    generators = [sp.symmetric_poly(j, *t) for j in range(1, n + 1)]
    ideal = sp.groebner(generators, *t, order="lex", domain=QQ)
    exps = list(product(*(range(j) for j in range(1, n + 1))))
    basis = [sp.prod(x**a for x, a in zip(t, powers)) for powers in exps]
    check(len(basis) == factorial(n), "dimension")

    def matrix(action):
        cols = []
        for f in basis:
            remainder = ideal.reduce(sp.expand(action(f)))[1]
            coeffs = sp.Poly(remainder, *t, domain=QQ).as_dict()
            check(set(coeffs).issubset(exps), "nonstandard monomial")
            cols.append([coeffs.get(e, 0) for e in exps])
        return sp.Matrix(cols).T

    top = n * (n - 1) // 2
    identity = sp.eye(len(basis))
    for i in range(n - 1):
        a, b = t[i:i+2]
        d = a - b
        mul = matrix(lambda f: d*f)
        div = matrix(lambda f: sp.cancel((f - f.xreplace({a: b, b: a}))/d))
        check(mul**(top+1) == sp.zeros(len(basis)), "nilpotence")
        check(mul**top != sp.zeros(len(basis)), "top coinvariant class")
        check(div**2 == sp.zeros(len(basis)), "divided difference squared")
        check(div*mul + mul*div == 2*identity, "divided difference rule")
        yield mul, div, top


def positive_divisors(r):
    return ((a, r // a) for a in range(1, r + 1) if r % a == 0)


def coefficients(num, den, r, top):
    """Scaled numerator Taylor coefficients, residue and scalar denominator.

    For Z = num/den and X = exp(d), the Fourier expansion is
       F(d,Z) = 1/(X-1) + Z/(Z-1)
                + sum_{a,b>0} omega^(a b) (X^(-a) Z^(-b) - X^a Z^b).
    Multiply numerator and denominator by (num-den)(K-1), and use
    omega = (V W K) q. This common rescaling clears all negative
    exponents of V,W,K and preserves every order of the identities.
    """
    base = (num-den)*(K-1)
    if r == 0:
        # 1/(exp(d)-1) = 1/d - 1/2 + d/12 - d^3/720 + ...
        tail = [QQ(-1, 2), QQ(1, 12), QQ(0), QQ(-1, 720)]
        first = [base*c for c in tail[:top+1]]
        second = first.copy()
        first[0] += num*(K-1)
        second[0] += K*(num-den)
        return base, first, second, num*K-den

    scale = (V*W*K)**r
    first = [R.zero for _ in range(top+1)]
    second = [R.zero for _ in range(top+1)]
    divisor = R.zero
    for a, b in positive_divisors(r):
        zm = scale.exquo(num**b)*den**b
        zp = scale.exquo(den**b)*num**b
        km, kp = scale.exquo(K**b), scale*K**b
        for j in range(top+1):
            c = QQ(a**j, factorial(j))
            first[j] += c*((-1)**j*zm-zp)
            second[j] += c*((-1)**j*km-kp)
        divisor += scale.exquo(num**a*K**b)*den**a - scale.exquo(den**a)*num**a*K**b
    return R.zero, [base*f for f in first], [base*f for f in second], base*divisor


def crossing(operators, num, den, order):
    """Return series of sparse numerator matrices and scalar denominators."""
    mul, div, top = operators
    basis_ops = [div] + [mul**j for j in range(top+1)]
    basis_ops += [mul**(j+1)*div for j in range(top+1)]
    entries = [{ij: QQ.convert(c) for ij, c in mat.todok().items()}
               for mat in basis_ops]
    numerator, denominator = [], []
    for r in range(order+1):
        residue, first, second, scalar = coefficients(num, den, r, top)
        factors = [residue] + [a-b for a, b in zip(first, second)] + second
        matrix = {}
        for factor, op in zip(factors, entries):
            for ij, weight in op.items():
                matrix[ij] = matrix.get(ij, R.zero) + factor*weight
        numerator.append({ij: c for ij, c in matrix.items() if c})
        denominator.append(scalar)
    check(bool(denominator[0]), "generic scalar denominator")
    return numerator, denominator


def compose(a, b):
    """Truncated multiplication, left operator after right."""
    answer = []
    for r in range(len(a)):
        matrix = {}
        for u in range(r+1):
            for (i, j), x in a[u].items():
                for (k, l), y in b[r-u].items():
                    if j == k:
                        matrix[i, l] = matrix.get((i, l), R.zero) + x*y
        answer.append({ij: c for ij, c in matrix.items() if c})
    return answer


def verify_fusion(source, target, block, parameter):
    """At a k-string, verify the checked block crossing on the internal invariants."""
    _, div, _ = source
    source_basis = sp.Matrix.hstack(*div.nullspace())
    target_test = target[1]
    check(source_basis.cols == 3 and len(target_test.nullspace()) == 3,
          "three classes in each 2+1 block")
    rows = [{ij: R(QQ.convert(c)) for ij, c in mat.todok().items()}
            for mat in (target_test, source_basis)]
    for r, matrix in enumerate(block):
        specialized = {ij: entry.compose(parameter, K) for ij, entry in matrix.items()}
        result = compose([rows[0]], compose([specialized], [rows[1]]))
        check(not result[0], f"fusion at {parameter}=K, order {r}")


def verify(n, order):
    operators = list(collision_fiber(n))
    size = factorial(n)
    unit = R.one
    direct = []
    for i, op in enumerate(operators):
        forward, f = crossing(op, V, unit, order)
        inverse, g = crossing(op, unit, V, order)
        direct.append(forward)
        check(any(i != j for i, j in forward[0]), "exchange is nonscalar")
        result = compose(inverse, forward)
        for r, matrix in enumerate(result):
            expected = sum((f[u]*g[r-u] for u in range(r+1)), R.zero)
            target = {(j, j): expected for j in range(size)} if expected else {}
            check(matrix == target, f"unitarity N={n}, i={i+1}, order {r}")
    print(f"N={n}: unitarity on all {size} classes at each adjacent pair passed", flush=True)

    if n == 3:
        # Both words have exactly the same three scalar denominator factors.
        third = [crossing(op, W, unit, order)[0] for op in operators]
        middle = [crossing(op, V*W, unit, order)[0] for op in operators]
        block12 = compose(middle[1], direct[0])
        block21 = compose(middle[0], third[1])
        left = compose(third[0], block12)
        right = compose(direct[1], block21)
        for r in range(order+1):
            check(left[r] == right[r], f"braid N=3, order {r}")
        print("N=3: marked braid relation on all 6 classes passed", flush=True)
        verify_fusion(operators[0], operators[1], block21, V)
        verify_fusion(operators[1], operators[0], block12, W)
        print("N=3: both 2+1 string exchanges on the 3 internal invariants passed",
              flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--order", type=int, default=4,
                        help="largest power of omega to check (default 4)")
    args = parser.parse_args()
    if args.order < 0:
        parser.error("--order must be nonnegative")
    for rank in (2, 3):
        verify(rank, args.order)
    print(f"Exact in V, W, K through omega^{args.order} inclusive.")
