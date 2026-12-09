"""Check the partition-lattice obstruction for the ordinary and dual eRS systems.

The arithmetic is exact. The theta sums are kept through order omega^2.
Run with Python 3 from any working directory.
"""
from fractions import Fraction as F
from verify_one_row import L, inv, one, plus, scale, theta, times, zero


def row_coefficients(m, Q, t):
    b = [one]
    for j in range(1, m+1):
        b.append(times(b[-1], times(theta(t*Q**(j-1)), inv(theta(Q**j)))))
    return [times(times(b[k], b[m-k]), inv(b[m])) for k in range(m+1)]


def check(Q, t):
    # Coefficient arrays in order x1^(m-k) x2^k; each entry is a series in omega.
    p2, p3, p4 = [row_coefficients(m, Q, t) for m in (2, 3, 4)]
    lhs = [plus(a, b) for a, b in zip([zero]+p3, p3+[zero])]
    remainder = [plus(a, scale(b, -1)) for a, b in zip(lhs, p4)]
    coeff = remainder[1]
    residual = [plus(a, scale(times(coeff,b), -1))
                for a,b in zip(remainder, [zero]+p2+[zero])]
    assert residual[0] == residual[1] == residual[3] == residual[4] == zero
    formula = ((t-Q)**2*(Q-1)**3*(Q+1)*(t-1)*(Q**3*t+1)*(Q**2+Q+1)
               / (Q**4*t*(Q*t-1)*(Q**2*t-1)))
    assert residual[2][0] == 0 and residual[2][1] == formula
    return residual[2]


if __name__ == '__main__':
    for Q in (F(2,3), F(1,2), F(3,4)):
        for t in (F(3,5), F(7,5), Q):
            check(Q, t)
    residual = check(F(2,3),F(3,5))
    assert residual[1] == F(1007,192456)
    import json
    print(json.dumps({"degree": 4, "coefficients": list(map(str, residual))}, indent=2))
