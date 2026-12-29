"""Check two Jacobians for the marked DELL transform at p = omega = 0.

Run with Python 3.10+ and assertions enabled. Only the standard library
is required. All entries are rational. The tests are examples, not proofs.
"""
from fractions import Fraction as F
from itertools import combinations


def rank(rows):
    pivots = {}
    for row in rows:
        for j in range(len(row)):
            if row[j] == 0:
                continue
            if j not in pivots:
                pivots[j] = [x / row[j] for x in row]
                break
            row = [x - row[j] * y for x, y in zip(row, pivots[j])]
    return len(pivots)


def gradient(x, P, t, r, c):
    """Log-coordinate gradient of H_r(cX,P) in retained positions and momenta.

    The last site is omitted in the marking. Its position is one and
    its momentum is fixed by the product constraint. The common scalar
    t^(-r(N-r)/2) in the odd theta frame does not affect the row rank.
    """
    X = [c * xj for xj in x] + [F(1)]
    d = len(x)
    indices = range(d + 1)
    out = [F(0)] * (2 * d)
    for I in combinations(indices, r):
        term = F(1)
        dx = [F(0)] * (d + 1)
        for i in I:
            term *= P[i]
            for j in indices:
                if j in I:
                    continue
                a = X[i] / X[j]
                term *= (1 - t * a) / (1 - a)
                diff = a / (1 - a) - t * a / (1 - t * a)
                dx[i] += diff
                dx[j] -= diff
        for j in range(d):
            out[j] += term * dx[j]
            out[d + j] += term * ((j in I) - (d in I))
    return out


def mixed(alpha, t):
    """Jacobian of the logarithms of the leading position ratios."""
    d = len(alpha)
    M = [[F(0)] * d for _ in range(d)]
    for i, j in combinations(range(d), 2):
        a = alpha[i] / alpha[j]
        w = a * (1 - 1 / t) / ((1 - a / t) * (1 - a))
        assert w > 0
        M[i][j] += w
        M[j][i] += w
        M[i][i] -= w
        M[j][j] -= w
    assert all(sum(row) == 0 for row in M)
    return M


def check(N):
    d, t = N - 1, F(9)
    x = [F(1, 13) ** k for k in range(d, 0, -1)]
    P = [F(2) ** k for k in range(1, d + 1)]
    P.append(F(1, 2) ** (d * (d + 1) // 2))
    # All H_r at c=1 and H_1 at d additional values of c.
    rows = [gradient(x, P, t, r, 1) for r in range(1, d + 1)]
    rows += [gradient(x, P, t, 1, c) for c in range(2, d + 2)]
    fixed = [[v[j] - v[d - 1] for j in range(d - 1)]
             + [v[d + j] - v[2 * d - 1] for j in range(d - 1)] for v in rows]
    # Common scaling of alpha does not change any R_ij.
    M = mixed([t ** j * P[j] for j in range(d)], t)
    results = rank(rows), rank(fixed), rank(M)
    assert results == (2 * d, 2 * d - 2, d - 1), (N, results)
    print(f"N={N}   {results[0]:2d}/{2*d:<2d}   {results[1]:2d}/{2*d-2:<2d}   {results[2]}/{d-1}")


if __name__ == "__main__":
    print("Rational tests at p=omega=0, t=9, X_i=13^(i-N), P_(i+1)=2^i.")
    print("      full    fixed   mixed")
    for n in range(3, 8):
        check(n)

