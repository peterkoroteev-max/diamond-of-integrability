"""Test the marking with two center samples, then every retained minor.

This independent numerical experiment uses positive multiplicative coordinates,
truncated theta sums, and synthetic data. It does not establish convergence.
Python 3.10+, mpmath 1.3.0. Leave assertions enabled.
"""

import mpmath as mp
from itertools import permutations

mp.mp.dps = 105
m = mp.mpf


def e(k):
    return k * (k - 1) // 2


def det(matrix):
    # Pivot explicitly. A tolerance based on the largest matrix entry
    # would discard resolved minors in the very asymmetric chamber.
    A = matrix.tolist()
    z = m(1)
    for i in range(len(A)):
        k = max(range(i, len(A)), key=lambda j: abs(A[j][i]))
        if k != i:
            z = -z
            A[i], A[k] = A[k], A[i]
        p = A[i][i]
        if not p:
            return m(0)
        z *= p
        for j in range(i + 1, len(A)):
            c = A[j][i] / p
            for l in range(i + 1, len(A)):
                A[j][l] -= c * A[i][l]
    return z


def test(N):
    d = N - 1
    t = m("1.27")
    w = m("0.000017")
    v = m("0.026")
    p = v**N
    Z = [v ** (d - j) for j in range(d)]
    alpha = [m(".51") * (m("1.91") ** j) for j in range(d)]
    lam = [1 / (mp.sqrt(t) * a) for a in alpha]

    def ratio(i, j):
        r = alpha[i] / alpha[j]
        return mp.sqrt(t) * (1 - r / t) / (1 - r)

    Y0 = [
        t ** (-m(N) / 2)
        * mp.fprod(ratio(i, j) for i in range(j))
        / mp.fprod(ratio(j, k) for k in range(j + 1, d))
        for j in range(d)
    ]
    P0 = [a * t ** (m(N - 1) / 2 - j) for j, a in enumerate(alpha)]
    # Theta column at a retained or omitted site. Drop nonzero row/column
    # factors. For row r, the harmonic r+Nk has coefficient
    # (-1)^(Nk) p^(rk+Ne(k)) * Theta_w(U t^(r+Nk-N/2)).
    terms = []
    for r in range(N):
        terms.append([])
        for k in range(-4, 6):
            base = (-1) ** (N * k) * p ** (r * k + N * e(k))
            c = t ** (r + N * k - m(N) / 2)
            terms[-1].append(
                (k, base, [(-1) ** n * c**n * w ** e(n) for n in range(-10, 12)])
            )
    powers_range = range(-10, 12)

    def col(X, U, B):
        T = X**N / B
        powers = [U**n for n in powers_range]
        return [
            X**r
            * mp.fsum(base * T**k * mp.fdot(coeff, powers) for k, base, coeff in row)
            for r, row in enumerate(terms)
        ]

    # Center scaling X_j, Z_i -> c X_j, c Z_i leaves the retained
    # columns unchanged. Only the last column takes X=1/c.
    def rows(V, check=False):
        X = [V[j] * Z[j] for j in range(d)]
        P = list(V[d:])
        P1 = 1 / mp.fprod(P)
        tests = []
        minors = []
        for i in range(d):
            B = mp.fprod(X) * Z[i]
            retained = [col(X[j], lam[i] * P[j], B) for j in range(d)]
            for c in (1, m(".83") / Z[i]):
                last = col(1 / c, lam[i] * P1, B)
                tests.append(det(mp.matrix(retained + [last])))
            if check:
                for skip in range(N):
                    M = mp.matrix([row[:skip] + row[skip + 1 :] for row in retained])
                    scale = mp.fsum(
                        abs(mp.fprod(M[i, perm[i]] for i in range(d)))
                        for perm in permutations(range(d))
                    )
                    minors.append(abs(det(M)) / scale)
        if check:
            return minors
        return mp.matrix(tests)

    V = mp.matrix(Y0 + P0)
    before = max(rows(V, True))
    scale = [max(abs(f), m("1e-180")) for f in rows(V)]
    for j in range(15):
        F = rows(V)
        J = mp.matrix(2 * d)
        step = m("1e-35")
        for k in range(2 * d):
            W = V.copy()
            W[k] += step
            J[:, k] = (rows(W) - F) / step
        for ii, sc in enumerate(scale):
            J[ii, :] = J[ii, :] / sc
            F[ii] /= sc
        a = mp.lu_solve(J, F)
        V -= a
        if max(abs(x) for x in a) < m("1e-43"):
            break
    # Increase both truncations after fitting. Recalculate coefficients.
    for r in range(N):
        terms[r] = []
        for k in range(-6, 8):
            base = (-1) ** (N * k) * p ** (r * k + N * e(k))
            c = t ** (r + N * k - m(N) / 2)
            terms[r].append(
                (k, base, [(-1) ** n * c**n * w ** e(n) for n in range(-13, 15)])
            )
    powers_range = range(-13, 15)
    err = rows(V, True)
    center = abs(mp.fprod(list(V)[:d]) * t ** (m(N * d) / 2) - 1)
    momentum = abs(mp.fprod(list(V)[d:]) * mp.fprod(lam) - 1)
    print(
        f"N={N}, {j+1} Newton steps, {len(err)} minors, scaled max before {mp.nstr(before,5)}, after {mp.nstr(max(err),5)}, center error {mp.nstr(center,5)}, product error {mp.nstr(momentum,5)}",
        flush=True,
    )
    assert before > m("1e-8") and max(err + [center, momentum]) < m("1e-29")


if __name__ == "__main__":
    for N in (3, 4, 5, 6, 7):
        test(N)
