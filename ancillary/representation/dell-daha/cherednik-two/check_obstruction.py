"""Check the first-order obstruction to scalar Grekov–Zotov factors.

Run with Python 3 and SymPy using `python3 check_obstruction.py`.

Let x = x1/x2, s interchange x1 and x2, and T_i multiply x_i by Q.
Assume an ordinary ordered product of two theta series with weights
(-z)^j omega^(j(j-1)/2) and omega-independent modes

    L_n = (a_n(x) + b_n(x) s) T_1^n,
    R_m = T_2^m (c_m(x) + d_m(x) s),      L_0 = R_0 = 1.

Write k_m(x) = (c_m+d_m)(Q^(-m) x). On symmetric input the target
coefficient of T_1^n T_2^m is t^m B_{n-m}(x), where
B_j(x) = Theta_p(t^j x)/Theta_p(x). The sectors with one zero index
force a_n = B_n and b_m(x) = B_m(1/x) - k_m(x). Consequently

    B_n(x) k_m(Q^n x) + (B_m(1/x)-k_m(x)) k_n(Q^m/x)
        = t^m B_{n-m}(x).

The trigonometric factors have k_m = 1 at p = 0. Write k_m = 1 + p f_m
modulo p^2. The first two terms of B_j are A_j + p beta_j, from
Theta_p(x) = (1-x)(1-p(x+1/x)) modulo p^2 up to a common scalar.
Since C_m(x) = A_m(1/x)-1, the linearized equations are

    A_n(x) f_m(Q^n x) - f_m(x) + C_m(x) f_n(Q^m/x) = h_nm(x),
    h_nm(x) = t^m beta_{n-m}(x) - beta_n(x) - beta_m(1/x).

The pairs (1,1), (-1,1), (1,-1) suffice through first order in omega.
The augmented determinant below is rational in Q, t and u. One nonzero
specialization proves that it is generically nonzero. Only the rational
matrix entries are specialized, so the unknown meromorphic functions need
no regularity at these particular points.
"""

from sympy import Integer, Matrix, Rational


def augmented_matrix(Q, t, u):
    """Build the 15 equations in 14 unknowns at x = Q^i u^e."""
    Q, t, u = map(Integer, (Q, t, u))

    def A(j, x):
        return (1 - t**j * x) / (1 - x)

    def C(j, x):
        return (t**j - 1) / (1 - x)

    def beta(j, x):
        return A(j, x) * ((1 - t**j) * x + (1 - t**(-j)) / x)

    signs = (-1, 1)
    columns = [(1, i, e) for i in (-1, 0, 1, 2) for e in signs]
    columns += [(-1, i, e) for i in (-1, 0, 1) for e in signs]
    position = {key: j for j, key in enumerate(columns)}
    sectors = (
        (1, 1, (-1, 0, 1)),
        (-1, 1, (0, 1, 2)),
        (1, -1, (-1, 0)),
    )
    rows = []
    for n, m, indices in sectors:
        for i in indices:
            for e in signs:
                x = Q**i * u**e
                assert A(n, x) + C(m, x) == t**m * A(n - m, x)
                assert C(m, x) == A(m, 1 / x) - 1
                row = [Integer(0)] * len(columns)
                row[position[m, i + n, e]] += A(n, x)
                row[position[m, i, e]] -= 1
                row[position[n, m - i, -e]] += C(m, x)
                h = t**m * beta(n - m, x) - beta(n, x) - beta(m, 1 / x)
                rows.append(row + [h])
    # Omit the final equation at (n,m,i,e) = (1,-1,0,1).
    return Matrix(rows[:-1])


if __name__ == "__main__":
    matrix = augmented_matrix(2, 3, 5)
    assert matrix.shape == (15, 15)
    determinant = matrix.det()
    assert determinant == Rational(-58552000, 1121931)
    print(f"Augmented determinant at (Q,t,u) = (2,3,5) is {determinant}.")
    print("The 15 equations in 14 unknowns are generically inconsistent.")
