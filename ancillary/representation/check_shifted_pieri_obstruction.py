"""First-order obstruction to a two-term Pieri rule for the raw Laumon waves.

Run python3 check_shifted_pieri_obstruction.py. Only the standard library is
needed. All calculations use rational numbers. The specialization Q=2, t=3
detects a nonzero rational determinant and thus a generic obstruction.

Assumptions after removing the common vacuum and normalizing the rows:

* In the two-color sector the upper operators act by A+B and a nonzero
  scalar multiple of A B, for commuting independent shift monomials A,B.
  The second operation sends each row (a,b) to a multiple of (a+1,b+1).
* For every monomial grade (i,j) the same symmetric frame d[i,j] A^i B^j
  is used in all input rows. The coefficients in these frames are the
  unmodified finite Laumon coefficients. The normalization at omega=0
  gives the usual monic Macdonald waves.
* Multiplying the wave labeled (n,0) by A+B has only the two outputs
  (n+1,0) and (n,1). Their scalar coefficients may deform freely.

Write W_n = sum_k h(n,k) A^(n-k) B^k for the monic one-row wave.
Determinant compatibility makes d[i+1,j+1]/d[i,j] depend only on i+j.
Consequently d[n-k,k]/d[n,0] = r_n r_(n-2) ... r_(n-2k+2) for 2k<=n,
where r_n=d[n-1,1]/d[n,0]. The remaining half follows by symmetry. We
allow independent r_n=1+omega*u_n+O(omega^2). This includes the shifted
product with a single scalar beta, where r_n=beta^(n-1).

The coefficient at k=1 determines the remaining Pieri factor, so

  (A+B) W_n = W_(n+1) + (1+h(n,1)-h(n+1,1)) A B W_(n-1).

Eight further coefficient equations through degree eight are incompatible
at first order. Only u_2,...,u_8 enter. The certificate tests this
specific scalar-frame ansatz. It does not address transforms that mix
monomial grades or change the parameter actions.
"""
from fractions import Fraction
from functools import lru_cache
from math import prod


Q, t = Fraction(2), Fraction(3)
indices = tuple(range(2, 9))
tests = ((3, 2), (4, 2), (5, 2), (5, 3),
         (6, 2), (6, 3), (7, 2), (7, 3))


@lru_cache(None)
def raw(n, k):
    """Return the constant coefficient and logarithmic first variation."""
    assert 0 <= 2*k <= n
    numerator = [x for j in range(k) for x in (t*Q**j, Q**(n-j))]
    denominator = [x for j in range(k) for x in (Q**(j+1), t*Q**(n-j-1))]
    # theta(x)=(1-x)(1-omega*(x+1/x))+O(omega^2).
    value = prod((1-x for x in numerator), start=Fraction(1))
    value /= prod((1-x for x in denominator), start=Fraction(1))
    variation = (sum(x+1/x for x in denominator)
                 - sum(x+1/x for x in numerator))
    assert value
    return value, variation


def coefficient(n, k, u):
    k = min(k, n-k)
    value, variation = raw(n, k)
    variation += sum(u.get(n-2*j, 0) for j in range(k))
    return value, value*variation


def residual(n, k, u):
    """Differentiate the coefficient of A^(n+1-k) B^k on the two sides."""
    x, dx = coefficient(n, k, u)
    y, dy = coefficient(n, k-1, u)
    z, dz = coefficient(n+1, k, u)
    a, da = coefficient(n, 1, u)
    b, db = coefficient(n+1, 1, u)
    c, dc = coefficient(n-1, k-1, u)
    assert x+y-z == (1+a-b)*c  # Ordinary Macdonald Pieri identity.
    return dx+dy-dz-(da-db)*c-(1+a-b)*dc


def augmented_row(n, k):
    # The residual is affine in u. Evaluate it at zero and the unit vectors.
    base = residual(n, k, {})
    lhs = [residual(n, k, {i: 1})-base for i in indices]
    return lhs + [-base]


def determinant(rows):
    """Exact elimination over the rationals."""
    a = [list(map(Fraction, row)) for row in rows]
    result = Fraction(1)
    for i in range(len(a)):
        j = next((j for j in range(i, len(a)) if a[j][i]), None)
        if j is None:
            return Fraction(0)
        if i != j:
            a[i], a[j] = a[j], a[i]
            result = -result
        result *= a[i][i]
        for j in range(i+1, len(a)):
            factor = a[j][i]/a[i][i]
            for k in range(i, len(a)):
                a[j][k] -= factor*a[i][k]
    return result


def mod29(x):
    # An inverse exists for every denominator in the certificate.
    return (x.numerator * pow(x.denominator, -1, 29)) % 29


def main():
    matrix = [augmented_row(n, k) for n, k in tests]
    det = determinant(matrix)
    assert det == Fraction(-5516371324625049000, 2381085560672724615919)
    assert determinant([row[:-1] for row in matrix[:-1]]) != 0
    reduced = [list(map(mod29, row)) for row in matrix]
    assert mod29(determinant(reduced)) == mod29(det) == 27
    print("Q=2, t=3. Augmented matrix [u_2 ... u_8 | RHS] modulo 29")
    for (n, k), row in zip(tests, reduced):
        print(f"({n},{k})  " + " ".join(f"{x:2}" for x in row[:-1])
              + f" | {row[-1]:2}")
    print(f"Exact augmented determinant = {det}")
    print("Determinant modulo 29 = 27. Coefficient rank 7, augmented rank 8.")
    print("The first-order two-term Pieri system is inconsistent.")


if __name__ == "__main__":
    main()
