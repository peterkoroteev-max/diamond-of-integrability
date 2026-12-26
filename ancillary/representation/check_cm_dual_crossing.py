"""Check the dual elliptic crossing on dynamical paths for 2, 3 and 4 colors.

Build the signed checked matrix from the unchecked Felder matrix. Compare
the evaluation contraction with the Kronecker formula, then test evaluation
and coevaluation on all basis words with both prefix signs. Requires mpmath.
"""
from functools import lru_cache
from itertools import combinations, product

from mpmath import mp

mp.dps = 75
q = mp.expjpi(mp.mpc("0.17", "0.89"))
k = mp.mpc("0.117", "0.061")
v = mp.mpc("0.31", "0.13")
colors = (mp.mpc("0.58", "-0.072"), mp.mpc("0.23", "0.15"),
          mp.mpc("-0.15", "-0.064"), mp.mpc("0.183", "0.07"))
tol = mp.mpf("1e-60")


@lru_cache(None)
def theta(x):
    return mp.jtheta(1, mp.pi*x, q)


def phi(x, y):
    return mp.pi*mp.jtheta(1, 0, q, 1)*theta(x+y)/(theta(x)*theta(y))


def shifted(labels, a, shift):
    return tuple(x+shift if i == a else x for i, x in enumerate(labels))


@lru_cache(None)
def checked(labels, z):
    """Conjugate (P R_FV(-z))^T by the sign of each two-letter word."""
    m = len(labels)
    R, P, sign = (mp.matrix(m*m) for _ in range(3))
    t = -z
    for a, b in product(range(m), repeat=2):
        col, reverse = m*a+b, m*b+a
        P[reverse, col] = 1
        sign[col, col] = 1 if a <= b else -1
        if a == b:
            R[col, col] = 1
            continue
        d = labels[a]-labels[b]
        R[col, col] = theta(t)*theta(d+k)/(theta(t-k)*theta(d))
        R[reverse, col] = -theta(t-d)*theta(k)/(theta(t-k)*theta(-d))
    return sign*(P*R).T*sign


def contraction(labels, z, prefix=1):
    """On the output of the first crossing the preceding dual has weight -e_x."""
    m = len(labels)
    M = mp.matrix(m*m)
    for x, y, r, s in product(range(m), repeat=4):
        A = checked(shifted(labels, x, prefix*k), z)
        M[m*x+y, m*r+s] = A[m*x+s, m*y+r]
    return M


def direct(labels, z):
    """Kronecker formula for M, built without contractions."""
    m = len(labels)
    M = mp.matrix(m*m)
    for x, y in product(range(m), repeat=2):
        d = labels[x]-labels[y]+k
        M[(m+1)*x, (m+1)*y] = phi(d, z)/phi(z, k)
        if x != y:
            M[m*x+y, m*x+y] = -phi(d, k)/phi(z, k)
    return M


def frobenius(labels, z):
    """Determinant of the block with x=y and r=s."""
    m = len(labels)
    det = theta(z)**(m-1)*theta(z+m*k)/theta(z+k)**m
    for a, b in combinations(labels, 2):
        d = a-b
        det *= theta(d)**2/(theta(d+k)*theta(d-k))
    return det


def dual(labels, z):
    """C has output (bar x,y), input (i,bar j)."""
    m = len(labels)
    C, inverse = mp.matrix(m*m), direct(labels, z)**-1
    for x, y, i, j in product(range(m), repeat=4):
        C[m*x+y, m*i+j] = inverse[m*j+i, m*x+y]
    return C


def evaluation(labels, C, prefix):
    """(ev tensor 1)(1 tensor A)(C tensor 1) = 1 tensor ev."""
    m = len(labels)
    generators = [checked(shifted(labels, x, prefix*k), v) for x in range(m)]
    err = mp.zero
    for i, j, r, s in product(range(m), repeat=4):
        actual = sum(C[m*x+y, m*i+j]*generators[x][m*x+s, m*y+r]
                     for x, y in product(range(m), repeat=2))
        err = max(err, abs(actual-int(j == r and i == s)))
    return err


def coevaluation(labels, prefix):
    """(1 tensor C)(A tensor 1)(1 tensor coev) = coev tensor 1."""
    m = len(labels)
    A = checked(labels, v)
    mixed = [dual(shifted(labels, x, -prefix*k), v) for x in range(m)]
    err = mp.zero
    for i, x, y, t in product(range(m), repeat=4):
        actual = sum(A[m*x+s, m*i+r]*mixed[x][m*y+t, m*s+r]
                     for r, s in product(range(m), repeat=2))
        err = max(err, abs(actual-int(x == y and i == t)))
    return err


def test(m):
    labels = colors[:m]
    I = mp.eye(m*m)
    assert mp.mnorm(checked(labels, 0)-I, mp.inf) < tol
    assert mp.mnorm(checked(labels, v)*checked(labels, -v)-I, mp.inf) < tol
    M, C = contraction(labels, v), dual(labels, v)
    D = mp.matrix([[M[(m+1)*x, (m+1)*r] for r in range(m)] for x in range(m)])
    errors = [mp.mnorm(M-direct(labels, v), mp.inf),
              abs(mp.det(D)-frobenius(labels, v)),
              evaluation(labels, C, 1), coevaluation(labels, 1)]
    assert max(errors) < tol and abs(mp.det(C)) > tol
    controls = [evaluation(labels, C, s) for s in (0, -1)]
    controls += [coevaluation(labels, s) for s in (0, -1)]
    assert min(controls) > mp.mpf("1e-5")

    # A(0)=I makes M the outer product of the diagonal indicator with itself.
    diagonal = mp.matrix([int(i == j) for i, j in product(range(m), repeat=2)])
    assert mp.mnorm(contraction(labels, 0)-diagonal*diagonal.T, mp.inf) < tol
    ranks = []
    for z in (0, -m*k):
        values = mp.svd(contraction(labels, z), compute_uv=False)
        ranks.append(sum(value > tol for value in values))
    assert ranks == [1, m*m-1]
    print(f"m={m}, M / determinant / evaluation / coevaluation residuals",
          ", ".join(mp.nstr(e, 4) for e in errors),
          f"min wrong-prefix defect {mp.nstr(min(controls), 4)}, ranks {ranks}")


if __name__ == "__main__":
    for count in (2, 3, 4):
        test(count)
