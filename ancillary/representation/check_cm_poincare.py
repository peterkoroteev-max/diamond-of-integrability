"""Check the line bundles of the elliptic color exchange at ovals 4 and 6.

Use both the original row convention and the operator on columns.
The two evaluation points move along with the exchange, whereas the
color parameters are fixed. The tests compare direct theta quotients with the automorphy of
source and target Poincare lines, including simultaneous period shifts.
These numerical checks do not establish a universal R-matrix.
Run with Python 3 and mpmath.
"""
from functools import lru_cache
from itertools import permutations

from mpmath import mp

mp.dps = 75
tau = mp.mpc("0.17", "0.89")
q = mp.expjpi(tau)
k = mp.mpc("0.232", "0.059")
z = tuple(mp.mpc(x, y) for x, y in (
    ("0.11", "0.034"), ("0.30", "-0.12"),
    ("0.72", "0.151"), ("-0.10", "-0.223")))
u = tuple(mp.mpc(x, y) for x, y in (
    ("0.58", "-0.072"), ("0.23", "0.15"),
    ("-0.15", "-0.064"), ("0.33", "-0.23")))


@lru_cache(None)
def theta(x):
    return mp.jtheta(1, mp.pi*x, q)


def phi(x, y):
    return mp.pi*mp.jtheta(1, 0, q, 1)*theta(x+y)/(theta(x)*theta(y))


def row(v, d, t):
    """Direct theta formulas for w -> w and w -> w s_i."""
    den = theta(v+t)*theta(d)
    return theta(t)*theta(d+v)/den, theta(v)*theta(d+t)/den


def poincare(x, y, a, b):
    """Deck factor for x -> x+a*tau, y -> y+b*tau. Unit shifts are trivial."""
    return mp.expjpi(-2*(a*y+b*x+a*b*tau))


def line(Z, U, A, B, C, sign=1):
    """sign=1 gives forward rows, sign=-1 the line for operator columns."""
    return mp.fprod(poincare(-x, y, -a, b)*poincare(j*(sign*y-x), k, j*(sign*b-a), C)
                    for j, (x, y, a, b) in enumerate(zip(Z, U, A, B)))


def swap(seq, i):
    return seq[:i]+(seq[i+1], seq[i])+seq[i+2:]


def compare(a, b):
    error = abs(a-b)/max(abs(a), abs(b), mp.mpf("1e-80"))
    assert error < mp.mpf("1e-60"), (a, b, error)
    return error


def test_deck(rank):
    Z = z[:rank]
    errors = []
    for word in permutations(range(rank)):
        U = tuple(u[l] for l in word)
        for i in range(rank-1):
            v, d = Z[i]-Z[i+1], U[i]-U[i+1]
            r, s = row(v, d, k)
            errors.append(compare(r, phi(v, d)/phi(v, k)))
            errors.append(compare(s, phi(d, k)/phi(v, k)))
            for shifts in (
                    ((1, 0, -1, 0), (0, 0, 0, 0), 0),
                    ((0, 0, 0, 0), (1, -1, 0, 1), 0),
                    ((0, 1, -1, 1), (-1, 1, 0, -1), 1)):
                A, b, C = shifts
                A, B = A[:rank], tuple(b[l] for l in word)
                # Also include integer shifts of v, d, k.
                rr, ss = row(v+(A[i]-A[i+1])*tau+1,
                             d+(B[i]-B[i+1])*tau-2, k+C*tau+1)
                before = line(Z, U, A, B, C)
                Z1, A1 = swap(Z, i), swap(A, i)
                errors.append(compare(rr/r, line(Z1, U, A1, B, C)/before))
                errors.append(compare(ss/s,
                    line(Z1, swap(U, i), A1, swap(B, i), C)/before))
                # Concatenation at this cut uses the slot offset on the tail.
                m = i+1
                offset = poincare(m*(sum(U[m:])-sum(Z[m:])), k,
                                  m*(sum(B[m:])-sum(A[m:])), C)
                errors.append(compare(before,
                    line(Z[:m], U[:m], A[:m], B[:m], C)
                    * line(Z[m:], U[m:], A[m:], B[m:], C)*offset))
                # Column action. The off-diagonal term pulls back the source.
                source = line(Z, U, A, B, C, -1)
                target = line(Z1, U, A1, B, C, -1)
                pulled = line(Z, swap(U, i), A, swap(B, i), C, -1)
                errors.append(compare(rr/r, target/source))
                errors.append(compare(ss/s, target/pulled))
                offset = poincare(-m*(sum(U[m:])+sum(Z[m:])), k,
                                  -m*(sum(B[m:])+sum(A[m:])), C)
                errors.append(compare(source,
                    line(Z[:m], U[:m], A[:m], B[:m], C, -1)
                    * line(Z[m:], U[m:], A[m:], B[m:], C, -1)*offset))
    print(f"N={rank}, {len(errors)} line comparisons, "
          f"maximum relative error {mp.nstr(max(errors), 4)}")


def cross_ratio(v, d):
    a, b = row(v, d, k)
    e, f = row(v, -d, k)
    return a*e/(b*f)


def test_division():
    v, d = z[0]-z[1], u[0]-u[1]
    for n in (2, 3, -2):
        # On the division cover d=n*s. Pulling P through [n] in the
        # first slot is equivalent to pulling it through [n] in the second.
        s = d/n
        compare(poincare(n*v, s, n, -1), poincare(v, d, 1, -n))
        # A change of lift shifts s by 1/n. Even diagonal gauges preserve
        # the cross ratio. Restoring the color order does not change it.
        base = cross_ratio(v, s)
        compare(base, cross_ratio(v, s+1))
        compare(base, cross_ratio(v, s+tau))
        compare(base, cross_ratio(v, -s))
        defect = abs(base-cross_ratio(v, s+mp.mpf(1)/n))
        assert defect > mp.mpf("1e-5"), defect
        print(f"n={n:+d}, cross ratio changes by {mp.nstr(defect, 5)} "
              "under a nontrivial choice of division point")


if __name__ == "__main__":
    for size in (2, 3, 4):
        test_deck(size)
    test_division()
