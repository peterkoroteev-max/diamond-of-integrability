"""Opposite ordered coproduct on meromorphic columns, in units h=1.

Check the coefficient flip, the simultaneous permutation of rows and arguments,
and the common dilation law. Use nonperiodic test inputs on all shuffle rows.
Also compare the two stable series coefficient by coefficient. Python + mpmath.
"""
from itertools import permutations
from functools import lru_cache
from mpmath import mp

mp.dps = 65
tau = mp.mpc("0.12", "0.87")
q = mp.expjpi(tau)
k = mp.mpc("0.187", "0.041")
v = mp.mpc("0.31", "0.11")
base = tuple(map(mp.mpf, ("0.17", "0.41", "0.89", "1.23")))


def swap(t, i):
    return t[:i]+(t[i+1], t[i])+t[i+2:]


def sample(row, u):
    return 1+sum((j+2)**2*(a+1)*(x*x+mp.mpf(j+1)*x)
                 for j, (a, x) in enumerate(zip(row, u)))


@lru_cache(None)
def coefficients(d):
    def theta(x):
        return mp.jtheta(1, mp.pi*x, q)
    den = theta(v+k)*theta(d)
    return theta(k)*theta(d+v)/den, theta(v)*theta(d+k)/den


def checked(i, f, mode=1):
    def apply(row, u):
        a, b = coefficients((u[i]-u[i+1])/mode)
        return a*f(row, u)-b*f(swap(row, i), swap(u, i))
    return apply


def flip(i, f):
    return lambda row, u: f(row, swap(u, i))


def dilation(n, f):
    return lambda row, u: f(row, tuple(x/n for x in u))


def particle(j, kind, f):
    def apply(row, u):
        pos = row.index(j)
        if kind == "X":
            return u[pos]*f(row, u)
        if kind == "U":
            return f(row, tuple(x+int(t == pos) for t, x in enumerate(u)))
        if kind == "partial":
            other = tuple(j+1 if a == j else j if a == j+1 else a for a in row)
            return (f(row, u)-f(other, u))/(u[pos]-u[row.index(j+1)])
        raise ValueError(kind)
    return apply


def test(n):
    u = base[:n]
    errors, defects = [], []
    for i in range(n-1):
        def opposite_R(f):
            return flip(i, checked(i, f))
        for row in permutations(range(n)):
            for kind in ("X", "U", "partial"):
                for j in range(n-int(kind == "partial")):
                    left = opposite_R(particle(j, kind, sample))(row, u)
                    right = flip(i, particle(j, kind, flip(i, opposite_R(sample))))(row, u)
                    errors.append(abs(left-right))
            for m in (-3, -1, 2, 3):
                lhs = dilation(m, checked(i, sample))(row, u)
                rhs = checked(i, dilation(m, sample), m)(row, u)
                errors.append(abs(lhs-rhs))
                if m == 2:
                    defects.append(abs(lhs-checked(i, dilation(m, sample))(row, u)))
    assert max(errors) < mp.mpf("1e-50")
    assert max(defects) > mp.mpf(".01")
    print(f"N={n}, {len(errors)} tests, max absolute residual {mp.nstr(max(errors), 4)}, "
          f"fixed exchange dilation defect {mp.nstr(max(defects), 5)}")


def stable():
    # Coefficient of omega^r z^m and of its opposite z -> 1/z.
    def coeff(r, m):
        return abs(m)*int(r % m == 0 and (m > 0 or r > 0)) if m else 0
    for r in range(13):
        for m in range(-12, 13):
            assert coeff(r, m)-coeff(r, -m) == (m if r == 0 else 0)
    print("Stable distribution: orders 0 through 12, modes -12 through 12.")


if __name__ == "__main__":
    for size in (2, 3, 4):
        test(size)
    stable()
