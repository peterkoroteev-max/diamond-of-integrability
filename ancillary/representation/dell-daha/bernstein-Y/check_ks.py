"""Three-particle check of the spherical Bernstein lift through omega^2.

Run with Python 3, mpmath and sympy: python3 check_ks.py > ks.txt
Exact coinvariant matrices are expanded in ordered words before evaluating
the theta difference operators. Commutativity of H_1 and H_2 is not imposed.
"""
from functools import lru_cache
from itertools import combinations, product

from mpmath import mp
import sympy as sp

mp.dps = 80
cache = lru_cache(None)
order = 2
p = mp.mpc("0.017", "0.003")
Q, t = mp.mpf("0.813"), mp.mpf("1.177")
x = tuple(map(mp.mpf, ("0.71", "1.24", "1.89")))
a, b = mp.mpf("1.03"), mp.mpf("1.67")
origin = (0, 0, 0)
pairs = list(combinations(range(3), 2))


@cache
def theta(u):
    """Multiplicative odd theta, (u;p)_infty (p/u;p)_infty."""
    value, pk = 1-u, p
    while abs(pk) * max(abs(u), 1/abs(u)) > mp.eps/10:
        value *= (1-pk*u) * (1-pk/u)
        pk *= p
    return value


def add(l, n):
    return tuple(i+j for i, j in zip(l, n))


@cache
def point(l):
    return tuple(u*Q**i for u, i in zip(x, l))


@cache
def coefficient(l, n):
    """Monic Delta(t^n Q^l x)/Delta(Q^l x), Delta = prod x_j theta(x_i/x_j)."""
    y = point(l)
    value = mp.mpf(1)
    for i, j in pairs:
        u = y[i]/y[j]
        value *= t**n[j]*theta(u*t**(n[i]-n[j]))/theta(u)
    return value


def wave(l):
    u, v, w = point(l)
    return 1+u+v+w+(u*v+u*w+v*w)**2+1/(u*v*w)


# For k<=2 each n_i belongs to {-1,0,1,2}.
support = {(r, k): [] for r in range(4) for k in range(order+1)}
for n in product(range(-1, 3), repeat=3):
    key = (sum(n), sum(i*(i-1)//2 for i in n))
    if key in support:
        support[key].append(n)
assert support[0, 0] == [origin]


def apply_D(r, k, rest, j, l):
    return mp.fsum(coefficient(l, n)*action(rest, j, add(l, n))
                   for n in support[r, k])


@cache
def action(word, k, l=origin):
    """[omega^k] H_{word[0]} ... H_{word[-1]} wave at Q^l x.

    Solve D_0 F = D_r F' by subtracting all positive orders of the pivot.
    """
    if not word:
        return wave(l) if k == 0 else mp.mpf(0)
    return (mp.fsum(apply_D(word[0], j, word[1:], k-j, l) for j in range(k+1))
            - mp.fsum(apply_D(0, j, word, k-j, l) for j in range(1, k+1)))


# Compute the matrices of multiplication by z_i over the symmetric center.
z = sp.symbols("z1:4")
u, v, w = z
s = sp.Rational(1177, 1000)
assert mp.mpf(int(s.p))/int(s.q) == t
E = [u+v+w, u*v+u*w+v*w, u*v*w]
S = 1+s+s**2
B = [1, u-s**2*E[0]/S, v-s*E[0]/S, v*w-E[1]/S, u*w-s*E[1]/S,
     (u-s*v)*(u-s*w)*(v-s*w)]


@cache
def expansion(d):
    monomials = [e for e in product(range(d+1), repeat=3) if sum(e) == d]
    labels, cols = [], []
    for i, f in enumerate(B):
        for k in product(range(d+1), repeat=3):
            word = tuple(r for r in (1, 2, 3) for _ in range(k[r-1]))
            if sum(word) + sp.Poly(f, *z).total_degree() == d:
                labels.append((i, word))
                cols.append(sp.Poly(f*sp.prod(E[r-1] for r in word), *z))
    A = sp.Matrix([[c.coeff_monomial(m) for c in cols] for m in monomials])
    return monomials, labels, A.inv()


def matrix(images):
    # Each key is (output basis index, input basis index, ordered H-word).
    out = {}
    for j, image in enumerate(images):
        poly = sp.Poly(image, *z)
        monomials, labels, inverse = expansion(poly.total_degree())
        coords = inverse*sp.Matrix([poly.coeff_monomial(m) for m in monomials])
        for (i, word), c in zip(labels, coords):
            if c:
                out[i, j, word] = mp.mpf(int(c.p))/int(c.q)
    return out


def hecke(f, i):
    zi, zj = z[i], z[i+1]
    sf = sp.sympify(f).xreplace({zi: zj, zj: zi})
    return s*f - (zi-s*zj)*sp.cancel((f-sf)/(zi-zj))


Y = [matrix([zi*f for f in B]) for zi in z]
T = [matrix([hecke(f, i) for f in B]) for i in range(2)]
assert all(not word for op in T for _, _, word in op)


def multiply(A, C):
    entries = {}
    for (i, j, w1), c in A.items():
        for (h, k, w2), d in C.items():
            if j == h:
                key = (i, k, w1+w2)
                entries[key] = entries.get(key, 0) + c*d
    return entries


def discrepancy(terms, k, columns):
    # Maximum scaled residual over the chosen input columns and all outputs.
    entries = {}
    for sign, operator in terms:
        for (i, j, word), c in operator.items():
            if j in columns:
                entries.setdefault((i, j), []).append(sign*c*action(word, k))
    return max(abs(mp.fsum(values))/max(1, mp.fsum(map(abs, values)))
               for values in entries.values())


def check(name, terms, columns=range(6)):
    errors = [discrepancy(terms, k, columns) for k in range(order+1)]
    print(f"{name:35}", " ".join(f"{mp.nstr(e, 5):>12}" for e in errors))
    assert max(errors) < mp.mpf("1e-65")


print("N=3, p=0.017+0.003i, Q=0.813, t=1.177, x=(0.71,1.24,1.89)")
print("Monic KS coefficients, left pivot inverse, 80 working digits")
print("Scaled residuals                         omega^0      omega^1      omega^2")
check("[H_1, H_2] on symmetric input", [(1, {(0, 0, (1, 2)): 1}), (-1, {(0, 0, (2, 1)): 1})])
for i, j in pairs:
    check(f"[Y_{i+1}, Y_{j+1}]", [(1, multiply(Y[i], Y[j])), (-1, multiply(Y[j], Y[i]))])
for i in (0, 1):
    check(f"T_{i+1} Y_{i+2} T_{i+1} - t Y_{i+1}",
          [(1, multiply(multiply(T[i], Y[i+1]), T[i])), (-t, Y[i])])
for i, j in ((0, 2), (1, 0)):
    check(f"[T_{i+1}, Y_{j+1}]", [(1, multiply(T[i], Y[j])), (-1, multiply(Y[j], T[i]))])
for r in (1, 2, 3):
    terms = [(-1, {(0, 0, (r,)): 1})]
    for I in combinations(range(3), r):
        op = Y[I[0]]
        for j in I[1:]:
            op = multiply(op, Y[j])
        terms.append((1, op))
    check(f"e_{r}(Y) - H_{r} on symmetric input", terms, [0])
    terms[0] = (-1, {(i, i, (r,)): 1 for i in range(6)})
    check(f"e_{r}(Y) - H_{r} I in basis", terms)

print("\nAbsolute values of the three coefficients on the symmetric test wave")
for r in (1, 2, 3):
    values = [abs(action((r,), k)) for k in range(order+1)]
    print(f"H_{r}", *(mp.nstr(e, 10) for e in values))
    if r < 3:
        assert min(values) > mp.mpf("1e-10")
    else:
        assert abs(action((3,), 0)-t**3*wave((1, 1, 1))) < mp.mpf("1e-65")
        assert max(values[1:]) < mp.mpf("1e-65")


def g(y):
    return theta(y/(Q*a))*theta(Q*y/b)/(theta(y/a)*theta(y/b))


def direct(l):
    U, V = map(g, point(l)[:2])
    return (1-t)*V/(U-V)


# Coefficient of the direct graph in [t^3 T^(1,1,1), mathsf T_1].
obstruction = t**3 * (direct((1, 1, 1)) - direct(origin))
print("\nDegree-two position pencil with a=1.03, b=1.67")
print("Bare total shift obstruction, direct graph:", mp.nstr(obstruction, 16))
assert abs(obstruction) > mp.mpf("1e-10")
print("All checks passed.")
