"""Three-particle check of the mixed Bernstein action. Requires mpmath and SymPy.

Run python3 check_mixed.py. We compare all normal-ordered graph coefficients
at one position, for the elementary and normalized theta lifts. A change of
homogeneous lift is tested independently on the elementary generators.
"""
from functools import lru_cache
from itertools import permutations, product
from collections import defaultdict
from mpmath import mp
import sympy as sp

mp.dps = 80
p = mp.mpc('0.017', '0.003')
Q, t = map(mp.mpf, ('0.813', '1.177'))
x = tuple(map(mp.mpf, ('0.71', '1.24', '1.89')))
a, b = map(mp.mpf, ('1.03', '1.67'))
o = (0, 0, 0)
perms = list(permutations(range(3)))
cache = lru_cache(None)


@cache
def theta(u):
    ans, pk = 1-u, p
    while abs(pk) * max(abs(u), 1/abs(u)) > mp.eps/10:
        ans *= (1-pk*u) * (1-pk/u)
        pk *= p
    return ans


def g(u):
    return theta(u/(Q*a))*theta(u*Q/b)/(theta(u/a)*theta(u/b))


def add(a, b):
    return tuple(i+j for i, j in zip(a, b))


@cache
def pos(l):
    return tuple(u*Q**k for u, k in zip(x, l))


@cache
def chart(l):
    return tuple(map(g, pos(l)))


def elementary(y):
    u, v, w = y
    return u+v+w, u*v+u*w+v*w, u*v*w


def basis(y, s, c):
    """c=0 is the simple-pole choice. c is an optional homogeneous shear."""
    u, v, w = y
    E1, E2, _ = elementary(y)
    S = 1+s+s*s
    L1, L2 = u-s*s*E1/S, v-s*E1/S
    return [1, L1, L2, v*w-E2/S+c*E1*L1,
            u*w-s*E2/S+c*E1*((s-1)*L1+s*L2), (u-s*v)*(u-s*w)*(v-s*w)]


@cache
def frame(l, c):
    return mp.matrix([basis([1/chart(l)[i] for i in pi], t, c) for pi in perms])


@cache
def inv_frame(l, c):
    return frame(l, c)**-1


# Build all three multiplication matrices over the polynomial center
# by exact homogeneous reduction. No Hecke relation is assumed here.
@cache
def multipliers(c):
    z = sp.symbols('z1:4')
    E = elementary(z)
    B = basis(z, sp.Rational(1177, 1000), c)

    @cache
    def reduction(deg):
        mon = [h for h in product(range(deg+1), repeat=3) if sum(h) == deg]
        labels, columns = [], []
        for i, f in enumerate(B):
            for k in product(range(deg+1), repeat=3):
                word = tuple(r for r in (1, 2, 3) for _ in range(k[r-1]))
                if sum(word) + sp.Poly(f, *z).total_degree() == deg:
                    labels.append((i, word))
                    columns.append(sp.Poly(f*sp.prod(E[r-1] for r in word), *z))
        A = sp.Matrix([[v.coeff_monomial(m) for v in columns] for m in mon])
        return labels, mon, A.inv()

    mats = [defaultdict(lambda: mp.matrix(6, 6)) for _ in z]
    for i, zi in enumerate(z):
        for j, f in enumerate(B):
            poly = sp.Poly(zi*f, *z)
            labels, mon, inverse = reduction(poly.total_degree())
            coords = inverse*sp.Matrix([poly.coeff_monomial(m) for m in mon])
            for (k, word), d in zip(labels, coords):
                if d:
                    mats[i][word][k, j] = mp.mpf(int(d.p))/int(d.q)
    return mats


@cache
def Xmat(l, c, j):
    """The multiplication matrix of X_j at the translated argument."""
    E = elementary([1/u for u in chart(l)])
    M = mp.matrix(6, 6)
    for word, C in multipliers(c)[j].items():
        M += C * mp.fprod(E[k-1] for k in word)
    return (M*M-E[0]*M+E[1]*mp.eye(6))/E[2]


# Ordered products of D_r / H_r retain every output shift graph.
D_modes = defaultdict(list)
for n in product(range(-1, 3), repeat=3):
    k = sum(i*(i-1)//2 for i in n)
    if k <= 1:
        D_modes[sum(n), k].append(n)


@cache
def D(n, l):
    u = pos(l)
    return mp.fprod(t**n[j]*theta(t**(n[i]-n[j])*u[i]/u[j])/theta(u[i]/u[j])
                    for i, j in [(0, 1), (0, 2), (1, 2)])


@cache
def paths(word, k, l=o):
    """Evaluate [omega^k] H_word at Q^l x via the left pivot recursion."""
    if not word:
        return {l: mp.mpf(1)} if k == 0 else {}
    if word[0] == -3:  # H_3^{-1}
        return {v: u/t**3 for v, u in paths(word[1:], k, add(l, (-1,)*3)).items()}
    out = defaultdict(mp.mpc)
    for j in range(k+1):
        for n in D_modes[word[0], j]:
            for end, h in paths(word[1:], k-j, add(l, n)).items():
                out[end] += D(n, l)*h
    if k == 1:
        for n in D_modes[0, 1]:
            for end, h in paths(word, 0, add(l, n)).items():
                out[end] -= D(n, l)*h
    return dict(out)


def ordered(word, k, normalized):
    out = defaultdict(mp.mpc, paths(word, k))
    if normalized and k == 1:
        corr = {1: [(-1,(1,)),(-1,(2,2,-3)),(1,(1,1,2,-3))],
                2: [(-1,(2,)),(-1,(1,1)),(1,(1,2,2,-3))], 3: []}
        for j, r in enumerate(word):
            for sign, extra in corr[r]:
                for l, h in paths(word[:j]+extra+word[j+1:], 0).items():
                    out[l] += sign*h
    return dict(out)


def graph_rows(c, k, normalized):
    """Return first orbit row V_0 C_{i,lambda}, prior to right extraction."""
    rows = []
    for mat in multipliers(c):
        d = defaultdict(lambda: mp.matrix(1, 6))
        for word, C in mat.items():
            u = frame(o, c)[0, :]*C
            for l, v in ordered(word, k, normalized).items():
                d[l] += v*u
        rows.append(d)
    return rows


def rel(u, v):
    return abs(u-v)/max(1, abs(u), abs(v))


def mixed(c, k, normalized):
    rows = graph_rows(c, k, normalized)
    worst, incorrect, reverse = 0, 0, 0
    graphs = set()
    for i, row in enumerate(rows):
        for l, u in row.items():
            P = inv_frame(l, c)
            coeff = u*P
            for j in range(3):
                right = (u*Xmat(l, c, j))*P
                stale = (u*Xmat(o, c, j))*P
                for r, pi in enumerate(perms):
                    # T^lambda pi X_j = g(Q^lambda_{pi(j)} x_{pi(j)}) T^lambda pi.
                    direct = coeff[r]*chart(l)[pi[j]]
                    worst = max(worst, rel(direct, right[r]))
                    incorrect = max(incorrect, rel(direct, stale[r]))
                    reverse = max(reverse, rel(direct, chart(o)[j]*coeff[r]))
                    if abs(coeff[r]) > mp.mpf('1e-45'):
                        graphs.add((l, pi))
    assert worst < mp.mpf('1e-55') and incorrect > mp.mpf('0.01') and reverse > mp.mpf('0.01')
    print(f'  omega^{k}: {len(graphs)} graphs, max scaled error {mp.nstr(worst, 5)}, '
          f'wrong unshifted argument {mp.nstr(incorrect, 5)}, '
          f'wrong reversed order {mp.nstr(reverse, 5)}')
    return rows


def pair_rows(c, k, j, h):
    """The coefficients of Y_j Y_h on symmetric inputs."""
    M = multipliers(c)
    result = defaultdict(mp.mpc)
    for word, mat in M[j].items():
        for word2, mat2 in M[h].items():
            val = (frame(o, c)[0, :]*mat*mat2)[0, 0]
            for l, coeff in paths(word+word2, k).items():
                result[l] += val*coeff
    return result


def shear(k):
    c = 2
    F = frame(o, 0)[0, 1]
    base = pair_rows(0, k, 1, 2)
    alt = pair_rows(c, k, 1, 2)
    rhs = defaultdict(mp.mpc, {l: -c*F*h for l, h in paths((1,), k).items()})
    if k == 0:
        rhs[o] += c*F*sum(1/y for y in chart(o))
    support = set(base) | set(alt) | set(rhs)
    err = max(rel(alt[l]-base[l],rhs[l]) for l in support)
    gap = max(abs(alt[l]-base[l]) for l in support)
    assert err < mp.mpf('1e-55') and gap > mp.mpf('0.01')
    print(f'  omega^{k}: max scaled defect formula error {mp.nstr(err, 5)}, '
          f'largest change in a shift coefficient {mp.nstr(gap, 7)}')


print('N=3, p=0.017+0.003i, Q=0.813, t=1.177, a=1.03, b=1.67')
print('x=(0.71,1.24,1.89), 80 working digits. All nine products Y_i X_j.')
for c, normalized in [(0, False), (0, True), (2, False)]:
    print(f'{"Theta" if normalized else "Elementary"} convention, shear c={c}')
    for k in (0, 1):
        mixed(c, k, normalized)
print("Shear c=2 in Y_2 Y_3 on symmetric inputs, elementary convention")
for k in (0, 1):
    shear(k)
print('All checks passed.')
