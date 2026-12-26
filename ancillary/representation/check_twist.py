"""Numerical checks of the Cartan twist for ovals 2 and 3.

Run with Python 3 and mpmath. We use (C,K)=(1,1), KO's opposite
Drinfeld coproduct, q_1=Q, q_2=t^(-1), q_3=t/Q. Cartan characters
are tuples of nonzero spectral points, so their tensor product is
concatenation. The root tests are on kets, with raising at w=x and
lowering at w=x/Q. The shift test instead uses a left difference
operator T_I on functions. This reverses the ratio of twist values.

We compare numerical truncations for generic positive Q,t and a small
elliptic parameter. These checks test the level-zero identities only.
No nonzero-level or global analytic extension is assumed.
"""
from collections import Counter
from functools import lru_cache
from itertools import combinations, combinations_with_replacement
from mpmath import mp

mp.dps = 68
Q, t, omega = map(mp.mpf, ('0.79', '0.66', '0.0011'))
modes = range(1, 49)
tol = mp.mpf('1e-51')
count = Counter()
worst = mp.zero


def check(label, a, b):
    global worst
    err = abs(a - b) / max(mp.one, abs(a), abs(b))
    if not mp.isfinite(err) or err > tol:
        raise AssertionError((label, a, b, err))
    worst = max(worst, err)
    count[label] += 1


@lru_cache(None)
def power(X, m):
    return mp.fsum(x**m for x in X)


def d(m):
    return omega**m / (m * (1 - omega**m))


def b(m):
    return t**m + (Q/t)**m - 1 - Q**m


@lru_cache(None)
def c(m):
    return (1 - t**(-m)) * (1 - (t/Q)**m) / m


D = {m: d(m) * b(m) / 2 for m in modes}
A = {m: D[m] / (1 - Q**m) for m in modes}


@lru_cache(None)
def twist(X, Y):
    return mp.exp(mp.fsum(
        A[m] * (power(X, -m)*power(Y, m) - power(X, m)*power(Y, -m))
        for m in modes))


@lru_cache(None)
def B(X):
    return mp.exp(mp.fsum(A[m]*power(X, -m)*power(X, m) for m in modes))


def ck(X, Y):
    # Cheewaphutthisakun-Kanno (2.2), (2.5), (2.7) before the B gauge.
    def term(m):
        kappa = mp.fprod(q**m - 1 for q in (Q, 1/t, t/Q))
        return (m * omega**m / (kappa * (1 - omega**m))
                * c(m)*power(X, m) * c(-m)*power(Y, -m))
    return mp.exp(mp.fsum(term(m) for m in modes))


@lru_cache(None)
def poch(z):
    return mp.fprod(1 - omega**k * z for k in range(1, 31))


def theta_ratio(s):
    # R_omega(s)/R_0(s), with common zeros or poles canceled first.
    def h(z):
        return poch(z) * poch(1/z)
    return h(t*s) * h(Q*s/t) / (h(s)*h(Q*s))


def psi(X, w, elliptic):
    def R(s):
        base = (1-t*s)*(1-Q*s/t)/((1-s)*(1-Q*s))
        return base * theta_ratio(s) if elliptic else base
    return mp.fprod(R(w/x) for x in X)


@lru_cache(None)
def K(X, w):
    return mp.exp(-mp.fsum(D[m] * (w**m*power(X, -m)
                                     + (Q*w)**(-m)*power(X, m))
                           for m in modes))


@lru_cache(None)
def L(X, after, sign, w):
    # Independently evaluate the normalized, symmetrically dressed root.
    # U_+ acts after raising, U_- before lowering. a_0/a_omega comes
    # from the ratio of multiplicative Pochhammer products.
    a_ratio = (poch(1)*poch(Q**(-sign))
               / (poch((t/Q)**sign)*poch(t**(-sign))))
    points = after if sign == 1 else X
    log_u = mp.fsum(-sign*m*d(m)*c(-sign*m)*power(points, -sign*m)
                    * w**(sign*m) for m in modes)
    return a_ratio * mp.exp(log_u) * B(X)/B(after)


def roots(X, Y):
    for left in (True, False):
        U, V = (X, Y) if left else (Y, X)
        for i, x in enumerate(U):
            for sign in (1, -1):
                w = x if sign == 1 else x/Q
                new = U[:i] + (x * Q**sign,) + U[i+1:]
                after = (new, V) if left else (V, new)
                ratio = twist(*after)/twist(X, Y)
                # Delta^op(e) = e x 1 + psi^- x e.
                # Delta^op(f) = 1 x f + f x psi^+.
                has_psi = (sign == 1) != left
                spectator = K(V, w)
                check('K sign', ratio, spectator if has_psi else 1/spectator)
                old = psi(V, w, False) if has_psi else 1
                new_psi = psi(V, w, True) if has_psi else 1
                if has_psi:
                    check('psi', new_psi, old*spectator**2)
                # Apply the elliptic coproduct and undo the dressing
                # on the whole tensor product, including root scalars.
                transported = (new_psi * L(U, new, sign, w)
                               / L(U+V, new+V, sign, w))
                check('raising' if sign == 1 else 'lowering',
                      ratio * old, transported)


def shift(X, Y):
    QX = tuple(Q*x for x in X)
    ratio = twist(X, Y)/twist(QX, Y)
    def term(m):
        def split(n):
            M = power(X+Y, n)
            partial = (power(QX+Y, n) - M)/(Q**n - 1)
            return partial, M - partial
        u, v = split(m)
        um, vm = split(-m)
        return -D[m] * (u * vm + Q**(-m) * um * v)
    check('operator E', ratio, mp.exp(mp.fsum(term(m) for m in modes)))
    check('theta product', ratio, mp.sqrt(mp.fprod(theta_ratio(x/y)
                                         for x in X for y in Y)))


def weights(n):
    def iterated(mu):
        V = tuple(t**(n-i-1)*Q**m for i, m in enumerate(mu))
        return mp.fprod(twist(V[:i], (V[i],)) for i in range(1, n))
    vacuum = iterated((0,)*n)
    for parts in combinations_with_replacement(range(-1, 3), n):
        mu = parts[::-1]
        contracted = mp.fprod(theta_ratio(t**(i-j)*Q**(-k))
                         for i, j in combinations(range(n), 2)
                         for k in range(1, mu[i]-mu[j]+1))
        check('J_mu', iterated(mu)/vacuum, 1/mp.sqrt(contracted))


def run(n):
    V = tuple(1+mp.mpf(3*i*i+2*i+7)/29 for i in range(n))
    for k in range(n+1):
        for I in combinations(range(n), k):
            X = tuple(V[i] for i in I)
            Y = tuple(V[i] for i in range(n) if i not in I)
            check('skew', twist(X, Y)*twist(Y, X), 1)
            check('CK', twist(X, Y), ck(X, Y)*B(V)/(B(X)*B(Y)))
            shift(X, Y)
            if X and Y:
                roots(X, Y)
            for j in range(len(Y)+1):
                W, Z = Y[:j], Y[j:]
                check('cocycle', twist(X, W)*twist(X+W, Z),
                      twist(W, Z)*twist(X, W+Z))
    weights(n)
    print('N=%d passed. Cumulative maximum scaled error %s'
          % (n, mp.nstr(worst, 5)))


if __name__ == '__main__':
    for n in range(2, 6):
        run(n)
    print(dict(count))
    print('All %d checks passed.' % sum(count.values()))
