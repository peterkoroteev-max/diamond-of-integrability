"""Complete Cherednik currents in ranks three and four.

Run python3 -B check_extract.py (Python 3.9+ and mpmath 1.3).
Every argument is recorded as ordered pairs (original index, Q exponent).
A term supported on a permutation has all Q exponents zero.
"""

from functools import lru_cache
from math import prod
from mpmath import mp

mp.dps = 110
p = mp.mpc(".017", ".003")
kappa = mp.mpc(".113", ".022")
t, Q = mp.mpf("1.177"), mp.mpf(".813")
positions = tuple(map(mp.mpf, (".731", ".953", "1.237", "1.559")))
anchors = tuple(map(mp.mpf, ("2.41", "3.37", "4.21")))
poch = mp.qp(p, p)


@lru_cache(None)
def th(v):
    """Multiplicative Jacobi series normalization."""
    return poch * mp.qp(v, p) * mp.qp(p / v, p)


def h(i, v):
    return prod(th(v / b) for b in anchors[:i])


def Z(i, x):
    return kappa * prod(anchors[:i]) * prod(x[i:])


def seed(N):
    return tuple((i, 0) for i in range(N))


def shift(arg, i, n):
    j, d = arg[i]
    return arg[:i] + ((j, d + n),) + arg[i+1:]


def swap(arg, i, j):
    out = list(arg)
    out[i], out[j] = out[j], out[i]
    return tuple(out)


def at(x, entry):
    return x[entry[0]] * Q**entry[1]


def unpack(x, arg):
    return tuple(at(x, entry) for entry in arg)


def direct_product(x, arg, i, n):
    """Expand d_i g_i R_{i,i+1} ... R_{i,N} g_i^{-1} T_i^n.

    The bare reflection is evaluated before any theta simplification.
    """
    a = t**n
    values = unpack(x, arg)
    z = Z(i, values)
    u = values[i]
    d = h(i, a*u) / h(i, u) * th(a*z) / th(z)

    def g(v):
        return h(i+1, v) / (v * h(i, a*v) * th(anchors[i]*z/v))

    terms = {arg: d*g(u)}
    for k in range(i+1, len(x)):
        H = 1 / (z * a**(k-i))
        out = {}
        for state, c in terms.items():
            v = at(x, state[i]) / at(x, state[k])
            flipped = swap(state, i, k)
            assert state not in out and flipped not in out
            out[state] = c * th(a*v) / th(v)
            out[flipped] = -c * th(a) * th(H*v) / (th(H)*th(v))
        terms = out
    return {shift(state, i, n): c/g(at(x, state[i]))
            for state, c in terms.items()}


def single(x, i, k, n, residue=False):
    """Closed single-swap coefficient. For residue replace theta(a^r Z)
    at a^r Z = 1 by its derivative with respect to a^r Z - 1.
    """
    a, z, b = t**n, Z(i, x), anchors[i]
    u, v, r = x[i], x[k], k-i
    q = (-th(a) * th(u/b) * th(a**r*z*v/u) * h(i, a*v) * th(b*z/v)
         / (th(z) * th(b*z/u) * th(u/v) * h(i+1, v)))
    if r > 1:
        q *= th(a*z) / (-poch**3 if residue else th(a**r*z))
    else:
        assert not residue
    for l in range(i+1, len(x)):
        if l != k:
            y = u if l < k else v
            q *= th(a*y/x[l]) / th(y/x[l])
    return q


def relative(x, y):
    return abs(x - y) / (1 + abs(y))


def terminal(N, n, u):
    """Coefficient of the last row, transported by a suffix permutation."""
    c = kappa * prod(anchors[:N-1])
    def g(v):
        return h(N-1, v) * th(c*v)
    return g(t**n * u) / g(u)


def filtered(x, i, n):
    """Start with the transported terminal mode -n at j, on the left.
    Evaluate all successive right-minus-left multiplication filters.
    """
    N = len(x)
    j = i + 1
    def F(v):
        return terminal(N, 1, v) * terminal(N, -1, Q*v)
    initial = shift(seed(N), j, -n)
    y = unpack(x, initial)
    term = terminal(N, -n, x[j])
    coeff = direct_product(x, initial, i, n)
    for k, l in [(j, j)] + [(k, j) for k in range(j+1, N)]:
        coeff = {a: c * (F(at(x, a[k])) - F(y[l])) for a, c in coeff.items()}
        # A killed term has identical arguments on both sides, no cutoff.
        coeff = {a: c for a, c in coeff.items() if c != 0}
    expected = swap(seed(N), i, j)
    assert set(coeff) == {expected}
    actual = term * coeff[expected]
    prediction = term * single(y, i, j, n) * (F(y[i]) - F(y[j]))
    for k in range(j+1, N):
        prediction *= F(y[k]) - F(y[j])
    assert abs(actual) > mp.mpf("1e-14")
    return actual, relative(actual, prediction)


def check_rows(N):
    x = positions[:N]
    for i in range(N-1):
        closed, extract, periodic = [], [], []
        for n in (1, -2):
            terms = direct_product(x, seed(N), i, n)
            for k in range(i+1, N):
                key = shift(swap(seed(N), i, k), i, n)
                closed.append(relative(terms[key], single(x, i, k, n)))
            c, err = filtered(x, i, n)
            extract.append(err)
            for j in range(i, N):
                shifted = x[:j] + (p*x[j],) + x[j+1:]
                shifted_c, _ = filtered(shifted, i, n)
                periodic.append(relative(shifted_c, c))
        errors = [max(q) for q in (closed, extract, periodic)]
        assert max(errors) < mp.mpf("1e-90")
        print(f"  N={N}  i={i+1}  surviving swap s{i+1}{i+2}  " +
              "  ".join(mp.nstr(e, 4) for e in errors))


def on_divisor(N, r, eps):
    prefix = positions[:N-1]
    return prefix + ((1+eps) / (t**r * kappa * prod(prefix)),)


def check_divisors(N):
    eps1, eps2 = mp.mpf("1e-25"), mp.mpf("1e-46")
    for r in range(N):
        u = on_divisor(N, r, eps1)
        v = on_divisor(N, r, eps2)
        near = direct_product(u, seed(N), 0, 1)
        closer = direct_product(v, seed(N), 0, 1)
        if r == 1:
            # The candidate pole is removable simultaneously in every path.
            err = max(relative(near[k], closer[k]) for k in near)
            assert err < mp.mpf("1e-21")
            print(f"  N={N}  r=1  all {len(near)} paths finite  " +
                  f"max change {mp.nstr(err, 4)}")
            continue
        x = on_divisor(N, r, mp.zero)
        if r == 0:
            key = shift(seed(N), 0, 1)
            prediction = th(t)/(-poch**3) * prod(
                th(t*x[0]/y)/th(x[0]/y) for y in x[1:])
        else:
            key = shift(swap(seed(N), 0, r), 0, 1)
            prediction = single(x, 0, r, 1, residue=True)
        assert abs(prediction) > mp.mpf("1e-14")
        assert relative(near[key]*eps1, prediction) < mp.mpf("1e-21")
        err = relative(closer[key]*eps2, prediction)
        assert err < mp.mpf("1e-42")
        print(f"  N={N}  r={r}  |residue| {mp.nstr(abs(prediction), 7)}  " +
              f"scaled error {mp.nstr(err, 4)}")


if __name__ == "__main__":
    print("110 digits, p = 0.017 + 0.003i, kappa = 0.113 + 0.022i, Q = 0.813, t = 1.177")
    print("Modes 1 and -2. Errors for single-swap formula, filtered coefficient, ellipticity")
    for rank in (3, 4):
        check_rows(rank)
    print("Collective poles in t^r Z_1 - 1, mode 1. Offsets 1e-25 and 1e-46")
    for rank in (3, 4):
        check_divisors(rank)
    print("All checks passed.")
