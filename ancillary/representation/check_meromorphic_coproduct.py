"""Numerical checks of ordered meromorphic assembly, using Python 3 and mpmath.

Compute all endpoints of words on two and three rows. Track the shared
auxiliary translation, retain negative signatures, and compare the two
bracketings to the flat ordered formula. These are finite examples.
"""
from collections import Counter, defaultdict
from functools import lru_cache
from mpmath import mp

mp.dps = 100
omega, Q, t, z, w, probe = map(mp.mpf, ("0.0049", "0.63", "0.79", "0.51", "1.31", "0.27"))
anchors = tuple(map(mp.mpf, ("0.73", "1.14", "1.63")))
frames = tuple(map(mp.mpf, ("1.21", "0.91", "1.37")))
counts, errors = Counter(), Counter()


def check(name, lhs, rhs, digits=48):
    err = abs(lhs-rhs) / max(1, abs(lhs), abs(rhs))
    if not err < mp.power(10, -digits):
        raise AssertionError((name, lhs, rhs, err))
    errors[name] = max(errors[name], err)
    counts[name] += 1


@lru_cache(None)
def theta(x):
    return mp.qp(x, omega)*mp.qp(omega/x, omega)


def b(x):
    return theta(t*x)/theta(Q*x)


ell = theta(t)*theta(Q/t)/theta(Q)
theta_prime = -mp.qp(omega, omega)**2


@lru_cache(None)
def r(x):
    return theta(t*x)*theta(Q*x/t)/(ell*theta(x)*theta(Q*x))


def K(v, V):
    return mp.fprod(r(v/x) for x in V)


def block(tree, V):
    if isinstance(tree, int):
        return V[tree:tree+1]
    return block(tree[0], V) + block(tree[1], V)


def edges(tree, V, op):
    # Each edge carries its lower endpoint until all Cartan factors act.
    upper = op == "E"
    if isinstance(tree, int):
        yield tree, V[tree] if upper else V[tree]/Q, mp.one
    else:
        for side in (0, 1):
            other = block(tree[1-side], V)
            for i, u, a in edges(tree[side], V, op):
                yield i, u, a*K(u, other) if side == upper else a


def flat(V, op):
    # Independent formula for the ordered action, including reversed lower ratios.
    for i, x in enumerate(V):
        if op == "E":
            yield i, x, mp.fprod(r(x/y) for y in V[:i])
        else:
            yield i, x/Q, mp.fprod(r(y/x) for y in V[i+1:])


def action(tree, word, mu, a=anchors, arg=w):
    # Each output records a signature and a power of the auxiliary translation T.
    cur = {(mu, 0): mp.one}
    for op in reversed(word):
        out = defaultdict(lambda: mp.zero)
        for (m, shift), coeff in cur.items():
            V = tuple(x*Q**j for x, j in zip(a, m))
            if op == "K":
                out[m, shift] += coeff*K(probe, V)
                continue
            paths = flat(V, op) if tree is None else edges(tree, V, op)
            for i, u, weight in paths:
                upper = op == "E"
                step = 1 if upper else -1
                p = b(z*u)/b(z)/frames[i] if upper else frames[i]*b(arg)/b(arg*u)
                n = m[:i]+(m[i]+step,)+m[i+1:]
                d = -m[i] if upper else m[i]-1
                out[n, shift+d] += coeff*weight*p
        cur = out
    return cur


def spectral(V, arg):
    v = 1/(Q*z)
    if arg == Q*z/t:
        # Coalescing poles at v. The first logarithmic jet enters with a minus sign.
        jet = mp.diff(lambda e: K(v*mp.exp(e), V), 0)
        return -theta(t/Q)*b(arg)*theta(Q/t)*jet/(b(z)*theta_prime)
    prefactor = theta(t/Q)*b(arg)/(b(z)*b(arg/(Q*z)))
    return prefactor*(K(1/(t*arg), V)-K(v, V))


def bracket(tree, mu, a=anchors, arg=w):
    V = tuple(x*Q**j for x, j in zip(a, mu))
    fe, ef = (action(tree, word, mu, a, arg) for word in ("FE", "EF"))
    diag = (mu, 0)
    for key in fe.keys() | ef.keys():
        if key != diag:
            check("mixed off-diagonal", fe[key], ef[key])
    value = fe[diag]-ef[diag]
    check("double pole" if arg == Q*z/t else "simple poles", value, spectral(V, arg))
    return value


def k(mu):
    return sum(j*(j-1)//2 for j in mu)


def assembly():
    for mu in ((-2, 0), (1, -1), (-1, 2, 0), (1, -2, 3)):
        trees = [(0, 1)] if len(mu) == 2 else [((0, 1), 2), (0, (1, 2))]
        for tree in trees:
            bracket(tree, mu)
            bracket(tree, mu, arg=Q*z/t)
        for word in ("E", "F", "EF", "FE", "EEKFF", "FEFKE", "FFEKEE", "EEFKFE"):
            direct = action(None, word, mu)
            for tree in trees:
                result = action(tree, word, mu)
                if result.keys() != direct.keys():
                    raise AssertionError((tree, word, mu, "support"))
                for (n, shift), coeff in result.items():
                    if shift != k(mu)-k(n):
                        raise AssertionError((tree, word, mu, n, shift))
                    check("two rows" if len(mu) == 2 else "three rows", coeff, direct[n, shift])


def moving_poles():
    # A single edge diverges. The mixed return has a regular continuation
    # given by the fixed spectral probes, even on a translated diagonal.
    x, delta = anchors[0], mp.mpf("1e-20")
    for y, sign in ((x, 1), (x/Q, -1)):
        V = (x, y*mp.exp(delta))
        weight = action((0, 1), "E", (0, 0), V)[(0, 1), 0]
        residue = sign*b(z*y)/(frames[1]*b(z)*theta_prime)
        check("moving edge residue", delta*weight, residue, 16)
        value = bracket((0, 1), (0, 0), V)
        check("regular return", value, spectral((x, y), w), 16)


if __name__ == "__main__":
    assembly()
    moving_poles()
    for name in counts:
        print(f"{name:22} {counts[name]:4}   max scaled error {mp.nstr(errors[name], 5)}")
