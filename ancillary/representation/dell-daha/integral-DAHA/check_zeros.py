"""Check the inversion-divisor obstruction with the monic KS normalization.

Run with Python 3 and mpmath.  Coordinates use zero-based indices in code.
The coefficient recursion uses D_0 H_r = D_r and no assumed zero divisors.
"""
from functools import lru_cache
from itertools import combinations, product
from mpmath import mp

mp.dps = 100
p = mp.mpc(".017", ".003")
Q, t = mp.mpf(".813"), mp.mpf("1.177")
a, b = mp.mpf("1.03"), mp.mpf("1.67")
tail = tuple(mp.mpc(re, im) for re, im in
             [("1.24", "-.28"), ("1.89", ".11"), ("-.7", ".53")])
cache = lru_cache(None)


@cache
def theta(u):
    # Omit (p;p)_infinity, which cancels from each quotient.
    f, h = 1-u, p
    while abs(h)*max(abs(u), 1/abs(u)) > mp.eps/20:
        f *= (1-h*u)*(1-h/u)
        h *= p
    return f


def g(u):
    return theta(u/(Q*a))*theta(Q*u/b)/(theta(u/a)*theta(u/b))


def sub(v, w):
    return tuple(i-j for i, j in zip(v, w))


def add(v, w):
    return tuple(i+j for i, j in zip(v, w))


def degree(n):
    return sum(i*(i-1)//2 for i in n)


def test(N):
    zero = (0,)*N
    e1, e2 = (1,)+(0,)*(N-1), (0, 1)+(0,)*(N-2)
    alpha = sub(e1, e2)
    lam = add(e1, alpha)
    assert degree(lam) == 2
    # [-1,2] includes every possible coordinate through order one.
    support = {}
    for n in product(range(-1, 3), repeat=N):
        if degree(n) <= 1:
            support.setdefault((sum(n), degree(n)), []).append(n)
    assert support[0, 0] == [zero]
    assert lam not in support.get((1, 1), ())

    def at(level):
        # This is the wall t Q^level x_1/x_2 = 1.
        x = (tail[0]/(t*Q**level),) + tail[:N-1]

        @cache
        def point(l):
            return tuple(u*Q**m for u, m in zip(x, l))

        @cache
        def weight(l, n):
            u = point(l)
            return mp.fprod(t**n[j] *
                            theta(t**(n[i]-n[j])*u[i]/u[j])/theta(u[i]/u[j])
                            for i, j in combinations(range(N), 2))

        @cache
        def H(r, d, n, l=zero):
            # Extract [omega^d T^n] H_r at Q^l x by the left pivot recursion.
            v = weight(l, n) if n in support.get((r, d), ()) else mp.mpf(0)
            return v - mp.fsum(weight(l, m)*H(r, d-j, sub(n, m), add(l, m))
                               for j in range(1, d+1)
                               for m in support.get((0, j), ()))

        val = H(1, 1, lam)
        expected = -weight(zero, alpha)*weight(alpha, e1)
        err = abs(val-expected)/(1+abs(expected))
        assert err < mp.mpf("1e-80")
        if N == 2:
            u = x[0]/x[1]
            exact_pair = -theta(t*t*u)*theta(t*Q*Q*u)/(t*theta(u)*theta(Q*Q*u))
            err = max(err, abs(val-exact_pair)/(1+abs(exact_pair)))
            assert err < mp.mpf("1e-80")
        if level == 0:
            # Every minuscule subset crossing the ordinary t-wall vanishes.
            zeros, nonzeros = [], []
            for n in product(range(2), repeat=N):
                if n[:2] == (1, 0):
                    zeros.append(abs(H(sum(n), 0, n)))
                if n[:2] == (0, 1):
                    nonzeros.append(abs(H(sum(n), 0, n)))
            assert len(zeros) == 2**(N-2)
            assert max(zeros) < mp.mpf("1e-80")
            assert min(nonzeros) > mp.mpf("1e-12")
            print(f"  order zero, {len(zeros)} crossed subsets: "
                  f"max absolute value {mp.nstr(max(zeros), 6)}")
            print(f"  reversed subsets: min absolute value {mp.nstr(min(nonzeros), 7)}")
            # Finite Hecke exchange term at this same wall.
            y, z = map(g, x[:2])
            coeff = (t*y-z)/(y-z)
            assert abs(coeff) > mp.mpf("1e-12")
            print("  finite Hecke exchange coefficient:", mp.nstr(coeff, 16))
        if level == 2:
            assert abs(val) < mp.mpf("1e-80")
        else:
            assert abs(val) > mp.mpf("1e-12")
        print(f"  level {level}: [omega T^(2,-1,0,...)] H_1 = {mp.nstr(val, 16)}")
        return err

    print(f"N={N}, d(2,-1,0,...)={degree(lam)}")
    errs = [at(i) for i in (0, 1, 2)]
    print("  max scaled recursion error:", mp.nstr(max(errs), 6))


if __name__ == "__main__":
    print(f"p={p}, Q={Q}, t={t}, a={a}, b={b}, {mp.dps} decimal digits")
    for rank in (2, 3, 4):
        test(rank)
    print("PASS: level 1 fails the proposed inversion zero in every tested rank.")
