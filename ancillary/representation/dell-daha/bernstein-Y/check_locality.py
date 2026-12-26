"""Check single-output-shift locality at omega=0. Run python3 -B check_locality.py.

The finite Hecke generators have eigenvalues t,-1. Direct orbit multiplication
computes their symmetrizer independently of the closed product formula.
"""
from collections import deque
from functools import lru_cache
from itertools import combinations
from mpmath import mp

mp.dps = 80
p, Q, t = mp.mpc('.017', '.003'), mp.mpf('.813'), mp.mpf('1.177')
kappa = mp.mpc('.113', '.022')
anchors = tuple(map(mp.mpf, ('2.41', '3.37', '4.21')))
points = tuple(map(mp.mpf, ('.731', '.953', '1.237', '1.559')))


@lru_cache(None)
def theta(z):
    return mp.qp(z, p) * mp.qp(p / z, p)


def delta(x):
    return mp.fprod(v * theta(u / v) for u, v in combinations(x, 2))


def factorial(n):
    return mp.fprod(sum(t**j for j in range(i + 1)) for i in range(n))


def swap(pi, i):
    return pi[:i] + (pi[i+1], pi[i]) + pi[i+2:]


def check(n):
    x, ix = points[:n], tuple(range(n))
    a, b = anchors[n-2], 1 / (kappa * mp.fprod(anchors[:n-1]))
    errors = {}

    def compare(key, lhs, rhs):
        err = abs(lhs - rhs) / (1 + abs(rhs))
        errors[key] = max(errors.get(key, 0), err)
        if not err < mp.mpf('1e-52'):
            raise AssertionError((key, err))

    @lru_cache(None)
    def g(u):
        return theta(u / (Q*a)) * theta(u*Q / b) / (theta(u/a) * theta(u/b))

    def F(u, v):
        return (t*g(u) - g(v)) / (g(u) - g(v))

    def R(u, v):
        return theta(t*u/v) / theta(u/v) / F(u, v)

    def cross(y, r, factor):
        return mp.fprod(factor(u, v) for u in y[-r:] for v in y[:-r])

    def multiply(row, i):
        # Right multiplication of an orbit row by T_i = t + F_i (s_i - 1).
        out = {}
        for pi, c in row.items():
            f, other = F(x[pi[i]], x[pi[i+1]]), swap(pi, i)
            out[pi] = out.get(pi, 0) + c*(t-f)
            out[other] = out.get(other, 0) + c*f
        return out

    # All length-increasing edges test reduced words. Descents check quadratics.
    rows, queue = {ix: {ix: mp.mpf(1)}}, deque([ix])
    while queue:
        w = queue.popleft()
        for i in range(n-1):
            v, row = swap(w, i), multiply(rows[w], i)
            if v not in rows:
                rows[v] = row
                queue.append(v)
            else:
                for pi in row.keys() | rows[v].keys() | rows[w].keys():
                    expected = rows[v].get(pi, 0)
                    if w[i] > w[i+1]:
                        expected = t*expected + (t-1)*rows[w].get(pi, 0)
                    compare('Hecke multiplication', row.get(pi, 0), expected)

    sym = {pi: sum(row.get(pi, 0) for row in rows.values()) / factorial(n) for pi in rows}
    compare('Hecke normalization', sum(sym.values()), 1)
    orbit = {pi: tuple(x[i] for i in pi) for pi in rows}
    for pi, y in orbit.items():
        compare('Hecke normalization', sym[pi],
                mp.fprod(F(v, u) for u, v in combinations(y, 2)) / factorial(n))

    print(f'\nN = {n}, {len(rows)} orbit points')
    A = {}
    for r in (1, 2):
        gauss = factorial(n) / (factorial(r)*factorial(n-r))
        internal = t**(r*(r-1)//2)
        for J in combinations(ix, r):
            ks = delta(tuple(t*x[i] if i in J else x[i] for i in ix)) / delta(x)
            group = [pi for pi in rows if tuple(sorted(pi[-r:])) == J]
            derived = internal * gauss * sum(sym[pi]*cross(orbit[pi], r, R) for pi in group)
            compare('KS subset coefficients', derived, ks)
            if J == ix[-r:]:
                multiplier = gauss * sum(sym[pi] for pi in group)
                compare('tail multiplier', multiplier, cross(x, r, F))
                A[r] = ks / (internal * multiplier)
                compare('tail coefficients', A[r], cross(x, r, R))
                print(f'  r={r}  KS tail = {mp.nstr(ks, 16)}  A_{r} = {mp.nstr(A[r], 16)}')

    shifted = x[:-2] + (Q*x[-1], x[-2])
    forced = A[1] * cross(shifted, 1, R)
    ratio = forced / A[2]
    compare('two-step factorization', ratio, R(x[-1], x[-2])*R(x[-2], Q*x[-1]))
    if abs(ratio-1) < mp.mpf('1e-6'):
        raise AssertionError('Locality discrepancy too small')
    print('  forced A_2 =', mp.nstr(forced, 16))
    print('  forced A_2 / A_2 =', mp.nstr(ratio, 16))
    print('  absolute discrepancy from 1 =', mp.nstr(abs(ratio-1), 12))

    # A zero of the ratio on the same total-product fiber rules out a scalar repair.
    u, v = x[-2]/t, x[-2]
    y = (x[0]*x[-1]/u,) + x[1:-1] + (u,)
    compare('fixed product', mp.fprod(y), mp.fprod(x))
    compare('fixed-product zero', cross(y, 1, R)*cross(y[:-2]+(Q*u, v), 1, R)/cross(y, 2, R), 0)
    for key, val in errors.items():
        print(f'  {key} max scaled error = {mp.nstr(val, 5)}')


if __name__ == '__main__':
    print('omega=0, p=0.017+0.003i, Q=0.813, t=1.177, precision=80 decimal digits')
    check(3)
    check(4)
    print('\nPASS. Both ranks violate single-output-shift locality at these parameters.')
