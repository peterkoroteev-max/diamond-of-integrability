"""Exact finite tests of the additive Grekov-Zotov factors for ovals 4 and 6.

The coefficients are rational numbers. Dictionaries retain the actual
ordered output points, including permutations, until the spherical test.
All indices in the code are zero-based. Python 3.9+, no dependencies.
"""
from fractions import Fraction as F
from itertools import combinations, product
from math import prod

h, g = 3, 5


def add(out, x, v):
    if v:
        out[x] = out.get(x, 0) + v
        if not out[x]:
            del out[x]


def swap(x, a, b):
    y = list(x)
    y[a], y[b] = y[b], y[a]
    return tuple(y)


def move(x, i, n):
    return x[:i] + (x[i]+n*h,) + x[i+1:]


def gz(data, a, n):
    # GZ (1.6),(1.7) in their labels, with x_i=exp(eps*c_{N+1-i}),
    # q=exp(-eps*h), t=exp(-eps*g). R=1+ng*(1-s)/(c'_i-c'_j)
    # for reversed coordinates c'. Its inverse flips the sign of n.
    def reflection(inp, i, j, m):
        out = {}
        for x, b in inp.items():
            r = F(m*g, x[i]-x[j])
            add(out, x, b*(1+r))
            add(out, swap(x, i, j), -b*r)
        return out

    N = len(next(iter(data)))
    i = N-1-a
    result = {x[::-1]: b for x, b in data.items()}
    for j in range(i+1, N):
        result = reflection(result, i, j, n)
    result = {move(x, i, n): b for x, b in result.items()}
    for j in range(i):
        result = reflection(result, j, i, -n)
    return {x[::-1]: b for x, b in result.items()}


def word(data, a, n, cut=None):
    # Independently use the ordered Demazure operators and a cyclic shift.
    def simple(inp, j):
        out = {}
        for x, b in inp.items():
            r = F(n*g, x[j]-x[j+1])
            add(out, swap(x, j, j+1), b*(1-r))
            add(out, x, b*r)
        return out

    N = len(next(iter(data)))
    for j in reversed(range(a)):
        data = simple(data, j)
    data = {x[1:]+(x[0]+n*h,): b for x, b in data.items()}
    for j in reversed(range(a if cut is None else cut, N-1)):
        data = simple(data, j)
    return data


def check(c):
    N = len(c)
    for a, n in product(range(N), range(-3, 4)):
        assert gz({c: 1}, a, n) == word({c: 1}, a, n)

    # Successively recover pi_{2h} from the scaled first translation.
    A = gz({c: 1}, 0, 2)
    for j in range(N-1):
        out = {}
        for y, v in A.items():
            add(out, y, -v*F(y[j+1]-c[j+1], 2*g))
        A = out
        assert A == word({c: 1}, 0, 2, j+1)
    assert A == {c[1:]+(c[0]+2*h,): 1}

    # The unique leading coefficient at 2e_a of the squared ordinary
    # translation vanishes on this wall. The scaled second mode survives.
    for a in range(N):
        b = (a+1) % N
        x = list(c)
        x[a] = x[b]-g-(h if b > a else 0)
        x = tuple(x)
        y = move(x, a, 2)
        assert y not in word(word({x: 1}, a, 1), a, 1)
        assert gz({x: 1}, a, 2).get(y, 0) != 0

    # For each power of omega and (-z), aggregate the ordered product
    # over symmetric output orbits. Compare with the alternant current.
    factors, alternant = {}, {}
    for ns in product(range(-1, 3), repeat=N):
        d = sum(n*(n-1)//2 for n in ns)
        if d > 2:
            continue
        row = (d, sum(ns))
        data = {c: 1}
        for a in reversed(range(N)):
            data = gz(data, a, ns[a])
        for y, v in data.items():
            add(factors, (row, tuple(sorted(y))), v)
        y = tuple(sorted(x+n*h for x, n in zip(c, ns)))
        v = prod(F(c[i]-c[j]+g*(ns[i]-ns[j]), c[i]-c[j])
                 for i, j in combinations(range(N), 2))
        add(alternant, (row, y), v)
    assert factors == alternant
    print(f'N={N}: {7*N} individual modes, {N} walls, cyclic recovery, '
          f'{len(factors)} symmetric coefficients through order 2 passed')


def bracket():
    c = (71, 13)
    u = c[0]-c[1]

    def comm(n, m):
        ab = gz(gz({c: 1}, 0, n), 1, m)
        ba = gz(gz({c: 1}, 1, m), 0, n)
        def value(data):
            return sum(v*(x-y)**4 for (x, y), v in data.items())
        return value(ab)-value(ba)

    for n, m in product(range(-3, 4), repeat=2):
        assert comm(n, m) == -16*n*m*(n-m)*g*h*h*(u+m*h)
    assert comm(1, -1)+comm(-1, 1) == -64*g*h**3
    print('49 commutators on the fourth power and the order-one constant mode passed')


if __name__ == '__main__':
    for N in (2, 3, 4):
        check((17, 113, 341, 811)[:N])
    bracket()
