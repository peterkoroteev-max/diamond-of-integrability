"""Termwise first-winding residue of Shiraishi's affine Laumon sum.

The fixed-point factors come directly from Definition 1.1 of arXiv:1903.07495.
Check that adjoining N terminal unit rows in any color multiplies the
residue by the isolated-column residue, at two rational parameter choices.
"""
from fractions import Fraction as F
from itertools import product
from math import prod
from check_ers_shiraishi_wave import factors
from check_ers_wilson_full_line import colors


def leading(diagrams, spectral, q, t):
    n = len(diagrams)
    order = 0
    coefficient = (t/q)**sum(sum(shape) for shape in diagrams)
    for i, j in product(range(n), repeat=2):
        for b, h in factors(diagrams[i], diagrams[j], j-i, n, q):
            u = b*spectral[j]/spectral[i]
            if u == 1:
                assert h
                order -= 1
                coefficient *= (1-q/t)/(-h)
            else:
                assert 1-q*u/t
                coefficient *= (1-q*u/t)/(1-u)
    return order, coefficient


def check(n, q, t, degree_limit=5):
    spectral = tuple(map(F,(7,11,19,41,71)[:n]))
    isolated = []
    for a in range(n):
        s = spectral[a]
        def ratio(v):
            return (1-q*v/t)/(1-v)
        isolated.append((t/q)**n*(1-q/t)/n*
                        prod(ratio(s/q/x) for x in spectral)*
                        prod(ratio(x/s) for i,x in enumerate(spectral) if i!=a))
    count = 0
    for k in range(degree_limit+1):
        for shapes in colors(n,k):
            degrees = [0]*n
            for i, shape in enumerate(shapes):
                for h, length in enumerate(shape):
                    degrees[(i+h)%n] += length
            if min(degrees):
                continue
            order, value = leading(shapes, spectral, q, t)
            assert order == 0
            for a in range(n):
                lifted = shapes[:a]+(shapes[a]+(1,)*n,)+shapes[a+1:]
                first_order, residue = leading(lifted, spectral, q, t)
                assert first_order == -1
                assert residue == value*isolated[a]
                count += 1
    return count


if __name__ == '__main__':
    for q,t in [(F(1,2),F(1,3)), (F(2,3),F(3,5))]:
        for n in (2,3,4,5):
            print(f'Q={q}, t={t}, N={n}: {check(n,q,t)} exact residue identities')
