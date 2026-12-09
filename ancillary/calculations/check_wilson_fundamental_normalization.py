"""Test the auxiliary partition sum against the abelian normalization.

All operations are exact in Q[[p]] modulo p**(degree+1).
Run this file with Python 3 from any directory.
"""
from fractions import Fraction
from itertools import product


def partitions(size, max_part=None):
    if size == 0:
        yield ()
        return
    for first in range(min(size, size if max_part is None else max_part), 0, -1):
        for tail in partitions(size - first, first):
            yield (first,) + tail


def divide(a, b):
    out = []
    for i in range(len(a)):
        out.append((a[i] - sum(b[j] * out[i-j] for j in range(1, i+1))) / b[0])
    return out


def normalization(u, v, degree=10):
    zero = Fraction(0)
    numer, denom = [zero]*(degree+1), [zero]*(degree+1)
    for n in range(degree+1):
        for lam in partitions(n):
            denom[n] += 1
            boxes = sum(u**i*v**j for i, length in enumerate(lam) for j in range(length))
            numer[n] += 1 - (1-u)*(1-v)*boxes
    shape_sum = divide(numer, denom)
    num, den = [Fraction(1)]+[zero]*degree, [Fraction(1)]+[zero]*degree
    for n, (array, weight) in product(range(1, degree+1), [(num, 1), (num, u*v), (den, u), (den, v)]):
        for j in range(degree, n-1, -1):
            array[j] -= weight*array[j-n]
    spectral_product = divide(num, den)
    assert shape_sum == spectral_product
    return shape_sum


def check_pair_factor(q1, q2, u):
    k = q1*q2
    v = k/u

    def line(h):
        return (1-q1*h)*(1-q2*h)/((1-h)*(1-k*h))

    def pair(h):
        return ((1-h)*(1-k*h)*(1-u*h/q1)*(1-u*h/q2) /
                ((1-q1*h)*(1-q2*h)*(1-u*h)*(1-u*h/k)))

    for y in (Fraction(-3, 5), Fraction(-7, 11), Fraction(-2)):
        h = k*y
        assert pair(h)*pair(1/h) == line(u*y)*line(v*y)/(line(y)*line(k*y))


if __name__ == '__main__':
    check_pair_factor(Fraction(2, 3), Fraction(4, 7), Fraction(5, 17))
    for u, v in [(Fraction(2, 3), Fraction(5, 7)),
                 (Fraction(3, 8), Fraction(9, 2))]:
        result = normalization(u, v)
        print(f'u={u}, v={v}: partition sum and product agree through p^{len(result)-1}.')
