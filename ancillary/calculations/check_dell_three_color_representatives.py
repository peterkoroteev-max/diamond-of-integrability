"""Verify independence of the three-particle representative equations at t=Q^-1.

At p=omega=0 the translated, cleared current has 19 possible coefficients.
Use the trigonometric wave to determine the two independent boundary scalars.
Test the reflection-free derivation using only the two translation laws, the
two even tests on each adjacent-root slice, and the normalized constant mode.
The rank computation is exact over the field with 1009 elements.
"""

from functools import cache
from itertools import combinations, product


prime = 1009
Q = 2
framing = (3, 5, 11)


def qpow(n):
    return pow(Q, n, prime)


def translate(mode, i, level):
    return tuple(n + level * (3 * int(i == j) - 1) for j, n in enumerate(mode))


def denominator():
    coefficients = {(0, 0, 0): 1}
    for i, j in combinations(range(3), 2):
        updated = dict(coefficients)
        for mode, coefficient in coefficients.items():
            shifted = tuple(n + int(k == i) - int(k == j) for k, n in enumerate(mode))
            updated[shifted] = updated.get(shifted, 0) - coefficient
        coefficients = {mode: value for mode, value in updated.items() if value}
    return coefficients


vandermonde = denominator()


@cache
def initial_wave(mode):
    """First Macdonald equation with the position denominators cleared."""
    if mode == (0, 0, 0):
        return 1
    if mode[0] < 0 or mode[2] > 0:
        return 0
    diagonal = sum(b * (qpow(n) - 1) for b, n in zip(framing, mode)) % prime
    off_diagonal = 0
    for delta, coefficient in vandermonde.items():
        if any(delta):
            factor = sum(b * (qpow(n - 2*h) - 1) for b, n, h in zip(framing, mode, delta))
            incoming = tuple(n - h for n, h in zip(mode, delta))
            off_diagonal += coefficient * factor * initial_wave(incoming)
    return -off_diagonal * pow(diagonal, -1, prime) % prime


def rank(rows, columns):
    matrix = [[v % prime for v in row] for row in rows]
    pivots = 0
    for col in range(columns):
        pivot = next((k for k in range(pivots, len(matrix)) if matrix[k][col]), None)
        if pivot is None:
            continue
        matrix[pivots], matrix[pivot] = matrix[pivot], matrix[pivots]
        pivot_row = matrix[pivots]
        inverse = pow(pivot_row[col], -1, prime)
        for k in range(pivots + 1, len(matrix)):
            factor = matrix[k][col] * inverse % prime
            matrix[k] = [(a - factor*b) % prime for a, b in zip(matrix[k], pivot_row)]
        pivots += 1
    return pivots


def main():
    zero = (0, 0, 0)
    first = initial_wave(translate(zero, 0, 1))
    last = pow(initial_wave(translate(zero, 2, -1)), -1, prime)
    multipliers = (first, pow(first * last, -1, prime), last)
    assert multipliers == (377, 430, 378)

    modes = [v for v in product(range(5), range(-2, 3), range(-4, 1)) if sum(v) == 0]
    assert len(modes) == 19
    rows = []
    for i, multiplier in enumerate(multipliers):
        for v in modes:
            if v[i] == -2*i:
                row = [0]*len(modes)
                row[modes.index(v)] = -multiplier
                row[modes.index(translate(v, i, 2))] = 1
                rows.append(row)
    ranks = [rank(rows, len(modes))]
    for i, j, spectator in ((0, 1, 2), (1, 2, 0)):
        for fixed in sorted({v[spectator] for v in modes}):
            center = framing[j] * pow(framing[i], -1, prime) * qpow(2 - fixed) % prime
            rows.append([int(v[spectator] == fixed) for v in modes])
            rows.append([
                qpow(v[i]) + center*qpow(-v[i]) if v[spectator] == fixed else 0
                for v in modes
            ])
        ranks.append(rank(rows, len(modes)))
    rows.append([int(v == zero) for v in modes])
    ranks.append(rank(rows, len(modes)))
    assert ranks == [7, 15, 18, 19]
    print("Rank on 19 coefficients after translation, first slice, second slice, normalization:", *ranks)


if __name__ == "__main__":
    main()
