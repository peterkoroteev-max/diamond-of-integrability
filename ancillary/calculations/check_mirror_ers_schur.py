"""Check both particle operators on the Schur kernel without using conjugation.

All arithmetic is rational. Electric theta sums use an inversion-symmetric
cutoff (the identities hold for every such cutoff). Dual coefficients are
exact through order two in omega. X_i=Q^k_i gives integer Fourier exponents.
"""
from fractions import Fraction as F
from itertools import combinations, permutations, product
from math import prod

Q = F(3, 5)
p = F(1, 127)
v = F(5, 13)
order = 2
shifts = tuple(i for i in range(-order, order + 2) if i*(i-1)//2 <= order)


def theta(z):
    return sum((-z)**i * p**(i*(i-1)//2) for i in range(-2, 4))


def delta(x):
    return prod(a-b for a, b in combinations(x, 2))


def delta_p(x):
    return prod(-b*theta(a/b) for a, b in combinations(x, 2))


def wave(x, k):
    X = [Q**d for d in k]
    total = 0
    for perm in permutations(range(len(x))):
        sign = (-1)**sum(i > j for i, j in combinations(perm, 2))
        total += sign * prod(x[j]**n for j, n in zip(perm, k))
    return total/(delta(x)*delta_p(X))


def check(x, k):
    N = len(k)
    X = [Q**d for d in k]
    value = wave(x, k)
    assert value
    for r in range(1, N+1):
        image = 0
        e_r = 0
        for I in combinations(range(N), r):
            e_r += prod(x[i] for i in I)
            coeff = Q**(r*(r-1)//2)*prod(
                theta(Q*X[i]/X[j])/theta(X[i]/X[j])
                for i in I for j in range(N) if j not in I)
            image += coeff*wave(x, [d + (i in I) for i, d in enumerate(k)])
        assert image == e_r*value, ('electric', N, r)
    # Compare every Laurent coefficient of v separately, including mode zero.
    # The common value v only keeps track of the sign convention of each mode.
    image, target = {}, {}
    for n in product(shifts, repeat=N):
        d = sum(i*(i-1)//2 for i in n)
        if d > order:
            continue
        mode = sum(n)
        key = d, mode
        shifted = [xi*Q**ni for xi, ni in zip(x, n)]
        image[key] = image.get(key, 0) + (
            (-v)**mode * delta(shifted)/delta(x)*wave(shifted, k))
        target[key] = target.get(key, 0) + (
            (-v)**mode * prod(Xi**ni for Xi, ni in zip(X, n))*value)
    assert image == target, ('dual', N)


if __name__ == '__main__':
    check([F(2), F(7)], (4, 1))
    check([F(2), F(7), F(11)], (5, 3, 0))
    import json
    print(json.dumps({"ranks": [2,3], "electric_operators_checked": True,
                      "dual_modes_checked_through_order": order}, indent=2))
