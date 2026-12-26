"""Exact affine chamber checks for the elliptic Calogero-Moser pair.

The heat recurrence uses affine simple-root degrees. The independent test
constructs the elliptic interlacing tilt directly from minuscule shifts by
Newton's identities. Use Python 3.10+ with assertions and the standard library.
"""
from collections import Counter
from fractions import Fraction as F
from functools import cache
from itertools import combinations, permutations, product
from math import factorial, prod


def rotate(x):
    return x[1:] + x[:1]


def cyclic(x, step):
    return x[1:] + (x[0] + step,)


def add(x, y):
    return tuple(u + v for u, v in zip(x, y))


def scale(a, x):
    return tuple(a * v for v in x)


def residual(d):
    return tuple(v - u for u, v in zip(d, rotate(d)))


def swap(x, i):
    return x[:i] + (x[i + 1], x[i]) + x[i + 2:]


def degrees(n, height):
    for d in product(range(height + 1), repeat=n):
        if sum(d) <= height:
            yield d


@cache
def real_roots(n, max_entry):
    # A positive real affine root is the sum of a nonempty proper cyclic
    # interval and any number of full turns.
    return tuple(tuple(t + int((j - i) % n < length) for j in range(n))
                 for t in range(max_entry) for length in range(1, n)
                 for i in range(n))


@cache
def heat(lam, k, d):
    if not any(d):
        return F(1)
    gamma = residual(d)
    den = sum(u * (u / F(2) - v) for u, v in zip(gamma, lam)) + (k - 1) * d[0]
    assert den, (lam, k, d)
    total = F(0)
    for root in real_roots(len(d), max(d)):
        for m in range(1, 1 + min(a // b for a, b in zip(d, root) if b)):
            total += m * heat(lam, k, add(d, scale(-m, root)))
    return k * (k - 1) * total / den


@cache
def trigonometric(lam, k, mu):
    # Ordinary finite positive roots, in simple-root coordinates.
    if not any(mu):
        return F(1)
    if min(mu) < 0:
        return F(0)
    v = (0,) + mu + (0,)
    gamma = tuple(y - x for x, y in zip(v, v[1:]))
    den = sum(u * (u / F(2) - v) for u, v in zip(gamma, lam))
    assert den, (lam, k, mu)
    total = F(0)
    for i, j in combinations(range(len(lam)), 2):
        for m in range(1, min(mu[i:j]) + 1):
            sub = mu[:i] + tuple(a - m for a in mu[i:j]) + mu[j:]
            total += m * trigonometric(lam, k, sub)
    return k * (k - 1) * total / den


def gamma_ratio(lam, k, shift):
    # f_0(lam+shift)/f_0(lam) from Gamma(z+1)=z Gamma(z).
    answer = F(1)
    for i, j in combinations(range(len(lam)), 2):
        z = lam[i] - lam[j]
        n = shift[i] - shift[j]
        if n >= 0:
            answer *= prod((z + a) / (z + k + a) for a in range(n))
        else:
            answer *= prod((z + k + a) / (z + a) for a in range(n, 0))
    return answer


@cache
def tilt(r, order, k):
    # The logarithm on a link r to r-1 is a polynomial in power sums.
    # A letter (r,m) means p_m on the last r labels. All r-1 letters
    # must precede the r letters when the link becomes a shift operator.
    if order == 0:
        return {(): F(1)}
    out = Counter()
    for j in range(1, order + 1):
        for m in range(1, j + 1):
            if j % m:
                continue
            terms = [((), -1)]
            for i, l in product((r - 1, r), repeat=2):
                terms.append((((i, m), (l, -m)), 1 if i == l else -1))
            for old, a in tilt(r, order - j, k).items():
                for right, sign in terms:
                    word = tuple(sorted(old + right))
                    out[word] += sign * j * a * (k - 1) / (m * order)
    return {key: value for key, value in out.items() if value}


@cache
def dress(r, order, k):
    if r == 1:
        return {(): F(1)} if order == 0 else {}
    out = Counter()
    for j in range(order + 1):
        for sub, v in dress(r - 1, j, k).items():
            for link, w in tilt(r, order - j, k).items():
                out[sub + link] += v * w
    return {key: value for key, value in out.items() if value}


@cache
def action(word, lam, k):
    """Normal shift expansion of an ordered power-sum word."""
    n = len(lam)
    if not word:
        return {(0,) * n: F(1)}
    r, m = word[0]
    sign = 1 if m > 0 else -1
    out = Counter()
    for j in range(1, min(r, abs(m)) + 1):
        # p_m = e_1 p_{m-1} - ... + (-1)^{m-1} m e_m, also for inverses.
        rest = word[1:]
        a = (-1) ** (j - 1)
        if j < abs(m):
            rest = ((r, m - j * sign),) + rest
        else:
            a *= j
        for indices in combinations(range(n - r, n), j):
            step = tuple(sign if i in indices else 0 for i in range(n))
            factor = prod(1 + sign * k / (lam[i] - lam[l]) for i in indices
                          for l in range(n - r, n) if l not in indices)
            for more, v in action(rest, add(lam, step), k).items():
                out[add(step, more)] += a * factor * v
    return {key: value for key, value in out.items() if value}


@cache
def dressed_shifts(lam, k, order):
    out = Counter()
    for word, v in dress(len(lam), order, k).items():
        for shift, w in action(word, lam, k).items():
            out[shift] += v * w
    return {shift: v for shift, v in out.items() if v}


def from_interlacing(lam, k, d):
    total = F(0)
    for shift, coeff in dressed_shifts(lam, k, d[0]).items():
        v = add(residual(d), shift)
        assert sum(v) == 0
        mu = tuple(sum(v[:j]) for j in range(1, len(v)))
        total += coeff * gamma_ratio(lam, k, shift) * trigonometric(add(lam, shift), k, mu)
    return total


def mode(n, x, lam):
    if n < 0:
        x, lam = x[::-1], lam[::-1]
    return scale(n, x), scale(F(1, n), lam)


def omega(x, lam, period, b):
    return cyclic(x, period), cyclic(lam, b)


def omega_pullback(n, x, lam, period, b):
    if n < 0:
        x, lam = x[::-1], lam[::-1]
    y, mu = omega(x, lam, period / n, n * b)
    return (y[::-1], mu[::-1]) if n < 0 else (y, mu)


def mode_checks(lam, k):
    b, period = k - 1, F(-13, 3)
    x = tuple(F(-2 * j, len(lam)) for j in range(len(lam)))
    count = 0
    for n, m in product((-3, -1, 1, 2), repeat=2):
        assert mode(m, *mode(n, x, lam)) == mode(n * m, x, lam)
        target = omega(*mode(n, x, lam), period, b)
        assert mode(n, *omega_pullback(n, x, lam, period, b)) == target
        assert mode(m, *omega_pullback(n*m, x, lam, period, b)) == omega_pullback(
            n, *mode(m, x, lam), period, b)
        # In the rotated chart the last finite wall is the affine wall.
        mu = target[1]
        assert mu[-2] - mu[-1] == mode(n, x, lam)[1][-1] - mode(n, x, lam)[1][0] - b
        z = mu[-2] - mu[-1]
        reflected = swap(mu, len(mu) - 2)
        assert reflected[-2] - reflected[-1] == -z
        count += 1
    return count


def check(lam, k, height, order):
    n = len(lam)
    tests = rotations = 0
    for d in degrees(n, height):
        expected = heat(lam, k, d)
        e, mu = d, lam
        for _ in range(n):
            e, mu = rotate(e), cyclic(mu, k - 1)
            assert heat(mu, k, e) == expected, (mu, e, d)
            rotations += 1
        if d[0] <= order:
            actual = from_interlacing(lam, k, d)
            assert expected == actual, (lam, k, d, expected, actual)
            tests += 1
    # No negative affine degree survives the independent W construction.
    for j in range(order + 1):
        for shift in dressed_shifts(lam, k, j):
            assert max(sum(shift[:i]) for i in range(n)) <= j
    print(f"N={n}, height <= {height}, winding <= {order}: {tests} tilt comparisons, "
          f"{rotations} cyclic identities, {mode_checks(lam, k)} signed dilations")


def ordered_face(lam, k, height):
    # The identity column on a single finite wall, normalized by its
    # identity entry at degree zero. Apply the full reflection matrix to
    # obtain the adjacent column at each successive degree.
    n = len(lam)
    words = list(permutations(range(n)))
    base = tuple(range(n))
    count = 0
    for i in range(n - 1):
        u = lam[i] - lam[i+1]
        s = swap(base, i)
        column = {word: F(int(word == base)) for word in words}
        sums = Counter()
        for m in range(1, height + 1):
            for word in words:
                t = k / (lam[word.index(i)] - lam[word.index(i+1)])
                other = tuple(s[a] for a in word)
                sums[word] += t * column[word] + (1-t) * column[other]
            column = {word: -k * sums[word] / (m + lam[word.index(i)] - lam[i])
                      for word in words}
            assert all(not x for word, x in column.items() if word not in (base, s))
            b = column[s] / (1 + k/u)
            a = column[base] - b*k/u
            assert a+b == trigonometric(lam[i:i+2], k, (m,))
            assert a-b == trigonometric(lam[i:i+2], k+1, (m,))
            if m == 1:
                # Right multiplication by s is fixed-point free. Subtract
                # the constant line from the trace of the first coefficient.
                assert factorial(n)*a-(a+b) == k*((factorial(n)-1)*k+1)/(1-u)
            count += 1
    return count


if __name__ == "__main__":
    labels = tuple(F(j, 97) for j in (23, 11, 2, -6, -19))
    for n, height, order in ((2, 8, 4), (3, 6, 3), (4, 5, 2), (5, 4, 1)):
        check(labels[:n], F(13, 8), height, order)
        print(f"N={n}, ordered finite-wall coefficients: {ordered_face(labels[:n], F(13, 8), 8)}")
