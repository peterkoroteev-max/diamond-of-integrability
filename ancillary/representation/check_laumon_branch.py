"""Check the finite Laumon fixed point formula against elliptic branching.

Run python3 check_laumon_branch.py with mpmath installed.  All arrays are
indexed from zero. The last row of a degree array is identically zero.
Q is the weight of the coordinate function and A_a=t^a Q^mu[-1-a].
"""
from collections import Counter
from functools import lru_cache
from itertools import combinations_with_replacement, product
from random import Random

from mpmath import mp


mp.dps = 70
Q, t, omega = map(mp.mpf, ("0.79", "0.73", "0.00349"))
s = t / Q


@lru_cache(None)
def theta(a, b, p):
    w = t**a * Q**b
    if p == 0:
        return 1 - w
    return mp.qp(w, p) * mp.qp(p / w, p)


def cotangent(degrees):
    # Invert the tangent character of Braverman and Finkelberg,
    # arXiv:math/0503456, Prop. 2.18(a), with v^(-2)=Q and t_a^2=A_a.
    # Use signed geometric sums, canceling before specializing the framing.
    weights = Counter()

    def add(a, b, lo, hi):
        for k in range(min(lo, hi) + 1, max(lo, hi) + 1):
            weights[a, b, k] += 1 if hi > lo else -1

    for i, row in enumerate(degrees[:-1]):
        above = degrees[i + 1]
        for a, u in enumerate(row):
            add(a, i + 1, 0, u - above[i + 1])
            for b, v in enumerate(row):
                add(a, b, u - v, u - above[b])
    assert min(weights.values(), default=0) >= 0
    assert sum(weights.values()) == 2 * sum(map(sum, degrees))
    return tuple(weights.elements())


def genus(mu, degrees, p):
    value = mp.one
    for a, b, k in cotangent(degrees):
        r, l = a - b, k + mu[-1 - a] - mu[-1 - b]
        value *= theta(r + 1, l - 1, p) / theta(r, l, p)
    return value / s**sum(map(sum, degrees))


@lru_cache(None)
def f(a, b, p):
    # f(t^a Q^b)/f(t^a) from the recurrence in the branching rule.
    if b < 0:
        return mp.fprod(theta(a + 1, k - 1, p) / theta(a, k, p)
                        for k in range(b + 1, 1))
    return mp.fprod(theta(a, k, p) / theta(a + 1, k - 1, p)
                    for k in range(1, b + 1))


def branching(mu, degrees, p):
    value = mp.one
    top = mu
    for row in reversed(degrees[:-1]):
        n = len(row)
        bottom = tuple(u + v for u, v in zip(mu[-n:], reversed(row)))
        if any(not top[i] >= bottom[i] >= top[i + 1] for i in range(n)):
            return mp.zero
        for i in range(n):
            for j in range(i, n):
                value *= (f(j - i, bottom[i] - bottom[j], p)
                          * f(j - i, top[i] - top[j + 1], p)
                          / f(j - i, top[i] - bottom[j], p)
                          / f(j - i, bottom[i] - top[j + 1], p))
        top = bottom
    return value


def cases(n):
    # An exhaustive small box of weakly decreasing columns, including
    # arrays violating the upper interlacing inequalities.
    cap = {2: 7, 3: 4, 4: 2, 5: 1}[n]
    columns = [tuple(combinations_with_replacement(range(cap + 1), k))
               for k in range(n - 1, 0, -1)]
    for data in product(*columns):
        rows = [tuple(data[j][n - i - 2] for j in range(i + 1))
                for i in range(n - 1)] + [(0,) * n]
        for mu in ((0,) * n, tuple(range(n - 1, -1, -1)),
                   tuple(reversed([k // 2 - 1 for k in range(n)]))):
            yield mu, rows

    # Larger interlacing arrays with determinant twists.
    rng = Random(781 + n)
    for _ in range(100):
        mu = tuple(sorted((rng.randint(-5, 8) for _ in range(n)), reverse=True))
        top = mu
        rows = [(0,) * n]
        while len(top) > 1:
            top = tuple(rng.randint(b, a) for a, b in zip(top, top[1:]))
            rows.append(tuple(v - u for v, u in zip(reversed(top), reversed(mu))))
        yield mu, list(reversed(rows))


def run(n):
    allowed = killed = 0
    worst = mp.zero
    for mu, degrees in cases(n):
        for p in (mp.zero, omega):
            actual = genus(mu, degrees, p)
            target = branching(mu, degrees, p)
            if target == 0:
                assert actual == 0, (mu, degrees, p, actual)
                killed += 1
            else:
                err = abs(1 - actual / target)
                assert err < mp.mpf("1e-58"), (mu, degrees, p, actual, target)
                worst = max(worst, err)
                allowed += 1
    print(f"N={n}  interlacing={allowed}  zero={killed}  "
          f"max relative error={mp.nstr(worst, 4)}")


if __name__ == "__main__":
    for rank in range(2, 6):
        run(rank)
