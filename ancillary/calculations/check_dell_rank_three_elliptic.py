"""Exact Laurent-polynomial certificate for [omega][H_1,H_2] in rank three.

Use the modular valence bound proved in Section 1.  No sampled parameters.
"""
from collections import Counter, defaultdict
from functools import reduce
from itertools import combinations, product
import json

PAIRS = tuple(combinations(range(3), 2))
A, B, C, AP, BP = (0, 1), (0, 2), (1, 0), (1, 1), (1, 2)
WORDS = ((1, (A, BP)), (-1, (BP, A)), (1, (AP, B)), (-1, (B, AP)),
         (-1, (A, C, B)), (1, (B, C, A)))


def winding(n):
    return sum(a*(a-1)//2 for a in n)


def grouped_paths():
    modes = defaultdict(list)
    for n in product(range(-1, 3), repeat=3):
        if winding(n) <= 1:
            modes[winding(n), sum(n)].append(n)
    result = defaultdict(list)
    for sign, word in WORDS:
        for path in product(*(modes[key] for key in word)):
            total = tuple(map(sum, zip(*path)))
            if total != tuple(sorted(total, reverse=True)):
                continue
            prefix = [0, 0, 0]
            den, num = Counter(), Counter()
            for row in path:
                for i, j in PAIRS:
                    diff = row[i]-row[j]
                    if diff:
                        # The basis is log(x1/x2), log(x2/x3), log Q, log t.
                        v = int(i == 0), int(j == 2), prefix[i]-prefix[j]
                        den[v+(0,)] += 1
                        num[v+(diff,)] += 1
                prefix = [a+b for a,b in zip(prefix,row)]
            result[total].append((sign, den, num))
    return result


def gram(vectors):
    return tuple(sum(v[i]*v[j] for v in vectors)
                 for i in range(4) for j in range(4))


def encode(v):
    return sum(a*1024**i for i,a in enumerate(v))


def theta_product(vectors, order):
    series = [{0:1}] + [{} for _ in range(order)]
    for v in vectors:
        shift = encode(v)
        result = [defaultdict(int) for _ in range(order+1)]
        for n in range(-order-1, order+3):
            w = n*(n-1)//2
            for k in range(order-w+1):
                target = result[k+w]
                for exponent, value in series[k].items():
                    target[exponent+n*shift] += (-1 if n%2 else 1)*value
        series = [{e:c for e,c in part.items() if c} for part in result]
    return series


def check(total, paths):
    common = reduce(lambda left, right: left|right, (d for _,d,_ in paths))
    groups = Counter()
    for sign, den, num in paths:
        factors = tuple(sorted((num+(common-den)).elements()))
        groups[factors] += sign
    groups = {f:s for f,s in groups.items() if s}
    if not groups:
        return {"shift":total, "paired_terms":len(paths)}
    seed = next(iter(groups))
    index = gram(seed)
    linear_sum = tuple(map(sum,zip(*seed)))
    degree = len(seed)
    bound = (sum(index[::5])-degree)//12
    assert bound >= 0
    residual = [defaultdict(int) for _ in range(bound+1)]
    sizes = [set() for _ in range(bound+1)]
    for factors,sign in groups.items():
        assert len(factors)==degree and gram(factors)==index
        assert tuple(map(sum,zip(*factors)))==linear_sum
        # Signed Laurent exponents have width < 1024 in every component.
        # This ensures the linear encoding is injective on their union.
        choices = [n for n in range(-bound-1,bound+3) if n*(n-1)//2<=bound]
        for i in range(4):
            assert 2*max(map(abs,choices))*sum(abs(v[i]) for v in factors)<1024
        for k,part in enumerate(theta_product(factors,bound)):
            sizes[k].update(part)
            for e,c in part.items():
                residual[k][e] += sign*c
    for k,part in enumerate(residual):
        assert all(c==0 for c in part.values()),(total,k)
    return {"shift":total,"paths":len(paths),"degree":degree,"diagonal":index[::5],
            "orders_verified":list(range(bound+1)), "monomials_tested":[len(d) for d in sizes]}


if __name__ == "__main__":
    print(json.dumps([check(t,paths) for t,paths in sorted(grouped_paths().items())],indent=2))
