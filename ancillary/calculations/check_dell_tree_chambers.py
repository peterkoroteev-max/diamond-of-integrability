"""Check the exact tree/chamber weight formula on labeled trees.

No theta expansion or cutoff in the geometric-series identity is used.
All weights are rational numbers at the supplied rational value of p.
"""
from argparse import ArgumentParser
from fractions import Fraction as F
from itertools import permutations, product
from collections import defaultdict


def trees(n):
    # Decode every Prüfer sequence.
    for seq in product(range(n), repeat=n - 2):
        degree = [1 + seq.count(i) for i in range(n)]
        edges = []
        for v in seq:
            u = next(i for i in range(n) if degree[i] == 1)
            edges.append((u, v))
            degree[u] -= 1
            degree[v] -= 1
        edges.append(tuple(i for i in range(n) if degree[i] == 1))
        yield edges


def orient(edges, alpha):
    neighbors = defaultdict(set)
    for i, j in edges:
        neighbors[i].add(j)
        neighbors[j].add(i)
    flow = []
    for i, j in edges:
        stack = [i]
        reached = {i, j}
        total = 0
        while stack:
            v = stack.pop()
            total += alpha[v]
            for w in neighbors[v] - reached:
                reached.add(w)
                stack.append(w)
        if not total:
            return None
        flow.append((i, j, total) if total > 0 else (j, i, -total))
    return flow


def check(alpha, p):
    n = len(alpha)
    assert n >= 2 and sum(alpha) == 0 and 0 < p < 1
    # Radius order is the natural order of the labels. Running every
    # permutation of the exponents tests every relative order of the radii.
    checks = 0
    noflow = 0
    for alpha in sorted(set(permutations(alpha))):
        w = {}
        for perm in permutations(range(n)):
            a = 0
            val = F(1)
            for j in range(n - 1):
                a += alpha[perm[j]]
                if a <= 0:
                    break
                val *= p ** (a if perm[j] > perm[j + 1] else 0) / (1 - p**a)
            else:
                w[tuple(perm.index(i) for i in range(n))] = val
        for edges in trees(n):
            flow = orient(edges, alpha)
            if flow is None:
                noflow += 1
                continue
            lhs = F(1)
            for i, j, k in flow:
                lhs *= p ** (k if i > j else 0) / (1 - p**k)
            rhs = sum(val for order, val in w.items()
                      if all(order[i] < order[j] for i, j, _ in flow))
            assert lhs == rhs, (alpha, flow, lhs, rhs)
            checks += 1
    return checks, noflow


if __name__ == "__main__":
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--alpha", help="optional single comma-separated charge list")
    parser.add_argument("--p", type=F, default=F(2, 7))
    args = parser.parse_args()
    if not __debug__:
        raise SystemExit("Run without -O so assertions are active.")
    cases = ([tuple(int(x) for x in args.alpha.split(","))] if args.alpha else
             [(2, 3, -5), (1, 0, -1), (3, 2, -3, -2),
              (2, -1, 0, -1), (2, -2, 1, -1, 0)])
    for alpha in cases:
        yes, zero = check(alpha, args.p)
        print(f"{alpha} at p={args.p}: {yes} nonzero-flow tree weights verified, "
              f"{zero} trees with a zero cut frequency excluded")
