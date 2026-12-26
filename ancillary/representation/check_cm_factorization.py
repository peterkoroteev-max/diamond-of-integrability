"""Factorization for the two elliptic Calogero-Moser sheaves, ranks 2-6.

Exact rational examples modulo omega**5. The normalized theta coefficients
are compared with direct multi-index sums. For the differential family we
keep every derivative monomial, not just the principal symbol. In a matching
all derivatives and all paired coefficients use disjoint labels, so their
product is already in normal order. Only the Python standard library is used.
"""
from fractions import Fraction as F
from functools import lru_cache
from itertools import combinations, permutations, product
from math import prod

ORDER = 4
Y = tuple(map(F, (2, 3, 5, 7, 11, 13)))
h, g = 3, 5
ONE = {(0, 0, 0): F(1)}


def add(a, key, value):
    total = a.get(key, 0) + value
    if total:
        a[key] = total
    else:
        a.pop(key, None)


def multiply(a, b):
    # Keys are (elliptic degree, mode or integral index, derivative mask).
    out = {}
    for (r, j, mask), v in a.items():
        for (s, k, other), w in b.items():
            if r+s <= ORDER:
                assert not mask & other
                add(out, (r+s, j+k, mask | other), v*w)
    return out


def normalize(a):
    # Divide by the zero mode, solving the triangular coefficient equations.
    out = {}
    for r, j, mask in sorted(a):
        assert not mask
    for j in {j for _, j, _ in a}:
        for r in range(ORDER+1):
            v = a.get((r, j, 0), 0)
            v -= sum(a.get((s, 0, 0), 0)*out.get((r-s, j, 0), 0)
                     for s in range(1, r+1))
            add(out, (r, j, 0), v/a[0, 0, 0])
    return out


@lru_cache(None)
def direct_theta(points):
    raw = {}
    for powers in product(range(-2, 4), repeat=len(points)):
        r = sum(j*(j-1)//2 for j in powers)
        if r <= ORDER:
            v = prod(y**j for y, j in zip(points, powers))
            add(raw, (r, sum(powers), 0), v)
    return normalize(raw)


def join(a, b):
    return normalize(multiply(a, b))


@lru_cache(None)
def pair(i, j, scale):
    x = Y[i]/Y[j]
    c = scale**2*g*(g-h)
    out = {(0, 2, 0): c*x/(1-x)**2}
    for r in range(1, ORDER+1):
        v = sum(m*(x**m + x**(-m)) for m in range(1, r+1) if r % m == 0)
        add(out, (r, 2, 0), c*v)
    return out


@lru_cache(None)
def direct_matching(ids, scale=1):
    if not ids:
        return ONE
    i, rest = ids[0], ids[1:]
    single = dict(ONE)
    single[0, 1, 1 << i] = scale*h
    out = multiply(single, direct_matching(rest, scale))
    for j in rest:
        left = direct_matching(tuple(k for k in rest if k != j), scale)
        for key, value in multiply(pair(i, j, scale), left).items():
            add(out, key, value)
    return out


@lru_cache(None)
def block(tree, ids):
    if isinstance(tree, tuple):
        a, b = tree
        left = tuple(i for i in ids if i in leaves(a))
        right = tuple(i for i in ids if i in leaves(b))
        out = {}
        # All partial bijections between the blocks give crossing pairs.
        for r in range(min(len(left), len(right))+1):
            for source in combinations(left, r):
                for target in permutations(right, r):
                    v = multiply(block(a, tuple(i for i in left if i not in source)),
                                 block(b, tuple(i for i in right if i not in target)))
                    for i, j in zip(source, target):
                        v = multiply(v, pair(i, j, 1))
                    for key, coeff in v.items():
                        add(out, key, coeff)
        return out
    return direct_matching(ids)


@lru_cache(None)
def leaves(tree):
    return leaves(tree[0]) | leaves(tree[1]) if isinstance(tree, tuple) else tree


def test(N):
    y = Y[:N]
    ids = tuple(range(N))
    spec = direct_theta(y)
    match = direct_matching(ids)
    splits = triples = 0
    for i in range(1, N):
        a = frozenset(ids[:i])
        b = frozenset(ids[i:])
        assert block((a, b), ids) == match
        assert join(direct_theta(y[:i]), direct_theta(y[i:])) == spec
        splits += 1
        for j in range(i+1, N):
            b, c = frozenset(ids[i:j]), frozenset(ids[j:])
            assert block(((a, b), c), ids) == match == block((a, (b, c)), ids)
            x1, x2, x3 = map(direct_theta, (y[:i], y[i:j], y[j:]))
            assert join(join(x1, x2), x3) == spec == join(x1, join(x2, x3))
            triples += 1
    for n in (-2, 3):
        assert direct_matching(ids, n) == {key: v*n**key[1] for key, v in match.items()}
    print(f'N={N}  splits={splits}  triples={triples}  '
          f'theta terms={len(spec)}  differential terms={len(match)}')


if __name__ == '__main__':
    for N in range(2, 7):
        test(N)
    # Repetitions within blocks do not obstruct projective multiplication.
    p, q = Y[:1]*2, Y[1:2]*2
    assert join(direct_theta(p), direct_theta(q)) == direct_theta(p+q)
    print(f'All comparisons passed through elliptic order {ORDER}.')


# Stable spherical coproduct. Give each successive block its own scale T_a,
# with T_{a+1}/T_a small. Keys are (elliptic order, degrees in the T_a).
# Only the potential is needed since the free quadratic term is primitive.
HEIGHT = ORDER+2
COUPLING = g*(g-h)


def degrees(count, a, m):
    return tuple(m if i == a else 0 for i in range(count))


def plus(a, b):
    return tuple(x+y for x, y in zip(a, b))


@lru_cache(None)
def p(indices, m):
    return sum(Y[i]**m for i in indices)


def direct_potential(groups):
    # Use the direct rational pair and expand its denominator by inversion.
    # The elliptic corrections come independently from the divisor sums.
    count = len(groups)
    owner = {i: a for a, group in enumerate(groups) for i in group}
    out = {}
    for i,j in combinations(range(len(owner)), 2):
        a, b = owner[i], owner[j]
        if a == b:
            for (r, _, _), value in pair(i,j,1).items():
                add(out, (r, (0,)*count), value)
            continue
        x = Y[j]/Y[i]
        root = plus(degrees(count,a,-1), degrees(count,b,1))
        prev, curr = F(0), x
        for m in range(1,HEIGHT+1):
            add(out,(0,tuple(m*v for v in root)), COUPLING*curr)
            prev, curr = curr, 2*x*curr-x*x*prev
        for r in range(1,ORDER+1):
            for m in range(-r,r+1):
                if m and r % m == 0:
                    add(out,(r,tuple(m*v for v in root)),COUPLING*abs(m)*x**m)
    return out


def stable_potential(groups, tree):
    count = len(groups)
    out = {}

    def expand_p(nodes, m):
        return [(degrees(count,a,m), p(groups[a],m)) for a in nodes]

    def visit(node):
        if isinstance(node, int):
            group = groups[node]
            for i,j in combinations(group,2):
                add(out, (0,(0,)*count), pair(i,j,1)[0,2,0])
            for m in range(1,ORDER+1):
                # The primitive rank removes the equal-index contribution.
                v = m*COUPLING*(p(group,m)*p(group,-m)-p(group,0))
                for r in range(m,ORDER+1,m):
                    add(out, (r,(0,)*count), v)
            return (node,)
        left, right = map(visit,node)
        for m in range(1,HEIGHT+1):
            for n, start in ((m,0),(-m,m)):
                for a,x in expand_p(left,-n):
                    for b,y in expand_p(right,n):
                        for r in range(start, ORDER+1, m):
                            add(out,(r,plus(a,b)),COUPLING*m*x*y)
        return left+right

    assert visit(tree) == tuple(range(count))
    return out


def compose(a, b):
    return tuple(a[i] for i in b)


def decompose(perm, groups):
    shuffle = tuple(v for group in groups for v in sorted(perm[i] for i in group))
    internal = tuple(shuffle.index(i) for i in perm)
    return shuffle, internal


def check_reversal(groups):
    # For a negative dilation the full reversal changes both the order of
    # the blocks and the internal indices of every block.
    N = sum(map(len,groups))
    reverse = tuple(reversed(range(N)))
    inside = tuple(i for group in groups for i in reversed(group))
    rev_groups = tuple(tuple(N-1-i for i in reversed(group))
                       for group in reversed(groups))
    rev_inside = tuple(i for group in rev_groups for i in reversed(group))
    b = compose(inside,reverse)
    inv = tuple(b.index(i) for i in range(N))
    count = 0
    for perm in permutations(range(N)):
        sigma, tau = decompose(perm, groups)
        lhs = decompose(compose(perm,reverse), rev_groups)
        rhs = compose(sigma,b), compose(compose(inv,tau),compose(b,rev_inside))
        assert lhs == rhs, (groups,perm,lhs,rhs)
        count += 1
    return count


if __name__ == '__main__':
    terms = reversals = 0
    for N in range(2,7):
        for blocks in (2,3):
            for cuts in combinations(range(1,N),blocks-1):
                groups = tuple(tuple(range(i,j))
                               for i,j in zip((0,)+cuts,cuts+(N,)))
                direct = direct_potential(groups)
                trees = ((0,1),) if blocks == 2 else (((0,1),2),(0,(1,2)))
                for tree in trees:
                    stable = stable_potential(groups,tree)
                    assert stable == direct, (groups,tree)
                    terms += len(direct)
                # The two ends of the chamber occur at different orders.
                edge = (-1,)+(0,)*(blocks-2)+(1,)
                other = tuple(-v for v in edge)
                assert (0,edge) in direct and (0,other) not in direct
                assert (1,other) in direct
                reversals += check_reversal(groups)
    print(f'Stable quadratic coproduct: {terms} power-sum comparisons passed '
          f'through elliptic order {ORDER}, mixed height {HEIGHT}.')
    print(f'Signed reversal: {reversals} shuffle decompositions passed.')
