"""Independent checks on the first-obstruction support and pole count.

The functional test evaluates one ordered three-mode product in two ways at
p=0 over a prime field. It uses a genuine shifted monomial inverse for the
recentered pivot and compares every coefficient in a rectangle in a,b.
Keeping the *unsigned* ordered product makes the comparison nonvacuous.
The other tests check integer central shifts, subset inequalities, and
coincident unordered configurations. These tests do not prove commutativity.
"""

from collections import defaultdict
from functools import cache
from itertools import combinations, combinations_with_replacement, product
from math import comb

FIELD, Q, T = 1_000_003, 11, 7


def add(x, y):
    return tuple(a + b for a, b in zip(x, y))


def neg(x):
    return tuple(-a for a in x)


def d(n):
    return sum(a * (a - 1) // 2 for a in n)


def position(x):
    @cache
    def coeff(n, shift):
        z = [a * pow(Q, h, FIELD) % FIELD for a, h in zip(x, shift)]
        value = 1
        for i, j in combinations(range(len(x)), 2):
            # (t^{n_j} x_j - t^{n_i} x_i)/(x_j-x_i)
            value *= (pow(T, n[j], FIELD) * z[j] - pow(T, n[i], FIELD) * z[i])
            value = value * pow(z[j] - z[i], -1, FIELD) % FIELD
        return value
    return coeff


def ordered(x, J, r, s, cutoff, recentered):
    """Return series of shift dictionaries for the original or recentered side."""
    rank, v = len(x), sum(J)
    zero = (0,) * rank
    pivot = J if recentered else zero
    start = neg(pivot)
    left, middle, right = (r + v, v, s + v) if recentered else (r, 0, s)
    # Reindex n -> n+e_J and use the coefficient argument (t/Q)^(-e_J) x.
    f = position(tuple(z * pow(Q * pow(T, -1, FIELD), j, FIELD) % FIELD
                       for z, j in zip(x, J)) if recentered else x)
    leading = position(x)(neg(J), zero) if recentered else 1
    modes = defaultdict(list)
    lattice = [h for h in range(-cutoff-2, cutoff+3) if d((h,)) <= cutoff]
    for n in product(lattice, repeat=rank):
        a, b = ((d(add(n, neg(J))), d(n)) if recentered else (d(n), d(add(n, J))))
        if a <= cutoff and b <= cutoff:
            modes[sum(n)].append((a, b, n))
    assert [n for a, b, n in modes[middle] if not (a or b)] == [pivot]

    @cache
    def inverse(a, b, l):
        l0 = add(l, neg(pivot))
        scale = pow(f(pivot, l0), -1, FIELD)
        if a == b == 0:
            return {neg(pivot): scale}
        out = defaultdict(int)
        for i, j, n in modes[middle]:
            if not (i or j) or i > a or j > b:
                continue
            m = add(neg(pivot), n)
            c = -scale * f(n, l0) % FIELD
            for h, w in inverse(a-i, b-j, add(l, m)).items():
                out[add(m, h)] += c*w
        return {m: c % FIELD for m, c in out.items() if c % FIELD}

    terms = defaultdict(int)
    for ai, bi, n in modes[left]:
        l = add(start, n)
        c = leading * f(n, start) % FIELD
        for aj, bj, m in modes[right]:
            for i in range(cutoff-ai-aj+1):
                for j in range(cutoff-bi-bj+1):
                    for h, w in inverse(i, j, l).items():
                        u = add(l, h)
                        key = (ai+aj+i, bi+bj+j, add(u, m))
                        terms[key] += c * w * f(m, u)
    return {key: v % FIELD for key, v in terms.items() if v % FIELD}


def central(rank):
    """Check the two gradings and the actual shift coefficient for n -> n+1."""
    x = (23, 31, 49, 61)[:rank]
    f = position(x)
    one = (1,) * rank
    shift = tuple(range(rank))
    checked = 0
    for v in range(rank+1):
        J = (1,)*v + (0,)*(rank-v)
        for n in product(range(-2, 3), repeat=rank):
            m, r = add(n, one), sum(n)
            assert d(m)-d(n) == r
            assert d(add(m, neg(J)))-d(add(n, neg(J))) == r-v
            assert f(m, shift) == pow(T, comb(rank, 2), FIELD) * f(n, add(shift, one)) % FIELD
            checked += 1
    return checked


def support(max_rank):
    shapes = collisions = 0
    for n in range(2, max_rank+1):
        for m in combinations_with_replacement(range(-1, 4), n):
            # A sorted tuple minimizes each v-subset sum on its first v entries.
            for r in range(1, n):
                s = sum(m) - r
                if not 1 <= s < n:
                    continue
                allowed = all(sum(m[:v]) >= max(0, r+v-n)+max(0, s+v-n)
                              for v in range(n+1))
                decomposition = m[0] >= 0 and m[-1] <= 2 and m.count(2) <= min(r,s)
                assert allowed == decomposition
                shapes += 1
                if not allowed or r != 1:
                    continue
                with_two = 2 in m
                poles = []
                for i,j in combinations(range(n),2):
                    for h in (-3,-2,-1,1,2,3):
                        # At x_j=Q^h x_i the swapped net exponents are as below.
                        a,b = m[j]+h, m[i]-h
                        if (a,b) == (m[i],m[j]):
                            continue
                        w = list(m)
                        w[i],w[j] = a,b
                        if min(w)>=0 and max(w)<=2 and w.count(2)<=int(with_two):
                            poles.append((i,j,h))
                            assert with_two and (a,b)==(1,1) and abs(h)==1
                assert len(poles) == (n-s if with_two else 0)
                collisions += len(poles)
    return shapes, collisions


if __name__ == '__main__':
    if not __debug__:
        raise SystemExit('Run without -O.')
    for n, r, s, J, cutoff in [(3,1,2,(1,0,1),3), (4,1,2,(0,1,1,1),2),
                               (4,2,3,(1,0,1,1),4), (3,1,2,(1,1,1),4)]:
        x = (23,31,49,61)[:n]
        a = ordered(x, J, r, s, cutoff, False)
        b = ordered(x, J, r, s, cutoff, True)
        assert a and a == b
        print(f'rank {n}, modes {r},{s}, J={J}, orders up to ({cutoff},{cutoff}): '
              f'{len(a)} nonzero ordered-product coefficients agree')
    print('central-shift coefficients checked:', central(3)+central(4))
    print('support candidates and nonconstant collision divisors checked:', support(8))
