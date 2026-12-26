"""Exact checks for the rank-three affine Bruhat calculation.

Python 3.9+ standard library. A group element (a,p) is T^a p, acting by
x_i -> Q^a[p[i]] x_p[i]. The wall (i,j,k) is x_i = Q^k x_j. All indices
inside the code start at zero. The last checks use a local rational wall
coordinate and do not test elliptic descent or any theta approximation.
"""
from collections import deque
from fractions import Fraction
from itertools import combinations, permutations, product

I = (0, 1, 2)
O = (0, 0, 0)
one = O, I
simple = ((2, 0, -1), (0, 1, 0), (1, 2, 0))
omega = (0, 0, 1), (2, 0, 1)


def mul(g, h):
    a, p = g
    b, q = h
    return (tuple(a[i]+b[p.index(i)] for i in I), tuple(p[q[i]] for i in I))


def inv(g):
    a, p = g
    return tuple(-a[p[i]] for i in I), tuple(p.index(i) for i in I)


def power(g, n):
    z = one
    for _ in range(abs(n)):
        z = mul(z, g if n > 0 else inv(g))
    return z


def root(g, h):
    a, p = g
    i, j, k = h
    return p[i], p[j], k-a[p[i]]+a[p[j]]


def reflection(h):
    i, j, k = h
    p = list(I)
    p[i], p[j] = j, i
    return tuple(k*((u == j)-(u == i)) for u in I), tuple(p)


def positive(h):
    i, j, k = h
    return k < 0 or (k == 0 and i < j)


def length(g):
    a, p = g
    return sum(abs(a[i]-a[j]+(p.index(i)>p.index(j))) for i, j in combinations(I,2))


def check_bruhat():
    assert power(omega,3) == ((1,1,1),I)
    assert {root(omega,h) for h in simple} == set(simple)
    # Independent breadth-first computation after removing the length-zero tail.
    targets = [(a,p) for a in product(range(-2,3),repeat=3) for p in permutations(I)]
    depth = max(map(length,targets))
    paths = {one: ()}
    todo = deque([one])
    while todo:
        w = todo.popleft()
        if len(paths[w]) < depth:
            for h in simple:
                u = mul(w,reflection(h))
                if u not in paths:
                    paths[u] = paths[w] + (h,)
                    todo.append(u)
    # A translation spread at most 4 can change a sign only at |k| <= 4.
    walls = [(i,j,k) for i,j in permutations(I,2) for k in range(-5,1)
             if positive((i,j,k))]
    descents = 0
    for w in targets:
        d = sum(w[0])
        tail = power(omega,d)
        word = paths[mul(w,inv(tail))]
        assert len(word) == length(w)
        u = one
        inversion = set()
        for h in word:
            beta = root(u,h)
            assert positive(beta) and beta not in inversion
            assert reflection(beta) == mul(mul(u,reflection(h)),inv(u))
            inversion.add(beta)
            u = mul(u,reflection(h))
        assert mul(u,tail) == w
        assert inversion == {h for h in walls if not positive(root(inv(w),h))}
        assert inversion == {h for h in walls if length(mul(reflection(h),w)) < len(word)}
        # Every affine root reflection has one negative sign in the antipode.
        for h in inversion:
            assert (length(w)-length(mul(reflection(h),w))) % 2 == 1
        descents += len(inversion)
    print(f"Rank 3, translations in [-2,2]^3, all permutations: {len(targets)} elements")
    print(f"Reduced words, left inversion sets and signed reflection descents: {descents} inversions")
    print(f"Length-zero rotation and all affine conjugations passed. Maximum length {depth}.")


Q = Fraction(7)


def evaluate(m, x):
    return x[0]**m[0]*x[1]**m[1]*x[2]**m[2]


def shifted(g, x):
    a, p = g
    return tuple(Q**a[p[i]]*x[p[i]] for i in I)


def check_walls():
    # D=(1-r)/(1-u). The signed antipode acts by (1+r)/(1-u)
    # with the denominator on the right, giving D+r on the left.
    x = tuple(map(Fraction,(2,3,5)))
    count = 0
    for i,j in combinations(I,2):
        for k in range(-3,4):
            r = reflection((i,j,k))
            wall = tuple(Q**k*x[j] if a==i else x[a] for a in I)
            assert shifted(r,wall) == wall and mul(r,r) == one
            y = shifted(r,x)
            u = Q**(-k)*x[i]/x[j]
            v = Q**(-k)*y[i]/y[j]
            assert v == 1/u
            for m in product(range(-2,3),repeat=3):
                a, b = evaluate(m,x), evaluate(m,y)
                d = (a-b)/(1-u)
                assert a/(1-u)+b/(1-v) == d+b
                assert (b-a)/(1-v) == u*d
                # Restriction of D x^m to the wall by the finite geometric sum.
                n = m[i]-m[j]
                exps = range(-n,0) if n>0 else range(-n)
                sign = -1 if n>0 else 1
                assert d == a*sign*sum(u**l for l in exps)
                assert sign*len(exps) == -n
                g = (m[1],m[2],m[0])
                c, e = evaluate(g,x), evaluate(g,y)
                assert (a*c-b*e)/(1-u) == d*c + b*(c-e)/(1-u)
                count += 1
    print(f"Local wall tests for fixed loci, regularity, Leibniz rule and signed antipode: {count}")
    print("All exact checks passed.")


if __name__ == "__main__":
    check_bruhat()
    check_walls()
