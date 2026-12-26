"""Exact finite models of the relative row groupoid, Python 3.9+.

Test G=S3, H=A3, then G=S3 x C2, H=S3 x {0}. The latter tests the
opposite order of the right moment with a nonabelian kernel.
An arrow (a,b) is the matrix unit e_{a,b}. Tensor identities with
nontrivial balancing are tested in the quotient, with multiplicities.
No DELL coefficients or analytic input are needed for these checks.
"""
from collections import Counter
from itertools import permutations, product


def check(extra):
    perms = tuple(permutations(range(3)))
    group = tuple(product(perms, range(2 if extra else 1)))
    G = range(len(group))
    index = {element: i for i, element in enumerate(group)}
    name = "S3 x C2, H = S3 x {0}" if extra else "S3, H = A3"
    one = index[((0, 1, 2), 0)]

    def parity(p):
        return sum(p[i] > p[j] for i in range(3) for j in range(i+1, 3)) % 2

    coset = tuple(bit if extra else parity(p) for p, bit in group)
    H = tuple(i for i in G if coset[i] == 0)
    table = {(x,y): index[(tuple(p[q[i]] for i in range(3)), a ^ b)]
             for x,(p,a) in enumerate(group) for y,(q,b) in enumerate(group)}
    mul = lambda x,y: table[x,y]
    inv = {x: next(y for y in G if mul(x,y) == one) for x in G}
    conj = lambda x,y: mul(mul(x,y), inv[x])
    comm = lambda x,y: mul(conj(x,y), inv[y])
    assert all(comm(a,b) in H for a,b in product(G, repeat=2))
    assert any(mul(a,b) != mul(b,a) for a,b in product(H,repeat=2)) == extra
    A = tuple((a,b) for a,b in product(G,repeat=2) if coset[a] == coset[b])
    unit = tuple((g,g) for g in G)

    def times(x, y):
        return (x[0], y[1]) if x[1] == y[0] else None

    def S(x):
        return (inv[x[1]], inv[x[0]]) if x is not None else None

    ell = {h: tuple((mul(h,g),g) for g in G) for h in H}
    right = {h: tuple((mul(g,h),g) for g in G) for h in H}
    eps = lambda x: x[0] if x[1] == one else None
    delta = {(a,b): tuple(((mul(a,inv[y]),mul(b,inv[y])),(y,y)) for y in G)
             for a,b in A}

    def matrix_product(X, Y):
        return Counter(z for x in X for y in Y if (z := times(x,y)) is not None)

    def balanced(terms):
        # e_{ah,b} tensor e_{c,d} = e_{a,b} tensor e_{hc,d}.
        # The source labels b,d and target product ac classify these orbits.
        return Counter((mul(x[0],y[0]),x[1],y[1]) for x,y in terms
                       if x is not None and y is not None)

    for h,k in product(H, repeat=2):
        assert matrix_product(ell[h],ell[k]) == Counter(ell[mul(h,k)])
        assert matrix_product(right[h],right[k]) == Counter(right[mul(k,h)])
        assert matrix_product(ell[h],right[k]) == matrix_product(right[k],ell[h])
        assert Counter(map(S,ell[h])) == Counter(right[h])
    assert any(Counter(ell[h]) != Counter(right[h]) for h in H)
    assert Counter(t for u in unit for t in delta[u]) == Counter(product(unit,unit))

    for x,y in product(A,repeat=2):
        assert S(times(x,y)) == times(S(y),S(x))
        lhs = balanced((times(a,c),times(b,d)) for a,b in delta[x] for c,d in delta[y])
        assert lhs == balanced(delta.get(times(x,y),()))
    for x in A:
        assert S(S(x)) == x
        left = Counter((a,b,c) for u,c in delta[x] for a,b in delta[u])
        other = Counter((a,b,c) for a,v in delta[x] for b,c in delta[v])
        assert left == other
        for h in H:
            left = balanced((times(a,t),b) for a,b in delta[x] for t in right[h])
            other = balanced((a,times(b,t)) for a,b in delta[x] for t in ell[h])
            assert left == other
        assert Counter(z for a,b in delta[x] for t in ell.get(eps(a),())
                       if (z := times(t,b)) is not None) == Counter([x])
        assert Counter(z for a,b in delta[x] for t in right.get(eps(b),())
                       if (z := times(t,a)) is not None) == Counter([x])
        # Both Boehm-Szlachanyi identities, with the involutive S.
        lhs = balanced((times(u,b),v) for a,b in delta[x] for u,v in delta[S(a)])
        assert lhs == balanced((e,S(x)) for e in unit)
        lhs = balanced((u,times(v,a)) for a,b in delta[x] for u,v in delta[S(b)])
        assert lhs == balanced((S(x),e) for e in unit)
        assert Counter(z for a,b in delta[x] if (z := times(S(a),b)) is not None) == Counter(right.get(eps(S(x)),()))
        assert Counter(z for a,b in delta[x] if (z := times(b,S(a))) is not None) == Counter(right.get(eps(x),()))

    # A homogeneous regular-module vector has one free target label and
    # a fixed source label. Operations below leave source labels attached
    # to their strands. Both sides have identical strand permutations.
    def norm(grades):
        out = one
        for a in grades:
            out = mul(out,a)
        return tuple(coset[a] for a in grades),out

    def cross(args, i):
        g,h = args[i:i+2]
        return args[:i] + (mul(comm(g,h),h),g) + args[i+2:]

    def braid(args, word):
        for i in word:
            args = cross(args,i)
        return args

    def act(x, args):
        return Counter(norm((a[0],b[0])) for a,b in delta[x] if (a[1],b[1]) == args)

    for g,h in product(G, repeat=2):
        pair = (g,h)
        assert norm(braid(pair,(0,0))) == norm(pair)
        for u in H:
            assert norm(cross((mul(g,u),h),0)) == norm(cross((g,mul(u,h)),0))
        for x in A:
            # c Delta(x) and Delta(x) c in the balanced tensor product.
            lhs = Counter(norm(cross((a[0],b[0]),0)) for a,b in delta[x]
                          if (a[1],b[1]) == pair)
            assert lhs == act(x,cross(pair,0))

    for g,h,k in product(G, repeat=3):
        triple = (g,h,k)
        assert braid(triple,(0,1,0)) == braid(triple,(1,0,1))
        # Crossing a pair on the right acts on its first tensor slot via Delta(ell).
        assert norm(braid(triple,(0,1))) == norm((mul(comm(g,mul(h,k)),h),k,g))
        assert norm(braid(triple,(1,0))) == norm((mul(comm(mul(g,h),k),k),g,h))

    g,h = index[((1,0,2),0)],index[((0,2,1),0)]
    gh = mul(g,h)
    assert act((gh,gh),(g,h)) and not act((gh,gh),(h,g))
    print(f"G = {name}. {len(A)} matrix units")
    print(f"  Moment maps, multiplication on {len(A)**2} pairs, coassociativity, Takeuchi and counits passed")
    print(f"  Involution and both balanced antipode identities passed on all {len(A)} units")
    print(f"  Balance on {len(H)*len(G)**2} inputs and intertwining on {len(A)*len(G)**2} inputs passed")
    print(f"  Balanced square on {len(G)**2} pairs, raw braid and both balanced hexagons on {len(G)**3} triples passed")
    print("  Ordered witness for g=(12), h=(23). Delta(p_gh) fixes (g,h) and kills (h,g)")


if __name__ == "__main__":
    check(False)
    check(True)
