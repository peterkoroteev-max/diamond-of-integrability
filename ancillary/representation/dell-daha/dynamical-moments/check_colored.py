"""Exact finite colored double. Python 3.9+, no third-party packages.

Use G = K = S3 and J = G semidirect K with the conjugation action.
A grade (a,g) records the vector v_a t_g. The Hopf algebroid basis
(u,v,j) records the abstract element ell(t_u) r(t_v) p_j, including
the stabilizers of the grade j. Matrix-unit quotients are not used.
"""
from collections import Counter
from itertools import permutations, product


perms = tuple(permutations(range(3)))
index = {p: i for i, p in enumerate(perms)}
G = range(len(perms))
e = index[(0,1,2)]
mul = {(i,j): index[tuple(p[q[k]] for k in range(3))]
       for i,p in enumerate(perms) for j,q in enumerate(perms)}
inv = {x: next(y for y in G if mul[x,y] == e) for x in G}
ad = {(x,y): mul[mul[x,y],inv[x]] for x,y in product(G,repeat=2)}

J = tuple(product(G,repeat=2))
one = (e,e)
times = {((a,g),(b,h)): (mul[a,ad[g,b]],mul[g,h]) for (a,g),(b,h) in product(J,repeat=2)}
ji = {(a,g): (ad[inv[g],inv[a]],inv[g]) for a,g in J}


def left(u,j):
    return times[(e,u),j]


def right(v,j):
    return times[j,(e,v)]


def normal(pair):
    (a,g),(b,h) = pair
    return a,ad[g,b],mul[g,h]


def normal3(triple):
    (a,g),(b,h),(c,k) = triple
    return (a,ad[g,b],ad[mul[g,h],c]),mul[mul[g,h],k]


def checked(x,y):
    a,g = x
    b,h = y
    return (ad[mul[a,g],b],g),(ad[inv[g],a],h)


def backwards(x,y):
    c,g = x
    d,h = y
    a = ad[g,d]
    return (a,g),(ad[inv[mul[a,g]],c],h)


def braid(args,path,exchange):
    for i in path:
        args = args[:i] + exchange(args[i],args[i+1]) + args[i+2:]
    return args


def hurwitz(a,b):
    return ad[a,b],a


def test_colored():
    for j in J:
        assert times[j,ji[j]] == times[ji[j],j] == one
    monodromy = 0
    images = set()
    for x,y in product(J,repeat=2):
        z,w = checked(x,y)
        images.add((z,w))
        assert times[x,y] == times[z,w]
        assert backwards(z,w) == (x,y) and checked(*backwards(x,y)) == (x,y)
        a,b,total = normal((x,y))
        assert normal((z,w)) == (*hurwitz(a,b),total)
        monodromy += normal(checked(z,w)) != normal((x,y))
        for u in G:
            assert normal((right(u,x),y)) == normal((x,left(u,y)))
            assert normal(checked(right(u,x),y)) == normal(checked(x,left(u,y)))
            assert checked(left(u,x),y) == (left(u,z),w)
            assert checked(x,right(u,y)) == (z,right(u,w))
    assert len(images) == len(J)**2
    for xyz in product(J,repeat=3):
        x,y,z = xyz
        assert times[times[x,y],z] == times[x,times[y,z]]
        colors,tail = normal3(xyz)
        a,b,c = colors
        lhs = braid(xyz,(0,1,0),checked)
        rhs = braid(xyz,(1,0,1),checked)
        assert lhs == rhs
        assert normal3(lhs) == (braid(colors,(0,1,0),hurwitz),tail)
        assert normal3(rhs) == (braid(colors,(1,0,1),hurwitz),tail)
        # Each hexagon compares two elementary braids with the product
        # color of a block. Moving a past bc conjugates b and c at once.
        l = (ad[a,b],ad[a,c],a)
        r = (ad[mul[a,b],c],a,b)
        assert (mul[l[0],l[1]],l[2]) == hurwitz(a,mul[b,c])
        assert (r[0],mul[r[1],r[2]]) == hurwitz(mul[a,b],c)
        assert normal3(braid(xyz,(0,1),checked)) == (l,tail)
        assert normal3(braid(xyz,(1,0),checked)) == (r,tail)
    a,b,c = index[1,0,2],index[0,2,1],index[2,1,0]
    assert hurwitz(a,b) == (c,a) and hurwitz(c,a) == (b,c)
    assert normal(checked(*checked((a,e),(b,e)))) == (b,c,e)
    assert times[(a,e),(b,e)] != times[(b,e),(a,e)]
    print("G = K = S3, conjugation action, 36 semidirect product grades")
    print(f"Total grade, invertibility, neutral exchange: {len(images)} pairs")
    print(f"Balance and both moments: {len(images)*len(G)} cases each")
    print(f"Raw and neutral braids, both block hexagons: {len(J)**3} triples each")
    print(f"Nontrivial balanced monodromy: {monodromy} of {len(images)} pairs")
    print("Neutral witness: ((12),(23)) -> ((13),(12)) -> ((23),(13))")


# H is the crossed product by the two moments. Keep the two moment
# labels separately even when their actions on a given grade coincide.
H = tuple(product(G,G,J))
target = {(u,v,j): right(v,left(u,j)) for u,v,j in H}
unit = tuple((e,e,j) for j in J)
ell = {u: tuple((u,e,j) for j in J) for u in G}
rgt = {v: tuple((e,v,j) for j in J) for v in G}
cop = {(u,v,j): tuple(((u,e,times[j,ji[k]]),(e,v,k)) for k in J)
       for u,v,j in H}
S = {(u,v,j): (v,u,ji[target[u,v,j]]) for u,v,j in H}
S[None] = None
eps = {(u,v,j): mul[u,v] if j == one else None for u,v,j in H}


def prod(x,y):
    u,v,j = x
    a,b,k = y
    return (mul[u,a],mul[b,v],k) if j == target[y] else None


def bal(pairs):
    # (u,v,j) tensor (a,b,k) = (u,1,j) tensor (v a,b,k) over kK.
    return Counter((x[0],mul[x[1],y[0]],y[1],x[2],y[2])
                   for x,y in pairs if x is not None and y is not None)


def test_bialgebroid():
    # Normal forms of left / right multiplication by either moment.
    def post_r(x,h):
        u,v,j = x
        return u,mul[h,v],right(inv[h],j)
    def post_l(x,h):
        u,v,j = x
        return mul[u,h],v,left(inv[h],j)
    for h in G:
        assert Counter(S[x] for x in ell[h]) == Counter(rgt[h])
    for u,v in product(G,repeat=2):
        assert Counter(post_l(x,v) for x in ell[u]) == Counter(ell[mul[u,v]])
        assert Counter(post_r(x,v) for x in rgt[u]) == Counter(rgt[mul[v,u]])
        assert Counter(post_r(x,v) for x in ell[u]) == Counter(post_l(x,u) for x in rgt[v])
    assert any(Counter(ell[h]) != Counter(rgt[h]) for h in G)
    assert Counter(t for x in unit for t in cop[x]) == Counter(product(unit,unit))
    for j in J:
        x = (e,e,j)
        assert Counter((a,b,c) for u,c in cop[x] for a,b in cop[u]) == Counter(
            (a,b,c) for a,v in cop[x] for b,c in cop[v])
    # Delta of the grade projectors sees the order of noncommuting colors.
    x,y = (index[1,0,2],e),(index[0,2,1],e)
    p = (e,e,times[x,y])
    inp = ((e,e,x),(e,e,y))
    assert inp in cop[p] and inp[::-1] not in cop[p]
    # Check every product of generators in the balanced quotient.
    def dc(elements):
        return tuple(t for a in elements for t in cop[a])
    for h in G:
        assert bal(dc(ell[h])) == bal(product(ell[h],unit))
        assert bal(dc(rgt[h])) == bal(product(unit,rgt[h]))
    # For basis products the following selects the only potentially
    # surviving term on the left for each right tensor term.
    def cop_product(x,y):
        for c,d in cop[y]:
            a,b = cop[x][index_of[target[d]]]
            yield prod(a,c),prod(b,d)
    index_of = {j:i for i,j in enumerate(J)}
    count = 0
    for x in H:
        assert S[S[x]] == x
        for h in G:
            assert bal((post_r(a,h),b) for a,b in cop[x]) == bal(
                (a,post_l(b,h)) for a,b in cop[x])
        # Counit on the unit module kK, supported on the grades (1,g).
        assert Counter(z for a,b in cop[x] for t in ell.get(eps[a],())
                       if (z := prod(t,b)) is not None) == Counter([x])
        assert Counter(z for a,b in cop[x] for t in rgt.get(eps[b],())
                       if (z := prod(t,a)) is not None) == Counter([x])
        # Both antipode identities with S = S^{-1}, including multiplicities.
        assert bal((prod(u,b),v) for a,b in cop[x] for u,v in cop[S[a]]) == bal(
            (t,S[x]) for t in unit)
        assert bal((u,prod(v,a)) for a,b in cop[x] for u,v in cop[S[b]]) == bal(
            (S[x],t) for t in unit)
        assert Counter(z for a,b in cop[x] if (z := prod(S[a],b)) is not None) == Counter(
            rgt.get(eps[S[x]],()))
        for u,v in product(G,repeat=2):
            # Every composable pair of basis elements occurs exactly once.
            j = left(inv[u],right(inv[v],x[2]))
            y = u,v,j
            z = prod(x,y)
            assert z is not None and S[z] == prod(S[y],S[x])
            assert bal(cop_product(x,y)) == bal(cop[z])
            count += 1
    print(f"H: {len(H)} basis elements, moment identities and noncocommutative grade coproduct passed")
    print(f"Coassociativity on {len(J)} projectors, coproduct and antipode on {count} composable products")
    print(f"Takeuchi: {len(H)*len(G)} cases. Both counits and both balanced antipode identities: {len(H)} cases each")


if __name__ == "__main__":
    test_colored()
    test_bialgebroid()
    print("All exact checks passed.")
