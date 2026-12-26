"""Exact tests of the graded exchange on a nonabelian group.

Run python3 -B check_graded.py. Requires only the Python 3.9+ standard library.
K = Q(z_0,z_1,z_2), D = K crossed with S_3. All coefficients here are
Laurent monomials, represented by their three integer exponents. Each
neutral factor has a basis e_0,e_1,e_2 permuted by the semilinear action.
A homogeneous tensor is (monomial, ordered basis indices, group element).
Empty basis indices denote an element of D. No numeric substitutions.
"""
from itertools import permutations, product

G = tuple(permutations(range(3)))
e = (0, 1, 2)
zero = (0, 0, 0)
table = {(g, h): tuple(g[i] for i in h) for g in G for h in G}
inv = {g: tuple(g.index(i) for i in e) for g in G}


def act(g, f):
    """g(z_i) = z_{g(i)}."""
    return tuple(f[i] for i in inv[g])


def unit(g):
    return zero, (), g


def tensor(x, y):
    """Balanced normal form (v[g]) tensor (w[h]) = (v tensor g(w))[gh].
    Also gives left or right D multiplication if one color list is empty.
    """
    a, I, g = x
    b, J, h = y
    return (tuple(s+t for s, t in zip(a, act(g, b))),
            I + tuple(g[j] for j in J), table[g, h])


def both(a, x, b):
    return tensor(tensor(unit(a), x), unit(b))


def crossing(x, y):
    """Flip after the unique surviving summand p_g tensor p_h of R."""
    g, h = x[2], y[2]
    raw = both(inv[g], x, h), both(g, y, inv[h])
    return raw[1], raw[0]


def braid(args, word):
    out = list(args)
    for i in word:
        out[i:i+2] = crossing(*out[i:i+2])
    return tuple(out)


def normal(x, y, z):
    return tensor(tensor(x, y), z)


def flip_height(x, r):
    """Semilinear involution z_i -> 1/z_{r(i)}, [g] -> [r g r^-1]."""
    a, I, g = x
    return tuple(-u for u in act(r, a)), tuple(r[i] for i in I), table[table[r,g],inv[r]]


def check():
    triples = pairs = balances = projectors = 0
    probes = ((1, -2, 3), (-3, 5, 1), (2, 1, -4))
    X, Y, Z = [[(a, (i,), g) for g in G for i in e] for a in probes]
    for x, y in product(X, Y):
        pairs += 1
        g, h = x[2], y[2]
        xy = tensor(x, y)
        a, b = crossing(x, y)
        assert (a[2], b[2]) == (g, h)
        assert crossing(a, b) == (x, y)
        # Independent neutral flip: permute basis slots of the balanced result.
        image = tensor(a, b)
        assert image == (xy[0], xy[1][::-1], xy[2])
        # Equivalent representative with first leg of grade e.
        alt = both(g, y, inv[table[g, h]]), tensor(x, unit(h))
        assert tensor(*alt) == image
        for d in G:
            # Delta p_d, before and after exchange.
            decompositions = [(p, table[inv[p], d]) for p in G]
            assert ((g,h) in decompositions) == (xy[2] == d) == (image[2] == d)
            projectors += 1
            for coeff in (zero, (2, -3, 7)):
                u = coeff, (), d
                left = tensor(x, u)
                right = tensor(u, y)
                assert tensor(left, y) == tensor(x, right)
                assert tensor(*crossing(left, y)) == tensor(*crossing(x, right))
                assert tensor(*crossing(tensor(u, x), y)) == tensor(u, image)
                assert tensor(*crossing(x, tensor(y, u))) == tensor(image, u)
                balances += 1
        for r in (e, (1, 0, 2)):
            fx, fy = flip_height(x, r), flip_height(y, r)
            assert flip_height(fx, r) == x
            assert flip_height(xy, r) == tensor(fx, fy)
            assert crossing(fx, fy) == (flip_height(a, r), flip_height(b, r))
        for z in Z:
            triples += 1
            xyz = (x, y, z)
            assert normal(*xyz) == tensor(x, tensor(y, z))
            assert braid(xyz, (0, 1, 0)) == braid(xyz, (1, 0, 1))
            assert tensor(*crossing(x, tensor(y, z))) == normal(*braid(xyz, (0, 1)))
            assert tensor(*crossing(tensor(x, y), z)) == normal(*braid(xyz, (1, 0)))
    # Both orders in the antipode contraction on the grade idempotents.
    for d, q in product(G, G):
        pairs_d = [(g, table[inv[g], d]) for g in G]
        assert sum(inv[g] == q == h for g, h in pairs_d) == (d == e)
        assert sum(g == q == inv[h] for g, h in pairs_d) == (d == e)
    print("S3, exact Laurent monomials, three neutral basis vectors per factor")
    print("Raw involution, neutral flip, equivalent representative:", pairs, "pairs")
    print("Balanced relation and left/right D-linearity:", balances, "tests each")
    print("Grade coproduct:", projectors, "tests; both antipode contractions: 36 each")
    print("Semilinear involution covariance:", 2*pairs, "pairs")
    print("Associativity, raw braid and both balanced hexagons:", triples, "triples each")
    print("All checks passed.")


if __name__ == "__main__":
    check()
