"""Exact test of left residue normalization, independently of the KS input.

Use a nontrivial test tuple W_i = U y_i U^{-1}, at Hecke parameter 1.
U = 1 + p * (sum of transpositions).
This example preserves finite Bernstein and total determinant. It is not
the KS specialization at t=1. The crossed product has generic translations
represented at Q=3. No roots of unity or finite periodic boundaries are used.
"""
from fractions import Fraction as F
from itertools import combinations

D = 3
Q = F(3)


def check(n):
    # y-linear functions are tuples of coefficients, and constants are scalars.
    # Products below contain at most one linear function in each term.
    I = tuple((i, 0) for i in range(n))
    cyc = ((n-1, -1),) + I[:-1]
    inv = I[1:] + ((0, 1),)
    one = {(0, I): F(1)}

    def compose(g, h):
        return tuple((g[i][0], g[i][1]+k) for i, k in h)

    def scale(c, a):
        return tuple(c*x for x in a) if isinstance(a, tuple) else a*c

    def action(g, a):
        if not isinstance(a, tuple):
            return a
        b = [F(0)]*n
        for v, (i, k) in zip(a, g):
            b[i] = Q**k*v
        return tuple(b)

    def add(*terms):
        res = {}
        for term in terms:
            for key, val in term.items():
                if key not in res:
                    res[key] = val
                elif isinstance(val, tuple):
                    res[key] = tuple(x+y for x,y in zip(res[key], val))
                else:
                    res[key] += val
        return {k:v for k,v in res.items() if (any(v) if isinstance(v,tuple) else v)}

    def mul(*terms, frozen=False):
        r = one
        for term in terms:
            products = []
            for (i,g), a in r.items():
                for (j,h), b in term.items():
                    if i+j>D:
                        continue
                    if not frozen:
                        b = action(g, b)
                    assert not (isinstance(a,tuple) and isinstance(b,tuple))
                    v = scale(b, a) if isinstance(a,tuple) else scale(a, b)
                    products.append({(i+j, compose(g, h)):v})
            r = add(*products)
        return r

    def neg(a):
        return {k:scale(-1,v) for k,v in a.items()}

    def invert(a, frozen=False):
        r = add(one, neg(a))
        assert all(i>0 for i,g in r)
        return add(one, *(mul(*([r]*j), frozen=frozen) for j in range(1,D+1)))

    def y(j):
        return {(0, I): tuple(F(i==j) for i in range(n))}

    P, Pi = {(0,cyc):F(1)}, {(0,inv):F(1)}
    U = one.copy()
    for i,j in combinations(range(n), 2):
        s = list(I)
        s[i],s[j] = s[j],s[i]
        U[1,tuple(s)] = F(1)
    Ui = invert(U)
    assert mul(U,Ui)==mul(Ui,U)==one
    W = [mul(U,y(j),Ui) for j in range(n)]
    assert mul(P, y(1), Pi)==y(0)
    G = add(mul(P,W[1],Pi),neg(W[0]))

    def residue(T):
        # Product of the resolvents is U prod_i(y_i-z_i)^(-1) Ui.
        # Compute the shifted denominator of each summand after expansion.
        # Coefficients are polynomial, so only a full set of simple poles
        # contributes. Renaming the polynomial variables y to z is implicit.
        rows = []
        for (i,g),a in U.items():
            factors = [(j,k) for j,k in enumerate(g) if k == (j,0)]
            if len(factors) != n:
                continue
            rows.append(mul({(i,g):a},Ui,T))
        return add(*rows)

    normalizer = invert(residue(one), frozen=True)
    answer = mul(normalizer,residue(G),frozen=True)
    wrong = mul(residue(G),normalizer,frozen=True)

    def evaluate(ordered):
        result = []
        for (i,g),f in ordered.items():
            result.append(mul(U,{(0,I):f},Ui,{(i,g):F(1)}))
        return add(*result)

    assert evaluate(answer)==G
    assert evaluate(wrong)!=G and residue(G)!=answer
    errors = add(evaluate(wrong),neg(G))
    assert min(i for i,g in errors)==2
    print(f'N={n}: left normalization recovered the rotation through p^{D}. '
          f'Right normalization first failed at p^2. '
          f'{len(answer)} nonzero (degree, graph) pairs.')


if __name__ == '__main__':
    for rank in (2,3):
        check(rank)
