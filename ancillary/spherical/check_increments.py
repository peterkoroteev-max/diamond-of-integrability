"""Spectral increments of the two regularized KS logarithmic modes.

Run python3 -B check_increments.py beside check_boundaries.py with SymPy.
All entries are rational.  We compute the four coefficients 1,p,omega,p*omega
directly in each eigenspace.  Only the raw position-side difference operators
are imported.  No strip formula or eigenvector in the elliptic basis is used
to obtain the energies.  We then compare with a separate residue prediction.

A scalar exchange with kernel b(v z), between the logarithmic Cartan current
and a root with a nonzero matrix element on an edge, forces the product of
its two signed first increments to be independent of that edge.  Indeed the
two increments multiply the matrix element by constants times z and 1/z,
respectively.  Their product eliminates z even if the spectral point moves.
We test edges on which the ordinary first raising operator is nonzero.
"""
from itertools import combinations, combinations_with_replacement, permutations
from math import prod

from sympy import Integer, eye, factor, symbols, zeros
import check_boundaries as raw


def signatures(total, margin):
    return sorted(mu[::-1] for mu in combinations_with_replacement(
        range(-margin, total+margin+1), raw.N) if sum(mu) == total)


def direct(total):
    """Direct joint perturbation in the homogeneous degree-total component.

    The sources are all partitions of this degree.  At order p one root
    X_i/X_j is inserted.  The dominances of all possible images are bounded
    by (total+1, 0, ..., -1).  The omega-only matrices are triangular.
    """
    n = raw.N
    raw.BOX = signatures(total, 1)
    raw.L = len(raw.BOX)
    raw.SOURCES = [raw.BOX.index(mu) for mu in signatures(total, 0)]
    rho = tuple(range(n-1, -1, -1))
    raw.TARGETS = [tuple(a+b for a, b in zip(mu, rho)) for mu in raw.BOX]
    h = raw.direct_modes()
    c = h[1, 0, 0]
    ev = [sum(raw.letters(mu)) for mu in raw.BOX]
    assert c.is_upper and list(c.diagonal()) == ev and len(set(ev)) == raw.L

    # Diagonalize the undeformed first mode, keeping a monic basis.
    m = eye(raw.L)
    for j in range(raw.L):
        for i in range(j-1, -1, -1):
            m[i, j] = sum(c[i, k]*m[k, j] for k in range(i+1, j+1))/(ev[j]-ev[i])
    inv = m.inv()
    h = {key: inv*a*m for key, a in h.items()}
    for r in range(n+1):
        assert h[r, 0, 0].is_diagonal() and h[r, 0, 1].is_upper
    determinant = raw.t**(n*(n-1)//2)*raw.Q**total
    assert h[n, 0, 0] == determinant*eye(raw.L)
    for p, w in ((1, 0), (0, 1), (1, 1)):
        assert h[n, p, w] == zeros(raw.L)

    for j in raw.SOURCES:
        mu = raw.BOX[j]
        others = [i for i in range(raw.L) if i != j]
        # First changes of the joint eigenvector, normalized at component j.
        u = {i: h[1, 1, 0][i, j]/(ev[j]-ev[i]) for i in others}
        w = {i: h[1, 0, 1][i, j]/(ev[j]-ev[i]) for i in others}
        for i in others:
            if i not in raw.SOURCES:
                assert not w[i] and not m[i, j]
            for r in (1, n-1):
                gap = h[r, 0, 0][j, j]-h[r, 0, 0][i, i]
                assert gap*u[i] == h[r, 1, 0][i, j]
                assert gap*w[i] == h[r, 0, 1][i, j]

        def energy(r, divisor=Integer(1)):
            mixed = h[r, 1, 1][j, j] + sum(
                h[r, 0, 1][j, i]*u[i] + h[r, 1, 0][j, i]*w[i] for i in others)
            return tuple(x/divisor for x in (h[r, 0, 0][j, j], h[r, 1, 0][j, j],
                                              h[r, 0, 1][j, j], mixed))

        hp, hm = energy(1), energy(n-1, determinant)
        plus = logarithmic(hp, energy(2), hm)
        minus = logarithmic(hm, energy(n-2, determinant), hp)
        assert plus[0] == ev[j] and minus[0] == sum(1/y for y in raw.letters(mu))
        yield mu, (plus, minus)


def logarithmic(first, second, opposite):
    # For s=-v, H_{-1}=omega*opposite.  To order omega,
    # (1-omega)[s]log H = first + omega*(opposite*(first^2-second)-first).
    # For the regular inverse mode apply this to H(omega/v), whose signed
    # coefficients are H_{N-r}/H_N.  Thus no division by a truncated omega
    # series is needed.
    a, da, u, du = first
    b, db = second[:2]
    c, dc = opposite[:2]
    assert u+c*(a*a-b)-a == 0
    return a, da, du+dc*(a*a-b)+c*(2*a*da-db)-da


def residue_prediction(mu, sign):
    """Check the independent formula [p]K_s=s c sum_i y_i^s (w_i^+ - w_i^-)."""
    t, q = raw.t, raw.Q
    y = raw.letters(mu)
    c = (1-t)*(1-q/t)/(1-q)
    dc = 2+q+1/q-t-1/t-q/t-t/q  # relative derivative of c
    total = mixed = Integer(0)
    for i, yi in enumerate(y):
        for orientation in (1, -1):
            us = [(yi/yj)**orientation for j, yj in enumerate(y) if j != i]
            weight = prod((1-t*z)*(1-q*z/t)/((1-z)*(1-q*z)) for z in us)
            term = sign*c*yi**sign*orientation*weight
            total += term
            mixed += term*(dc+sum((1-t)*(1-q/t)*(z+1/(q*z)) for z in us))
    return total, mixed


def edge_product(low, high):
    (a, da, ma), (b, db, mb) = [
        tuple(y-x for x, y in zip(l, h)) for l, h in zip(low, high)]
    assert a*b == (raw.Q-1)*(1/raw.Q-1)
    return da*b+a*db, ma*b+a*mb



def symbolic_chain():
    """A separate symbolic check after telescoping the residue products.

    Put y=(z,t^(N-2),...,1), T=t^(N-2).  At omega=0 all but four products
    vanish since R_0(1/t)=0.  For N=2 the second and last row coincide.
    Treat T independently, so the computation checks all lengths at once.
    """
    q, t, T, z = symbols('Q t T z')

    def R(x):
        return (1-t*x)*(1-q*x/t)/((1-x)*(1-q*x))

    c = (1-t)*(1-q/t)/(1-q)
    C = (1-t*T)*(1-q)/((1-t)*(1-q*T))
    w1p = (1-t*z)*(1-q*z/(t*T))/((1-z/T)*(1-q*z))
    w1m = (1-t*T/z)*(1-q/(t*z))/((1-1/z)*(1-q*T/z))
    w2p, wNm = C*R(T/z), C*R(z)
    f = factor(c*(z*(w1p-w1m)+T*w2p-wNm))
    g = factor(-c*((w1p-w1m)/z+w2p/T-wNm))
    D = factor((1/q-1)/z*(f.subs(z,q*z)-f)+(q-1)*z*(g.subs(z,q*z)-g))
    gap = factor(D.subs(z,t*T)-D.subs(z,q*t*T))
    predicted = ((q-1)**3*(q+1)*(q-t)*(T*q**3-1)*(T*t-1)*(T*q**2*t**2-1)
                 /(q**2*t*(T*q-1)*(T*q**2*t-1)*(T*q**3*t-1)))
    assert factor(gap-predicted) == 0
    print("Symbolic [p] difference of the first two product increments, T=t^(N-2)")
    print(f"  {gap}")
    return lambda n, q0, t0, k: D.subs({q:q0, t:t0, T:t0**(n-2), z:t0**(n-1)*q0**k})


def run(n, q, t, prediction, top=4):
    raw.N, raw.Q, raw.t = n, Integer(q), Integer(t)
    raw.PAIRS = list(combinations(range(n), 2))
    raw.MODES = range(-1, n+2)
    raw.ALT = [(d, (-1)**sum(d[i] < d[j] for i, j in raw.PAIRS))
               for d in permutations(range(n-1, -1, -1))]
    values = dict(pair for degree in range(top+1) for pair in direct(degree))
    print(f"N={n}, Q={q}, t={t}, [1] product={(raw.Q-1)*(1/raw.Q-1)}")
    for mu, pair in sorted(values.items(), key=lambda item: (sum(item[0]), item[0])):
        for sign, data in zip((1, -1), pair):
            assert data[1:] == residue_prediction(mu, sign), (mu, sign)
        if not any(mu[1:]):
            print(f"  {mu}  [p] K_1={pair[0][1]}, K_-1={pair[1][1]}"
                  f"   [p*omega] K_1={pair[0][2]}, K_-1={pair[1][2]}")
    print(f"  Both signs match the residue formula for all {len(values)} signatures.")
    print("  Edge increments, product corrections")
    edges = {}
    for mu in values:
        for i in range(n):
            nu = tuple(x+int(j == i) for j, x in enumerate(mu))
            if nu not in values:
                continue
            # Verify that the ordinary Pieri edge is nonzero.
            y = raw.letters(mu)
            assert prod((1-raw.t*z)*(1-raw.Q*z/raw.t)/((1-z)*(1-raw.Q*z))
                        for z in [y[i]/y[j] for j in range(i)]) != 0
            pair = edge_product(values[mu], values[nu])
            edges[mu, i] = pair
            if not any(mu[1:]) and (not i or mu[0] == 1):
                print(f"  {mu} -> {nu}   [p]={pair[0]}   [p*omega]={pair[1]}")
    x = (1,0)+(0,)*(n-2)
    y = (1,1)+(0,)*(n-2)
    assert raw.letters(x)[0] == raw.letters(y)[0]
    assert all(a != b for a,b in zip(edges[x,0],edges[y,0]))
    print(f"  Fixed first letter {raw.letters(x)[0]}: {x} gives {edges[x,0]}, {y} gives {edges[y,0]}.")
    chain = [edges[(j,)+(0,)*(n-1), 0] for j in range(top)]
    for k, (p, _) in enumerate(chain):
        assert p == prediction(n, q, t, k)
    for a, b in zip(chain, chain[1:]):
        assert a[0] != b[0] and a[1] != b[1]
    print(f"  All {len(edges)} edges checked, with unequal consecutive first-row corrections.")


if __name__ == "__main__":
    if not __debug__:
        raise RuntimeError("Run without -O to keep assertions enabled.")
    prediction = symbolic_chain()
    for rank in (2, 3):
        run(rank, 3, 2, prediction)
    print("All exact checks passed.")
