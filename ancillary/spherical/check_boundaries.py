"""Compare two expansions of the signed KS modes for N=2,3 modulo (p²,ω²).

Run with python3 -B check_boundaries.py and SymPy. All arithmetic is rational.

Position side: expand Δ_p(t^n x)/Δ_p(x), strip the common Vandermonde and
recover the symmetric monomial coefficients by triangular linear algebra.
Left-normalize. Use first-order eigenvector perturbation of the p=0 first
mode for the unitriangular part of J, and the specified square-root product
for its diagonal. This makes the off-diagonal check of the first ω mode
automatic. The mixed pω and other mode tests remain independent.

Spectral side: expand normalized scalar theta products and the first
nonscalar alternant through the two possible strip paths. No ordered
X,Y relations, p-derivative eigenvectors or shifted residues are used.

A mode has sign convention (-v)^r. The matrices below include *all* target
signatures of the specified source columns at the orders tested.
"""

from itertools import combinations, combinations_with_replacement, permutations, product
from math import prod

from sympy import Integer, eye, zeros


def letters(mu):
    return [t**(N-1-i)*Q**m for i, m in enumerate(mu)]


def signature_box(margin):
    """Homogeneous Laurent degree N. The larger box also contains the output."""
    return sorted([p[::-1] for p in combinations_with_replacement(
        range(-margin, N+margin+1), N) if sum(p) == N])


def alt_coefficient(n, mu, target):
    """Columns after multiplication by det(x_i^(N-j))."""
    constant = first = 0
    for perm, sign in ALT:
        for alpha in set(permutations(mu)):
            diff = tuple(z-a-b for a, b, z in zip(alpha, perm, target))
            if sum(abs(x) for x in diff) > 2:
                continue
            weight = sign * Q**sum(x*r for x,r in zip(alpha,n)) * t**sum(
                d*r for d, r in zip(perm,n))
            if not any(diff):
                constant += weight
            else:
                # A term x_i/x_j from the order-p expansion of a theta ratio.
                i, j = diff.index(1), diff.index(-1)
                first += weight * (1 - t**(n[i]-n[j]))
    return constant, first


def direct_modes():
    # A shift n costs sum binomial(n_i,2). Up to ω only one entry
    # may lie outside {0,1}, and only -1 and 2 can occur there.
    d = {(r,p,w): zeros(L) for r in MODES for p,w in product((0,1), repeat=2)}
    for n in product(range(-1,3), repeat=N):
        r = sum(n)
        w = sum(x*(x-1)//2 for x in n)
        if w > 1:
            continue
        for i, target in enumerate(TARGETS):
            for j, mu in enumerate(BOX):
                x, y = alt_coefficient(n, mu, target)
                d[r,0,w][i,j] += x
                if j in SOURCES:
                    d[r,1,w][i,j] += y

    # The zero shift gives the undeformed basis change to alternants.
    unstrip = d[0,0,0].inv()
    d = {k: unstrip * m for k,m in d.items()}
    assert d[0,0,0] == eye(L) and d[0,1,0] == zeros(L)
    h = {}
    for r in MODES:
        for p in (0,1):
            h[r,p,0] = d[r,p,0]
            h[r,p,1] = d[r,p,1] - d[0,0,1] * d[r,p,0]
            if p:
                h[r,p,1] -= d[0,1,1] * d[r,0,0]
    return h


def S(u):
    """[ω] of sqrt(R_ω/R_0), after removable factors cancel."""
    return (1-t)*(1-Q/t)*(u + 1/(Q*u))/2


def macdonald_frame(h):
    # Monic Macdonald polynomials from an ordinary triangular eigenproblem.
    C = h[1,0,0]
    ev = [sum(letters(mu)) for mu in BOX]
    assert C.is_upper and list(C.diagonal()) == ev and len(set(ev)) == L
    M = eye(L)
    for j in range(L):
        for i in range(j-1,-1,-1):
            M[i,j] = sum(C[i,k]*M[k,j] for k in range(i+1,j+1))/(ev[j]-ev[i])
    U = M.inv()
    h = {k: U * m * M for k, m in h.items()}
    J = zeros(L)
    for j, mu in enumerate(BOX):
        # J = 1 + ω J_1 + O(ω²) in the monic Macdonald basis.
        for i in range(L):
            if i != j:
                J[i,j] = h[1,0,1][i,j]/(ev[j]-ev[i])
        J[j,j] = -sum(S(t**(a-b)*Q**(-d)) for a,b in PAIRS
                       for d in range(1,mu[a]-mu[b]+1))
    assert J.is_upper
    for j in SOURCES:
        assert all(J[i,j] == 0 and M[i,j] == 0 for i in range(L) if i not in SOURCES)
    return {(r,p,w): h[r,p,w] + (h[r,p,0]*J - J*h[r,p,0] if w else zeros(L))
            for r in MODES for p,w in product((0,1),repeat=2)}, M


def strip(mu, I, z, inverse=False):
    """A step B_|I|(z v). Return the next partition, R_0 product,
    logarithmic first variation of square roots, and theta ratios."""
    if inverse:
        assert len(I) == N
        lam = tuple(x-1 for x in mu)
        _, _, _, ratios = strip(lam,I,z)
        return lam, Integer(1), 0, [(b,a) for a,b in ratios]
    lam = tuple(x+int(i in I) for i,x in enumerate(mu))
    if tuple(sorted(lam,reverse=True)) != lam:
        return None
    V = letters(mu)
    weight, logS = Integer(1), Integer(0)
    for i in I:
        for j in range(N):
            if j in I:
                continue
            u = V[i]/V[j]
            logS += S(u)
            if j < i:
                weight *= (1-t*u)*(1-Q*u/t)/((1-u)*(1-Q*u))
    return lam, weight, logS, [(t*z*V[i],Q*z*V[i]) for i in I]


def paths(mu):
    """B_{N-1}(v/t) B_N(v/t)^(-1) B_1(v) - B_N(v/t)^(-1) B_N(v)."""
    full = tuple(range(N))
    for I in [(i,) for i in full] + [full]:
        first = strip(mu,I,Integer(1))
        if first is None:
            continue
        middle = strip(first[0],full,1/t,True)
        complement = [None] if I == full else list(combinations(full,N-1))
        for K in complement:
            group = [first,middle]
            if K is not None:
                end = strip(middle[0],K,1/t)
                if end is None:
                    continue
                group.append(end)
            dest = group[-1][0]
            weight = (-1 if I == full else 1)*prod(c[1] for c in group)
            yield dest, weight, sum(c[2] for c in group), sum((c[3] for c in group),[])


def theta_entry(lam, weight=Integer(1), logS=0, ratios=()):
    """Scalar H(v;V_lam) times the indicated strip ratios, with variable s=-v.
    Θ_ω(-s x)=(1+s x)(1+ω(s x-1+1/(s x))) through order one.
    """
    V = letters(lam)
    base = [weight] + [0]*(N+4)
    cplus, cminus = sum(V), sum(1/y for y in V)
    c0 = logS - cplus*cminus   # zero-mode normalization of the theta product
    for x in V:
        for j in range(len(base)-1,0,-1):
            base[j] += x*base[j-1]
    for a,b in ratios:
        cplus += a-b
        cminus += 1/a-1/b
        for j in range(len(base)-1,0,-1):
            base[j] += a*base[j-1]
        for j in range(1,len(base)):
            base[j] -= b*base[j-1]

    def coeff(j):
        return base[j] if j >= 0 else 0

    return {r:(coeff(r), cplus*coeff(r-1)+c0*coeff(r)+cminus*coeff(r+1))
            for r in range(-1,N+3)}


def spectral_modes():
    f = {(r,p,w):zeros(L) for r in MODES for p,w in product((0,1),repeat=2)}
    for j in SOURCES:
        mu = BOX[j]
        h = theta_entry(mu)
        for r in MODES:
            for w in (0,1):
                f[r,0,w][j,j] = h[r][w]
        for dest, weight, logS, ratios in paths(mu):
            i = BOX.index(dest)
            G = theta_entry(dest, weight, logS, ratios)
            # Left normalization contributes G_0 H(v;V_mu) - G(v).
            for r in MODES:
                f[r,1,0][i,j] += G[0][0]*h[r][0] - G[r][0]
                f[r,1,1][i,j] += G[0][0]*h[r][1] + G[0][1]*h[r][0] - G[r][1]
    return f


def rank_two(direct, M):
    """Check the two first-order spherical formulas using A, B, C, D."""
    # P=A²/B-2 acts by multiplication by x₁/x₂+x₂/x₁. Build its
    # Macdonald matrix from symmetric monomials; one extra row suffices.
    P = zeros(L)
    for j in SOURCES:
        for a,b in set(permutations(BOX[j])):
            for d in (-1,1):
                dest = (a+d,b-d)
                if dest[0] >= dest[1]:
                    P[BOX.index(dest),j] += 1
    P = M.inv()*P*M
    C = direct[1,0,0]
    D = direct[2,0,0]
    first = ((t-1)*(1+Q**2/t)*P*C + Q*(1/t-t)*C*P)/(Q**2-1)
    assert first[:,SOURCES] == direct[1,1,0][:,SOURCES]
    assert -C*(C**2*D.inv()-2*eye(L)) == direct[1,0,1]


def run(n,q,c):
    global N,Q,t,BOX,L,SOURCES,PAIRS,TARGETS,ALT,MODES
    N,Q,t = n,Integer(q),Integer(c)
    BOX = signature_box(2)
    L = len(BOX)
    SOURCES = [BOX.index(mu) for mu in signature_box(1)]
    PAIRS = list(combinations(range(N),2))
    MODES = range(-1,N+2)
    rho = tuple(range(N-1,-1,-1))
    TARGETS = [tuple(x+y for x,y in zip(mu,rho)) for mu in BOX]
    ALT = [(d,(-1)**sum(d[i]<d[j] for i,j in PAIRS)) for d in permutations(rho)]
    direct, M = macdonald_frame(direct_modes())
    predicted = spectral_modes()
    columns = list(SOURCES)
    for p in (0,1):
        D = direct[N,0,0]
        assert D == (t**(N*(N-1)//2)*Q**N)*eye(L)
        assert direct[-1,p,0] == direct[N+1,p,0] == zeros(L)
        assert direct[-1,p,1] == D.inv()*direct[N-1,p,0]
        assert direct[N+1,p,1] == D*direct[1,p,0]
    if N == 2:
        rank_two(direct, M)
    for key in direct:
        m = direct[key][:,columns]
        d = m-predicted[key][:,columns]
        assert d == zeros(*m.shape), (key, d)
    print(f'N={N}, Q={Q}, t={t}. Sources {len(SOURCES)}, targets {L}, signed modes -1 through {N+1}.')
    for p,w in ((0,0),(1,0),(0,1),(1,1)):
        total = len(MODES)*L*len(SOURCES)
        nz = sum(x!=0 for r in MODES for row in direct[r,p,w][:,columns].tolist() for x in row)
        print(f'  p^{p} omega^{w}: {total} entries, {nz} nonzero, exact agreement.')
    assert direct[1,1,1][:,columns] != zeros(L,len(columns))
    print('  Mixed first mode on diagonal at',BOX[columns[-1]],'=',direct[1,1,1][columns[-1],columns[-1]])


if __name__=='__main__':
    if not __debug__:
        raise SystemExit('Enable Python assertions.')
    for n in (2,3):
        for q,c in ((3,2),(2,5)):
            run(n,q,c)
    print("Signed-mode recurrences and the two rank-two generator formulas passed.")
