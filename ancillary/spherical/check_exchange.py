"""Check both signs of the KS exchange and a failure of bare substitution.

Run python3 -B check_exchange.py with SymPy next to check_boundaries.py.
From the direct KS expansion build Z H(v) U(v)^{-1} modulo (p^2,omega^2)
on signatures of three adjacent total degrees. Compute the first ordered
minor with a lowering strip, without using a full determinant. Verify
the current exchange on every allowed one-step edge out of a sample
weight, as a Laurent identity in -v after clearing the theta denominator.
This is a finite rational check. No infinite-rank input is called.
"""
from itertools import combinations, combinations_with_replacement, permutations
from sympy import Integer, symbols, cancel
from math import prod
import check_boundaries as b


def chamber(total, margin):
    return sorted([p[::-1] for p in combinations_with_replacement(
        range(-margin, b.N+margin+1), b.N) if sum(p) == total])


def frame(total):
    b.BOX = chamber(total, 2)
    b.L = len(b.BOX)
    b.SOURCES = [b.BOX.index(mu) for mu in chamber(total, 1)]
    rho = tuple(range(b.N-1, -1, -1))
    b.TARGETS = [tuple(x+y for x, y in zip(mu, rho)) for mu in b.BOX]
    return b.macdonald_frame(b.direct_modes())[0]


def lower(mu, i):
    target = tuple(m-int(k == i) for k, m in enumerate(mu))
    if tuple(sorted(target, reverse=True)) != target:
        return
    V = b.letters(mu)
    us = [V[j]/V[i] for j in range(b.N) if j != i]
    weight = prod((1-b.t*u)*(1-b.Q*u/b.t)/((1-u)*(1-b.Q*u))
                  for u in [V[j]/V[i] for j in range(i+1,b.N)])
    # reciprocal f(v V_i/(Qt)), argument of the negative strip is v/t
    return target, weight, sum(b.S(u) for u in us), [(V[i]/b.t, V[i]/b.Q)]


def first_minor(mu):
    """M_(1) = bar B_1(v/t) B_1(v) - F(v/t)^(-1) F(v)."""
    for i in range(b.N):
        first = b.strip(mu, (i,), Integer(1))
        if first is None:
            continue
        for j in range(b.N):
            last = lower(first[0], j)
            if last is None:
                continue
            yield last[0], first[1]*last[1], first[2]+last[2], first[3]+last[3]
    ratios = [(b.Q*x/b.t, x) for x in b.letters(mu)]
    ratios += [(b.t*x, b.Q*x) for x in b.letters(mu)]
    yield mu, -1, 0, ratios


def undress(total, needed):
    direct = frame(total)
    output = {}
    for mu in needed:
        j = b.BOX.index(mu)
        assert j in b.SOURCES
        wave = b.theta_entry(mu)
        V = b.letters(mu)
        ct = sum(V)*sum(1/x for x in V)
        data = {}
        for r in b.MODES:
            for p in range(2):
                for w in range(2):
                    data[r,p,w] = direct[r,p,w][:,j].copy()
        # Multiply the direct normalized current on the right by
        # 1+p M_(1) and on the left by 1-p CT(H M_(1)).
        for dest, weight, logS, ratios in first_minor(mu):
            i = b.BOX.index(dest)
            term = b.theta_entry(dest, weight, logS, ratios)
            for r in b.MODES:
                data[r,1,0][i] += term[r][0] - term[0][0]*wave[r][0]
                data[r,1,1][i] += (term[r][1] - term[0][0]*wave[r][1]
                                     - term[0][1]*wave[r][0])
        # CT(T)=1+omega (sum V)(sum 1/V) through degree one.
        # After multiplying by it the surviving column should be diagonal.
        for r in b.MODES:
            for p in range(2):
                data[r,p,1] += ct*data[r,p,0]
                for w in range(2):
                    assert all(value == 0 for k, value in enumerate(data[r,p,w])
                               if k != j or p), (mu, r, p, w)
        output[mu] = {(r,w):data[r,0,w][j] for r in b.MODES for w in range(2)}
    return output


def multiply_theta(wave, x):
    # Theta_omega(-s x) = 1+s x+omega*(s^2 x^2+1/(s x)), s=-v.
    result = {}
    for (r,w), a in wave.items():
        for k,c,h in [(0,1,0),(1,x,0),(-1,1/x,1),(2,x*x,1)]:
            if h+w <= 1:
                key = r+k,w+h
                result[key] = result.get(key,0)+a*c
    return {k:v for k,v in result.items() if v}


def run(n):
    b.N, b.Q, b.t = n, Integer(3), Integer(2)
    b.PAIRS = list(combinations(range(n),2))
    b.MODES = range(-1,n+2)
    b.ALT = [(d,(-1)**sum(d[i]<d[j] for i,j in b.PAIRS))
             for d in permutations(range(n-1,-1,-1))]
    mu = (2,0) if n == 2 else (2,1,0)
    start = undress(sum(mu), [mu])[mu]
    for eps in (1,-1):
        targets = [tuple(m+eps*int(j==i) for j,m in enumerate(mu)) for i in range(n)]
        assert all(tuple(sorted(v,reverse=True)) == v for v in targets)
        finish = undress(sum(mu)+eps, targets)
        for i,nu in enumerate(targets):
            x = b.letters(mu)[i]
            assert multiply_theta(finish[nu],x) == multiply_theta(start,x*b.Q**eps)
        print(f"N={n}, sign {eps:+d}, source {mu}: {n} edges pass including p*omega.")


def obstruction():
    x,Q,t = symbols('x Q t')
    def r(u):
        return ((1-t*u)*(1-Q*u/t)/((1-u)*(1-Q*u))
                *(1-t)*(1-Q/t)*(u+1/(Q*u)))
    mismatch = (Q-1)*((1/Q-x)*r(x)+(x/Q-1)*r(1/x))
    predicted = ((t-Q)*(Q-1)**2*(t-1)*(x+1)/(Q**2*t**2)
                 *(t*(Q+1)*(x+1/x)-Q-t**2))
    assert cancel(mismatch-predicted) == 0 and cancel(predicted) != 0
    print("Symbolic rank-two first-order obstruction agrees and is nonzero.")


if __name__ == '__main__':
    if not __debug__:
        raise RuntimeError("Run without -O to keep checks enabled")
    obstruction()
    for n in (2,3):
        run(n)
