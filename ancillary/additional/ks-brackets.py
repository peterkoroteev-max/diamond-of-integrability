#!/usr/bin/env python3
"""Check Poisson brackets for the centered KS current by direct Fourier summation.

Run with Python 3 and mpmath (tested with 1.3.0) using
    python3 ks-brackets.py

The source formula is the determinant current in the manuscript section
"The classical Hamiltonian current", with its common spectral theta
factor removed from each O_k. We set p_a = log P_a. Both derivatives
are taken analytically term by term. The full canonical bracket agrees
on the centered slice with the constrained bracket for these observables
because each coefficient is invariant under simultaneous position shifts.
For the Jacobian check we set dp_N = -sum_{a<N} dp_a. The example is
numerical evidence at two points, independent of the geometric proof.
"""
import itertools as it
import mpmath as m

m.mp.dps = 42
TAU = m.mpc(".13", "1.08")
OMEGA = m.mpc(".016", ".004")
ETA = m.mpc(".071", ".012")
POSITIONS = ["-.31", "-.08", ".12", ".27"]
LOG_MOMENTA = [".21", "-.34", ".08", ".05"]


def centered(values, rank):
    a = list(map(m.mpf, values[:rank]))
    return [x - sum(a) / rank for x in a]


def check(rank, cutoff):
    q, p = centered(POSITIONS, rank), centered(LOG_MOMENTA, rank)
    t = m.exp(m.pi * m.j * TAU)

    def theta(x, derivative=0):
        return m.pi**derivative * m.jtheta(1, m.pi*x, t, derivative=derivative)

    pairs = list(it.combinations(range(rank), 2))
    ratios, logs = {}, {}
    for a, b in pairs:
        u = q[a] - q[b]
        base = theta(u, 1) / theta(u)
        for d in range(-2*cutoff, 2*cutoff+1):
            v = u + ETA*d
            ratios[a, b, d] = theta(v) / theta(u)
            logs[a, b, d] = theta(v, 1) / theta(v) - base
    integers = range(-cutoff, cutoff+1)
    weights = {(a,n): m.exp(p[a]*n)*OMEGA**(n*(n-1)//2)
               for a in range(rank) for n in integers}
    O = [m.mpc(0) for _ in range(rank)]
    Q = [[m.mpc(0) for _ in q] for _ in q]
    P = [[m.mpc(0) for _ in q] for _ in q]
    for n in it.product(integers, repeat=rank):
        k = sum(n)
        if k not in range(rank):
            continue
        v = (m.fprod(weights[a,n[a]] for a in range(rank)) *
             m.fprod(ratios[a,b,n[a]-n[b]] for a,b in pairs))
        O[k] += v
        for a in range(rank):
            P[k][a] += n[a]*v
        for a,b in pairs:
            z = v*logs[a,b,n[a]-n[b]]
            Q[k][a] += z
            Q[k][b] -= z

    def max_bracket():
        return max(abs(sum(Q[i][a]*P[j][a]-Q[j][a]*P[i][a] for a in range(rank)))
                   for i,j in it.combinations(range(1, rank), 2))

    raw = max_bracket()
    for k in range(1, rank):
        for A in (Q, P):
            A[k] = [(s-O[k]/O[0]*u)/O[0] for s,u in zip(A[k], A[0])]
    normalized = max_bracket()
    jac = m.matrix([[P[i][a]-P[i][-1] for a in range(rank-1)] for i in range(1,rank)])
    return normalized, raw, abs(m.det(jac))


if __name__ == "__main__":
    print(" N   K     max |{H_i,H_j}|      max |{O_i,O_j}|     |momentum minor|")
    for rank in (3, 4):
        for cutoff in (2, 3, 4):
            values = check(rank, cutoff)
            print(f"{rank:2d}  {cutoff:2d}  " + " ".join(f"{m.nstr(v, 8):>19}" for v in values))
