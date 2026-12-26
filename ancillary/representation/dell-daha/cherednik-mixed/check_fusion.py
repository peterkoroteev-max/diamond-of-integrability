"""Check the longest checked braid, its exterior specialization and KS extraction.

Only mpmath is needed in addition to Python 3.9+. A word has two permutations.
The spectral labels always switch at a crossing. The position permutation
switches only in the reflected summand. All paths are accumulated separately
by their final position permutation before testing any identity.
"""
from collections import defaultdict
from functools import lru_cache
from itertools import permutations, product
from math import prod
from mpmath import mp

mp.dps = 66
t, Q, kappa = map(mp.mpf, ("1.219", ".787", ".173"))
positions = tuple(map(mp.mpf, (".681", "1.127", "1.803", "2.317", "2.857")))
auxiliary = tuple(map(mp.mpf, (".604", "1.593", "1.156", ".827", "2.249")))


def swap(seq, i):
    return seq[:i] + (seq[i+1], seq[i]) + seq[i+2:]


def discrepancy(actual, expected):
    return max(abs(actual.get(k, 0)-expected.get(k, 0))/(1+abs(expected.get(k, 0)))
               for k in actual.keys() | expected.keys())


def report(name, err):
    print(f"  {name:<62} {mp.nstr(err, 7)}")
    if err >= mp.mpf("1e-50"):
        raise AssertionError((name, err))


def check(p, rank):
    print(f"p={p}, N={rank}")
    x, z = positions[:rank], auxiliary[:rank]
    start = tuple(range(rank))
    w0 = start[::-1]
    pairs = tuple((i, j) for i in start for j in range(i+1, rank))
    word = tuple(i for stop in reversed(start) for i in range(stop))
    mirror = tuple(rank-2-i for i in word)

    @lru_cache(None)
    def theta(u, q=p):
        # (q;q)_infinity cancels from the ratios.
        return mp.qp(u, q)*mp.qp(q/u, q) if q else 1-u

    @lru_cache(None)
    def gate(T, u):
        return theta(T*u)/theta(u), -theta(T)*theta(t*u)/(theta(t)*theta(u))

    def longest(labels, args, order):
        terms = {start: mp.one}
        for i in order:
            T = labels[i]/labels[i+1]
            out = defaultdict(lambda: mp.zero)
            for perm, weight in terms.items():
                if not weight:
                    continue
                u = args[perm[i]]/args[perm[i+1]]
                a, b = gate(T, u)
                out[perm] += weight*a
                out[swap(perm, i)] += weight*b
            terms = out
            labels = swap(labels, i)
        return terms

    def vandermonde(args):
        return prod(args[j]*theta(args[i]/args[j]) for i, j in pairs)

    def sign(perm):
        return (-1)**sum(perm[i] > perm[j] for i, j in pairs)

    # The string specializes the last crossing to a multiple of 1-s_i.
    # Test every permutation, including the scalar on the alternating sum.
    string = tuple(t**i for i in w0)
    fused = longest(string, x, word)
    scalar = prod(theta(t**(j-i))/theta(t)*theta(t*x[i]/x[j])/theta(x[i]/x[j])
                  for i, j in pairs)
    report(f"Fused alternation, all {len(fused)} supports",
           discrepancy(fused, {s: sign(s)*scalar for s in permutations(start)}))
    report("Fused longest element, two reduced words",
           discrepancy(fused, longest(string, x, mirror)))

    # Repeating a bare label kills the longest channel. Repeated physical
    # shifts below do not do this, since the labels include x_i.
    collision = tuple(t**(i//2) for i in start)
    repeated = longest(collision, z, word)
    report("Repeated spectral labels, two words and vanishing w0 channel",
           max(abs(repeated.get(w0, 0)), discrepancy(repeated, longest(collision, z, mirror))))
    base = longest(x, z, word)[w0]
    delta = vandermonde(x)
    shifts = list(product(range(-2, 3) if rank == 3 else range(-1, 2), repeat=rank))
    if rank > 3:
        shifts.extend([(-2, 2, -1, 0, 1)[:rank], (2, 2, 0, -2, -2)[:rank]])
    word_err = extreme_err = mp.zero
    for ns in shifts:
        labels = tuple(a*t**n for a, n in zip(x, ns))
        left = longest(labels, z, word)
        right = longest(labels, z, mirror)
        word_err = max(word_err, discrepancy(left, right))
        got = t**sum(j*ns[j] for j in start)*left[w0]/base
        goal = vandermonde(labels)/delta
        extreme_err = max(extreme_err, abs(got-goal)/(1+abs(goal)))
    report(f"Inhomogeneous longest element, {len(shifts)} pairs of words", word_err)
    report(f"Extremal KS ratios, {len(shifts)} shifts including repeats", extreme_err)

    # Expand W times the product of one-variable currents. Group by the
    # actual Q-shift of each x_j on symmetric input. No determinant formula
    # or sign rule is used to compute the left side.
    @lru_cache(None)
    def section(i, j, n):
        y = x[j]*t**n
        if not p and i:
            return y**i
        return y**i*theta((-1)**(rank+1)*kappa*p**i*y**rank, p**rank)

    def symmetric(args):
        return 1+sum(args)**2+prod(args)

    denom = sum(weight*prod(section(i, perm[i], 0) for i in start)
                for perm, weight in fused.items())
    raw = defaultdict(lambda: mp.zero)
    expected = {}
    modes = range(-1, 2) if rank < 5 else (0, 1)
    X = prod(x)
    for ns in product(modes, repeat=rank):
        for perm, weight in fused.items():
            physical = [0]*rank
            for i, j in enumerate(perm):
                physical[j] = ns[i]
            test = symmetric(tuple(x[j]*Q**ns[i] for i, j in enumerate(perm)))
            raw[tuple(physical)] += weight*test*prod(
                section(i, j, ns[i]) for i, j in enumerate(perm))
        shifted = tuple(x[i]*t**ns[i] for i in start)
        test = symmetric(tuple(x[i]*Q**ns[i] for i in start))
        frame = theta(kappa*X*t**sum(ns))/theta(kappa*X)
        expected[ns] = frame*vandermonde(shifted)/delta*test
    report(f"Fused section product on symmetric input, {len(raw)} supports",
           discrepancy({ns: value/denom for ns, value in raw.items()}, expected))


if __name__ == "__main__":
    for parameter in (mp.mpc(".037", ".004"), mp.mpf(".037"), mp.zero):
        for N in (3, 4, 5):
            check(parameter, N)
