"""Three-color Laumon identities at t=Q^{-r} from the raw row intervals.

Test the reflection separately for each choice of all rows of colors other
than i. Sum the corresponding odd theta moment in that same group. Compose
two reflections and color rotation to test both translations on raw cyclic
coefficients. Use --rank 4 for the same simple-root tests in four colors and --r 2 for the next integer coupling.
"""
from argparse import ArgumentParser
from collections import defaultdict
from fractions import Fraction
from functools import cache
from itertools import product
from math import prod

from check_ers_shiraishi_wave import factors


def retained(diagrams, root):
    rank = len(diagrams)
    return tuple(tuple(n for j, n in enumerate(shape) if (i+j) % rank != root)
                 for i, shape in enumerate(diagrams))


def swapped(seq, i):
    seq = list(seq)
    j = (i+1) % len(seq)
    seq[i], seq[j] = seq[j], seq[i]
    return tuple(seq)


@cache
def diagrams_at(degrees, r):
    """Each column height can occur at most r times at this coupling."""
    rank = len(degrees)

    @cache
    def contributions(start, bounds):
        empty = (0,)*rank
        result = [(empty, ())]
        for height in range(1, sum(bounds)+1):
            col = tuple((height+rank-1-(i-start) % rank)//rank for i in range(rank))
            if any(v > lim for v, lim in zip(col, bounds)):
                break
            for deg, shape in result[:]:
                for copies in range(1, r+1):
                    new = tuple(v+copies*w for v, w in zip(deg, col))
                    if any(v > lim for v, lim in zip(new, bounds)):
                        break
                    new_shape = tuple((shape[j] if j < len(shape) else 0)+copies
                                      for j in range(height))
                    result.append((new, new_shape))
        return result

    def rec(start, remaining):
        if start == rank:
            if not any(remaining):
                yield ()
            return
        for d, lam in contributions(start, remaining):
            rest = tuple(v-w for v, w in zip(remaining, d))
            for tail in rec(start+1, rest):
                yield (lam,)+tail

    return list(rec(0, degrees))


def run(rank, r, bound, elliptic):
    if elliptic:
        from mpmath import mp
        mp.dps = 70
        q, kappa, omega = map(mp.mpf, (".763", "1.039", ".019"))
        frames = tuple(map(mp.mpf, ("1.56", ".948", "2.691", "1.127", ".824")[:rank]))

        @cache
        def theta(z):
            return mp.qp(z, omega)*mp.qp(omega/z, omega)

        normalization = q**(-mp.mpf(r+1)/2)
        parameters = [mp.mpf(".461") + h*mp.mpf(".021") for h in range(2*r)]
        tolerance = mp.mpf("1e-54")
    else:
        q, kappa = Fraction(2 if r % 2 else 4), Fraction(3)
        normalization = q**(-(r+1)//2) if r % 2 else Fraction(2)**(-r-1)
        parameters = [Fraction(2*h+3, 19) for h in range(2*r)]
        frames = tuple(map(Fraction, (5, 7, 11, 13, 17)[:rank]))
        theta = lambda x: 1-x
        tolerance = 0

    @cache
    def H(z):
        return normalization*theta(q**(r+1)*z)/theta(z)

    @cache
    def pair(lam, mu, diff, ratio):
        return prod(H(z*kappa**h*ratio) for z,h in factors(lam,mu,diff,rank,q))

    def weight(diagrams, s):
        return prod(pair(diagrams[i],diagrams[j],j-i,s[j]/s[i])
                    for i, j in product(range(rank), repeat=2))

    def check(x, y, scale, name):
        if tolerance:
            assert abs(x-y) <= tolerance*scale, (name, abs(x-y)/scale)
        else:
            assert x == y, name

    def reflection(s, i):
        sn = list(s)
        j = (i+1) % rank
        sn[i], sn[j] = kappa*s[j], s[i]/kappa
        return tuple(sn), (-1)**r*prod(H(s[i]/(q**h*kappa*s[j])) for h in range(1,r+1))

    groups = moments = coeffs = 0
    for root in range(rank):
        adj = (root+1) % rank
        sf, edge = reflection(frames, root)
        for d in product(range(bound+1), repeat=rank):
            if d[root] != 0: continue
            D = d[root-1]+d[adj]
            center = frames[root]*q**(r+D)/(kappa*frames[adj])
            raw, other = defaultdict(dict), defaultdict(dict)
            for n in range(r+D+1):
                deg = d[:root]+(n,)+d[root+1:]
                for diagram in diagrams_at(deg,r):
                    key = retained(diagram, root)
                    raw[key][n] = raw[key].get(n, 0)+weight(diagram, frames)
                    exchanged = swapped(key, root)
                    h = r+D-n
                    other[exchanged][h] = other[exchanged].get(h, 0)+edge*weight(diagram, sf)
            assert raw.keys() == other.keys()
            for key, original in raw.items():
                mirror = other[key]
                assert original.keys() == mirror.keys(), (root, d, key)
                for n, val in original.items():
                    check(val, mirror[n], max(abs(val), abs(mirror[n])), (root, d, n, key, "reflection"))
                    coeffs += 1
                for shift in range(r):
                    terms = []
                    for n, val in original.items():
                        x = q**n
                        even = prod(theta(z*x)*theta(z*center/x) for z in parameters[shift:shift+r-1])
                        terms.append(x*theta(center/x**2)*even*val)
                    check(sum(terms), 0, sum(map(abs, terms)), (root, d, key, shift, "moment"))
                    moments += 1
                groups += 1
    translations = 0
    if rank == 3:
        @cache
        def raw(deg, s):
            return sum(weight(diagram, s) for diagram in diagrams_at(deg,r))

        for d in product(range(bound+1), repeat=3):
            a,b,k = d
            for which, rotated, terms, target in [
                (1, frames[1:]+frames[:1], (1,0), (2*r+2*a-k,r+a+b-k,a)),
                (2, frames[-1:]+frames[:-1], (0,1), (r+a+b-k,2*r+2*b-k,b))
            ]:
                s, fac = rotated, 1
                for root in terms:
                    s, step = reflection(s, root)
                    fac *= step
                lhs = raw(d, frames)
                rhs = fac*raw(target, s) if min(target) >= 0 else 0
                check(lhs, rhs, max(abs(lhs),abs(rhs)), ("translation", which, d))
                translations += 1
    print(f"N={rank}, r={r}, transverse degree <= {bound}, "
          f"{'nonzero omega' if elliptic else 'exact sample at omega=0'}: "
          f"{coeffs} reflected coefficients, {moments} odd identities in "
          f"{groups} retained-row groups, {translations} translated coefficients.", flush=True)


if __name__ == "__main__":
    cli = ArgumentParser(description=__doc__)
    cli.add_argument("--r", type=int, default=1)
    cli.add_argument("--rank", type=int, choices=range(3, 6), default=3)
    cli.add_argument("--rational-degree", type=int, default=3)
    cli.add_argument("--elliptic-degree", type=int, default=2)
    args = cli.parse_args()
    if args.r < 1 or min(args.rational_degree, args.elliptic_degree) < 0:
        cli.error("degrees must be nonnegative and r positive")
    run(args.rank, args.r, args.rational_degree, False)
    run(args.rank, args.r, args.elliptic_degree, True)
