"""Check the character cancellation and bare-lattice orders before applying Euler factors.

Monomials are Q^a v^b, with u=1/(Qv). Only the standard library is needed.
"""
from collections import Counter
from functools import lru_cache
from argparse import ArgumentParser


@lru_cache(None)
def parts(n, bound=None):
    if not n:
        return ((),)
    return tuple((i,) + p for i in range(1, min(n, n if bound is None else bound) + 1)
                 for p in parts(n-i, i))


def shifted(c, a, b):
    return Counter({(i+a, j+b): m for (i,j), m in c.items()})


def diff(c, d):
    c = c.copy()
    c.subtract(d)
    return Counter({x:y for x,y in c.items() if y})


@lru_cache(None)
def shape(lam, first):
    # 1-(1-first)(1-v) times the box sum, with first either Q or u.
    a,b = first
    c = Counter({(0,0):1})
    for i, length in enumerate(lam):
        for j in range(length):
            x,y = i*a,i*b+j
            c[x,y] -= 1
            c[x+a,y+b] += 1
            c[x,y+1] += 1
            c[x+a,y+b+1] -= 1
    return c


def combined(lam, mu, j):
    c = shifted(shape(lam,(-1,-1)), -j,-j)
    d = shifted(shape(mu,(1,0)), 1-j,0)
    return diff(diff(c,shifted(c,1,0)),diff(shifted(d,-1,-1),d))


def partner(lam, mu, j):
    l = j-1
    x, y = lam[0] if lam else 0, mu[0] if mu else 0
    if y+l >= x:
        return (((y+l,) if y+l else ()) + lam, mu[1:], j-1)
    return (lam[1:], ((x-l-1,) if x-l-1 else ()) + mu, j+1)


def degree(lam,mu,j):
    return sum(lam)+sum(mu)+j*(j-1)//2


def check(cutoff):
    triples = walls = 0
    for m in range(cutoff+1):
        for mu in parts(m):
            c = shape(mu,(1,0))
            fold = diff(shifted(c,-1,-1), c)
            bare = Counter({a:x for (a,b),x in fold.items() if b==0})
            h, h2 = len(mu), sum(i>=2 for i in mu)
            expected = Counter()
            expected[h] -= 1
            expected[h-1] -= 1
            expected[h2-1] += 1
            assert diff(bare, expected) == {}
            walls += 1
            for j in range(-cutoff-1,cutoff+2):
                budget = cutoff - degree((),mu,j)
                for size in range(budget+1):
                    for lam in parts(size):
                        mirror = partner(lam,mu,j)
                        assert partner(*mirror)==(lam,mu,j)
                        assert degree(*mirror)==degree(lam,mu,j)
                        assert abs(j-mirror[2])==1
                        assert combined(*mirror)==combined(lam,mu,j)
                        triples += 1
    print(f"All {triples} signed triples and {walls} column boundary characters agree through degree {cutoff}.")


if __name__ == "__main__":
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--degree", type=int, default=8)
    check(parser.parse_args().degree)
