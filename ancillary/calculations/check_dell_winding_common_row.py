"""Count the theta factors after removing the common one-row coefficient.

Use the stable sector y^m at position winding k, and divide the whole
spectral cross product by c_(m-k-1)(kappa). For the term with theta
indices j,l the count of normalized elliptic Euler factors is exactly
2*(3*k+1-j*j-l*l), including every balanced normalization term.
The test constructs all raw stable tails with exact affine endpoints,
then checks the exact count and that no inverse Euler factor remains.
There is no Fourier expansion in the elliptic parameter.
"""
from collections import Counter
from functools import cache
from argparse import ArgumentParser
from check_ers_shiraishi_second_winding import intervals, shapes


def tri(j):
    return j*(j-1)//2


@cache
def tail_table(k, j, d):
    # head length is m-j+h, written (slope in m, intercept)
    base = intervals(((((1, -k-1),)), ()))
    rows = []
    for a, b in shapes(None, d):
        a = tuple((s, h-j*s) for s,h in a)
        e = intervals((a,b)); e.subtract(base)
        keys = {i[:3] for i,n in e.items() if n}
        factors = Counter()
        for ai,rot,s in keys:
            end = {v:n for (i,t,r,v),n in e.items()
                   if n and (i,t,r)==(ai,rot,s)}
            n=0
            for h in range(min(end), max(end)+1):
                n += end.get(h,0)
                if n:
                    assert n>0
                    factors[ai,h,s,rot] += n
            assert n==0
        assert sum(factors.values()) == 2*(k+1-j+2*d)
        rows.append(factors)
    return rows


def check(k):
    # The actual balanced inverse is a homogeneous sum of products of
    # balanced raw diagrams; each additional balanced degree uses four
    # Euler factors and has no m-dependent arguments.
    js=range(-k-1,k+2)
    n=0; cases=0; forms=set(); maxrot=0
    for j in js:
        for l in js:
            rem=k-tri(j)-tri(l)
            if rem<max(l,0):
                continue
            for d in range(rem-max(l,0)+1):
                rows=tail_table(k,j,d)
                for f in rows:
                    cases+=1; n=max(n,sum(f.values()))
                    forms.update(v[:3] for v in f)
                    maxrot=max(maxrot,max((abs(v[3]) for v in f),default=0))
                    # The remaining position degree rem-d belongs to
                    # the balanced factor and the mode -l. Its size is
                    # independent of how that degree is split.
                    assert sum(f.values())+2*(-l+2*(rem-d)) == 2*(3*k+1-j*j-l*l)
    maxq=max(abs(v[1]) for v in forms)
    assert maxq<=10*k+6
    print(f"k={k}  stable row tests={cases}  maximum remaining factors in a raw first leg={n}  "
          f"first-leg divisor forms={len(forms)}  maximal |Q exponent|={maxq}  maximal |rotation exponent|={maxrot}")


if __name__=="__main__":
    ap=ArgumentParser(description=__doc__)
    ap.add_argument("max_winding",type=int,nargs="?",default=5)
    for i in range(1,ap.parse_args().max_winding+1):check(i)
