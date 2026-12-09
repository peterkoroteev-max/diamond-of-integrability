"""Check the first variation at t=1 of Shiraishi's fixed-point weights.

Evaluate the original finite-kappa products in the ring h^2=0, t=1+h.
Compare every colored tuple through fixed total degree with the rectangle
formula, and check its stationary particle equation by explicit subset sums.
Run with python3 -B ancillary/calculations/check_ers_laumon_linearized.py.
"""
from collections import Counter
from fractions import Fraction as F
from itertools import combinations
from math import prod
from check_ers_shiraishi_wave import factors
from check_ers_wilson_full_line import colors


def fixed_point(shapes, s, q, kappa):
    n = len(s)
    size = sum(sum(lam) for lam in shapes)
    c = q ** (-size)
    h = size * c
    for i, lam in enumerate(shapes):
        for j, mu in enumerate(shapes):
            for v, d in factors(lam, mu, j-i, n, q):
                v *= kappa**d * s[j]/s[i]
                a, b = (1-q*v)/(1-v), q*v/(1-v)
                h, c = h*a+c*b, c*a
    return c, h


def bulk_residue(shapes,s,q):
    """Extract [t-1](q2-1)^-1 from the unprojected ADHM tangent character."""
    q1=1/q
    boxes=[(s[i]*q1**c,r) for i,lam in enumerate(shapes)
           for r,length in enumerate(lam) for c in range(length)]
    if not boxes:
        return F(0)
    T=Counter()
    for a,r in boxes:
        for b in s:
            T[b/a,-r]+=1
            T[q1*a/b,r+1]+=1
        for b,h in boxes:
            v, d=a/b,r-h
            T[v,d]-=1
            T[q1*v,d]+=1
            T[v,d+1]+=1
            T[q1*v,d+1]-=1
    assert all(m>=0 for m in T.values())
    pivots=T.get((q1,0),0)
    assert pivots>=1
    if pivots>1:
        return F(0)
    assert T.get((1,0),0)==0
    power,value=0,q1**(-len(s)*len(boxes))
    for (v,h),m in T.items():
        if not m:
            continue
        if (v,h)==(q1,0):
            # The only linear term comes from y-u with u=q1*t.
            a=-q1
        elif v==q1:
            power+=m
            a=v*h
        else:
            a=v-q1
        if v==1:
            power-=m
            b=h
        else:
            b=v-1
        value*=(a/b)**m
    assert power>=-1
    return value if power==-1 else F(0)


def test(s, q, kappa, degree):
    n = len(s)
    checked = 0
    for size in range(degree+1):
        for shapes in colors(n,size):
            c,h = fixed_point(shapes,s,q,kappa)
            assert c == int(size == 0)
            nonempty = [(i,lam) for i,lam in enumerate(shapes) if lam]
            if len(nonempty) != 1 or len(set(nonempty[0][1])) != 1:
                assert h == 0 and bulk_residue(shapes,s,q)==0
                continue
            a, lam = nonempty[0]
            L, M = len(lam),lam[0]
            # At bulk degree LM the matching balanced Laumon rectangle has
            # height n*L. Its linear residue in q2-1 is 1/L.
            assert bulk_residue(shapes,s,q)==F(1,L)
            b = (a+L)%n
            B = (s[a]/s[b])*kappa**(-L)*q**(-M*int(a!=b))
            assert h == (1-q**M*B)/((q**M-1)*(1-B))
            if b==a:
                continue
            rect = (s[b]-s[a])/((q**M-1)*(s[b]-q**(-M)*s[a]))
            for r in range(1,n+1):
                residual = 0
                for I in combinations(range(n),r):
                    other = prod(s[i] for i in I)
                    shiftweight = q**(M*(int(b in I)-int(a in I)))
                    sign = int(a in I)-int(b in I)
                    residual += other*((shiftweight-1)*rect+sign)
                assert residual == 0
            checked += 1
    print(f"N={n}, all diagram tuples through total degree {degree}; "
          f"{checked} unbalanced rectangles checked.")


if __name__ == "__main__":
    for n in (2,3,4):
        test(tuple(map(F,(11,13,17,19)[:n])),F(2,3),F(5,7),8)
