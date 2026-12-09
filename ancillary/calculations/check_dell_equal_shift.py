"""Verify the equal-coupling DELL conjugation mode by mode. Exact bivariate truncation."""
from fractions import Fraction as F
from itertools import combinations, permutations, product
from math import prod
from functools import lru_cache
import json
from verify_one_row import theta, one, zero, plus, times, scale, inv, weight, L

Q = F(2, 3)


@lru_cache(None)
def vandermonde(x):
    a = one
    for i, j in combinations(range(len(x)), 2):
        a = times(a, scale(theta(x[i]/x[j]), -x[j]))
    return a


def alternant(x, powers):
    n = len(x)
    def term(p):
        cnt = sum(p[i]>p[j] for i,j in combinations(range(n),2))
        return (-1)**cnt * prod(a**powers[b] for a,b in zip(x,p))
    return sum(term(p) for p in permutations(range(n)))


def check(x, powers):
    n = len(x)
    psi = scale(inv(vandermonde(x)), alternant(x, powers))
    modes, eigen = {}, {}
    count = 0
    for m in product(range(-1,3),repeat=n):
        w = sum(map(weight,m))
        if w>L:
            continue
        shift = tuple(a*Q**i for a,i in zip(x,m)); coef=one
        for a,b in combinations(range(n),2):
            coef=times(coef,scale(times(theta(Q**(m[a]-m[b])*x[a]/x[b]), inv(theta(x[a]/x[b]))), Q**m[b]))
        assert times(coef,vandermonde(x))==vandermonde(shift)
        wave=scale(inv(vandermonde(shift)),alternant(shift,powers))
        key=w,sum(m)
        modes[key]=plus(modes.get(key,zero),times(coef,wave))
        eigen[key]=eigen.get(key,F(0))+Q**sum(j*k for j,k in zip(m,powers))
        count+=1
    for key in eigen:
        assert modes[key]==scale(psi,eigen[key])
    assert scale(psi,Q**(sum(powers)-n*(n-1)//2))==scale(inv(vandermonde(tuple(Q*a for a in x))),alternant(tuple(Q*a for a in x),powers))
    return count


if __name__=="__main__":
    sizes=[]
    for n,ell in [(2,(3,0)),(3,(6,3,0)),(4,(5,3,2,-1))]:
        sizes.append(check(tuple(map(F,(2,5,11,17)[:n])),ell))
    print(json.dumps({"ranks":[2,3,4],"term_counts":sizes,"orders_in_p_and_omega":[L,L]}))
