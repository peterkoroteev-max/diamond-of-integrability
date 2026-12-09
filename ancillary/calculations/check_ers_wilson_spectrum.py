"""Check the first elliptic coefficient of ordinary eRS against the bare exterior Wilson insertion.

Run python3 -B ancillary/calculations/check_ers_wilson_spectrum.py from the manuscript.
Only rational arithmetic and the Python standard library are used.
The spectral calculation evaluates the original Macdonald operators on
symmetric Laurent polynomials. It does not use a Pieri or residue formula.
"""
from fractions import Fraction as F
from itertools import combinations, permutations
from math import prod


def elem(xs, r):
    return sum(prod(sub) for sub in combinations(xs, r))


def solve(A, b):
    B = [list(row) + [value] for row, value in zip(A, b)]
    n = len(B)
    for k in range(n):
        j = next(j for j in range(k, n) if B[j][k])
        B[k], B[j] = B[j], B[k]
        d = B[k][k]
        B[k] = [x/d for x in B[k]]
        for i in range(n):
            if i != k and B[i][k]:
                d = B[i][k]
                B[i] = [x-d*y for x,y in zip(B[i], B[k])]
    return [row[-1] for row in B]


def m(x, weight):
    return sum(prod(y**k for y,k in zip(x,a)) for a in set(permutations(weight)))


def action(x, r, f, Q, t, order):
    out = 0
    for I in combinations(range(len(x)),r):
        cross = [x[i]/x[j] for i in I for j in range(len(x)) if j not in I]
        coeff = t**(r*(r-1)//2)*prod((1-t*v)/(1-v) for v in cross)
        if order == 1:
            coeff *= sum((1-t)*v + (1-1/t)/v for v in cross)
        out += coeff*f(tuple(y*Q if i in I else y for i,y in enumerate(x)))
    return out


def weight_rows(total, bound):
    # GL(3) Laurent weights in ascending dominance order, min >= -bound.
    all_weights = [(a,b,total-a-b) for a in range(-bound,total+2*bound+1)
                   for b in range(-bound,a+1) if -bound <= total-a-b <= b]
    return sorted(all_weights)


def points(rank):
    small = [2,3,5,7,11,13,17,19,23,29,31,37]
    return [tuple(map(F,(small[j],small[j+1],small[j+3]))) for j in range(rank+2)]


def e1_trig_basis(Q,t, weights, xs):
    A = [[m(x,w) for w in weights] for x in xs[:len(weights)]]
    columns = []
    for w in weights:
        values = [action(x,1,lambda y:m(y,w),Q,t,0) for x in xs]
        col = solve(A, values[:len(weights)])
        assert all(sum(c*m(x,k) for c,k in zip(col,weights)) == v for x,v in zip(xs,values))
        columns.append(col)
    mac = []
    for j in range(len(weights)):
        assert not any(columns[j][j+1:])
        coeff=[F(0)]*len(weights)
        coeff[j] = F(1)
        for i in reversed(range(j)):
            coeff[i] = sum(columns[k][i]*coeff[k] for k in range(i+1,j+1))/(columns[j][j]-columns[i][i])
        mac.append(coeff)
    return mac


def spectral_slopes(lam,Q,t):
    n=len(lam)
    weights=weight_rows(sum(lam),1)
    xs=points(len(weights))
    mac=e1_trig_basis(Q,t,weights,xs)
    j=weights.index(lam)
    def poly(k,x):
        return sum(c*m(x,w) for c,w in zip(mac[k],weights) if c)
    A=[[poly(k,x) for k in range(len(weights))] for x in xs[:len(weights)]]
    s=tuple(t**(n-1-i)*Q**k for i,k in enumerate(lam))
    slopes=[]
    for r in (1,2,3):
        assert all(action(x,r,lambda y:poly(j,y),Q,t,0)==elem(s,r)*poly(j,x) for x in xs)
        b=[action(x,r,lambda y:poly(j,y),Q,t,1) for x in xs]
        c=solve(A,b[:len(weights)])
        assert all(sum(a*poly(k,x) for k,a in enumerate(c))==v for x,v in zip(xs,b))
        slopes.append(c[j])
    return s,slopes


def virtual_wilson_coefficient(s,Q,t,r):
    # One-box weight in the tangent convention giving the operator parameters Q,t.
    # Universal-sheaf insertion expanded to first order in the second rotation.
    acc=0
    for i,a in enumerate(s):
        others=s[:i]+s[i+1:]
        factor=prod((a/t-b)*(t*a-Q*b)/((a-b)*(a-Q*b)) for b in others)
        insertion=sum((-a/Q)**k*elem(others,r-1-k) for k in range(r))
        acc+=a*factor*insertion
    return (1-t)*(1-Q/t)/Q*acc


if __name__=='__main__':
    Q,t=F(1,2),F(1,3)
    defects={}
    for lam in [(2,0,0),(1,1,0)]:
        s,Es=spectral_slopes(lam,Q,t)
        print('lambda =',lam,'s =',*[str(a) for a in s])
        for r in (1,2):
            W=virtual_wilson_coefficient(s,Q,t,r)
            defect=(Es[r-1]-W)/elem(s,r)
            defects[lam,r]=defect
            print(f'  r = {r}: E1 = {Es[r-1]}, W1 = {W}, relative defect = {defect}')
    assert defects[(2,0,0),1] == defects[(1,1,0),1] == F(2,3)
    assert defects[(2,0,0),2] == F(-89,40)
    assert defects[(1,1,0),2] == F(-104,25)
    assert defects[(2,0,0),2] - defects[(1,1,0),2] == F(387,200)
