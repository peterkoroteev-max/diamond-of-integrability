"""Ordinary eRS on the one-of-each-color sector, N=3. Pure Python."""
from cmath import exp, sin, cos
from math import pi, prod
from itertools import permutations, combinations
import json

z=(0.11+0.03j,0.44-0.08j,0.72+0.04j)
t=(0.36+0.05j,0.62-0.02j,0.83+0.08j)
eta=0.043+0.004j
tau=0.26+0.92j
moments=(0.77,1.12,1.51)
perms=list(permutations(range(3)))
n=len(perms)
identity=[[int(i==j) for j in range(n)] for i in range(n)]


def theta(x, derivative=False):
    return sum(2*(-1)**k*exp(pi*1j*tau*(k+0.5)**2)*
               ((2*k+1)*pi*cos((2*k+1)*pi*x) if derivative else sin((2*k+1)*pi*x))
               for k in range(9))


def phi(x,v):
    return theta(0,True)*theta(x+v)/(theta(x)*theta(v))


def matmul(a,b):
    return [[sum(a[i][k]*b[k][j] for k in range(n)) for j in range(n)] for i in range(n)]


def relative_error(a,b):
    return max(abs(x-y) for r,s in zip(a,b) for x,y in zip(r,s))/max(
        1,max(abs(x) for r in a+b for x in r))


def inverse_crossing(i,j):
    out=[[0j]*n for _ in perms]
    dz=z[i]-z[j]; den=phi(dz,eta)
    for row, perm in enumerate(perms):
        u=t[perm[i]]-t[perm[j]]
        swapped=list(perm); swapped[i],swapped[j]=swapped[j],swapped[i]
        out[row][row]=phi(u,eta)/den
        out[row][perms.index(tuple(swapped))]=-phi(u,-dz)/den
    return out


def site(i):
    out=identity
    for j in range(i+1,3):
        out=matmul(out,inverse_crossing(i,j))
    twist=[[int(a==b)*moments[perm[i]] for b in range(n)] for a,perm in enumerate(perms)]
    out=matmul(out,twist)
    for j in range(i):
        out=matmul(out,inverse_crossing(i,j))
    return out


def weight(x,subset):
    return prod(theta(x[i]-x[j]+eta)/theta(x[i]-x[j])
                for i in subset for j in range(3) if j not in subset)


sites=[site(i) for i in range(3)]
errors={}
for i,j in combinations(range(3),2):
    errors[f'commutator_{i}{j}']=relative_error(matmul(sites[i],sites[j]),matmul(sites[j],sites[i]))
for k in (1,2,3):
    total=[[0j]*n for _ in perms]; level=0j
    for subset in combinations(range(3),k):
        m=identity
        for i in subset:
            m=matmul(m,sites[i])
        w=weight(z,subset)
        for i in range(n):
            for j in range(n):
                total[i][j]+=w*m[i][j]
        level+=weight(t,subset)*prod(moments[i] for i in subset)
    errors[f'scalar_level_{k}']=relative_error(total,[[v*level for v in row] for row in identity])
tol=1e-11
assert max(errors.values())<tol, errors
print(json.dumps({'N':3,'dimension':n,'tolerance':tol,'scaled_residuals':errors}, indent=2))
