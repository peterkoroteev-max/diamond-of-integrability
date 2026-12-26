"""First-order supports, elementary chambers and four-label coefficients."""
from fractions import Fraction as F
from itertools import permutations,combinations
from math import prod
q,t=F(3),F(2)
def alpha(y,i,a):
    return prod((t*y[i]-r if a else y[i]-t*r)/(y[i]-r)
                for j,r in enumerate(y) if j!=i)
def delta(y): return prod(x-t*z for x,z in combinations(y,2))
def shift(y,h,k):
    return tuple(x*q**(k if i==h else 0) for i,x in enumerate(y))
def lead(y,h,l):
    return t**(1-len(y))*((1-t)*y[h]/q*alpha(y,l,True)*alpha(shift(y,l,1),h,False)
           +(1-1/t)*q*y[l]*alpha(y,h,False)*alpha(shift(y,h,-1),l,True))
def defect(w,h,l):
    u=shift(shift(w,h,-1),l,1)
    assert len(set(w))==len(set(u))==len(u)
    c=lead(w,h,l)
    assert c and delta(w)
    support=[a for a in permutations(range(len(u))) if delta([u[j] for j in a])]
    assert support and all(a[0]!=h for a in support)
    for a in support:
        for j in range(len(u)-1):
            if u[j]==t*u[j+1]:
                assert a.index(j)>a.index(j+1)
    return c*delta(w),len(support)
for y,l in [((q*t**3,t**2,t/q,q**-7),2),
            ((q*t**3,t**2,t*q**-7,q**-8),3),
            ((q*t**2,t,1/q,t**3*q**7),2)]:
    a,m=defect(y,0,l)
    print('Four-label sign test. Nonzero:',bool(a),'eligible orderings:',m)
for n in range(2,11):
    u=tuple(t**j for j in reversed(range(n)))
    y=shift(shift(u,0,1),n-1,-1)
    c=lead(y,0,n-1)*delta(y)/delta(u[::-1])
    assert (c==0)==(n>=4)
    print('Full reversal',n,':',c)
for n in range(2,16):
    choices=[]
    for i,j in permutations(range(n),2):
        heights=[int(k==i)-int(k==j) for k in range(n)]
        if all(a>=b for a,b in zip(heights,heights[1:])):
            choices.append((i,j))
    assert choices==[(0,n-1)]
print('First-order source patterns checked through N=15.')
def comps(n):
    if n==0: yield ()
    for k in range(1,n+1):
        for tail in comps(n-k): yield (k,)+tail
for n in range(2,17):
    a=max(sum(i*j for i,j in zip(v,v[1:])) for v in comps(n))
    assert a==n*n//4
print('Maximum contact counts on all ordered compositions through N=16.')
