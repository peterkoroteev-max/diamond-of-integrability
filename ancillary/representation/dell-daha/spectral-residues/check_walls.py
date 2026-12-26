"""Exact rank-two and rank-three interpolation and zero-mode checks."""
from itertools import permutations, combinations
from sympy import Matrix, symbols, prod, factor, diff, simplify, Integer as I
Q,t = symbols('Q t')
def basis(y):
    if len(y)==2: return [1,y[0]-t*y[1]]
    s = 1+t+t**2
    e = sum(a*b for a,b in combinations(y,2))
    return [I(1)]+[y[i]-t**(2-i)*sum(y)/s for i in (0,1)]+[
        prod(y[j] for j in range(3) if i!=j)-t**i*e/s for i in (0,1)]+[
        prod(a-t*b for a,b in combinations(y,2))]
def alt(y):
    return prod(a-t*b for a,b in combinations(y,2))
def ab(y,i,plus):
    return prod((t*y[i]-z if plus else y[i]-t*z)/(y[i]-z)
                for j,z in enumerate(y) if j!=i)
def move(y,i,k):
    return tuple(a*Q**(k*(i==j)) for j,a in enumerate(y))
def beam(y,h,l):
    f = ab(y,l,True)*ab(move(y,l,1),h,False)
    g = ab(y,h,False)*ab(move(y,h,-1),l,True)
    assert factor(f-g)==0
    return factor(t**(1-len(y))*((1-t)*y[h]*f/Q+(1-1/t)*y[l]*g*Q))
def b(n):
    return (1-t**n)*(1-t**(n-1))*(Q-t)/(t*(1-Q*t**(n-1)))
def coeff(y):
    return sum(z*(t**(1-len(y))*(
        (1-t)*ab(y,i,True)*ab(move(y,i,1),i,False)+
        (1-1/t)*ab(y,i,False)*ab(move(y,i,-1),i,True))-(2-t-1/t))
        for i,z in enumerate(y))
for n in [2,3]:
    u=tuple(t**i for i in reversed(range(n)))
    assert factor(coeff(u)-b(n))==0
    if n==3:
        # Complement the subset and remove the total shift before commutation.
        E2zero=prod(u)*sum((t**(1-n)*(
            (1-t)*ab(u,i,False)*ab(move(u,i,-1),i,True)+
            (1-1/t)*ab(u,i,True)*ab(move(u,i,1),i,False))-(2-t-1/t))/z
            for i,z in enumerate(u))
        assert factor(E2zero-t*b(n))==0
    # Freeze columns at u. V diag-derivative yields the actual reflection.
    vel=(t**(n-1),)+(0,)*(n-2)+(-1,)
    z=symbols('z')
    pert=tuple(v+z*h*b(n)/(t**(n-1)-1) for v,h in zip(u,vel))
    V=Matrix([basis(row) for row in permutations(u)])
    der=Matrix([basis(pert)]).diff(z).subs(z,0)
    mats=V.inv()
    s1=list(permutations(u)).index((u[1],u[0])+u[2:])
    c=factor((u[0]-u[1])*(der*mats[:,s1])[0])
    want=-(2 if n==2 else 1)*t**(n-1)*b(n)/((1+t)*(t**(n-1)-1))
    assert factor(c-want)==0
    y=move(move(u,0,1),n-1,-1)
    amp=factor(beam(y,0,n-1)*((Matrix([basis(y)])*mats[:,-1])[0]))
    assert factor(amp-beam(y,0,n-1)*alt(y)/alt(u[::-1]))==0
    assert amp.subs({Q:3,t:2})!=0
    print('N =',n,'finite s1 term:',c)
    print('Direct shifted reversal at Q=3, t=2:',amp.subs({Q:3,t:2}))
    if n==3: assert factor((der*mats[:,-1])[0])==0
# Repeated targets. Use full jets in the fiber, including the derivative.
for m in (0,1):
    u=(t,t**m,I(1))
    y=(Q*t,t**m,1/Q)
    bmat=[]; value=[]; jet=[]
    for row in dict.fromkeys(permutations(u)):
        a,c=[j for j,v in enumerate(row) if v==t**m]
        w=list(row); w[a]+=z; w[c]-=z
        r=Matrix([basis(w)])
        bmat += [list(r.subs(z,0)),list(r.diff(z).subs(z,0))]
        value += [int(row==u[::-1]),0]
        jet += [0,int(row==u[::-1])]
    g=Matrix([basis(y)])*Matrix(bmat).inv()
    a0=factor((g*Matrix(value))[0]); a1=factor((g*Matrix(jet))[0])
    assert factor(a0+t*(t**2-Q)*(Q-1)/(Q*(t-1)**2*(1+t+t**2)))==0
    b1=beam(y,0,2)
    assert all(factor(c*b1).subs({t:2,Q:3})!=0 for c in [a0,a1])
    print('Target',u[::-1],'value and derivative amplitudes at Q=3, t=2:',
          *[factor(c*b1).subs({t:2,Q:3}) for c in [a0,a1]])
for n in range(2,10):
    u=tuple(I(2)**i for i in reversed(range(n)))
    assert factor(coeff(u).subs(t,2)-b(n).subs(t,2))==0
print('Zero-translation trace checked for t=2 and symbolic Q through N=9.')
