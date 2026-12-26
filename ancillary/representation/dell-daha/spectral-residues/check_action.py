"""Exact polynomial action and finite extractor residues."""
from sympy import symbols, Integer, cancel, prod, expand, Matrix
from itertools import permutations,combinations
for n in [2,3]:
    y=symbols('y1:'+str(n+1))
    Q,t=Integer(3),Integer(2)
    def sub(f,z): return f.xreplace(dict(zip(y,z)))
    def L(i,f):
        a,b=y[i:i+2]
        return cancel(t*f+(a-t*b)*(sub(f,y[:i]+(b,a)+y[i+2:])-f)/(a-b))
    def R(i,f): return cancel((L(i,f)+(1-t)*f)/t)
    def P(f): return sub(f,(y[-1]/Q,)+y[:-1])
    def X(i,f):
        for j in reversed(range(i)): f=L(j,f)
        f=P(f)
        for j in reversed(range(i,n-1)): f=R(j,f)
        return expand(t**(-i)*f)
    def O(f):
        f*=y[0]
        for i in range(n-1): f=R(i,f)
        return f
    def C(i,f):
        for j in reversed(range(i)): f=R(j,f)
        f=O(f)
        for j in reversed(range(i,n-1)): f=L(j,f)
        return expand(t**i*f)
    for f in [Integer(1),y[0]**2+y[1],y[-1]**3*y[0]-y[1]**2]:
        for i in range(n):
            assert cancel(C(i,f)-y[i]*f)==0
            assert cancel(O(X(i,f))-Q**int(i==0)*X((i-1)%n,O(f)))==0
            for j in range(i):
                assert cancel(X(i,X(j,f))-X(j,X(i,f)))==0
        for i in range(n-1):
            assert cancel(L(i,X(i,L(i,f)))-t*X(i+1,f))==0
            assert cancel(L(i,y[i+1]*L(i,f))-t*y[i]*f)==0
    for f in [Integer(1),sum(y)**2,prod(y)]:
        E=0
        for i,u in enumerate(y):
            E+=t**(1-n)*prod((u-t*v)/(u-v) for v in y if v!=u)*f.subs(u,u/Q)
        assert cancel(E-sum(X(i,f) for i in range(n)))==0
    def bs(z):
        if n==2: return [1,z[0]-t*z[1]]
        s=sum(t**i for i in range(n)); e=sum(a*b for a,b in combinations(z,2))
        return [1]+[z[i]-t**(2-i)*sum(z)/s for i in [0,1]]+[
          prod(z[j] for j in range(n) if j!=i)-t**i*e/s for i in [0,1]]+[
          prod(a-t*b for a,b in combinations(z,2))]
    V=Matrix([bs(w) for w in permutations(y)])
    den=prod(u-v for u,v in combinations(y,2))
    W=V.inv(method='DM')
    for h in W: assert cancel(h*den).is_polynomial(*y)
    for i in range(n):
        j=(i+1)%n
        for a,w in enumerate(permutations(y)):
            partner=tuple(y[j] if z==y[i] else y[i] if z==y[j] else z for z in w)
            b=list(permutations(y)).index(partner)
            for c in range(W.rows):
                assert cancel(den*(W[c,a]+W[c,b])).subs(y[i],y[j]).expand()==0
    print('N =',n,'ordered generators, rotation, spherical shifts, inverse and residues passed.')
