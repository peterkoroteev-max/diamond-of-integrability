"""Finite DELL PBW checks. Run with Python 3 + SymPy and assertions enabled.

The first test is polynomial over QQ[t,A_1,...,A_N] with cleared scalar
denominators. The second test uses the entire Q=-1 orbit of the labels
(2,3) or (2,3,5), keeping the first position variation at omega=0.
This finite test uses only formulas regular at Q=-1, not genericity there.
"""
from itertools import combinations, permutations, product
from math import prod, factorial
from sympy import QQ, Matrix, Rational, eye, zeros, diag
from sympy.polys.matrices import DomainMatrix as DM


def symbolic(n):
    R = QQ.poly_ring('t', *('A%d' % (i+1) for i in range(n)))
    t,*a = R.gens
    m = factorial(n)
    one = DM.eye((m,m),R).to_dense()
    z = one*0
    # Coordinates 1,v for two letters, 1,u,v,uv,v^2,uv^2 for three.
    # Multiplication by the last letter v uses its monic spectral polynomial.
    if n==2:
        V = DM.from_list([[0,-a[1]], [1,a[0]]],R)
        M = [a[0]*one-V,V]
    else:
        x1,x2,x3 = a
        V = DM.from_list([[0,0,0,0,x3,0], [0,0,0,0,0,x3],
                          [1,0,0,0,-x2,0], [0,1,0,0,0,-x2],
                          [0,0,1,0,x1,0], [0,0,0,1,0,x1]],R)
        # u^2=(A_1-v)u-A_2+A_1 v-v^2.
        c = x1*one-V
        h = V*c-x2*one
        r = h[:,:1]+c[:,1:2]
        U = one[:,1:2].hstack(r,one[:,3:4],V*r,one[:,5:6],V*V*r)
        M = [c-U,U,V]
    def elementary(k):
        ans=z
        for items in combinations(M,k):
            ans+=prod(items,start=one)
        return ans
    for i in range(n):
        assert elementary(i+1)==a[i]*one
    # b is the Hecke-stable basis, scaled by one common S.
    S = sum(t**i for i in range(n)) if n==3 else R.one
    cols = [S*one]
    if n==3:
        cols += [S*M[j]-t**(2-j)*a[0]*one for j in [0,1]]
        cols += [S*M[2]*M[1-j]-t**j*a[1]*one for j in [0,1]]
    cols += [S*prod((u-t*v for u,v in combinations(M,2)), start=one)]
    T = cols[0][:,:1].hstack(*(c[:,:1] for c in cols[1:]))
    Ti,den = T.inv_den()
    assert Ti*T==T*Ti==den*one
    assert all(sum(e[1:])==0 for e in den.to_dict())
    # All M_i and d_i in the b basis below have denominator den in QQ[t].
    B = [Ti*u*T for u in M]
    assert sum(B,z)==(den*a[0])*one
    assert all(u*v==v*u for u,v in combinations(B,2))
    # Divided differences on ordinary monomials before changing bases.
    exps = [(0,0),(0,1)] if n==2 else [(0,i,j) for j in range(3) for i in range(2)]
    ds=[]; ls=[]
    for i in range(n-1):
        def column(ex):
            p,q=ex[i:i+2]
            sign=1 if p>=q else -1
            # (u^p v^q-u^q v^p)/(u-v)
            s=z
            for k in range(abs(p-q)):
                powers=list(ex)
                powers[i]=min(p,q)+k
                powers[i+1]=max(p,q)-1-k
                s+=sign*prod((M[j]**d for j,d in enumerate(powers)),start=one)
            return s[:,:1]
        cs=[column(ex) for ex in exps]
        additive=cs[0].hstack(*cs[1:])
        d=Ti*(-M[i+1])*additive*T
        L=Ti*(t*one-(M[i]-t*M[i+1])*additive)*T
        assert all(sum(e[1:])==0 for row in L.to_list() for v in row for e in v.to_dict())
        u,v=B[i:i+2]
        assert d*d==den*d
        assert (u-t*v)*d==v*(L-(t*den)*one)
        assert d*u==v*d-den*v and d*v==u*d+den*v
        assert L*v*L==(t*den**2)*u
        assert ((L-(t*den)*one)*(L+den*one)).is_zero_matrix
        for j in set(range(n))-{i,i+1}:
            assert L*B[j]==B[j]*L and d*B[j]==B[j]*d
        ds.append(d); ls.append(L)
    if n==3:
        for u,v in (ds,ls):
            assert u*v*u==v*u*v
    print('N=%d. Symbolic A,t: basis substitution, d^sharp, idempotence, Leibniz, Hecke and Bernstein passed.' % n)


    return B,ds,den


def orbit(n, data):
    """Use the entire orbit, with ordinary finite matrices and first derivatives."""
    B,ds,den=data
    m=factorial(n)
    q,t=Rational(-1),Rational(7)
    reps=[tuple(a*b for a,b in zip(s,[2,3,5])) for s in product([-1,1],repeat=n)]
    k=len(reps)
    pts=[z for row in reps for z in permutations(row)]
    M=k*m
    def tab(fun):
        return Matrix(M,M,lambda i,j: int(fun(pts[i])==pts[j]))
    def mult(fun):
        return diag(*(fun(z) for z in pts))
    Pi=tab(lambda z:(q*z[-1],)+z[:-1])
    y=[mult(lambda z:z[i]) for i in range(n)]
    d=[]; L=[]
    for i in range(n-1):
        swap=tab(lambda z:z[:i]+(z[i+1],z[i])+z[i+2:])
        r=y[i]*y[i+1].inv()
        d.append((eye(M)-r).inv()*(eye(M)-swap))
        L.append(t*eye(M)+(r-t*eye(M))*d[-1])
    def basis(z):
        if n==2: return [1,z[0]-t*z[1]]
        S=1+t+t**2
        a=sum(u*v for u,v in combinations(z,2))
        return ([1]+[z[i]-t**(2-i)*sum(z)/S for i in [0,1]]+
                [prod(z[j] for j in range(n) if i!=j)-t**i*a/S for i in [0,1]]+
                [prod(u-t*v for u,v in combinations(z,2))])
    V=diag(*(Matrix([basis(z) for z in permutations(rep)]) for rep in reps))
    Vi=V.inv()
    # Independent first variation on the symmetric column.
    E,F=zeros(k),zeros(k)
    for j,row in enumerate(reps):
        for i,u in enumerate(row):
            c=reps.index(row[:i]+(-u,)+row[i+1:])
            E[j,c]=t**(1-n)*prod((u-t*v)/(u-v) for v in row if v!=u)
            F[j,c]=prod((t*u-v)/(u-v) for v in row if v!=u)
    def derivative(D,E,F):
        return ((1-t)*F*(D*E-E*D)/(q-1)+(1-1/t)*E*(D*F-F*D)/(1/q-1)
                -(2-t-1/t)*D)
    base=[diag(*(sum(prod(s) for s in combinations(row,r)) for row in reps))
          for r in range(1,n+1)]
    delta=[derivative(base[0],E,F)]
    if n==3:
        half=base[-1]/t**(n-1)
        delta.append(half*derivative(half.inv()*base[-2],F,E))
    delta.append(zeros(k))
    # Upper right block = first derivative. Each A acts on two copies.
    A=[a.row_join(b).col_join(zeros(k).row_join(a)) for a,b in zip(base,delta)]
    assert all(a*b==b*a for a,b in combinations(A,2))
    mon={}
    def subst(poly):
        ans=zeros(2*k)
        coeff={}
        for (power,*exp),value in poly.to_dict().items():
            key=tuple(exp)
            coeff[key]=coeff.get(key,0)+t**power*Rational(value)
        for exp,c in coeff.items():
            if exp not in mon:
                mon[exp]=prod([a**d for a,d in zip(A,exp) if d],start=eye(2*k))
            ans+=c*mon[exp]
        return ans
    scalar=subst(den)[0,0]
    assert scalar!=0
    def variation(table, expected):
        a,b=zeros(M),zeros(M)
        for i,row in enumerate(table.to_list()):
            for j,entry in enumerate(row):
                f=subst(entry)/scalar
                for r,s in product(range(k), repeat=2):
                    a[m*r+i,m*s+j]=f[r,s]
                    b[m*r+i,m*s+j]=f[r,s+k]
        assert V*a*Vi==expected
        return V*b*Vi
    W=[variation(a,b) for a,b in zip(B,y)]
    D=[variation(a,b) for a,b in zip(ds,d)]
    assert all(b!=zeros(M) for b in D)
    for i in range(n-1):
        # Differentiate the alternative Hecke formula, testing D independently.
        assert ((y[i]-t*y[i+1])*D[i]+(W[i]-t*W[i+1])*d[i]
                ==W[i+1]*(L[i]-t*eye(M)))
        assert L[i]*W[i+1]*L[i]==t*W[i]
        assert Pi*y[i+1]==y[i]*Pi
        # New rotation relation and its overlap with the finite Leibniz rule.
        # Difference between normal orderings of d_i^sharp Pi Y_{i+1}.
        correction=Pi*W[i+1]-W[i]*Pi
        lhs=D[i]*Pi*y[i+1]+d[i]*Pi*W[i+1]
        plain=(W[i+1]*(d[i]-eye(M))+y[i+1]*D[i])*Pi
        assert lhs==plain+d[i]*correction and lhs!=plain
    print('N=%d. Q=-1, t=7: %d ordered labels, first position correction,'%(n,M),
          'd^sharp, Bernstein and nonzero mixed rotation overlap passed.')


if __name__=='__main__':
    for n in [2,3]:
        orbit(n,symbolic(n))
