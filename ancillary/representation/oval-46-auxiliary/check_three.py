#!/usr/bin/env python3
"""Independent N=3 test of the full auxiliary comparison at omega=0.

Uses only NumPy and SciPy. Start with G^0(0)=I at the particle collision,
compute the regular Taylor initial data by the radial Cherednik recurrence,
then integrate all 6 permutation views of all 6x6 entries along the first
period paths. Separately integrate the KZ frame along the finite detours.
Compare second translations of the trigonometric sector with a separate
6x6 path transport on permutation views. The trigonometric equations do
not depend on the chosen displacement L. The first elliptic correction is also checked by applying the first shift
coefficient independently on six scalar turns and on the six by six
auxiliary spherical average. No Harish-Chandra series are used.
"""
from itertools import permutations,combinations,product
from math import factorial
from functools import lru_cache
import numpy as np
from scipy.integrate import solve_ivp
from scipy.special import bernoulli

k=.234
K=np.exp(1j*np.pi*k)
u=np.array([.19+.09j,-.21-.04j,.37+.015j])
base=np.array([1.14,.22,-.78])
identity=tuple(range(3))
group=list(permutations(identity))
pv=np.array(group)
pairs=list(combinations(identity,2))
M=np.eye(6)
I=np.eye(36)
def exchange(a,b):
    s=list(identity)
    s[a],s[b]=s[b],s[a]
    return tuple(s)
def comp(g,w):
    return tuple(g[j] for j in w)
P={g:M[[group.index(comp(g,w)) for w in group]] for g in group}
# P here permutes basis row indices by left multiplication. For generators
# the inverse is identical, and longer words use explicit matrix products.
p0,p1=[P[exchange(i,i+1)] for i in (0,1)]
swap=np.array([[group.index(comp(w,exchange(a,b))) for w in group] for a,b in pairs])
pref=np.array([P[exchange(a,b)] for a,b in pairs])
perm=np.array([np.argmax(p,axis=1) for p in pref])
partial=np.kron(M,sum(pref))
simultaneous=np.array([np.kron(M[w],p) for w,p in zip(swap,pref)])
radial=k*(partial-sum(simultaneous))
project=sum(simultaneous)
# E_x is the invariant projection for simultaneous permutations.
E=((project@project)+3*project)/18
assert np.linalg.norm(E@E-E)<1.e-12

def compare(name,x,y,eps=3e-9):
    err=np.linalg.norm(x-y)/max(np.linalg.norm(x),np.linalg.norm(y),1e-15)
    print(f'{name:47} {err:.4g}')
    assert err<eps, (name,err)

def integrate(rhs,initial,a=0.,b=1.):
    sol=solve_ivp(rhs,(a,b),initial.astype(complex).ravel(),method='DOP853',
                  atol=3e-14,rtol=2e-12,t_eval=[b])
    assert sol.success,sol.message
    return sol.y[:,-1].reshape(initial.shape)

def gaps(x):
    return np.array([x[:,a]-x[:,b] for a,b in pairs])

def initial(y,V,base=base):
    # Taylor expansion in t for the path t*base. The radial equation
    # contains precisely t*d/(1-exp(-t*d)), so B_1=+1/2.
    diff=gaps(base[pv])
    degree=18
    bern=bernoulli(degree)
    bern[1]=.5
    A=[]
    F=[np.tile(V,(6,1))]
    for r in range(1,degree+1):
        mat=k*bern[r]/factorial(r)*sum(np.repeat(d**r,6)[:,None]*s
                                         for d,s in zip(diff,simultaneous))
        if r==1:
            mat=mat+np.diag(np.repeat(base[pv]@y[::-1],6))
        A.append(mat)
        F.append(np.linalg.solve(r*I+radial,sum(A[m]@F[r-1-m] for m in range(r))))
    t0=.09
    start=sum(t0**j*a for j,a in enumerate(F)).reshape(6,6,6)
    def rhs(t,flat):
        g=flat.reshape(6,6,6)
        return derivative(y,t*base,base,g).ravel()
    return integrate(rhs,start,t0,1.)

def derivative(y,x,dx,g):
    delta=gaps(x[pv])
    d=gaps(dx[pv])
    out=((dx[pv]@y[::-1])[:,None,None]*g).astype(complex)
    for sw,p,z,dz in zip(swap,perm,delta,d):
        out += k*(dz/(-np.expm1(-z)))[:,None,None]*g[sw][:,p]
        out -= k*(dz/z)[:,None,None]*g[:,p]
    return out

def log_connection(x,dx):
    return k*sum((dx[a]-dx[b])/(x[a]-x[b])*p for (a,b),p in zip(pairs,pref))

def kz_turn(i,sign):
    """Clockwise half detour of the gap for a positive crossing."""
    j=i+1
    v=np.zeros(3)
    v[i]=(base[i]-base[j])/2
    v[j]=-v[i]
    def rhs(t,g):
        w=v*np.exp(-sign*1j*np.pi*t)
        return (g.reshape(6,6)@log_connection(base-v+w,-sign*1j*np.pi*w)).ravel()
    return integrate(rhs,M)@(p0,p1)[i]

def shift(y,init,m,start=base,J0=M):
    # All 216 entries of G, and separately the logarithmic gauge J.
    dx=2j*np.pi*np.asarray(m)
    def rhs(t,w):
        x=start+t*dx
        g=w[:216].reshape(6,6,6)
        J=w[216:].reshape(6,6)
        return np.concatenate([derivative(y,x,dx,g).ravel(),(J@log_connection(x,dx)).ravel()])
    result=integrate(rhs,np.concatenate([init.ravel(),J0.ravel()]))
    return result[:216].reshape(6,6,6),result[216:].reshape(6,6)

def sph(stack):
    return (E@stack.reshape(36,6))[:6]

def reflect_checks():
    # Direct qKZ transport in the local Cherednik spectral frame.
    G=initial(u,M)
    coeff=[]
    for i,p in enumerate((p1,p0)):
        d=u[i]-u[i+1]
        v=u.copy()
        v[i],v[i+1]=u[i+1],u[i]
        F=initial(v,(d*p-k*M)/(d-k))
        at=group.index(exchange(1-i,2-i))
        compare('Finite reflection '+str(i+1),p@G[at],(1-k/d)*F[0]+k/d*G[0])
    cyc=np.array([u[1],u[2],u[0]+1])
    F=initial(cyc,p0@p1)
    compare('Affine label shift',F[0],np.exp(base[0])*p0@p1@G[group.index((1,2,0))])
    for w in group:
        # Form V at the reordered tuple recursively along adjacent swaps.
        line=list(identity)
        V=M
        for pos,a in enumerate(w):
            q=line.index(a)
            while q>pos:
                l=q-1
                d=u[line[l]]-u[line[q]]
                V=((d*(p1,p0)[l]-k*M)@V)/(d-k)
                line[l],line[q]=line[q],line[l]
                q-=1
        uw=u[list(w)]
        y=initial(uw,V)[0]
        weight=np.prod([1+k/(uw[i]-uw[j]) for i,j in pairs])/6
        proj=6*np.prod([(uw[i]-u[j])/(u[i]-u[j]+k) for i,j in pairs])
        coeff.append((weight*y,proj*weight*y))
    compare('Spectral and auxiliary spherical averages',sum(c[0] for c in coeff),sph(G))
    compare('Ordered triangular projector',sum(c[1] for c in coeff),G[0])
    return G


def representation():
    basis=list(product(range(1),range(2),range(3)))
    Z=np.exp(2j*np.pi*u[pv])
    def artin(X):
        return np.prod(X[None,:,:]**np.array(basis)[:,None,:],axis=2)
    A=artin(Z)
    D=[(A*Z[:,i])@np.linalg.inv(A) for i in range(3)]
    B=[]
    for i in (0,1):
        a,b=Z[:,i],Z[:,i+1]
        E=artin(Z[:,list(exchange(i,i+1))])
        B.append((A/K+(a/K-K*b)/(a-b)*(E-A))@np.linalg.inv(A))
    return basis,D,B


def view(stack,J):
    # P[w].T implements w on the left in this basis.
    return np.array([J @ P[w].T @ stack[i] for i,w in enumerate(group)])


def view_transport(dx):
    def rhs(t,vec):
        x=base+t*dx
        H=np.diag(dx[pv]@u[::-1])
        for sw,z,dz in zip(swap,gaps(x[pv]),gaps(dx[pv])):
            H+=k*(dz/(-np.expm1(-z)))[:,None]*M[sw]
        return (H @ vec.reshape(6,6)).ravel()
    return integrate(rhs,M)


def second_checks(G,basis,R):
    # Two independent methods for the trigonometric part at each translated
    # endpoint: direct 216-entry integral and gauge-reduced 6x6 transport.
    # Then propagate every first turn to check reconstruction of the mean.
    displacement=-3.61+.37j
    V0=view(G,M)
    compare('View average matches finite projector',V0.mean(axis=0),sph(G))
    for j in range(3):
        dx=displacement*np.eye(3)[j]
        direct,J=shift(u,G,dx/(2j*np.pi))
        V=view(direct,J)
        B=view_transport(dx)
        predicted=np.einsum('ij,jkl->ikl',B,V0)
        compare('Trigonometric L'+str(j+1)+' six-view transport',predicted,V)
        compare('Trigonometric L'+str(j+1)+' complement',
                predicted[0]-predicted.mean(axis=0),J@(direct[0]-sph(direct)))
        fs=[]
        for m in basis:
            g,j0=(G,M) if not any(m) else shift(u,G,m)
            target,j1=shift(u,g,dx/(2j*np.pi),base+2j*np.pi*np.array(m),j0)
            fs.append((j1@sph(target))[0].sum())
        compare('Trigonometric L'+str(j+1)+' mean from continued turns',R(fs),J@sph(direct))


def derivative_check(G):
    # Independent numerical differentiation on a small circle via Taylor
    # integration from the collision, without substituting any eigenvalues.
    F=lambda a: a-(E@a.reshape(36,6)).reshape(6,6,6)
    Y=np.exp(base[pv])
    A=F(G)
    circ=.055*np.exp(2j*np.pi*np.arange(10)/10)
    gradients=np.array([sum(F(initial(u,M,base+t*e))/t for t in circ)/len(circ)
                        for e in np.eye(3)])
    def D(i):
        a=2-i
        result=gradients[pv[:,a],np.arange(6)].copy()
        for q,(l,r) in enumerate(pairs):
            if a not in (l,r):
                continue
            b=l+r-a
            coeff=(int(b<a)-Y[:,a]/(Y[:,a]-Y[:,b]))[:,None,None]
            dist=(base[pv[:,a]]-base[pv[:,b]])[:,None,None]
            result+=k*(A[:,perm[q]]/dist+coeff*A[swap[q]][:,perm[q]])
        return result
    for i in (0,1):
        lhs=sph(D(i)-D(i+1))
        compare('Projected Cherednik derivative '+str(i+1),lhs,(u[i]-u[i+1]-k)*sph(G))

def first_w():
    # [omega] of each link contributes (k-1) times
    # R_r+ R_r- - R_tail- R_r+ - R_tail+ R_r- + R_tail+ R_tail- - 1.
    # The right factor sees the spectral shift from the left one.
    out={}
    def add(v,c):
        key=tuple(v)
        out[key]=out.get(key,0)+c*(k-1)
    def elementary(y,r,sign):
        for i in range(3-r,3):
            delta=np.eye(3,dtype=int)[i]*sign
            value=np.prod([1+sign*k/(y[i]-y[j]) for j in range(3-r,3) if j!=i])
            yield delta,value
    for r in (2,3):
        add((0,0,0),-1)
        for n,s,m,t,factor in ((r,1,r,-1,1),(r-1,-1,r,1,-1),
                               (r-1,1,r,-1,-1),(r-1,1,r-1,-1,1)):
            for shift,a in elementary(u,n,s):
                for more,b in elementary(u+shift,m,t):
                    add(shift+more,factor*a*b)
    assert abs(sum(out.values())) < 1e-13
    return out

def propagate(y0,offset):
    # Follow the spectral affine Weyl action on the initial value V.
    y=y0.copy()
    V=M
    def reflection(i):
        nonlocal y,V
        d=y[i]-y[i+1]
        V=((d*(p1,p0)[i]-k*M)@V)/(d-k)
        y[i],y[i+1]=y[i+1],y[i]
    for i,sign in enumerate(offset):
        if sign==1:
            for l in range(i-1,-1,-1):
                reflection(l)
            y=np.array([y[1],y[2],y[0]+1])
            V=p0@p1@V
            for l in range(1,i-1,-1):
                reflection(l)
        elif sign==-1:
            for l in range(i,2):
                reflection(l)
            y=np.array([y[2]-1,y[0],y[1]])
            V=p1@p0@V
            for l in range(i):
                reflection(l)
    assert np.linalg.norm(y-(y0+offset)) < 1e-13
    return V

def elliptic_check(basis,R):
    # The comparison A has already been fixed at unshifted u. The
    # elliptic coefficient is obtained independently at each shifted u.
    projected=np.zeros((6,6),dtype=complex)
    scalar=np.zeros(6,dtype=complex)
    for offset,coefficient in first_w().items():
        y=u+offset
        G=initial(y,propagate(u,offset))
        projected+=coefficient*sph(G)
        for r,m in enumerate(basis):
            g,J=(G,M) if not any(m) else shift(y,G,m)
            scalar[r]+=coefficient*(J@sph(g))[0].sum()
    print('First elliptic matrix coefficient norm',np.linalg.norm(projected))
    assert np.linalg.norm(projected)>1.e-4
    compare('First elliptic W on full projected matrix',projected,R(scalar))

def main():
    print('Scaled residuals for all N=3 matrix entries')
    G=reflect_checks()
    basis,D,B=representation()
    M0,M1=[kz_turn(i,1) for i in (0,1)]
    compare('KZ inverse detour',M0@kz_turn(0,-1),M)
    compare('KZ braid',M0@M1@M0,M1@M0@M1)
    compare('KZ Hecke relation',M0@M0,M+(1/K-K)*M0)
    def orbit(X,Y):
        return np.array([M,X,Y,X@Y,Y@X,X@Y@X])
    L=orbit(M0,M1)[:,0,:]
    print('L_* smallest singular value',np.linalg.svd(L,compute_uv=False)[-1])
    assert np.linalg.cond(L)<100
    T=orbit(*B)
    @lru_cache(None)
    def kernels(m):
        A,J=(G,M) if m==(0,0,0) else shift(u,G,m)
        H=J@sph(A)
        full=J@A[0]
        return np.stack((H,full-H,full))
    columns=np.array([kernels(m) for m in basis])
    rows=columns[:,0,0,:]
    f=rows @ np.ones(6)
    stack=[]
    for m in basis:
        fm=f
        for n,t in zip(m,D):
            fm=np.linalg.matrix_power(t,n)@fm
        stack.append(fm)
    A=np.linalg.solve(np.array(stack),rows)
    print('Turn comparison condition number',np.linalg.cond(A))
    # Reconstruct the six by six spherical matrix from a single scalar row.
    def R(F):
        return np.linalg.solve(L,np.einsum('wij,j->wi',T,F))@A
    compare('H reconstructed from six identity-row turns',R(f),columns[0,0])
    for j,m in enumerate([M0,M1]):
        compare('KZ and detour compatibility '+str(j+1),R(B[j]@f),m@R(f))
    for j in range(3):
        shifted=np.array([kernels(tuple(np.asarray(m)+np.eye(3,dtype=int)[j])) for m in basis])
        lifted=np.tensordot(D[j],columns,axes=1)
        for p,name in enumerate(['spherical','complement','full']):
            compare('D'+str(j+1)+' '+name,shifted[:,p],lifted[:,p])

    second_checks(G,basis,R)
    derivative_check(G)
    elliptic_check(basis,R)

if __name__=='__main__':
    main()
