"""Nonsymmetric column reductions at p=0. Run with Python 3 and NumPy.

On a cyclic Q-orbit, every entry is a finite square matrix and entries
in distinct rows of the column determinant commute. The same finite theta
cut is used on both sides, so the test also checks the corresponding
Laurent-polynomial identities. No specialization to symmetric functions.
"""
import os
for name in ('OPENBLAS_NUM_THREADS','VECLIB_MAXIMUM_THREADS','MKL_NUM_THREADS'):
    os.environ[name]='1'
import numpy as np
from itertools import permutations, product, combinations
from functools import lru_cache, reduce

cache=lru_cache(None)
L=4
Q=np.exp(2j*np.pi/L)
t=1.08+.04j
omega=.021+.006j
z=.38+.17j
rad=6
modes=range(-rad,rad+1)

def relative(A,B):
    return np.max(abs(A-B))/max(1,np.max(abs(A)),np.max(abs(B)))

def sign(a):
    return (-1)**sum(i>j for i,j in combinations(a,2))

def check(N):
    axes=(L,)*N
    count=L**N
    orbit=(.85+.11j,1.11-.12j,1.34+.18j)[:N]
    base=tuple(range(N-1,-1,-1))
    x=np.array(orbit)[:,None]*Q**np.arange(L)
    I=np.eye(count,dtype=complex)
    T={n:np.roll(np.eye(L),-n,axis=0) for n in modes}
    print('N =',N,'dimension',count)
    @cache
    def c(i,k,s=0):
        # c_k(i; z t^s) as a matrix on the single i-th orbit.
        u=z*t**(k+s)
        theta=sum((-u)**n*omega**(n*(n-1)//2)*T[n] for n in modes)
        return (x[i]**k)[:,None]*theta

    def full(i,k):
        return reduce(np.kron,[c(i,k) if i==j else np.eye(L) for j in range(N)])

    @cache
    def det(cols,s=0):
        # Direct determinant by row permutations using commuting tensor factors.
        if len(set(cols))<N:
            return np.zeros_like(I)
        return sum(sign(pi)*reduce(np.kron,[c(i,cols[pi[i]],s) for i in range(N)])
                   for pi in permutations(range(N)))

    @cache
    def B(r,s):
        cols=tuple(k for k in range(N,-1,-1) if k!=N-r)
        return np.linalg.solve(det(base,s),det(cols,s))

    @cache
    def Binv(s):
        return np.linalg.inv(B(N,s))

    def reduce_last(k,entry,reverse=False,unshifted=False):
        # entry is the last column with any fixed prefix. Preserve the
        # order of the right multipliers, including the terminal inverse.
        mul=(lambda a,b:b@a) if reverse else (lambda a,b:a@b)
        if k>=N:
            s=0 if unshifted else k-N
            return sum((-1)**(r-1)*mul(entry(k-r),B(r,s)) for r in range(1,N+1))
        assert k<0
        s=0 if unshifted else k
        A=entry(k+N)-sum((-1)**(r-1)*mul(entry(k+N-r),B(r,s)) for r in range(1,N))
        return (-1)**(N-1)*mul(A,Binv(s))

    direct=[0.,0.]
    reverse=[0.,0.]
    wrong_shift=[0.,0.]
    for i in range(N):
        row=lambda j:full(i,j)
        for k in (-2,-1,N,N+1,N+2):
            j=int(k<0)
            direct[j]=max(direct[j],relative(row(k),reduce_last(k,row)))
            reverse[j]=max(reverse[j],relative(row(k),reduce_last(k,row,reverse=True)))
            wrong_shift[j]=max(wrong_shift[j],relative(row(k),reduce_last(k,row,unshifted=True)))
    for j,name in enumerate(('positive','negative')):
        print(f'  {name} columns {direct[j]:.4g}, reversed product {reverse[j]:.4g}, unshifted B {wrong_shift[j]:.4g}')
        assert direct[j]<2e-11 and min(reverse[j],wrong_shift[j])>1e-4

    @cache
    def expanded(cols):
        # Return A(z)^{-1} det(cols) by recursive reduction alone.
        if len(set(cols))<N:
            return np.zeros_like(I)
        for i,k in enumerate(cols):
            if k<0 or k>=N:
                prefix=cols[:i]+cols[i+1:]
                return (-1)**(N-1-i)*reduce_last(k,lambda j:expanded(prefix+(j,)))
        return sign(cols)*sign(base)*I

    # Independent raw KS shift sum and its zero mode. Use the same
    # descending Vandermonde in both numerator and denominator.
    labels=np.arange(count).reshape(axes)
    xx=x[np.arange(N)[:,None],np.indices(axes).reshape((N,-1))]
    delta=lambda a:np.prod([a[i]-a[j] for i,j in combinations(range(N),2)],axis=0)
    vand=delta(xx)
    D=np.zeros_like(I)
    D0=np.zeros_like(I)
    Dp=np.zeros_like(I)
    Dp0=np.zeros_like(I)
    def correction(a):
        return N-N*(N-1)//2-np.sum(a,axis=0)*np.sum(1/a,axis=0)
    for n in product(modes,repeat=N):
        w=sum(h*(h-1)//2 for h in n)
        coeff=omega**w*delta((t**np.array(n))[:,None]*xx)/vand
        dest=np.roll(labels,tuple(-k for k in n),axis=tuple(range(N))).ravel()
        D[np.arange(count),dest]+=(-z)**sum(n)*coeff
        cp=coeff*(correction((t**np.array(n))[:,None]*xx)-correction(xx))
        Dp[np.arange(count),dest]+=(-z)**sum(n)*cp
        if sum(n)==0:
            Dp0[np.arange(count),dest]+=cp
            D0[np.arange(count),dest]+=coeff
    H=np.linalg.solve(D0,D)
    # Constant term from a separate discrete Fourier sum with more nodes
    # than the maximal absolute Laurent exponent N*rad.
    size=2*N*rad+1
    def sample(node,powers=base):
        # c_k(i; z t^s) at z=Z by direct evaluation at this Fourier node.
        cols=[]
        for i in range(N):
            cols.append([(x[i]**k)[:,None]*sum((-node*t**k)**n*omega**(n*(n-1)//2)*T[n]
                         for n in modes) for k in powers])
        return sum(sign(pi)*reduce(np.kron,[cols[i][pi[i]] for i in range(N)])
                   for pi in permutations(range(N)))
    A0=sum(sample(z*np.exp(2j*np.pi*m/size)) for m in range(size))/size
    ct_err=relative(A0,vand[:,None]*D0)
    ks_err=relative(H,np.linalg.solve(A0,det(base)))
    print(f'  constant Laurent coefficient {ct_err:.4g}, normalized KS current {ks_err:.4g}')
    assert max(ct_err,ks_err)<2e-11
    # First p derivative from a signed pair factor and the two-sided
    # hook formula. Compute the hook zero mode independently by DFT.
    hook=(N,)+tuple(range(N-2,0,-1))+(-1,)
    hook0=sum(sample(z*np.exp(2j*np.pi*m/size),hook) for m in range(size))/size
    R=B(N-1,-1)@Binv(-1)@B(1,0)-Binv(-1)@B(N,0)
    assert relative(R,np.linalg.solve(det(base),det(hook)))<2e-11
    first=np.linalg.solve(D0,Dp-Dp0@H)
    first_rhs=np.linalg.solve(A0,hook0)@H-H@R
    first_err=relative(first,first_rhs)
    print(f'  first p derivative, normalized current via hook {first_err:.4g}')
    assert first_err<2e-11
    cases=[(3,-1),(4,-2),(-1,3)] if N==2 else [(4,1,-1),(5,3,-2),(-1,4,0),(4,3,2)]
    for cols in cases:
        rhs=expanded(cols)
        a=relative(np.linalg.solve(det(base),det(cols)),rhs)
        b=relative(np.linalg.solve(A0,det(cols)),H@rhs)
        print(f'  columns {cols}, A-normalized {a:.4g}, zero-mode normalized {b:.4g}')
        assert max(a,b)<2e-11

if __name__=='__main__':
    print('Q=i, t=1.08+.04i, omega=.021+.006i, z=.38+.17i, theta exponents -6..6')
    for N in (2,3):
        check(N)
    print('PASS')
