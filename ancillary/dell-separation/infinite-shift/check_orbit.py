"""Finite sections of the infinite Fourier orbit for the two rows in (1).
The step is irrational. Boundary errors need only decay on interior vectors.
Requires NumPy. Run python3 check_orbit.py.
"""
from itertools import product
import numpy as np
from numpy.linalg import eig, solve

h=1/(4+np.sqrt(2))
Q=np.exp(2j*np.pi*h)
t=np.exp(.38j)
s=.056
p=s**3
omega=.003
P2=1.87*np.exp(.1j); P3=1.08*np.exp(-.24j); P1=1/(P2*P3)
def e(n):
    return n*(n-1)//2
def theta(x):
    return sum((-x)**n*p**e(n) for n in range(-5,7))

def particles(I):
    # Sampling here computes multiplication coefficients, never a cyclic h.
    g=56
    v=np.exp(2j*np.pi*np.arange(g)/g)
    X=s*s*v[:,None]; Y=s*v[None,:]
    pairs=(X/Y,X+0*Y,Y+0*X)
    rat={(k,n):t**(-n/2)*theta(t**n*x)/theta(x)
         for k,x in enumerate(pairs) for n in range(-7,8)}
    args=np.array(list(product(I,I)))
    a,b=args.T
    m=len(a)
    ix=(a[:,None]-a)%g; iy=(b[:,None]-b)%g
    D=[np.zeros((m,m),complex) for _ in range(3)]
    for i,j,k in product(range(-3,5),repeat=3):
        r=i+j+k
        if r not in range(3) or e(i)+e(j)+e(k)>7:
            continue
        W=rat[0,i-j]*rat[1,i-k]*rat[2,j-k]
        coeff=np.fft.fft2(W)/g**2
        weights=(P2*Q**a)**i*(P3*Q**b)**j*(P1*Q**(-a-b))**k
        D[r]+=omega**(e(i)+e(j)+e(k))*coeff[ix,iy]*weights[None,:]
    return [solve(D[0],d) for d in D[1:]],args

def rows(I,i):
    eye=np.eye(len(I))
    radius,mu=[(s*s,t**.5/P2),(s,t**(-.5)/P3)][i]
    B=[]
    for j in range(3):
        b=np.zeros((len(I),len(I)),complex)
        for ell in range(-3,4):
            k=j+3*ell
            T=omega**(ell*j+3*e(ell))*(-mu*t**.5*Q**(-I))**k
            for n in range(-5,7):
                b+=((I[:,None]-I[None,:])==n)*(-radius*t**(-k))**n*p**e(n)*T[None,:]
        B.append(np.kron(eye,b) if i else np.kron(b,eye))
    return B

def match(H):
    # Identify each column by its free character, with its leading entry one.
    mix=.37j
    _,V=eig(H[0]+mix*H[1])
    order=abs(V).argmax(axis=1)
    assert len(set(order))==len(order)
    V=V[:,order]
    assert min(abs(np.diag(V)))>.15
    return V/np.diag(V)

def run(r):
    I=np.arange(-r,r+1)
    H,args=particles(I)
    A,B=rows(I,0),rows(I,1)
    den=A[1]@B[2]-A[2]@B[1]
    K=[solve(den,A[2]@B[0]-A[0]@B[2]),solve(den,A[0]@B[1]-A[1]@B[0])]
    WH,WK=match(H),match(K)
    U=solve(WH.T,WK.T).T
    center=np.abs(args).sum(axis=1)<=1
    U0=U[:,center]
    UH=[U@j[:,center] for j in H]
    nrm=np.linalg.norm
    inter=[nrm(K[j]@U0-UH[j])/nrm(UH[j]) for j in range(2)]
    row=[]
    for R in [A,B]:
        terms=[R[0]@U0,R[1]@UH[0],R[2]@UH[1]]
        row.append(nrm(sum(terms))/sum(map(nrm,terms)))
    print(f'box ±{r}, dim {len(args):3}: ratios {inter[0]:.3e}, {inter[1]:.3e}   rows {row[0]:.3e}, {row[1]:.3e}')
    return max(inter+row)

if __name__=='__main__':
    print('h = 1/(4+sqrt(2)),  t = exp(0.38i), p = 0.056^3, omega = 0.003')
    print('Relative Frobenius errors on the five interior input modes |n|_1 <= 1.')
    err=[run(r) for r in (2,3,4,5,6,7)]
    assert err[-1]<1e-8 and err[-1]<err[0]*1e-4
