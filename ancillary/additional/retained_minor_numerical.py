"""At a fixed regular elliptic example, verify eq. (retained-minor pullback) for user-chosen N.
Run python retained_minor_numerical.py N L, where L truncates both theta indices to [-L,L]."""
import sys
import numpy as np
N=int(sys.argv[1]) if len(sys.argv)>1 else 3
L=int(sys.argv[2]) if len(sys.argv)>2 else 6
r=N-1
tau, tw, eta = 0.07+0.87j,-0.11+0.96j,0.14+0.09j
periods=np.array([[tau,-N*eta],[-eta,tw]])
shifts=np.array([[0.18+0.13j,0.06-0.11j],[-0.21-0.12j,0.17+0.21j],[0.44+0.38j,-0.06-0.09j],[-0.19+0.46j,-0.17+0.32j],[-0.48-0.39j,0.19+0.27j]])
assert 2<=N<=6
shifts=shifts[:r]
def canonical(x):
    b=np.linalg.solve(periods.imag,x.imag)
    a=x.real-periods.real@b
    return a-np.rint(a)+periods@(b-np.rint(b))
IX=np.arange(-L,L+1)
n,m=np.meshgrid(IX,IX,indexing='ij')
n=n.reshape(1,-1); m=m.reshape(1,-1)+(0.5-(1+np.arange(N)[:,None])/N)
X=2j*np.pi*m; Y=2j*np.pi*n
weight=np.exp(1j*np.pi*(tw*n*n+N*tau*m*m-2*N*eta*m*n)+X*(N/2))
pre=weight[None,:,:]*np.exp(X*shifts[:,0,None,None]+Y*shifts[:,1,None,None])
rows=np.array([[k for k in range(N) if k!=i] for i in range(N)])
def evaluate(v):
    A=pre*np.exp(X*v[0]+Y*v[1])
    mat=A.sum(axis=2).T
    md=[(X*A).sum(axis=2).T,(Y*A).sum(axis=2).T]
    matrices=[mat]
    for j in range(r):
        for deriv in md:
            B=mat.copy()
            B[:,j]=deriv[:,j]
            matrices.append(B)
    dets=np.linalg.det(np.array(matrices)[:,rows,:]).T
    f,K=dets[:,0],dets[:,1:]
    D=K.reshape(N,r,2).sum(axis=1)
    return f,D,K,np.linalg.norm(mat,axis=0).prod() if r>1 else 1.0
def search(v):
    for k in range(100):
        f,D,_,scale=evaluate(v)
        if np.linalg.norm(f)/scale<2e-15:
            for _ in range(2):
                f,D,_,scale=evaluate(v)
                v=canonical(v+np.linalg.lstsq(D,-f,rcond=None)[0])
            return canonical(v)
        update=np.linalg.lstsq(D,-f,rcond=None)[0]
        if np.linalg.norm(update)>0.19: update*=0.19/np.linalg.norm(update)
        v=canonical(v+update)
rng=np.random.default_rng(330218)
roots=[]
for iteration in range(1000):
    a,b=rng.uniform(-.5,.5,size=(2,2))
    v=search(a+periods@b)
    if v is not None and all(np.linalg.norm(canonical(v-u))>1e-5 for u in roots):
        roots.append(v)
        if len(roots)>=r: break
assert len(roots)==r
J=np.array([[0,1],[-1,0]])
form=np.zeros((2*r,2*r),complex)
for v in roots:
    f,D,K,scale=evaluate(v)
    B=np.linalg.lstsq(D,-K,rcond=None)[0]
    print("a =",v,"normalized minor residual =",np.linalg.norm(f)/scale,
          "implicit differential residual =",np.linalg.norm(D@B+K)/np.linalg.norm(K))
    form+=B.T@J@B
pred=np.kron((np.eye(r)+np.ones((r,r)))/N,J)
print("rank",N,"theta cutoff",L,"seeds",iteration+1,"distinct roots",len(roots),"max entrywise form error =",np.max(np.abs(form-pred)))
