"""Theta dressing for the actual wave; marked transport on a level-four frame.
Run using numpy, scipy and mpmath in this directory.
"""
from itertools import product, permutations
import numpy as np
import mpmath as mp
import check_biextension as cb

mp.mp.dps = 52
I = 2j * mp.pi
tau = mp.mpc('.16', '.92')
k = mp.mpf('.68')
b = k-1
def th(x):
    return mp.jtheta(1,mp.pi*x,mp.exp(I*tau/2))
def t3(x):
    return mp.jtheta(3,mp.pi*x,mp.exp(I*tau/2))
def phi(x,y):
    return th(x+y)/(th(x)*th(y))  # the common derivative cancels
def swap(y,i):
    w=list(y)
    w[i],w[i+1]=w[i+1],w[i]
    return tuple(w)
def trans(y,i,t):
    w=list(y)
    w[i]+=t
    return tuple(w)
def mark(y,z):
    return (mp.fprod(th(z[i]-z[j]+k) for i in range(len(z)) for j in range(i+1,len(z)))
        *mp.fprod(t3(a-c-i*k) for i,(a,c) in enumerate(zip(y,z))))
def exchange(f,y,z,i):
    d=y[i]-y[i+1]
    v=z[i]-z[i+1]
    return (phi(d,v)*f(y)-phi(d,k)*f(swap(y,i)))/phi(v,k)
def theta_level(y,w,a,D):
    return sum(mp.exp(I*(tau*n*n/(2*D)+n*(y-w/D))) for n in range(-24,25) if n%D==a)
def frame(y,z,D):
    grid=np.array([[complex(theta_level(q,z[j]+j*k,a,D)) for q in y] for j in range(len(z)) for a in range(D)])
    return np.array([[np.prod([grid[j*D+sigma[j],rho[j]] for j in range(len(z))])
                      for sigma in permutations(range(len(z)))] for rho in permutations(range(len(y)))])
for N in (2,3):
    y=tuple(mp.mpc(s) for s in ('.108','.289','-.17')[:N])
    z=tuple(mp.mpc(s) for s in ('.129','-.071','.34')[:N])
    errors=[]
    for i in range(N-1):
        for q in [y,trans(y,i,tau),trans(y,i,tau+b),trans(y,i,y[i+1]-y[i]+tau+mp.mpf('1e-20'))]:
            errors.append(abs(exchange(lambda u:mark(u,z),q,z,i)-mark(q,swap(z,i))))
    for i in range(N):
        for j in (-2,0,1):
            q=trans(y,i,j*b)
            lhs=mark(q,trans(z,i,tau))*mp.exp(-I*b*j)
            rhs=mark(q,z)*mark(y,trans(z,i,tau))/mark(y,z)
            errors.append(abs(lhs-rhs))
    M=frame(y,z,4)
    assert max(errors)<mp.mpf('1e-28')
    assert np.linalg.matrix_rank(M)==len(M)
    print('N=%d max normalized crossing/period error %.3g, level 4 rank %d, min singular value %.3g'%(N,max(errors),len(M),np.linalg.svd(M,compute_uv=False)[-1]))
    # All ordering columns and both braid words on the same evaluation sheets.
    sheets=list(permutations(range(N)))
    def propagated(word):
        out=M.copy()
        marks=z
        for i in word:
            R=np.zeros_like(out)
            v=marks[i]-marks[i+1]
            for row,sheet in enumerate(sheets):
                d=y[sheet[i]]-y[sheet[i+1]]
                col=sheets.index(swap(sheet,i))
                R[row,row]=complex(phi(d,v)/phi(v,k))
                R[row,col]=-complex(phi(d,k)/phi(v,k))
            out=R@out
            marks=swap(marks,i)
        return out
    err=np.linalg.norm(propagated([0,0])-M)/np.linalg.norm(M)
    if N==3:
        left,right=propagated([0,1,0]),propagated([1,0,1])
        err=max(err,np.linalg.norm(left-right)/np.linalg.norm(left))
    print('N=%d inverse and braid max relative residual %.3g'%(N,err))
    assert err<1e-11
    # Independent check of the dense-wall limit with the actual integral.
    # Use cb.tau and cb.k for this quadrature, with the same real k.
    oldtau=tau
    tau=I*0+mp.mpc(cb.tau)
    x=np.linspace(1.8,-1.8,N).astype(complex)
    G=cb.grid(20,x)
    v=z[0]-z[1]
    d=tau-b
    u=np.array([complex(d),0.,-.154][:N])
    modes=np.arange(-3,4)
    eta=np.array(np.meshgrid(*([modes]*N),indexing='ij'))
    diff=eta[0]-eta[1]
    pole=(mp.exp(-I*v)-mp.exp(-I*k))/(phi(v,k)*mp.diff(th,0))
    expected=complex(pole)*cb.coefficients(G,u,modes)[diff==1].sum()
    delta=mp.mpc(0,'1e-10')
    u[0]+=complex(delta)
    data=cb.coefficients(G,u,modes)
    obs=0j
    for j in range(-6,7):
        a=d+delta+j*b
        obs+=complex(delta*(phi(a,v)-phi(a,k))/phi(v,k))*data[diff==j].sum()
    rel=abs(obs-expected)/abs(expected)
    assert rel<1e-7 and abs(expected)>1e-15
    print('N=%d dense-wall residue scaled error %.3g for displacement 1e-10'%(N,rel))
    tau=oldtau

# Direct integral of the two-variable theta factors versus the marked orbit sum.
tau = mp.mpc(cb.tau)
for N in (2,3):
    x=np.linspace(1.7,-1.7,N).astype(complex)
    u=np.array([.19,-.084,.27][:N])
    z=np.array([.34,-.19,.10][:N])
    xi=np.array([.13+.025j,-.21-.07j,.21+.02j][:N])
    G=cb.grid(18,x)
    modes=np.arange(-4,5)
    A=cb.coefficients(G,u,modes)
    loc=G[0].copy()
    for j,l in enumerate(G[1]):
        X=0j
        for n in modes:
            for m in modes:
                X+=np.exp(cb.L*(n*n+m*m)/2+cb.i2pi*(cb.b*n*m-xi[j]*n+
                           m*(u[j]-z[j]-j*cb.k))+(u[j]+cb.b*n)*l)
        loc*=X
        factor=[complex(t3(u[j]+b*int(n)-z[j]-j*k))*np.exp(-cb.i2pi*n*xi[j]) for n in modes]
        A=np.tensordot(factor,A,axes=([0],[0]))
    err=abs(loc.sum()-A)/max(1,abs(A))
    print('N=%d marked two-variable theta integral vs shifted quadrature %.3g'%(N,err))
    assert err<1e-12
