"""All-rank row asymptotics, finite-scheme and eRS pencil tests (requires NumPy)."""
import cmath
import itertools
from functools import lru_cache
from math import prod
import json
import numpy as np

FREQ = 2j*np.pi
NOME = 0.058 + 0.009j
TAU = .17 + .95j
ETA = .019 + .003j


def data(rank):
    q = np.array([.05+.016j, .31-.047j, -.21+.041j, .43+.072j][:rank])
    p = np.array([.14+.032j, -.23-.063j, .37-.023j, -.39+.095j][:rank])
    return q-q.mean(), p-p.mean()


def multiplicative_theta(x, nome=NOME):
    return sum((-x)**n*nome**(n*(n-1)//2) for n in range(-12, 13))


def theta(z):
    s = np.arange(-10, 11) + .5
    return np.sum(np.exp(FREQ*(TAU*s*s/2+s*(z+.5))))


def rows(q, p, v, powers, eta=ETA, nome=NOME):
    xi, t, momenta = np.exp(FREQ*q), np.exp(FREQ*eta), np.exp(FREQ*p)
    return np.array([[xi[a]**j*multiplicative_theta(t**j*v*momenta[a], nome)
                      for a in range(len(q))] for j in powers])


def normalized_surface(q, p, tau, chart, z0, v, nome=NOME):
    # Direct bilateral n-sum of the characteristic theta coefficients after
    # factoring out the known row scalar and the single column frame.
    rank = len(q)
    h = 1-rank/2
    spec = v*np.exp(-FREQ*ETA*h)
    s = np.arange(-5,6)[:,None]
    n = np.arange(-11,12)[None,:]
    mat = np.empty((rank,rank), dtype=complex)
    for j in range(rank):
        alpha = .5-(j+1)/rank
        d = alpha+s
        for a in range(rank):
            exponent = (tau*(rank*(s*s+2*alpha*s)/2 + chart*s)
                        + s*(z0+rank/2) -rank*d*(q[a]+n*ETA)-h*q[a])
            mat[j,a] = (np.exp(FREQ*exponent) *
                        (-spec*np.exp(FREQ*p[a]))**n *
                        nome**(n*(n-1)//2)).sum()
    return mat


def xi(z, positions):
    rank = len(positions)
    ks = np.arange(-8, 9)
    output=[]
    for j in range(rank):
        freq = (ks+.5-(j+1)/rank)[:,None]
        output.append(np.exp(FREQ*(rank*TAU*freq**2/2+
                         freq*(z-rank*positions[None,:]+rank/2))).sum(axis=0))
    return np.array(output)


def pencil(q, p, z, lam, eta, omega=0):
    rank=len(q)
    center=np.exp(FREQ*p)
    if not omega:
        return xi(z,q) - lam*xi(z-rank*eta,q)*center
    return sum((-lam*center)**n*omega**(n*(n-1)//2)*xi(z-n*rank*eta,q)
               for n in range(-3,5))


@lru_cache(None)
def determinant_terms(size):
    return [(perm, (-1)**sum(perm[i] > perm[j] for i in range(size)
                             for j in range(i+1, size)))
            for perm in itertools.permutations(range(size))]


def small_determinant(matrix):
    # These examples have size at most four and include singular minors.
    # Direct expansion avoids backend-dependent divide-by-zero warnings.
    a = np.asarray(matrix)
    size = a.shape[0]
    assert a.shape == (size, size)
    return sum(sign * prod(a[i, perm[i]] for i in range(size))
               for perm, sign in determinant_terms(size))


def projective_residual(mat):
    rows, cols=mat.shape
    minors = [small_determinant(mat[list(group), :])
              for group in itertools.combinations(range(rows), cols)]
    if not np.all(np.isfinite(minors)):
        raise ArithmeticError("Nonfinite marked minor")
    scale=max(1.,np.linalg.norm(mat,2)**cols)
    return max(abs(np.array(minors)))/scale


def relative(a,b):
    return float(np.max(np.abs(a-b))/max(1.,np.max(np.abs(b))))


def newton(fun, x):
    x=np.array(x, dtype=complex)
    for _ in range(22):
        residual=np.atleast_1d(fun(x))
        delta=1e-6*np.eye(len(x))
        jac=np.array([(np.atleast_1d(fun(x+d))-np.atleast_1d(fun(x-d)))/2e-6 for d in delta]).T
        step=np.linalg.solve(jac, residual)
        x -= step
        if max(abs(step))<1e-12:
            return x
    raise ArithmeticError("The chart did not reach a simple root")


def nodal_tests(q,p):
    rank=len(p)
    tau=.133+15.2j
    z=.243+.082j
    v=.78+.16j
    R=rows(q,p,v,range(rank))
    neck=normalized_surface(q,p,tau,.5,z,v)
    fixed=normalized_surface(q,p,tau,0,z,v)
    correction=(-1)**rank*np.exp(FREQ*z)
    fixed_prediction=R.copy()
    fixed_prediction[-1] += correction*rows(q,p,v,[-1])[0]
    D=lambda v:small_determinant(rows(q,p,v,range(rank)))
    A=lambda v:small_determinant(rows(q,p,v,range(rank-1))[:,1:])
    b=lambda v:small_determinant(rows(q,p,v,range(rank-2))[:,2:]) if rank>2 else 1
    t=np.exp(FREQ*ETA)
    xi_t=np.exp(FREQ*q)
    roots=[]
    residuals={"neck_rows":relative(neck,R),"fixed_rows":relative(fixed,fixed_prediction),
               "fixed_determinant":relative(small_determinant(fixed),D(v)-np.exp(FREQ*z)*D(v/t))}
    for a in range(1,rank):
        root=np.exp(FREQ*newton(lambda x:A(np.exp(FREQ*x[0])),[-p[a]])[0])
        roots.append(root)
        fixed_rows=rows(q,p,root,range(rank-2))[:,1:] if rank>2 else np.empty((0,1),complex)
        cofactor=lambda j:small_determinant(np.vstack((fixed_rows,rows(q,p,root,[j])[:,1:])))
        Z=(-1)**(rank+1)*cofactor(rank-1)/cofactor(-1)
        za=np.log(Z)/FREQ
        W=normalized_surface(q,p,tau,0,za,root)
        bethe=-xi_t[1]/xi_t[0]*A(t*root)*b(root)/(A(root/t)*b(t*root))
        residuals[f"marked_minors_{a}"]=projective_residual(W[:,1:])
        residuals[f"marked_section_{a}"]=relative(D(root),Z*D(root/t))
        residuals[f"nested_root_{a}"]=relative(bethe,Z)
    root_spread=min((abs(a-b) for a,b in itertools.combinations(roots,2)),default=1)
    assert root_spread > .01
    return residuals


def ers_tests(q,p):
    rank=len(p)
    P=np.exp(FREQ*p)
    z=.191+.117j
    lam=.715-.151j
    eta=.004+.0008j
    omega=3e-12+.2e-12j
    W0=pencil(q,p,z,lam,eta)
    W=pencil(q,p,z,lam,eta,omega)
    L=np.linalg.solve(xi(z,q),xi(z-rank*eta,q))*P
    subset=0j
    for size in range(rank+1):
        for I in itertools.combinations(range(rank),size):
            H=np.prod([P[i] for i in I])*np.prod([
                theta(q[i]-q[j]+eta)/theta(q[i]-q[j])
                for i in I for j in range(rank) if j not in I])
            subset+=(-lam)**size*H*theta(z-size*eta)/theta(z)
    residuals={"ers_rows":relative(W,W0),
               "ers_subset_polynomial":relative(small_determinant(np.eye(rank)-lam*L),subset)}
    branches=[]
    for a in range(1,rank):
        others=[i for i in range(1,rank) if i!=a]
        def incidence(x, nome=0):
            z, lam=x
            M=np.linalg.solve(xi(z,q),pencil(q,p,z,lam,eta,nome))
            v=np.zeros(rank,complex)
            v[a]=1
            if others: v[others]=np.linalg.solve(M[np.ix_(others,others)],-M[others,a])
            ev=M@v
            return np.array([ev[a],ev[0]/eta])
        point=newton(incidence, [q[a]-q[0],1/P[a]])
        lift=newton(lambda x:incidence(x,omega),point)
        delta=np.linalg.norm(point-lift)
        assert delta < 5e-7
        branches.append(point)
        W_at=pencil(q,p,*point,eta)
        residuals[f"ers_mark_{a}"]=projective_residual(W_at[:,1:])
        residuals[f"smooth_mark_{a}"]=projective_residual(pencil(q,p,*lift,eta,omega)[:,1:])
    assert min((np.linalg.norm(a-b) for a,b in itertools.combinations(branches,2)),default=1) > .01
    return residuals



def square_tests(q,p):
    rank=len(q)
    idx=range(rank)
    xi,P=np.exp(FREQ*q),np.exp(FREQ*p)
    t=np.exp(FREQ*ETA)
    v=.73+.14j
    z=.259+.107j
    Z=np.exp(FREQ*z)
    tau=.133+15.2j
    omega=1e-15+.2e-15j
    V=np.array([xi**j for j in idx])
    T=np.diag(np.array([t**j for j in idx]))
    M=lambda v:V-v*(T@V)*P
    D=lambda v:small_determinant(M(v))
    lag=np.array([[np.prod([(t*xi[b]-xi[d])/(xi[a]-xi[d]) for d in idx if d!=a])*P[b]
                   for b in idx] for a in idx])
    residuals={"square_lagrange":relative(lag,np.linalg.solve(V,T@V)*P)}
    for chart,name in ((.5,"neck"),(0,"fixed")):
        bottom=M(v)
        coord_first=rows(q,p,v,idx,nome=omega)
        if not chart:
            bottom[-1]+=(-1)**rank*Z/xi*(1-v*P/t)
            coord_first[-1]+=(-1)**rank*Z*rows(q,p,v,[-1],nome=omega)[0]
        mom_first=normalized_surface(q,p,tau,chart,z,v,nome=0)
        joint=normalized_surface(q,p,tau,chart,z,v,nome=omega)
        residuals[f"square_{name}_coord_first"]=relative(coord_first,bottom)
        residuals[f"square_{name}_mom_first"]=relative(mom_first,bottom)
        residuals[f"square_{name}_joint"]=relative(joint,bottom)
    coef=[]
    for k in range(rank+1):
        hk=0j
        for I in itertools.combinations(idx,k):
            hk+=np.prod([P[i] for i in I])*np.prod([(t*xi[i]-xi[b])/(xi[i]-xi[b])
                                                    for i in I for b in idx if b not in I])
        coef.append(t**(k*(k-1)//2)*hk)
    # Characteristic coefficients, not just the determinant at a sample.
    actual=np.poly(lag)
    residuals["square_all_coefficients"]=relative(actual, np.array([(-1)**k*h for k,h in enumerate(coef)]))
    expected=sum((-v)**k*h*(1-Z*t**(-k))/(1-Z) for k,h in enumerate(coef))
    residuals["square_fixed_ratio"]=relative((D(v)-Z*D(v/t))/((1-Z)*small_determinant(V)),expected)

    # Test the full elliptic transition independently of setting either nome to zero.
    J=np.roll(np.eye(rank),-1,axis=0).astype(complex)
    J[-1]*=(-1)**rank
    S=np.diag(np.array([1.]*(rank-1)+[1/Z]))
    F=normalized_surface(q,p,TAU,0,z,v)
    F_translated=normalized_surface(q,p,TAU,0,z+TAU,v/t)
    residuals["square_exact_elliptic_transition"]=relative(F_translated,J.T@S@F@np.diag(xi))
    def infinity_frame(w):
        return np.vstack((M(w)[:-1],(-1)**rank*(1-w*P/t)/xi))
    residuals["square_boundary_gluing"]=relative(infinity_frame(t*v),J@M(v)@np.diag(1/xi))
    def kernels(matrix):
        left,_,right_adj=np.linalg.svd(matrix)
        return right_adj[-1].conj(),left[:,-1]
    nodes=1/np.linalg.eigvals(lag)
    for i,root in enumerate(nodes):
        B0,Binf=M(root),infinity_frame(t*root)
        r0,l0=kernels(B0)
        rinf,linf=kernels(Binf)
        # Hyperplane annihilator of the image represents the dual cokernel.
        assert abs(r0[0])+abs(rinf[0])>.0001
        r0,rinf=r0/r0[0],rinf/rinf[0]
        residuals[f"square_node_right_{i}"]=relative(rinf/xi,r0/xi[0])
        residuals[f"square_node_codual_{i}"]=float(np.linalg.norm(l0-(J.T@linf)*np.vdot(J.T@linf,l0)))
    A=lambda v:small_determinant(M(v)[:-1,1:])
    marked=[]
    for a in range(1,rank):
        root=newton(lambda value:A(value[0]),[1/P[a]])[0]
        marked.append(root)
        assert abs(A(t*root)*A(root/t))>1e-15
        base=M(root)[:-2,1:]
        upper=M(root)[-1,1:]
        lower=(1-root*P/t)[1:]/xi[1:]
        Zb=(-1)**(rank+1)*small_determinant(np.vstack((base,upper)))/small_determinant(np.vstack((base,lower)))
        lift=normalized_surface(q,p,tau,0,np.log(Zb)/FREQ,root,nome=omega)
        residuals[f"square_graph_{a}"]=projective_residual(lift[:,1:])
        residuals[f"square_top_{a}"]=relative(D(root),Zb*D(root/t))
    # Dualizing residue gluing at N nodes and the independent polynomial Abel inversion.
    h=np.poly(np.concatenate((nodes,t*nodes)))
    dh=np.polyder(h)
    m=np.poly(marked)
    k_glue=np.polyval(m,t*nodes)/np.polyval(m,nodes)/xi[0]
    canonical=-np.polyval(dh,nodes)/np.polyval(dh,t*nodes)
    spec_glue=k_glue*canonical
    samples=np.array([.36+.09j,-.57+.11j,.67-.18j,-.93-.07j])[:rank]
    target=np.poly(samples)[::-1]
    ratio=np.polyval(target[::-1],nodes)/np.polyval(target[::-1],t*nodes)
    aux=ratio*t**rank*spec_glue
    gamma=t**(-rank)*aux/spec_glue
    degree=np.arange(rank+1)
    abel=nodes[:,None]**degree-gamma[:,None]*(t*nodes[:,None])**degree
    coeff=np.r_[np.linalg.solve(abel[:,:-1],-abel[:,-1]),1]
    residuals["square_nodal_abel_inversion"]=relative(coeff,target)
    residuals["square_dualizing_residues"]=relative(
        canonical/np.polyval(dh,nodes),-1/np.polyval(dh,t*nodes))
    ba_X=.752+.143j
    shared=ba_X*aux/t
    ba_rows=[]
    worst=0.
    for j in idx:
        row_glue=shared/t**j
        matrix=nodes[:,None]**degree-row_glue[:,None]*(t*nodes[:,None])**degree
        c=np.r_[1,np.linalg.solve(matrix[:,1:],-matrix[:,0])]
        left=np.polyval(c[::-1],nodes)/nodes**j
        right=np.polyval(c[::-1],t*nodes)/(t*nodes)**j
        worst=max(worst,relative(left,shared*right))
        ba_rows.append(np.polyval(c[::-1],samples)/samples**j)
    assert abs(small_determinant(ba_rows))>1e-6
    residuals["square_BA_row_gluing"]=worst
    # An independent meromorphic basis on a generic fiber exercises the pushforward.
    atZ=.74+.18j
    fixed0=lambda w:np.vstack((M(w)[:-1],M(w)[-1]+(-1)**rank*atZ*(1-w*P/t)/xi))
    shift=np.linalg.solve(fixed0(0),fixed0(0)-fixed0(1))
    roots=1/np.linalg.eigvals(shift)
    rights=np.array([kernels(fixed0(w))[0] for w in roots]).T
    assert abs(small_determinant(rights))>1e-4
    residuals["square_pushforward_action"]=relative(shift@rights,rights/roots)
    return residuals


if __name__=="__main__":
    report={}
    for rank in (2,3,4):
        q,p=data(rank)
        er=dict(nodal_tests(q,p),**ers_tests(q,p),**square_tests(q,p))
        report[str(rank)]={k:float(v) for k,v in er.items()}
    assert all(np.isfinite(v) for er in report.values() for v in er.values())
    maximum=max(v for er in report.values() for v in er.values())
    print(json.dumps(dict(errors=report,count=sum(map(len,report.values())),maximum=maximum,tolerance=1e-9),indent=2))
    assert maximum<1e-9
