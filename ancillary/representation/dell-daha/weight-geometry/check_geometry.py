"""Numerical tests of the weight torus, gamma gauge and elliptic resultant.
Run python3 -B check_geometry.py. Requires mpmath 1.3.0.
The two residual columns compare coefficients by |a-b|/(1+|b|).
Singular values use the resultant matrix after scaling columns to max norm one.
"""
from functools import lru_cache
from itertools import product
from math import prod
from mpmath import mp

mp.dps = 75
p, Q, t = mp.mpc(".017", ".003"), mp.mpf(".27"), mp.mpf("1.177")
kappa, c = mp.mpc(".113", ".022"), mp.mpf("2.051")
anchors = tuple(map(mp.mpf, ("2.41","3.37","4.21")))
tol = mp.mpf("1e-55")


@lru_cache(None)
def theta(y, r=p):
    return mp.qp(y, r)*mp.qp(r/y, r)


def H(y, N):
    b = anchors[:N-1]
    return prod(theta(y/a) for a in b)*theta(kappa*prod(b)*y)


def m(X):
    return theta(t*X/c)/theta(X/c)


def mn(X,n):
    if n < 0:
        return 1/mn(X*Q**n,-n)
    return prod(m(X*Q**j) for j in range(n))


@lru_cache(None)
def gamma(y):
    # Truncate only the outer product. For these parameters |p|^48 < 1e-84.
    return prod(mp.qp(p**(j+1)*Q/y,Q)/mp.qp(p**j*y,Q) for j in range(48))


def gauge(x,u):
    y = prod(x)/c
    return gamma(t*y)/gamma(y)*prod(theta(a*b,Q)/theta(a,Q) for a,b in zip(x,u))


def change(x,i,r):
    return tuple(a*r if i==j else a for j,a in enumerate(x))


def coeffs(x,i,n):
    """All branches of the unshifted row, keyed by the index in each slot."""
    N = len(x)
    a = t**n
    perm = tuple(range(N))
    z = kappa*prod(anchors[:i])*prod(x[i:])
    def h(y):
        return prod(theta(y/b) for b in anchors[:i])
    def g(y):
        return h(y)*theta(y/anchors[i])/(y*h(a*y)*theta(anchors[i]*z/y))
    out = {perm:h(a*x[i])*theta(a*z)/(h(x[i])*theta(z))}
    for j in range(i+1,N):
        v = 1/(z*a**(j-i))
        new = {}
        for w,b in out.items():
            y,r = x[w[i]],x[w[j]]
            sw = list(w)
            sw[i],sw[j] = sw[j],sw[i]
            new[w] = b*theta(a*y/r)/theta(y/r)
            new[tuple(sw)] = -b*theta(a)*theta(v*y/r)*g(y)/(theta(v)*theta(y/r)*g(r))
        out = new
    return out


def resultant(N,U,V):
    """Theta basis for multiplier B y^(-d), B equal to 1.483 times
    the multiplier of the complementary line. Evaluate on a circle."""
    d = 2*N
    A = mp.mpf("1.483")/kappa**2
    def basis(y,B):
        return [y**j*theta(-p**j*y**d/B,p**d) for j in range(d)]
    rows = []
    for k in range(2*d):
        y = mp.mpf(".89")*mp.exp(mp.j*mp.pi*k/d)
        s1 = H(t*y,N)*H(Q*y/t,N)-U*H(y,N)*H(Q*y,N)
        s2 = H(t*y/Q,N)*H(y/t,N)-V*H(y/Q,N)*H(y,N)
        rows.append([s1*b for b in basis(y,A*Q**N)]+[s2*b for b in basis(y,A/Q**N)])
    # Transposition preserves the spectrum of singular values.
    scaled = mp.matrix([[a/max(map(abs,col)) for a in col] for col in zip(*rows)])
    values = mp.svd(scaled,compute_uv=False)
    return min(values)/max(values)


def check(N):
    x = tuple(map(mp.mpf,(".731",".953","1.237","1.559")[:N]))
    u = tuple(map(mp.mpf,("1.13",".87","1.24")[:N-1]))
    u += (1/prod(u),)
    X = prod(x)
    zeta = mp.exp(2*mp.pi*mp.j/N)
    errors = []
    def same(a,b):
        err = abs(a-b)/(1+abs(b))
        assert err < tol, (a,b,err)
        errors.append(err)
    same(prod(u),1)
    ds = tuple(H(t*y,N)/H(y,N) for y in x)
    h = m(X)/(ds[-1]*u[-1])
    same(h**N,prod(d*a for a,d in zip(u,ds))/(ds[-1]*u[-1])**N*m(X)**N/prod(ds))
    for n,r in product(range(-3,4),repeat=2):
        same(mn(X,n+r),mn(X,n)*mn(X*Q**n,r))
    modes = (-2,-1,1,2)
    base = {(i,n):coeffs(x,i,n) for i,n in product(range(N),modes)}
    branches = sum(len(row) for row in base.values())
    for k in range(N):
        xp = change(x,k,p)
        up = tuple(a*t**(N*(j==k)-1) for j,a in enumerate(u))
        same(prod(up),1)
        same(m(prod(xp))*H(xp[-1],N)/(H(t*xp[-1],N)*up[-1]),h)
        for (i,n),row in base.items():
            moved = coeffs(xp,i,n)
            for w,b in row.items():
                l = w[i]
                same(moved[w]*up[l]**n/mn(prod(xp),n),b*u[l]**n/mn(X,n))
                same((zeta*u[l])**n*zeta**(-n),u[l]**n)
    # Concatenate shifted and reflected terms before taking total charge.
    # Include every reflection choice in the order 2,1,3,...,N.
    order = (1,0)+tuple(range(2,N))
    def walk(k,w,L,g):
        if k==N:
            same(g,prod(a**l for a,l in zip(u,L))/mn(X,sum(L)))
            return 1
        i,n = order[k],(1,-2,2,1)[k]
        paths = 0
        for v in base[i,n]:
            a = w[v[i]]
            factor = u[a]**n/mn(X*Q**sum(L),n)
            new = tuple(e+n*(j==a) for j,e in enumerate(L))
            paths += walk(k+1,tuple(w[j] for j in v),new,g*factor)
        return paths
    paths = walk(0,tuple(range(N)),(0,)*N,mp.one)
    first = max(errors)
    errors.clear()
    G = gauge(x,u)
    for (i,n),row in base.items():
        for w,b in row.items():
            xp = change(tuple(x[j] for j in w),i,Q**n)
            up = tuple(u[j] for j in w)
            same(b*u[w[i]]**n/mn(X,n)*gauge(xp,up)/G,b)
    print(f"N={N} branches={branches} deck checks={N*branches} paths={paths}  "
          f"torus and degree {mp.nstr(first,6)}  gamma {mp.nstr(max(errors),6)}")
    def terminal(y,xdet,n):
        return H(t**n*y,N)/H(y,N)*u[-1]**n/mn(xdet,n)
    y = x[-1]
    U = terminal(y,X,1)*terminal(Q*y,Q*X,-1)
    V = terminal(y,X,-1)*terminal(y/Q,X/Q,1)
    same(U,H(t*y,N)*H(Q*y/t,N)/(H(y,N)*H(Q*y,N)))
    same(V,H(t*y/Q,N)*H(y/t,N)/(H(y/Q,N)*H(y,N)))
    collapsed = terminal(y,X,1)*terminal(y,X,-1)
    real = resultant(N,U,V)
    fake = resultant(N,collapsed,collapsed)
    print(f"    {4*N}x{4*N} resultant s_min/s_max  physical {mp.nstr(real,7)}  "
          f"shifts omitted {mp.nstr(fake,7)}")
    assert real < tol and fake > mp.mpf("1e-40")


if __name__ == "__main__":
    print("Working digits",mp.dps,"p =",p,"Q =",Q,"t =",t)
    for N in (3,4):
        check(N)
    print("All checks passed.")
