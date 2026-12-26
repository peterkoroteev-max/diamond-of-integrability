"""Numerical checks of the auxiliary flat connection (10.92) on the cover.

We independently integrate the full and the reduced equations on all
reflected views. Initial data here are unrestricted vectors. The radial
kernel and its comparison at the collision are tested in check_three.py.
"""
from itertools import permutations, combinations
import numpy as np
from scipy.integrate import solve_ivp

I = 2j*np.pi
tau = .83j
L = I*tau
k = .371
j = np.arange(17)
arg = (2*j+1)*np.pi
coef = 2*(-1.)**j * np.exp(.5*L*(j+.5)**2)
prime = arg @ coef


def theta(x):
    return np.sin(np.asarray(x)[...,None]*arg) @ coef


def run(N):
    sheet = np.array(list(permutations(range(N))))
    d = len(sheet)
    idx = {tuple(w):i for i,w in enumerate(sheet)}
    t = np.array([.11+.01j,.39-.012j,.736+.021j])[:N]
    x0 = np.array([.76+.37j,.14+1.20j,-.68+2.72j])[:N]
    u = np.array([.21+.02j,.11-.07j,-.253+.04j])[:N]
    Id = np.eye(d,dtype=complex)
    basis = np.eye(N)
    errors = {}

    def test(name,lhs,rhs):
        e = np.linalg.norm(lhs-rhs)/max(1,np.linalg.norm(lhs),np.linalg.norm(rhs))
        errors[name] = max(errors.get(name,0),e)
        assert e < 5e-9, (N,name,e)

    def swap(w,a,c):
        s = w.copy()
        s[a],s[c] = s[c],s[a]
        return idx[tuple(s)]

    pairs = list(combinations(range(N),2))
    permutations_at_wall = np.array([[swap(w,a,c) for w in sheet] for a,c in pairs])
    a,c = np.array(pairs).T
    dif = t[sheet[:,a].T]-t[sheet[:,c].T]
    pre = (k/I)*prime/theta(dif)
    masks = Id[permutations_at_wall]

    def Omega(x,dx):
        r = (x[a]-x[c])/I
        weights = pre*theta(r[:,None]+dif)*((dx[a]-dx[c])/theta(r))[:,None]
        return np.einsum('jd,jdl->dl',weights,masks)

    def deck(i):
        return np.diag(np.exp(-I*t[sheet[:,i]]))

    def solve(rhs,y):
        sol = solve_ivp(lambda s,Y:rhs(s,Y.reshape(y.shape)).ravel(),
                        (0,1),y.ravel(),method='DOP853',rtol=1e-12,atol=2e-14)
        assert sol.success
        return sol.y[:,-1].reshape(y.shape)

    def transport(x,dx):
        return solve(lambda s,H:-Omega(x+s*dx,dx)@H,Id)

    hol = []
    for i,ei in enumerate(basis):
        D = deck(i)
        dx = L*ei
        H = transport(x0,dx)
        hol.append(np.linalg.solve(D,H))
        test('two consecutive turns',np.linalg.solve(D@D,transport(x0,2*dx)),
             hol[-1]@hol[-1])
        for v in basis:
            form = Omega(x0,v)
            test('flatness',form@Omega(x0,ei),Omega(x0,ei)@form)
            test('deck covariance',Omega(x0+dx,v)@D,D@form)
            test('first period',Omega(x0+I*ei,v),form)
        # Directly differentiate in each reflected argument. The pair
        # contribution in the D equations uses the local slot order.
        rng = np.random.default_rng(419+i)
        y0 = rng.standard_normal((d,d))+1j*rng.standard_normal((d,d))

        def direct(s,G):
            out = np.zeros_like(G)
            x = x0+s*dx
            for j,w in enumerate(sheet):
                y,v = x[w],dx[w]
                out[j] = ((v@u[::-1])*G[j]-Omega(y,v)@G[j])
                for p,(r,l) in enumerate(pairs):
                    out[j] += k*(v[r]-v[l])/(1-np.exp(y[l]-y[r]))*(
                        masks[p]@G[permutations_at_wall[p,j]])
            return out

        # Convert reflected arguments to the original fiber frame.
        P = np.array([Id[[idx[tuple(y[w])] for y in sheet]] for w in sheet])
        relist = lambda F:np.einsum('wij,wj->wi',P,F)

        def reduced(s,U):
            y,v = (x0+s*dx)[sheet],dx[sheet]
            coeff = k*(v[:,a]-v[:,c])/(1-np.exp(y[:,c]-y[:,a]))
            return (v@u[::-1])[:,None]*U+np.einsum(
                'wj,jwi->wi',coeff,U[permutations_at_wall])

        test('all reflected views',relist(solve(direct,y0)),
             solve(reduced,relist(y0))@H.T)
    for i,j in pairs:
        test('parallel turns',hol[i]@hol[j],hol[j]@hol[i])
    for name,val in errors.items():
        print(f'N={N} {name:30s} {val:.3e}')


if __name__=='__main__':
    for n in (2,3):
        run(n)
