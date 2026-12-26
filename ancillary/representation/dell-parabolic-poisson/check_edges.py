"""Both elliptic edges directly from the double sum, in ranks 2,3,4.
Python 3, mpmath. The cutoffs and test points are fixed. No file I/O.
"""
from itertools import product
import mpmath as mp

mp.mp.dps = 54
I = 2j*mp.pi
ex = lambda z: mp.exp(I*z)
eta = mp.mpc(".063", ".004")
s = mp.mpc(".142", ".027")
y = mp.mpc(".086", "-.023")
lam, Z, t = ex(y), ex(s), ex(eta)
fixed = mp.mpc(".17", ".94")
def centered(seq):
    return seq + [-mp.fsum(seq)]


def check(n, depth):
    q = centered([mp.mpf(x) for x in (".128", "-.203", ".323")][:n-1])
    nu = centered([mp.mpf(x) for x in (".17", ".088", "-.36")][:n-1])
    a = [mp.mpf(".5")-mp.mpf(j+1)/n for j in range(n)]
    h = 1-mp.mpf(n)/2
    P, xi = list(map(ex, nu)), list(map(ex,q))
    small = mp.mpc(".04", depth)
    tiny, w = ex(small), ex(fixed)
    cutoff = range(-9, 10)
    def W(j,b,tau,tw,z,ell):
        # Original two theta indices with the full characteristic.
        def term(m,k):
            u = m+a[j]
            return ((-ell*P[b])**k * ex(tw*(k*(k-1)//2)
                    +n*tau*u*u/2+u*(z-n*q[b]-n*k*eta+mp.mpf(n)/2)))
        return mp.fsum(term(m,k) for m,k in product(cutoff,repeat=2))
    def Xi(j,b,z):
        return mp.fsum(ex(n*fixed*(a[j]+m)**2/2+(a[j]+m)*(z-n*q[b]+mp.mpf(n)/2))
                       for m in cutoff)
    def R(j,b,v):
        return xi[b]**j*mp.fsum((-v*P[b]*t**j)**k*w**(k*(k-1)//2) for k in cutoff)
    def frame(j,b,tau,z):
        return ex(n*tau*a[j]**2/2+a[j]*(z+mp.mpf(n)/2)+h*q[b])
    v = ex(y+h*eta)
    err = [mp.mpf("0")]*4
    for j,b in product(range(n),repeat=2):
        aw = W(j,b,fixed,small,s,lam)
        bw = Xi(j,b,s)-lam*P[b]*Xi(j,b,s-n*eta)
        ap = W(j,b,small,fixed,s,lam)/frame(j,b,small,s)
        bp = R(j,b,v) + ((-1)**n*Z*R(-1,b,v) if j==n-1 else 0)
        shifted = s+small/2
        mid = W(j,b,small,fixed,shifted,lam)/frame(j,b,small,shifted)
        sw = W(j,b,fixed,small,s-n*eta,tiny*lam)
        tests = [(aw,bw),(ap,bp),(mid,R(j,b,v)),(sw,-aw/(lam*P[b]))]
        for k,(x,z) in enumerate(tests):
            err[k] = max(err[k], abs(x-z)/max(1,abs(z)))
    assert err[3] < mp.mpf("1e-44")
    print("rank",n,"Im(period)",depth,"errors",*(mp.nstr(x,5) for x in err))
    return err


if __name__ == "__main__":
    print("Column order: omega limit, fixed p chart, half-period p chart, omega period identity")
    for n in (2,3,4):
        lo = check(n,4)
        hi = check(n,8)
        assert max(hi[:3]) < mp.mpf("1e-8")
        assert all(hi[j] < lo[j]*mp.mpf("1e-4") for j in range(3))
    print("Both degenerations passed.")
