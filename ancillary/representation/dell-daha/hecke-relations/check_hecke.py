"""Hecke and mixed identities on elliptic position coordinates, Python 3 + mpmath."""
from itertools import permutations
from functools import lru_cache
from mpmath import mp

mp.dps=80
p=mp.mpc('.017','.003')
Q=mp.mpf('.813')
t=mp.mpf('1.177')
kappa=mp.mpc('.113','.022')
anchors=tuple(mp.mpf(x) for x in ('2.41','3.37','4.21'))
positions=tuple(mp.mpf(x) for x in ('.731','.953','1.237','1.559'))

@lru_cache(None)
def theta(z):
    return mp.qp(z,p)*mp.qp(p/z,p)

def check(N):
    a=anchors[N-2]
    b=1/(kappa*mp.fprod(anchors[:N-1]))
    @lru_cache(None)
    def g(x):
        return theta(x/(Q*a))*theta(x*Q/b)/(theta(x/a)*theta(x/b))
    points=positions[:N]
    perms=list(permutations(range(N)))
    d=len(perms)
    ix={v:i for i,v in enumerate(perms)}
    eye=mp.eye(d)
    X=[mp.diag([g(points[v[i]]) for v in perms]) for i in range(N)]
    Si=[]
    for i in range(N-1):
        s=mp.zeros(d)
        for j,v in enumerate(perms):
            sw=list(v)
            sw[i],sw[i+1]=sw[i+1],sw[i]
            s[j,ix[tuple(sw)]]=1
        Si.append(s)
    def invdiag(M):
        return mp.diag([1/M[i,i] for i in range(d)])
    def T(xx):
        return [t*eye-(t*xx[i]-xx[i+1])*invdiag(xx[i]-xx[i+1])*(eye-s)
                for i,s in enumerate(Si)]
    Ts=T(X)
    dualX=[invdiag(x) for x in X]
    dual=T(dualX)
    errors=[]
    def test(a,b):
        if isinstance(a,mp.matrix):
            e=mp.mnorm(a-b,mp.inf)/(1+mp.mnorm(b,mp.inf))
        else:
            e=abs(a-b)/(1+abs(b))
        errors.append(e)
        assert e<mp.mpf('1e-54'),e
    for x in points:
        test(g(p*x),g(x))
        test(g(a*b/x),g(x))
    for ops,xx in [(Ts,X),(dual,dualX)]:
        for i,h in enumerate(ops):
            test((h-t*eye)*(h+eye),mp.zeros(d))
            test(h*xx[i]*h,t*xx[i+1])
            if i+1<len(ops):
                k=ops[i+1]
                test(h*k*h,k*h*k)
            for k in ops[i+2:]:
                test(h*k,k*h)
    for i,h in enumerate(Ts):
        z=invdiag(X[i]-X[i+1])*(eye-Si[i])
        rec=invdiag(X[i+1])*((h-t*eye)-t*(dual[i]-t*eye))/(1-t**2)
        test(z,rec)
        test(z*z,mp.zeros(d))
    print("N =",N," permutation representation size",d,
          "max scaled Hecke and character residual",mp.nstr(max(errors),7))
    errors.clear()
    # Determine the 9 coefficients up to scale, using 8 points only.
    def row(x):
        return [g(x)**i*g(Q*x)**j for i in range(3) for j in range(3)]
    def point(j):
        return mp.mpf('1.319')*mp.exp(mp.j*(j*mp.mpf('.7831')+mp.mpf('.26')))
    sample=mp.matrix([row(point(i)) for i in range(8)])
    # Leave out each column and choose the largest minor to normalize.
    def minor(j):
        return mp.matrix([[sample[r,s] for s in range(9) if s!=j] for r in range(8)])
    coeff=[(-1)**j*mp.det(minor(j)) for j in range(9)]
    size=max(map(abs,coeff))
    assert size>mp.mpf('1e-35')
    coeff=[v/size for v in coeff]
    def evaluate(u,v):
        return sum(c*u**(k//3)*v**(k%3) for k,c in enumerate(coeff))
    for j in range(9):
        test(coeff[j],coeff[3*(j%3)+j//3])
    for x in [point(j) for j in range(8,23)]+list(points):
        u=g(x)
        # Extract trace and norm from the interpolated equation.
        c0,c1,c2=[sum(coeff[3*i+j]*u**i for i in range(3)) for j in range(3)]
        test(evaluate(u,g(x*Q)),0)
        test(evaluate(u,g(x/Q)),0)
        test(-c1/c2,g(x*Q)+g(x/Q))
        test(c0/c2,g(x*Q)*g(x/Q))
    print("  biquadratic, trace and norm on",15+N,
          "new points, max scaled residual",mp.nstr(max(errors),7))
    assert abs(g(Q*points[0])-Q*g(points[0]))>mp.mpf('.00001')
    print("  ordinary Q scaling defect",mp.nstr(abs(g(Q*points[0])-Q*g(points[0])),7))

if __name__=="__main__":
    for N in (3,4):
        check(N)
    print("All checks passed.")
