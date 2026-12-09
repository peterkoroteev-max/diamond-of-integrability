"""Independent finite check of two-column normalized currents.
Build the raw alternant action by numerical determinant evaluation
and interpolation in the number of twos, without the matching classification. This is a regression with a finite
theta-product truncation, independent of the analytic proof. Requires mpmath."""
import mpmath as M
from functools import lru_cache
M.mp.dps=90
q,t,w=M.mpf('1.18'),M.mpf('0.867'),M.mpf('0.00073')
@lru_cache(None)
def th(u):
    return M.fprod((1-u*w**j)*(1-w**(j+1)/u) for j in range(48))
A=lambda v:th(v)/th(q*v)
B=lambda v:th(q**2*v)/th(q*v)
def test(N,d):
 lo=max(0,d-N); hi=d//2
 sig=lambda k: [2]*k+[1]*(d-2*k)+[0]*(N-d+k)
 def row(i,z):
    k=lo+i;b=[x+N-a-1 for a,x in enumerate(sig(k))]
    def det(v):
        def entry(a,j):
            a=int(a);j=int(j);ell=N-1-j; n=b[a]-ell
            return (0 if n<0 or n>2 else (v if n==2 else 1)*th(z*t**ell*q**n))
        return M.det(M.matrix([[entry(i,j) for j in range(N)] for i in range(N)]))
    # A x^r corresponds to input with r twos, including forced prefix
    zs=list(map(M.mpf,range(1,hi-lo+2)))
    ys=[det(zv)/zv**lo for zv in zs]
    mat=M.matrix([[x**n for n in range(hi-lo+1)] for x in zs])
    return M.lu_solve(mat,M.matrix(ys))
 def raw(z):
    rows=[row(i,z) for i in range(hi-lo+1)]
    return M.matrix([[v for v in r] for r in rows])
 zref=M.mpf('0.764'); R=raw(zref);err=M.mpf(0)
 for m in range(lo,hi+1):
    col=M.matrix(hi-lo+1,1);K=M.matrix(hi-lo+1,1);col[m-lo]=1;K[m-lo]=1
    for k in range(m-1,lo-1,-1):
        L=d-2*k; s=m-k
        K[k-lo]=K[k+1-lo]*q*A(t**s/q)/B(t**(L-s)/q)
        diag=R[m-lo,m-lo]
        col[k-lo]=(K[k-lo]*diag-sum(R[k-lo,j-lo]*col[j-lo] for j in range(k+1,m+1)))/R[k-lo,k-lo]
    for zz in [M.mpf('.641'),M.mpf('0.912')]:
        Z=raw(zz);e=Z*col-Z[m-lo,m-lo]*K
        err=max(err, max(abs(x) for x in e)/max(max(abs(x) for x in Z*col),M.mpf('1e-60')))
 print(N,d, M.nstr(err,7)); assert err<M.mpf('1e-67')
for case in ((5,6),(7,7),(8,6),(9,9),(10,11),(12,12)):
 test(*case)
