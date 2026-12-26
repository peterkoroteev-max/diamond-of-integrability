"""Test the outgoing period obstruction and the N=4 coproduct on rows.
Run python3 -B check_boundary.py. The companion modules are included.
"""
import check_frame as fr
import check_extract as ex
from mpmath import mp

mp.dps=90
p,Q,t = ex.p,ex.Q,ex.t

def swap_entry(x):
    """Evaluate the two by two action of B A B^-1 A^-1 on a swap orbit."""
    N=len(x)
    i,j=N-2,N-1
    seed=ex.seed(N)
    trans=ex.swap(seed,i,j)
    sx=ex.unpack(x,trans)
    def coeff(args, arg):
        return args[ex.shift(arg,i,1)]
    ax=ex.direct_product(x,seed,i,1)
    ay=ex.direct_product(sx,seed,i,1)
    A=mp.matrix([[coeff(ax,seed),coeff(ax,trans)],
                 [coeff(ay,trans),coeff(ay,seed)]])
    d=ex.terminal(N,1,x[j])
    c=ex.terminal(N,1,x[i])
    B=mp.diag([d,c])
    P=B*A*(B**-1)*(A**-1)
    ac=A[0,0]*(A**-1)[0,1]
    return P[0,1], ac, d/c

def test_pair(N):
    x=list(ex.positions[:N])
    a,b,c=swap_entry(x)
    u,v,w=swap_entry(fr.shifted(x,N-1,p))
    error=max(ex.relative(a,b*(1-c)),ex.relative(u,v*(1-w)),
              ex.relative(b,v),ex.relative(w,c*t**(-N)),
              ex.relative(1-a/b,c))
    defect=abs(a-u)
    print(f"N={N}   period change {mp.nstr(defect,6)}   ratio recovery error {mp.nstr(error,5)}")
    assert defect>mp.mpf('1e-8') and error<mp.mpf('1e-75')

def lift(x,k,n):
    # Coefficient of Y_k^n in the physical position representation.
    if n<0:
        return 1/lift(fr.shifted(x,k,Q**n),k,-n)
    result=mp.one
    for j in range(n):
        result*=fr.frame(fr.shifted(x,k,Q**j))[k]
    return result

def normalize(x,i,n):
    terms=ex.direct_product(x,ex.seed(4),i,n)
    units=[lift(x,k,n) for k in range(4)]
    return {arg:c/units[arg[i][0]] for arg,c in terms.items()}

def test_coproduct():
    x=list(ex.positions)
    err=mp.zero
    for i in range(3):
        for n in (1,-2):
            terms=normalize(x,i,n)
            for j in range(4):
                b=normalize(fr.shifted(x,j,p),i,n)
                for arg,c in terms.items():
                    err=max(err,ex.relative(b[arg],c))
    print("N=4   periodicity error of lifted row coefficients",mp.nstr(err,5))
    assert err < mp.mpf('1e-72')

    def U(y):
        return ex.terminal(4,1,y)*ex.terminal(4,-1,Q*y)

    def coproduct_action(e):
        w=x.copy()
        w[1]=w[0]*(1+e)
        terms=normalize(w,0,1)
        summands=[]
        for arg,c in terms.items():
            y=ex.unpack(w,arg)
            # Evaluate the coproduct on two elliptic inputs and multiply.
            summands.append(c*U(y[0])*U(y[1])**2)
        return sum(summands),max(map(abs,summands))

    z,large=coproduct_action(mp.mpf('1e-19'))
    u,larger=coproduct_action(mp.mpf('1e-33'))
    change=ex.relative(u,z)
    print("N=4   diagonal, largest term growth",mp.nstr(larger/large,5),
          "   relative change after summation",mp.nstr(change,5))
    assert larger > mp.mpf('1e12')*large and change < mp.mpf('1e-15')

if __name__=='__main__':
    for N in (3,4):
        test_pair(N)
    test_coproduct()
    print("All tests passed.")
