"""Check the last three slots at modes (1,1,1), keeping p exact.

Run python3 -B check_obstruction.py with check_exchange.py and mpmath 1.3.0.
We reuse only elementary row actions and parameters. No pruning of coefficients.
"""
from functools import lru_cache
from math import prod
from mpmath import mp
from check_exchange import A, Q, t, p, kappa, b, theta, value, shifted, swap, apply


def check(n):
    i,j,k = range(n-3,n)
    x = tuple((l,0,0) for l in range(n))
    sx = swap(x,i,k)
    # C_k s_ik C_k^{-1} has argument T_k T_i^{-1} s_ik.
    moving = shifted(swap(shifted(x,k,1,0),i,k),k,-1,0)
    base = {x:mp.one}

    def P(data, exponent=1):
        # A_j A_i A_j^{-1} A_i^{-1} in the indicated operator order.
        for l,inv in [(j,False),(i,False),(j,True),(i,True)]:
            data = apply(data,lambda a:A(a,l,exponent,inv))
        return data

    def T(data, sign):
        return {shifted(a,k,sign,0):v for a,v in data.items()}

    # Compare the prescribed outgoing prefix action with the complete row.
    pair = P(base)
    left = apply(base,lambda a:A(a,k,1,False))
    out = apply(P(left),lambda a:A(a,k,1,True))
    full = apply(T(P(T(left,1)),-1),lambda a:A(a,k,1,True))
    assert min(abs(pair[sx]),abs(out[sx]),abs(full[moving])) > mp.mpf("1e-12")
    assert sx not in full and moving not in out

    @lru_cache(None)
    def H(y):
        return prod(theta(y/c) for c in b[:k])*theta(kappa*prod(b[:k])*y)

    @lru_cache(None)
    def U(y):
        return H(t*y)*H(Q*y/t)/(H(y)*H(Q*y))

    def r(a):
        return sum(U(value(z)) for z in a)

    def shifted_r(a):
        return r(shifted(a,k,1,0))

    def residual(op,f):
        return max(abs(coeff*(f(a)-f(x))) for a,coeff in op.items())

    # The shift of a symmetric scalar must commute with any semilinear
    # conjugation of P by a complete k-th row.
    ctrl = max(residual(pair,r),residual(full,shifted_r))
    defect = abs(out[sx]*(shifted_r(sx)-shifted_r(x)))
    assert ctrl < mp.mpf("1e-65") and defect > mp.mpf("1e-12")

    # Compare the small-coupling s_ik term with the row derivative formula.
    # Using t**exponent = exp(eps) avoids resetting the row cache.
    eps = mp.mpf("1e-18")
    h = eps/mp.log(t)
    a_s = A(x,i,h,False)[sx]/eps
    b_diff = (A(x,j,h,False)[x]-A(sx,j,h,False)[sx])/eps
    expected = a_s*b_diff
    observed = P(base,h)[sx]/eps**2
    error = abs(observed-expected)/(1+abs(expected))
    assert abs(observed)>mp.mpf("1e-12") and error<mp.mpf("1e-13")
    print(f"N={n}, slots {k+1}{i+1}{j+1} -> {k+1}{j+1}{i+1}, s=({i+1} {k+1})")
    for label,y in [("|P_s|",abs(pair[sx])),("|out_s|",abs(out[sx])),
                    ("|full translated s term|",abs(full[moving])),
                    ("|[out,T_k r]_s|",defect),("max control residual",ctrl),
                    ("|P_s(exp(eps))/eps^2|",abs(observed)),
                    ("scaled first derivative comparison",error)]:
        print(f"  {label}: {mp.nstr(y,10)}")


if __name__=="__main__":
    print(f"p={p}, Q={Q}, t={t}, kappa={kappa}, dps={mp.dps}")
    print("All three modes are 1. The expansion test uses eps=1e-18.")
    for n in (3,4):
        check(n)
    print("Both distinct-row obstruction checks passed.")
