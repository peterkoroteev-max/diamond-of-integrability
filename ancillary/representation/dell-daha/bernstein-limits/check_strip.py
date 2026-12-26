"""Check the square-root gauge for the DAHA realization of each strip."""
from itertools import product,combinations
from functools import lru_cache
from mpmath import mp
mp.dps=75
Q,t,omega=mp.mpf('.797'),mp.mpf('1.081'),mp.mpf('0.00007')
@lru_cache(None)
def theta(k,d):
    v=t**k*Q**d
    return mp.fsum((-v)**j*omega**(j*(j-1)//2) for j in range(-10,11))

@lru_cache(None)
def R(k,d,ell):
    h=theta if ell else (lambda a,b: 1-t**a*Q**b)
    return h(k+1,d)*h(k-1,d+1)/(h(k,d)*h(k,d+1))

@lru_cache(None)
def r(k,d):
    return R(k,d,True)/R(k,d,False)

@lru_cache(None)
def J(mu):
    return mp.fprod(1/mp.sqrt(r(i-j,-d)) for i,j in combinations(range(len(mu)),2)
                    for d in range(1,1+mu[i]-mu[j]))

def test(n):
    err=mp.mpf('0')
    count=0
    for gaps in product(range(3),repeat=n-1):
        mu=tuple(sum(gaps[i:])-2 for i in range(n))
        for bits in product((0,1),repeat=n):
            nu=tuple(a+b for a,b in zip(mu,bits))
            if any(a<b for a,b in zip(nu,nu[1:])):
                continue
            I=[i for i in range(n) if bits[i]]
            C=[i for i in range(n) if not bits[i]]
            def coeff(ell):
                return mp.fprod(R(j-i,mu[i]-mu[j],ell) for i in I for j in C if j<i)
            lhs=J(mu)/J(nu)*coeff(True)
            rhs=coeff(False)*mp.fprod(mp.sqrt(r(j-i,mu[i]-mu[j])) for i in I for j in C)
            err=max(err,abs(lhs-rhs)/(1+abs(lhs)+abs(rhs)))
            count+=1
    print('N =',n,'strips',count,'max scaled discrepancy',mp.nstr(err,6))
    assert err<mp.mpf('1e-68')
if __name__=='__main__':
    for n in range(2,6):
        test(n)
    print('PASS')
