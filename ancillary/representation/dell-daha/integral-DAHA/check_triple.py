"""First-order coefficients at a simultaneous rank-three collision and t-wall."""
from check_zeros import mp, t, theta, Q, p
from itertools import combinations, product

mp.dps = 125
zero = (0,0,0)
D = [v for v in product((-1,0,1),repeat=3) if sorted(v)==[-1,0,1]]
def add(a,b):
    return tuple(k+j for k,j in zip(a,b))

def shift(z,n):
    return tuple(v*Q**d for v,d in zip(z,n))

def a(z,n):
    return mp.fprod(t**n[j]*theta(t**(n[i]-n[j])*z[i]/z[j])/theta(z[i]/z[j])
                    for i,j in combinations(range(3),2))

def c(z,n):
    # The first-order coefficient in the raw numerator minus the pivot product.
    terms=[a(z,n)] if sum(j*(j-1)//2 for j in n)==1 else []
    for b in D:
        m=tuple(j-k for j,k in zip(n,b))
        if set(m) <= {0,1}:
            terms.append(-a(z,b)*a(shift(z,b),m))
    return mp.fsum(terms), max(map(abs,terms))

def test():
    print('p=0.017+0.003i, t=1.177, Q=0.813, 125 working digits')
    for n in [(2,0,0),(1,1,-1)]:
        for i,j,k in ((1,-2,3),(-1,0,1),(0,0,1)):
            def at(h):
                z=(mp.exp(h*i)/t,mp.exp(h*j),mp.exp(h*k))
                if n==(1,1,-1):
                    z=tuple(1/y for y in z[::-1])
                return c(z,n)
            h=mp.mpf('1e-29')
            v,sz=at(h)
            w,_=at(-h)
            val=(v+w)/2
            expected=2*t**(2 if n==(2,0,0) else 1)
            assert abs(val-expected)<mp.mpf("1e-50")
            print(n,(i,j,k),'limit',mp.nstr(val,20),'largest term',mp.nstr(sz,6))
if __name__=="__main__":
    test()
    print("PASS: both repeated-color coefficients")
