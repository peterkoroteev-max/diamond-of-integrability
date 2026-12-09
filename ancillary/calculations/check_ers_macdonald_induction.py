"""Compare the two-particle Macdonald-basis induction with the theta equation."""
from collections import defaultdict
from fractions import Fraction as F
from functools import lru_cache
from check_ers_wilson_full_line import chamber
from check_ers_shiraishi_wave import stationary


def compute(h, t, a, K):
    Q = h*h
    beta = Q/t
    @lru_cache(None)
    def c(m, A):
        if m < 0:
            return 0
        if m == 0:
            return F(1)
        x = Q**m
        return c(m-1,A)*(x-beta)*(x-beta*A)/(beta*(x-1)*(x-A))
    def B(j):
        return 1+c(1,a*Q**j)-c(1,a*Q**(j+1))
    def E(j):
        return a*h**j+h**(-j)
    def add(out, v, b):
        for i, w in v.items():
            out[i] += b*w
    @lru_cache(None)
    def L(n,j):
        # Common center factor chosen so the vacuum eigenvalue is a+1.
        if not n:
            return {j:E(j)}
        k = n-1 if n>0 else n+1
        ML, LM = defaultdict(F), defaultdict(F)
        for i,w in L(k,j).items():
            ML[i+1] += w
            ML[i-1] += B(i)*w
        add(LM, L(k,j+1),1)
        add(LM, L(k,j-1),B(j))
        return {i:((LM[i]-ML[i]/h) if n>0 else (h*ML[i]-LM[i]))/(h-1/h)
                for i in set(ML)|set(LM)}
    factors = {(0,0):F(1)}
    for r in range(1,K+1):
        for sign, coupling in ((1,t),(-1,1/t)):
            grown = defaultdict(F,factors)
            for (d,l),v in factors.items():
                for i in range(1,(K-d)//r+1):
                    grown[d+r*i,l+sign*i] += (1-coupling)*v
            factors = grown
    v, energy = [{0:F(1)}], [E(0)]
    for k in range(1,K+1):
        residual = defaultdict(F)
        for d in range(1,k+1):
            for j, w in v[k-d].items():
                for l in range(-d,d+1):
                    add(residual,L(2*l,j),w*factors.get((d,l),0))
            if d<k:
                add(residual,v[k-d],-energy[d])
        energy.append(residual[0])
        vk = {j:-w/(E(j)-E(0)) for j,w in residual.items() if j and w}
        vk[0] = -sum(w*c(j//2,a*Q**j) for j,w in vk.items())
        v.append(vk)
    def coefficient(k,m):
        return sum(w*c(m+j//2,a*Q**j) for j,w in v[k].items())
    return energy, coefficient


if __name__ == '__main__':
    for h,t,a in ((F(2,3),F(3,5),F(7,4)),(F(3,4),F(4,7),F(5,2))):
        K=6
        E,f=compute(h,t,a,K)
        ref,wave=chamber((a,F(1)),h*h,t,K,return_wave=True)
        assert E==ref[1]
        geom=stationary((a,F(1)),h*h,t,K)
        for (i,j),w in wave.items():
            assert f(j,i-j)==w==geom[i,j],(i,j,w)
        print(f'Q={h*h}, t={t}, a={a}: all {K+1} energies and '
              f'{len(wave)} chamber and Laumon coefficients agree; [p^3] E/s_2={E[3]}')
