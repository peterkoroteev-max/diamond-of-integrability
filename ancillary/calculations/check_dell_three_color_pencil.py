"""Check D_r f=E_r D_0 f from three-color Laumon localization.

All cyclic degrees lie in [0,K]^3. The momentum parameter is an indeterminate
truncated at degree W. Frames, Q and coupling are specialized in the indicated
prime field. Take the finite part after position-constant division, using the
original row intervals before specializing the rotation kappa=1+epsilon.
The particle calculation clears the three position theta factors and computes
the modes D_0,D_1,D_2 independently of any Laumon reflection or moment.
"""
from argparse import ArgumentParser
from functools import cache
from itertools import combinations, product
from math import comb, prod

from check_ers_shiraishi_wave import factors
from check_ers_wilson_full_line import colors
from check_dell_elliptic_laumon_two import SymbolExponent

PRIME = 1000000007


def binom(n, i):
    if n < 0:
        return (-1)**i*comb(i-n-1, i)
    return comb(n, i) if i <= n else 0


def run(K, W, coupling, rank=3):
    mod = PRIME
    q = 2
    t = 3 if coupling == "generic" else pow(q, -int(coupling), mod)
    beta = q*pow(t, -1, mod) % mod
    s = (5, 11, 17, 23)[:rank]
    unit = tuple(tuple(int(i==j==0) for j in range(W+1)) for i in range(K+1))
    zero = tuple((0,)*(W+1) for i in range(K+1))

    def conv(a, b, i, j):
        return sum(a[v][w]*b[i-v][j-w] for v in range(i+1) for w in range(j+1)) % mod

    def mul(a, b):
        return tuple(tuple(conv(a,b,i,j) for j in range(W+1)) for i in range(K+1))

    def div(a,b):
        result = [[0]*(W+1) for i in range(K+1)]
        inv = pow(b[0][0],-1,mod)
        for i,j in product(range(K+1),range(W+1)):
            result[i][j] = (a[i][j]-conv(result,b,i,j))*inv % mod
        return tuple(map(tuple,result))

    @cache
    def theta(v,h):
        value = [[0]*(W+1) for i in range(K+2)]
        for j in range(-W-2,W+3):
            d = j*(j-1)//2
            if d > W: continue
            c = (-1)**(j % 2)*pow(v,j,mod)
            for a in range(K+2):
                value[a][d] += c*binom(j*h,a)
        return tuple(tuple(x%mod for x in row) for row in value)

    @cache
    def euler(i,j,l,h):
        arg = s[j]*pow(s[i],-1,mod)*pow(q,l,mod) % mod
        num, den = theta(beta*arg % mod,h), theta(arg,h)
        if not any(any(row) for row in num):
            return 0, zero
        a,b = int(not num[0][0]), int(not den[0][0])
        return a-b, div(num[a:],den[b:])

    @cache
    def pair(i,j,lam,mu):
        val, series = 0, unit
        for z,h in factors(lam,mu,j-i,rank,SymbolExponent(1)):
            k,a = euler(i,j,z.e,h)
            if a == zero: return 0, zero
            val,series = val+k, mul(series,a)
        return val,series

    degrees = sorted(product(range(K+1),repeat=rank),key=sum)
    raw = {d:[[0]*(W+1) for i in range(K+1)] for d in degrees}
    for count in range(rank*K+1):
        scalar = pow(beta,-count,mod)
        for diagram in colors(rank,count):
            ds = [0]*rank
            for i,shape in enumerate(diagram):
                for j,row in enumerate(shape):
                    ds[(i+j)%rank] += row
            if max(ds)>K: continue
            d = tuple(ds)
            val, series = 0, unit
            for i,j in product(range(rank),repeat=2):
                h,a = pair(i,j,diagram[i],diagram[j])
                if a == zero:
                    series = zero
                    break
                val, series = val+h, mul(series,a)
            if series == zero: continue
            off = min(d)+val
            assert off >= 0, ("unexpected fixed-point pole", d, val)
            for i in range(off,K+1):
                for j in range(W+1):
                    raw[d][i][j] = (raw[d][i][j]+scalar*series[i-off][j]) % mod

    quot, f = {}, {}
    for d in degrees:
        result = [row.copy() for row in raw[d]]
        depth = min(d)
        for h in range(1,depth+1):
            sub = mul(raw[(h,)*rank],quot[tuple(v-h for v in d)])
            for i,j in product(range(K+1), range(W+1)):
                result[i][j] = (result[i][j]-sub[i][j]) % mod
        assert not any(any(row) for row in result[:depth]), ("stationary pole",d)
        quot[d],f[d] = result,result[depth]

    # With y_i=x_i/x_(i+1), the position factor for x_i/x_j crosses raw
    # fugacities i,...,j-1. The spectral coefficients b_i=1/s_i have
    # b_(i+1)/b_i=s_i/s_(i+1); their common scale is immaterial.
    roots = list(combinations(range(rank),2))
    positions = []
    for ks in product(range(-K-1,K+2),repeat=len(roots)):
        winding = sum(k*(k-1)//2 for k in ks)
        shift, delta = [winding]*rank,[0]*rank
        for (i,j), k in zip(roots,ks):
            for h in range(i,j):
                shift[h] += k
            delta[i] += k
            delta[j] -= k
        if max(shift) <= K:
            assert min(shift) >= 0
            positions.append((tuple(shift),tuple(delta),(-1)**(sum(ks)%2)))

    @cache
    def fourier(chars,r):
        out = [0]*(W+1)
        for ns in product(range(-W-2,W+3),repeat=rank):
            if sum(ns) != r: continue
            w = sum(n*(n-1)//2 for n in ns)
            if w<=W:
                out[w] = (out[w]+prod(pow(v,n,mod) for v,n in zip(chars,ns))) % mod
        return out

    @cache
    def left(d,r):
        out = [0]*(W+1)
        for shift,delta,sign in positions:
            e = tuple(d[i]-shift[i] for i in range(rank))
            if min(e)<0: continue
            chars = tuple(pow(s[i],-1,mod)*pow(q,e[i]-e[i-1],mod)
                          *pow(t,delta[i],mod) % mod for i in range(rank))
            pol = fourier(chars,r)
            for w in range(W+1):
                out[w] = (out[w]+sign*sum(pol[h]*f[e][w-h] for h in range(w+1))) % mod
        return out

    equations = 0
    base = {d:left(d,0) for d in degrees}
    for r in range(1,rank):
        E = {}
        for d in degrees:
            for w in range(W+1):
                residual = left(d,r)[w]
                for h,j in product(range(min(d)+1),range(w+1)):
                    residual -= E.get((h,j),0)*base[tuple(x-h for x in d)][w-j]
                residual %= mod
                if min(d)==max(d):
                    E[d[0],w] = residual
                else:
                    assert not residual, (rank, coupling,d,r,w,residual)
                    equations += 1
    print(f'N={rank}, t={t} mod {mod} (parameter {coupling}), [0,{K}]^{rank}, '
          f'omega degree <= {W}: {equations} off-diagonal pencil coefficients verified.',flush=True)


if __name__ == "__main__":
    cli = ArgumentParser(description=__doc__)
    cli.add_argument("--box",type=int,default=2)
    cli.add_argument("--omega",type=int,default=2)
    cli.add_argument("--rank",type=int,choices=(3,4),default=3)
    cli.add_argument("--coupling",nargs="+",default=["1","2","generic"])
    args = cli.parse_args()
    if min(args.box,args.omega) < 0:
        cli.error("degrees must be nonnegative")
    for coupling in args.coupling:
        run(args.box,args.omega,coupling,args.rank)
