#!/usr/bin/env python3
"""Tests of the parallel periods, dilation cocycle and quadratic growth bound.

Requires mpmath. Track each assignment and each integer shift independently.
The direct braid words are compared to a single simultaneous crossing for
a prefix of particles. No support cutoff is used in the direct calculation.
The Gaussian test isolates the position and spectral exponentials, not the
other factors of the interlacing integral.
"""
from collections import defaultdict
from functools import lru_cache
from itertools import combinations, permutations, accumulate
import mpmath as mp

mp.mp.dps = 50
I = mp.j * mp.pi
L = mp.mpc('-1.77', '.34')
ell = -L.real
U = tuple(mp.mpc(a,b) for a,b in
          [('.25','.077'),('-.16','-.045'),('.42','.18'),('-.31','-.14')])
tolerance = mp.mpf('1e-34')


def bin2(n):
    return n*(n-1)//2


def majorized(a, t):
    x,y = [list(accumulate(sorted(z, reverse=True))) for z in (a,t)]
    return x[-1] == y[-1] and all(i <= j for i,j in zip(x,y))


def check(N,b):
    k = b+1
    u = U[:N]
    rows = tuple(permutations(tuple((i,0) for i in range(N))))
    worst = defaultdict(float)
    counts = defaultdict(int)
    def compare(tag,x,y):
        d = abs(x-y)/max(1,abs(x),abs(y))
        assert d < tolerance, (tag,d,x,y)
        worst[tag] = max(worst[tag],d)
        counts[tag] += 1

    def value(j):
        return u[j[0]]-b*j[1]

    @lru_cache(None)
    def pair(a,c,eps):
        d = value(a)-value(c)
        return (mp.exp(-eps*I*d)*mp.sinpi(k)/mp.sinpi(d),
                mp.sinpi(d+k)/mp.sinpi(d))

    @lru_cache(None)
    def cyclic(w):
        last = w[-1]
        new = (last[0],last[1]+1)
        fac = mp.exp(L*value(last))
        for slot in w[:-1]:
            fac /= pair(new,slot,1)[1]
        return (new,)+w[:-1],fac

    def apply(w0,word):
        a = {w0:mp.mpc(1)}
        for i in word:
            q = defaultdict(mp.mpc)
            for w,c in a.items():
                if i==0:
                    v,r = cyclic(w)
                    q[v] += c*r
                else:
                    t = abs(i)-1
                    j,l = w[t:t+2]
                    d,s = pair(j,l,1 if i>0 else -1)
                    q[w] += c*d
                    q[w[:t]+(l,j)+w[t+2:]] += c*s
            a = q
        return a

    # A signed integer abbreviates B_i^+ or B_i^-, zero denotes C.
    def R(i):
        return list(range(i+1,N))+[0]+list(range(-1,-i-1,-1))

    def support(w0,t,direct):
        result = apply(w0,direct)
        for w,z in result.items():
            m = tuple(j for i,j in sorted(w))
            if not majorized(m,t):
                compare('support',z,0)
            elif abs(z)>tolerance:
                assert sum(x*x for x in m) <= sum(x*x for x in t)
                counts['terminal'] += 1
        return result

    for r in range(1,N+1):
        prefix = [i for s in range(r,0,-1)
                  for i in range(s,s+N-r)] + [0]*r
        for J in combinations(range(N),r):
            t = [int(i in J) for i in range(N)]
            direct = sum((R(i) for i in J),[])
            for w in rows:
                a = support(w,t,direct)
                if J == tuple(range(r)):
                    c = apply(w,prefix)
                    for v in a.keys() | c.keys():
                        compare('prefix',a.get(v,0),c.get(v,0))
    for t in ([2,1,1,0][:N],[1,0,2,1][:N],[1,2,1,2][:N]):
        support(rows[0],t,sum((R(i)*p for i,p in enumerate(t)),[]))

    # The nth dilate uses the primitive shift nb and the factor
    # exp(b*n^2*x + b*L*bin2(n)). Iterate at a second scale.
    for n,m in [(2,3),(3,4),(7,5)]:
        x = mp.mpc('.017','.11')
        nested = mp.fprod(mp.exp(b*(n*n*(m*x+L*j)+L*bin2(n))) for j in range(m))
        compare('dilation',nested/mp.exp(b*((n*m)**2*x+L*bin2(n*m))),1)
        assert m*bin2(n)+n*n*bin2(m)==bin2(n*m)
        # First-turn characters compose under division of the labels.
        for label in u:
            primitive = mp.exp(2*I*label/(n*m))
            compare('dilation',(primitive**n)**m,mp.exp(2*I*label))

    # The first period raises the affine projection by a phase at each
    # cyclic step. Check the phase on every terminal assignment.
    for i in range(N):
        r = rows[0]
        for v,amplitude in apply(r,[0]*3).items():
            t = (i-3) % N
            hits = sum((i-j)%N==0 for j in range(3))
            compare('mixed',amplitude*mp.exp(2*I*value(v[i])),
                    amplitude*mp.exp(2*I*(value(r[t])-b*hits)))

    # Test the exponential decomposition and upper bound for many scales.
    a = (mp.mpf(0),mp.sqrt(2)/3,mp.sqrt(3)/2,mp.sqrt(5)/2)[:N]
    spread = sum((t-sum(a)/N)**2 for t in a)
    for n in (1,3,7,17,29,67):
        t = tuple(int(mp.floor(n*q)) for q in a)
        rr = tuple((n*q-j)*L for q,j in zip(a,t))
        m = list(t)
        while True:
            assert majorized(m,t)
            pos = sum(b*(rr[i]+j*L) for i in range(N) for j in range(t[i]))
            lab = sum(L*(u[i]/n-j*b) for i in range(N) for j in range(m[i]))
            quad = ell*b*(sum(j*j for j in m)-sum(j*j for j in t))/2
            rem = sum(b*j*y.real for j,y in zip(t,rr))+sum((L*j*y/n).real for j,y in zip(m,u))
            compare('exponent',(pos+lab).real,quad+rem)
            # Rounding n*a to floor(n*a) changes the variance by O(n).
            bound = max(0,-b)*ell*(n*n*spread+2*n*sum(a)+N)/2
            assert quad <= bound+tolerance
            if max(m)-min(m)<=1:
                break
            lo,hi=m.index(min(m)),m.index(max(m))
            m[lo]+=1
            m[hi]-=1
    print(f'N={N}, k={mp.nstr(k,6)}, supported entries={counts["terminal"]}, '
          f'other entries={counts["support"]}, '
          f'largest scaled errors '+', '.join(f'{key}={mp.nstr(worst[key],4)}'
                                          for key in sorted(worst)),flush=True)


if __name__=='__main__':
    for rank in (2,3,4):
        for sign in (-1,1):
            check(rank,sign*mp.sqrt(2)/6)
