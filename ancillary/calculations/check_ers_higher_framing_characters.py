"""Compare relative Nekrasov characters symbolically in generic rank.
All framing variables, Q, kappa, and x=Q**d_i are indeterminate.
"""
from collections import Counter, defaultdict
from itertools import product
from check_ers_wilson_full_line import colors


def relative(shape, N, root):
    def ends(shape):
        C=Counter()
        for u,v in product(range(N),repeat=2):
            g=tuple(int(j==v)-int(j==u) for j in range(N))
            for side,(lam,mu) in enumerate(((shape[u],shape[v]),(shape[v],shape[u]))):
                for j,length in enumerate(lam):
                    stop=lam[j+1] if j+1<len(lam) else (0,0)
                    for i in range(j+1):
                        h=mu[i] if i<len(mu) else (0,0)
                        if side==0:
                            if (j-i-v+u)%N: continue
                            b=(stop[0]-h[0],stop[1]-h[1]);e=(length[0]-h[0],length[1]-h[1]);d=j-i
                        else:
                            if (j-i+v-u+1)%N: continue
                            b=(h[0]-length[0],h[1]-length[1]);e=(h[0]-stop[0],h[1]-stop[1]);d=i-j-1
                        C[g,d,b[0],b[1]]+=1; C[g,d,e[0],e[1]]-=1
        return C
    C=ends(shape);C.subtract(ends(tuple((((1,0),) if u==root else ()) for u in range(N))))
    groups=defaultdict(Counter)
    for (fr,d,s,j),m in C.items():
        if m: groups[fr,d,s][j]=m
    out={}
    for (fr,d,s),c in groups.items():
        n=0
        for j in range(min(c),max(c)+1):
            n+=c[j]
            if n:out[fr,d,s,j]=n
        assert not n
    return out

def test(d, i):
    N=len(d);ip=(i+1)%N; D=d[i-1]+d[ip];target=list(d);target[i]=D
    out={}
    for shape in colors(N,sum(target)):
        m=[0]*N
        for j,P in enumerate(shape):
            for k,L in enumerate(P):m[(j+k)%N]+=L
        if m!=target:continue
        long=shape[i][0] if shape[i] else 0
        src=[tuple((0,L) for L in P) for P in shape]
        src[i]=((1,long-D),)+src[i][1:]
        tails=list(shape);tails[i]=tails[i][1:]
        out[tuple(tails)]=relative(src,N,i)
    for shape,terms in out.items():
        partner=list(shape);partner[i],partner[ip]=partner[ip],partner[i]
        reflected={}
        for (fr,d,s,j),n in terms.items():
            z=list(fr);z[i],z[ip]=fr[ip]-s,fr[i]+s
            reflected[tuple(z),d+fr[i]-fr[ip]+s,s,j]=n
        assert reflected==out[tuple(partner)],shape
    print(f'N={N}, root {i+1}, stable degree {tuple(target)}: '
          f'exact character exchange on {len(out)} shapes',flush=True)


if __name__=='__main__':
    for d in [(1,2,3),(1,2,1,2),(1,1,0,1,1)]:
        for i in range(len(d)):
            test(d,i)
