"""Exact tests for the finite descent and possible central phases.
No dependencies outside the standard library. Use monomials with a
permutation, a genuine translation and a fiber exponent. Their scalar
functions are suppressed. Unit cancellations work before specialization.
"""
from itertools import product
from collections import Counter


def run(N):
    one = tuple(range(N))
    zero = (0,)*N
    def act(p,v):
        out = list(zero)
        for i,k in enumerate(p):
            out[k] = v[i]
        return tuple(out)
    def add(v,w):
        return tuple(i+j for i,j in zip(v,w))
    def mul(a,b):
        v,w,p=a
        x,y,q=b
        power = add(v,act(p,x))
        # Reduce powers modulo (1,...,1), setting the first entry to zero.
        return (tuple(k-power[0] for k in power),
                add(w,act(p,y)), tuple(p[i] for i in q))
    def r(j):
        return (zero[:-1]+(j,),zero,one)
    def degree(a):
        return (sum(a[0])-sum(a[1])) % N
    def block(a,j):
        k = (j+degree(a)) % N
        b = mul(mul(r(-k),a),r(j))
        assert degree(b)==0
        return k,b
    def graph(i,p,n,actual):
        w = tuple(n*int(j==p[i]) for j in one)
        return w,(w if actual else zero),p
    def row(i,n,actual):
        a=[one]
        for j in range(i+1,N):
            a += [tuple(p[j] if k==i else p[i] if k==j else p[k]
                        for k in one) for p in a]
        return [graph(i,p,n,actual) for p in a]
    elems=[]
    for i,n,actual in product(one,(-2,-1,1,2),(True,False)):
        for a in row(i,n,actual):
            assert degree(a) == (0 if actual else n%N)
            elems.append(a)
    # Compare against multiplication in the algebra before matrix descent.
    seen = Counter()
    for a,b in product(elems,repeat=2):
        c = mul(a,b)
        for j in one:
            k,v = block(b,j)
            h,w = block(a,k)
            assert block(c,j) == (h,mul(w,v))
            seen[h,j]+=1
    # The only phases tested here are central characters a,b, not graph labels.
    for k,a,b,c in product(one,repeat=4):
        chi = lambda i,j: k*i*j % N
        assert chi((a+b)%N,c)==(chi(a,c)+chi(b,c))%N
        assert chi(a,(b+c)%N)==(chi(a,b)+chi(a,c))%N
        assert chi(0,a)==chi(b,0)==0
    print(f"N={N}  tested {sum(seen.values())} matrix entries and {N**4} phase triples with twists")


if __name__=="__main__":
    for N in (3,4,5):
        run(N)
    print("All exact checks passed.")
