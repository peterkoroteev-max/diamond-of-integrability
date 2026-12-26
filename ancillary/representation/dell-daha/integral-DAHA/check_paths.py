"""Exact finite tests of charges and of the sorting paths. Integers only."""
from itertools import product, combinations

def compositions(n):
    if n == 0:
        yield ()
    for j in range(1,n+1):
        for tail in compositions(n-j):
            yield (j,)+tail

def charges(n):
    for a in product(range(-2,4),repeat=n):
        # A change of one is already paid for by a numerator.
        slots = [i if a[i]>=2 else i+1 for i in range(n-1) if a[i]-a[i+1]>=2]
        assert len(slots)==len(set(slots))
        assert all(a[i]>=2 or a[i]<=-1 for i in slots)
        assert len(slots)<=sum(j*(j-1)//2 for j in a)
    return 6**n

def path(m):
    color = [c for c,n in enumerate(m) for _ in range(n)]
    order = list(range(len(color)))
    h = [16*i for i in order]
    pairs = list(combinations(order,2))
    cost = moves = 0

    def step(*factors):
        nonlocal moves
        for i,j in pairs:
            if color[i]==color[j]:
                assert abs(h[i]-h[j])>10
        for f in factors:
            for i,j in pairs:
                if h[i]==h[j]:
                    # Q exponent zero. Compare t exponents.
                    assert color[i]!=color[j]
                    assert color[i]+f.get(i,0)!=color[j]+f.get(j,0)
            for i,a in f.items():
                h[i]+=a
        moves+=1

    while True:
        k=next((j for j in range(len(order)-1) if color[order[j]]<color[order[j+1]]),None)
        if k is None:
            break
        i,j=order[k:k+2]
        left,right=h[i],h[j]
        assert right-left==16
        while h[i]<left+7:
            step({i:1})
        while h[j]>left+8:
            step({j:-1})
        if color[i]+1==color[j]:
            # The two factors of the order-one coefficient.
            assert h[i]-h[j]==-1
            step({i:1,j:-1},{i:1})
            cost+=1
        while h[i]<right:
            step({i:1})
        while h[j]>left:
            step({j:-1})
        order[k:k+2]=j,i
    assert cost==sum(a*b for a,b in zip(m,m[1:]))
    assert cost<=sum(m)**2//4
    return moves,cost

if __name__=='__main__':
    for n in range(2,8):
        print('N =',n,'charge assignments',charges(n))
    for n in range(2,10):
        paths=[path(m) for m in compositions(n)]
        print('N =',n,'profiles',len(paths),'moves',sum(a for a,b in paths),
              'max order',max(b for a,b in paths))
        assert max(b for a,b in paths)==n*n//4
    print('PASS')
