"""Exact theta certificates for the connected three-particle interval 410 to 221.

Use independent indeterminates Q,t and the modular valence bound for dominance intervals in Section 2.
The signed theta [a,b]=(Q^a t^b)^(-1/2) Theta(Q^a t^b) is odd.
All coefficients of each required elliptic order are integer Laurent polynomials.
"""
from collections import Counter
from itertools import permutations, product
from functools import reduce
from math import prod


def staircase(output, source):
    beta = tuple(a+b for a,b in zip(output, (2,1,0)))
    terms = []
    for p in set(permutations(source)):
        staircase = tuple(x-y for x,y in zip(beta,p))
        if sorted(staircase) != [0,1,2]:
            continue
        sign = (-1)**sum(a<b for i,a in enumerate(staircase) for b in staircase[i+1:])
        terms.append((sign, ''.join(str(p[staircase.index(j)]) for j in (2,1,0))))
    return sorted(terms)


def F(abc, point):
    sign, factors = 1, []
    for n,j in zip(map(int,abc),(2,1,0)):
        v = (n+point[0], j+point[1])
        if v == (0,0):
            return []
        if v < (0,0):
            sign, v = -sign, (-v[0],-v[1])
        factors.append(v)
    return [(sign,factors)]


def mul(*factors):
    return [(prod(s for s,_ in row), sum((f for _,f in row),[]))
            for row in product(*factors)]


def neg(row):
    return [(-s,f) for s,f in row]


def normalize(terms):
    collected = Counter()
    for s,f in terms:
        collected[tuple(sorted(f))] += s
    rows = [(s,Counter(f)) for f,s in collected.items() if s]
    if not rows:
        return []
    common = reduce(lambda a,b:a&b,(f for _,f in rows))
    return [(s,sorted((f-common).elements())) for s,f in rows]


def certificate(terms):
    rows=normalize(terms)
    if not rows:
        return len(rows), 0, (), 0
    def data(f):
        return len(f), tuple(sum(v[i]*v[j] for v in f) for i,j in ((0,0),(0,1),(1,1)))
    degree,G=data(rows[0][1])
    k=(G[0]+G[2]-degree)//12
    assert k>=0
    total=Counter()
    for sign,f in rows:
        assert data(f)==(degree,G)
        c={(0,0,0):1}
        for a,b in f:
            new=Counter()
            for n in range(-k-1,k+3):
                h=n*(n-1)//2
                for (i,j,l),value in c.items():
                    if i+h<=k:
                        new[i+h,j+(2*n-1)*a,l+(2*n-1)*b]+=(-1 if n%2 else 1)*value
            c=new
        for key,val in c.items():
            total[key]+=sign*val
    assert not any(total.values()), 'A nonzero Laurent coefficient remains'
    return len(rows),degree,G,k


def main():
    columns=[(4,1,0),(3,2,0),(3,1,1),(2,2,1)]
    matrix=[[staircase(k,l) for l in columns] for k in columns]
    assert matrix==[
        [[(1,'410')],[],[],[]],
        [[(-1,'140')],[(1,'320')],[],[]],
        [[(-1,'041')],[(-1,'302')],[(1,'311')],[]],
        [[(1,'104')],[(-1,'203')],[(-1,'131')],[(1,'221')]]
    ]
    a=lambda y:F(y,(0,0))
    b=lambda y:F(y,(-1,-1))
    w=lambda y:F(y,(-3,-2))
    den,num=b('320'),b('140')
    c=mul(a('041'),den)+mul(a('302'),num)
    d=neg(mul(a('104'),den,a('311')))+mul(a('203'),num,a('311'))+mul(a('131'),c)
    row3=mul(b('041'),den)+mul(b('302'),num)
    row4=(mul(b('104'),den,a('311'),a('221'))+neg(mul(b('203'),num,a('311'),a('221')))
          +neg(mul(b('131'),c,a('221')))+mul(b('221'),d))
    lower=(mul(w('221'),a('203'),a('311'))+mul(w('221'),a('302'),a('131'))
           +neg(mul(w('203'),a('311'),a('221')))+neg(mul(w('131'),a('302'),a('221'))))
    for label,terms in [('410 row 3',row3),('410 row 4',row4),('320 row 4',lower)]:
        print(label, certificate(terms))


if __name__=='__main__':
    main()
