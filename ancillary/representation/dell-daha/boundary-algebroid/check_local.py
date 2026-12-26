"""Exact boundary tests of the complete Cherednik row exchanges.

Python 3.9+ standard library. States retain every shift and permutation.
Use the trigonometric limit with theta(y)=1-y and Z_i -> 0. Setting
anchors=None also sends the flag anchors to infinity (monic limit).
"""
from collections import defaultdict
from fractions import Fraction as F
from math import prod


class Rows:
    def __init__(self, n=(1, 2, -1), x=(1, 3, 5), t=2, q=7, anchors=None):
        self.n, self.x = n, tuple(map(F, x))
        self.t, self.q = F(t), F(q)
        self.b = () if anchors is None else tuple(map(F, anchors))
        self.seed = tuple((j, 0) for j in range(len(n)))

    def value(self, entry):
        j, e = entry
        return self.x[j] * self.q**e

    def shift(self, data, i, sign):
        return {a[:i]+((a[i][0], a[i][1]+sign*self.n[i]),)+a[i+1:]: w
                for a,w in data.items()}

    def A(self, data, i, inv=False):
        T = self.t**self.n[i]
        def h(j, y):
            return prod((1-y/b for b in self.b[:j]), start=F(1))

        def d(y):
            return h(i,T*y)/h(i,y)

        def f(y):
            return h(i+1,y)/h(i,T*y)

        data = {a: w*f(self.value(a[i]))*(1 if inv else d(self.value(a[i])))
                for a,w in data.items()}
        for j in (reversed(range(i+1,len(self.n))) if inv else range(i+1,len(self.n))):
            out = defaultdict(F)
            for a,w in data.items():
                u = self.value(a[i])/self.value(a[j])
                b = list(a)
                b[i], b[j] = b[j], b[i]
                r = 1/T if inv else T
                out[a] += w*(1-r*u)/(1-u)
                out[tuple(b)] += w*(r-1)/(1-u)
            data = {a:w for a,w in out.items() if w}
        return {a:w/f(self.value(a[i]))/(d(self.value(a[i])) if inv else 1)
                for a,w in data.items()}

    def run(self, word):
        data = {self.seed:F(1)}
        for op,i in word:
            if op in ('A','a'):
                data = self.A(data,i,inv=op=='a')
            elif op in ("T","t"):
                data = self.shift(data,i,1 if op=='T' else -1)
            else:
                raise ValueError(op)
        return data

    @staticmethod
    def P(i,j):
        return [('A',j),('A',i),('a',j),('a',i)]

    @staticmethod
    def Z(i,j):
        return [('t',i),('a',i),('t',j),('A',i),('T',j),('T',i)]

    @staticmethod
    def W(order):
        return [(op,i) for i in order for op in ('A','T')]


def frozen(obj,kind):
    crossing = getattr(obj,kind)
    w = [(0,1),(0,2),(1,2)]
    L,R = [obj.run([step for i,j in path for step in crossing(i,j)])
           for path in (reversed(w),w)]
    diff = {a:L.get(a,0)-R.get(a,0) for a in set(L)|set(R)}
    diff = {a:w for a,w in diff.items() if w}
    print('  Frozen',kind,'nonzero defect entries:',len(diff))
    return diff


def inverse(word):
    return [(op.swapcase(),i) for op,i in reversed(word)]


def Frow(order):
    return [('A',i) for i in order]


def Trow(order):
    return [('T',i) for i in order]


def Hrow(order):
    # H_w = G_w^{-1} in the earlier exchange note.
    return inverse(Rows.W(order)) + Frow(order) + Trow(order)


def contextual(order,r,side):
    # Explicit transitions for a swap after prefix a and before suffix b.
    a,u,b = order[:r], order[r:r+2], order[r+2:]
    v = u[::-1]
    mid = Frow(v) + inverse(Frow(u))
    if side == 'P':
        return Frow(a) + mid + inverse(Frow(a))
    assert side == 'Z'
    return (inverse(Rows.W(b)) + inverse(Rows.W(v)) + Hrow(a)
            + inverse(Trow(a)) + mid + Trow(a)
            + inverse(Hrow(a)) + Rows.W(u) + Rows.W(b))


def braid(side,path):
    order = (0,1,2)
    word = []
    for r in path:
        word = contextual(order,r,side) + word
        order = order[:r] + order[r:r+2][::-1] + order[r+2:]
    assert order == (2,1,0)
    return word


def check_corrected(obj):
    # Raw operator products are used, so all intermediate Q shifts remain.
    paths = [(0,1,0), (1,0,1)]
    a, b = (0,1,2), (2,1,0)
    for i,j in ((0,1),(1,2),(0,2)):
        assert obj.run(obj.P(i,j)+Rows.W((i,j))) == obj.run(Rows.W((j,i))+obj.Z(i,j))
        assert obj.run(obj.P(i,j)) == obj.run(contextual((i,j),0,'P'))
        assert obj.run(obj.Z(i,j)) == obj.run(contextual((i,j),0,'Z'))
    for side,frame in [('P',Frow),('Z',Hrow)]:
        ans = obj.run(frame(b) + inverse(frame(a)))
        for path in paths:
            assert obj.run(braid(side,path)) == ans
        print('  Corrected',side,'both paths equal direct transition;',
              len(ans),'supports.')
    assert obj.run(braid('P',paths[0])+Rows.W(a)) == obj.run(Rows.W(b)+braid('Z',paths[1]))
    print('  Corrected 123 to 321 boundary square: exact.')


def witness(diff, arg, expected):
    assert diff[arg] == expected
    print('  Witness',tuple((i+1,e) for i,e in arg),':',diff[arg])


if __name__=='__main__':
    print('D(H) = H23 H13 H12 - H12 H13 H23. Each pair (i,e) denotes Q^e x_i.')
    print('Modes (1,2,-1), x=(1,3,5), t=2, Q=7')
    print('Three particles, monic boundary')
    r = Rows()
    assert not frozen(r,'P')  # A3 is 1
    witness(frozen(r,'Z'), ((1,1),(0,1),(2,-2)), F(-187425,145408))
    check_corrected(r)
    print('Three particles, finite anchors b=(-1,-3), p and kappa tend to zero')
    r = Rows(anchors=(-1,-3))
    witness(frozen(r,'P'), r.seed, F(1629728426467,646568738816))
    witness(frozen(r,'Z'), ((1,1),(0,2),(2,-3)), F(3270375,399872))
    check_corrected(r)
    print('Four particles, monic boundary, x4=11 and n4=0')
    r = Rows(n=(1,2,-1,0),x=(1,3,5,11))
    witness(frozen(r,'P'), r.seed, F(-86691,4096))
