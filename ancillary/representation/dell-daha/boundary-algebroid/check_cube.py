"""Exact three-row cube. The rational limit is the same as check_local.py.
Verify both orientations of every edge, the prefix/suffix tests, all paths,
and the change of gauge to the remaining-shift calculation.
"""
from itertools import permutations
from check_local import Rows, Frow, Trow, inverse

r = Rows(anchors=(-1, -3))
I = tuple(range(3))
words = list(permutations(I))
full = (1 << len(I)) - 1

def active(w, a):
    return tuple(i for i in w if (a >> i) & 1)

def W(w, a):
    return r.W(active(w, a))

def frame(w, a):
    return inverse(W(w, a)) + Frow(w) + Trow(w)

def edge(w, a, i):
    b = w[w.index(i)+1:]
    return inverse(W(b, a)) + (inverse(r.W([i])) if (a>>i)&1 else r.W([i])) + W(b, a)

def exchange(w, v, a):
    return inverse(W(v,a)) + Frow(v) + inverse(Frow(w)) + W(w,a)

def pending(a):
    w = active(I, full ^ a)
    return Frow(w)+Trow(w)

def gauge(w,a):
    return frame(w,a)+inverse(pending(a))

def eq(left, right):
    assert r.run(left) == r.run(right)

if __name__ == "__main__":
    edge_count, square_count, path_count, exchange_count = 0, 0, 0, 0
    for w in words:
        for a in range(full+1):
            for i in I:
                b = a ^ (1 << i)
                eq(edge(w,a,i), frame(w,a)+inverse(frame(w,b)))
                eq(gauge(w,a)+pending(a)+inverse(pending(b)),edge(w,a,i)+gauge(w,b))
                edge_count += 1
                for j in range(i+1,len(I)):
                    c = a ^ (1 << j)
                    eq(edge(w,a,i)+edge(w,b,j), edge(w,a,j)+edge(w,c,i))
                    square_count += 1
                for ix in [0,1]:
                    v = w[:ix]+w[ix:ix+2][::-1]+w[ix+2:]
                    eq(exchange(w,v,a)+edge(w,a,i), edge(v,a,i)+exchange(w,v,b))
                    exchange_count += 1
        for order in words:
            a, path = 0, []
            for i in order:
                step = edge(w,a,i)
                if order == w:
                    eq(step,r.W([i]))
                path += step
                a ^= 1 << i
            eq(path,r.W(w))
            path_count += 1
    print("Exact three-particle cube at finite anchors, all six word orders")
    print("Oriented edges, including comparison with remaining shifts:",edge_count)
    print("Square tests, including reversed directions:", square_count)
    print("Edge covariance under adjacent exchanges:", exchange_count)
    print("Corner paths checked against original word:", path_count)
    print("All checks passed.")
