"""Exact checks for the chamber test in Section 10. Work modulo omega^3 and y^3."""
from fractions import Fraction as F
from functools import lru_cache
from itertools import product
from math import prod
import json

from verify_one_row import L, inv, ns, one, plus, scale, theta, times, weight, zero


def minus(a, b):
    return plus(a, scale(b, -1))


@lru_cache(None)
def coefficient(k, u, Q, t):
    a = one
    for j in range(k):
        num = times(theta(t*Q**j), theta(u/Q**j))
        den = times(theta(Q**(j+1)), theta(t*u/Q**(j+1)))
        a = times(a, times(num, inv(den)))
    return a


def ab(u, Q, t):
    c = lambda k, v: coefficient(k, v, Q, t)
    return (plus(minus(c(2, Q*u), c(2, u)),
                 times(minus(c(1, u), c(1, Q*u)), c(1, u/Q))),
            minus(c(1, u/Q), c(1, u)))


def determinant(us, Q, t):
    a, b = zip(*(ab(u, Q, t) for u in us))
    return minus(times(minus(a[1], a[0]), minus(b[2], b[0])),
                 times(minus(b[1], b[0]), minus(a[2], a[0])))


def face_current(v, chars, Q, t):
    # x^alpha, Q^alpha_i=chars_i. Only y=x2/x1 survives on the face.
    rank = len(chars)
    c = [coefficient(k, chars[0]/chars[1], Q, t) for k in range(3)]
    result = [zero]*3
    for n in product(ns, repeat=rank):
        w = sum(map(weight, n))
        if w > L:
            continue
        # Direct leading term for each Vandermonde pair except the first.
        common = (-v)**sum(n) * prod(z**j for z, j in zip(chars,n))
        common *= prod(t**n[i] for i in range(rank) for j in range(i+1,rank) if (i,j)!=(0,1))
        a, b = t**n[0], t**n[1]
        for k in range(3):
            val = zero
            for j in range(k+1):
                coeff = a if j == k else a-b
                val = plus(val, scale(c[j], coeff*Q**((n[1]-n[0])*j)))
            result[k] = plus(result[k], (F(0),)*w+scale(val[:L+1-w], common))
    return result


def characteristic(v, chars, t):
    d = one
    for i,z in enumerate(chars):
        d = times(d,theta(v*z*t**(len(chars)-1-i)))
    return d


def check_face(rank, u, Q, t):
    chars = (2*u,F(2),F(7),F(11))[:rank]
    v0, v = F(2,7), F(4,11)
    left = face_current(v, chars, Q, t); right = face_current(v0, chars, Q, t)
    for a,b in zip(left,right):
        assert times(characteristic(v0,chars,t),a)==times(characteristic(v,chars,t),b)


if __name__=='__main__':
    Q, t = F(2,3), F(3,5)
    a = determinant((F(2),F(3),F(4)), Q, t)
    b = determinant((Q**2,Q**3,Q**4), Q,t)
    assert a[:2]==(0,F(-27295,90754092)) and b[:2]==(0,F(210235,469977552))
    assert determinant((F(2),F(3),F(4)),Q,Q)==zero
    for rank in (2,3,4):
        for u in (F(2),F(3),F(4)):
            check_face(rank,u,Q,t)
    print(json.dumps({"first_order_determinant":str(a[1]),"interior_lattice_determinant":str(b[1]),
                      "checked_ranks":[2,3,4],"elliptic_order":L,"chamber_degree":2}))
