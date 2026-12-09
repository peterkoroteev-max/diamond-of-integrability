"""Exact rational function identities for the rank-two Laumon wave modulo p^2.

Run with Python 3 and SymPy. The indeterminate x stands for Q**m,
so the main identity covers every relative exponent m >= 2 at once.
"""
from sympy import QQ
from sympy.polys.fields import field

K, a, Q, t, x = field("a,Q,t,x", QQ)
beta = Q / t


def h(y):
    return (1 - beta*y)/(1 - y)


def d(y):
    return (1-beta)*y/((1-y)*(1-beta*y))


def R(y):
    return h(1/y)*h(a/y)/beta


def g(y):
    return h(1/Q)/beta**2 * (
        h(a)*h(1/(Q*y))*h(y/a) + h(a/(Q*y))*h(y)*h(1/a)
        - h(1/Q)*h(1/a)*h(a)
        + (1-beta)*(h(a)*h(1/(a*Q))*(d(a/y)-d(a))
                    + h(a/Q)*h(1/a)*(d(1/y)-d(a/Q))))


def A(j,y):
    return a*t**j/y+t**(-j)*y-a-1


bminus = h(1/Q)*h(1/(a*Q))/beta
e = a*(a+1)*(Q-t)**2*(t-1)**2/(t**2*(a-Q)*(a*Q-1))
assert A(0,x)*R(x) == A(-1,x/Q)
assert A(0,1/Q)*bminus == A(1,1)
assert e == -A(-1,1/Q)*bminus-A(1,Q)*R(Q)
assert A(0,Q)*R(Q)*g(Q) == A(1,Q**2)*R(Q**2)*R(Q) + e*(R(Q)-1)
assert (A(0,x)*(g(x)-g(x/Q)) - A(1,Q*x)*R(Q*x)
        + A(-2,x/Q**2)/(R(x)*R(x/Q)) - e*(1-1/R(x))) == 0
print("The zero-winding identity, three boundary identities, and unrestricted")
print("first-winding recurrence all hold over Q(a,Q,t,x).")

# Independently expand the two products of Definition 1.1 before taking a
# limit. A triple denotes the argument a**i * Q**j * kappa**k of h.
# Compare multisets with multiplicities, retaining negative multiplicities
# for denominator factors. This uses exact exponents for unrestricted
# a,Q,t,kappa at each of the following row lengths.
from collections import Counter
from fractions import Fraction as F
from check_ers_shiraishi_wave import factors


def q_exponent(v):
    v = F(v)
    assert v.numerator.bit_count() == v.denominator.bit_count() == 1
    return v.numerator.bit_length() - v.denominator.bit_length()


def raw(shapes):
    out = Counter()
    for i in range(2):
        for j in range(2):
            for w, k in factors(shapes[i], shapes[j], j-i, 2, F(2)):
                out[(i-j, q_exponent(w), k)] += 1
    return out


for m in range(1, 15):
    base = raw(((m,), ()))
    assert base == Counter([(0,-j,0) for j in range(1,m+1)]
                           + [(1,-j,-1) for j in range(1,m+1)])
    base[(0,-1,0)] += 1
    rows = [
        (((m+1,), (1,)),
         [(1,0,-1), (0,-m-1,0), (-1,m,-1)], []),
        (((m,), (1,1)),
         [(0,0,-2), (1,0,-1), (-1,-1,-1), (1,-m,1)], [(1,-m,-1)]),
        (((m+1,1), ()),
         [(1,-m-1,-1), (0,m,-2), (-1,0,1)], []),
        (((m,1,1), ()),
         [(0,0,-2), (1,-1,-3), (-1,0,1), (0,-m,2)], [(0,-m,0)]),
    ]
    for shapes, num, den in rows:
        expected = base.copy()
        expected.update(num)
        expected.subtract(den)
        assert raw(shapes) == expected, (m,shapes,raw(shapes),expected)
# The endpoint m=0 has three diagrams; the f_{-1} endpoint has one.
base = Counter([(0,-1,0)])
for shapes, left in [
    (((1,), (1,)), [(0,-1,0), (-1,0,-1), (1,0,-1)]),
    (((1,1), ()), [(0,0,-2), (-1,0,1), (1,-1,-1)]),
    (((), (1,1)), [(0,0,-2), (1,0,1), (-1,-1,-1)]),
    (((), (1,)), [(-1,-1,-1)]),
]:
    assert raw(shapes) == base + Counter(left)
print("Direct Nekrasov-factor comparisons pass separately for all four shapes")
print("at m=1,...,14 and for every endpoint shape, with kappa unspecialized.")
