"""Check the generic two-particle spectral-lattice construction by exact evaluation."""
from fractions import Fraction as F
from itertools import product
import json
from verify_one_row import L, zero, plus, scale, times
from check_ers_mirror_pieri import row_coefficients


def moves(d, Q, t):
    c = row_coefficients(d, Q, t)
    A = []
    for k in range((d+1)//2+1):
        v = plus(c[k] if k <= d else zero, c[k-1] if k else zero)
        for j in range(k):
            v = plus(v, scale(times(A[j], row_coefficients(d+1-2*j, Q, t)[k-j]), -1))
        A.append(v)
    return A


def wave(m, n, Q, t, x, y):
    coefs = row_coefficients(m-n, Q, t)
    val = zero
    for k, a in enumerate(coefs):
        val = plus(val, scale(a, x**(m-k)*y**(n+k)))
    return val


def check(Q, t, x, y, d, n):
    m = n+d
    val = zero
    for j, A in enumerate(moves(d, Q, t)):
        val = plus(val, times(A, wave(m+1-j, n+j, Q,t,x,y)))
    assert val == scale(wave(m,n,Q,t,x,y), x+y)
    assert wave(m+1,n+1,Q,t,x,y) == scale(wave(m,n,Q,t,x,y),x*y)


if __name__ == '__main__':
    count=0
    for Q,t in ((F(2,3),F(3,5)),(F(3,4),F(5,7))):
        for (x,y),d,n in product(((F(2),F(7)),(F(4),F(3))),range(9),(-1,0,2)):
            check(Q,t,x,y,d,n)
            count+=1
    assert moves(3,F(2,3),F(3,5))[2][1] == F(1007,192456)
    print(json.dumps({"two_operator_lattice_checks":count,"elliptic_order":L,"largest_row":8}))
