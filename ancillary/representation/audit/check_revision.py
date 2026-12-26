"""Independent finite checks for the v2-r1 representation results.

Run python3 -B check_revision.py with assertions enabled. Only the standard
library is needed. These checks use the formulas of the manuscript.
The all-rank proofs and the scope of each result are given there.
"""
from fractions import Fraction as F
from itertools import permutations
from math import factorial, prod


def reciprocal(a):
    assert a[0] == 1
    b = [F(1)]
    for m in range(1, len(a)):
        b.append(-sum(a[i] * b[m-i] for i in range(1, m+1)))
    return b


def check_jet(k, degree=28):
    # The rank-two reflected equation and the scalar ODE in Section 10.
    # C(d)=d/(1-exp(-d)), W(d)=d^2/(4*sinh(d/2)^2).
    C = reciprocal([F((-1)**j, factorial(j+1)) for j in range(degree+1)])
    W = reciprocal([F(2, factorial(2*j+2)) for j in range(degree//2+1)])
    f, a = [F(1)], [F(1)]
    for j in range(1, degree+1):
        f.append(k*sum(C[i]*(-1)**(j-i)*f[j-i] for i in range(1, j+1))
                 / (j+k*(1-(-1)**j)))
    for m in range(1, degree//2+1):
        a.append(k*(k-1)*sum(W[i]*a[m-i] for i in range(1, m+1))
                 / (2*m*(2*m-1+2*k)))
    assert a == f[::2] and a[1] == -k*(k-1)/(24*(1+2*k))
    print(f"Jet k={k}, through degree {degree}, quadratic coefficient {a[1]}")


def check_degrees():
    # Eulerian recursion, with an independent enumeration through eight letters.
    a = [1]
    for n in range(2, 11):
        if n > 2:
            a = [(j+1)*(a[j] if j < len(a) else 0)
                 + (n-1-j)*(a[j-1] if j else 0) for j in range(n-1)]
        if n <= 9:
            direct = [0]*(n-1)
            for w in permutations(range(n-1)):
                direct[sum(i > j for i, j in zip(w, w[1:]))] += 1
            assert a == direct
        assert n*sum(a) == factorial(n) and a == a[::-1]
        degree = sum(n*(n-1-j)*x for j,x in enumerate(a))
        assert degree == n*factorial(n)//2
        print(f"N={n}, degree {degree} on the Abel fiber")


def check_obstruction(Q, t):
    # Compare rotating the first variation and the isolated expression
    # in Appendix E at momentum parameter zero.
    def R(x):
        return (1-t*x)*(1-Q*x/t)/((1-x)*(1-Q*x))

    c = (1-Q/t)*(1-t)/(Q-1)

    def eta(y, i):
        return c*y[i]*(prod(R(v/y[i]) for j,v in enumerate(y) if j != i)
                       - prod(R(y[i]/v) for j,v in enumerate(y) if j != i))

    for n in range(2, 7):
        y = tuple(map(F, [11, 13, 17, 19, 23, 29][:n]))
        assert sum(eta(y,i)/y[i] for i in range(n)) == 0
        diff = eta((y[-1]/Q,)+y[:-1], 1) - eta(y, 0)
        u = y[-1]/y[0]
        A = prod(R(v/y[0]) for v in y[1:-1])
        B = prod(R(y[0]/v) for v in y[1:-1])
        assert diff == c*y[0]*((A+B)*R(u/Q)-A*R(u)-B*R(u/Q**2))
        assert diff != 0
        if (n,Q,t) == (2,2,3):
            assert (eta(y,0),diff) == (F(25168,405),-F(147862,1395))
    print(f"Cyclic defect and product constraint at Q={Q}, t={t}, ranks 2-6")


def check_conjugation(n, order=4):
    # Finite permutation orbit. Conjugate a known diagonal family by a
    # power series, then recover the tuple using the coefficient recursion.
    points = list(permutations(range(2,n+2)))
    m = len(points)
    def matrix(f):
        return [[F(f(i,j)) for j in range(m)] for i in range(m)]
    zero = matrix(lambda i,j: 0)
    one = matrix(lambda i,j: i == j)
    def mul(a,b):
        cols = list(zip(*b))
        return [[sum(x*y for x,y in zip(row,col)) for col in cols] for row in a]
    def series_mul(a,b):
        result = []
        for j in range(order+1):
            parts = [mul(a[i],b[j-i]) for i in range(j+1)]
            result.append(matrix(lambda u,v: sum(M[u][v] for M in parts)))
        return result
    def conjugate(a, d, r):
        left, right = [one]+[zero]*order, [one]+[zero]*order
        left[r] = d
        for j in range(r,order+1,r):
            tmp = mul(d,right[j-r])
            right[j] = matrix(lambda u,v: -tmp[u][v])
        return [series_mul(series_mul(left,x),right) for x in a]

    start = [[matrix(lambda i,j: (i == j)*points[i][a]**(k+1))
              for k in range(order+1)] for a in range(n)]
    W = conjugate(start, matrix(lambda i,j: (2*i+3*j+1)%7), 1)
    for r in range(1,order+1):
        def correction(i,j):
            if i == j:
                return 0
            steps = [points[j][a]-points[i][a] for a in range(n)]
            values = {-W[a][r][i][j]/s for a,s in enumerate(steps) if s}
            assert len(values) == 1
            d = values.pop()
            assert all(W[a][r][i][j]+d*s == 0 for a,s in enumerate(steps))
            return d
        W = conjugate(W, matrix(correction), r)
    assert W == start
    print(f"Simultaneous normal form on {m} orderings through degree {order}")


if __name__ == "__main__":
    if not __debug__:
        raise SystemExit("Enable Python assertions.")
    for k in [F(2,5),F(5,3)]:
        check_jet(k)
    check_degrees()
    for Q,t in [(F(2),F(3)), (F(3,5),F(7,4)), (F(4,3),F(5,2))]:
        check_obstruction(Q,t)
    for n in (2,3):
        check_conjugation(n)
