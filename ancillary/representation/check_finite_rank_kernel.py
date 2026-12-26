"""Exact tests for the finite-rank meromorphic kernel note. Python 3.9+.
No dependencies. This tests one good reduction, not a proof over C.
All group elements are multiples of G on y^2=x^3+2x+3 mod p.
r is scaled by a constant so its value at the reflection center is 1.
"""
from collections import Counter
from itertools import combinations_with_replacement, product
from functools import lru_cache

p = 1_000_003
assert all(p % d for d in range(2, 1001))
G = (3, 6)
def add(P, R):
    if P is None:
        return R
    if R is None:
        return P
    x, y = P
    u, v = R
    if x == u and (y + v) % p == 0:
        return None
    m = ((v - y)*pow(u-x, -1, p) if x != u else
         (3*x*x+2)*pow(2*y, -1, p)) % p
    w = (m*m-x-u) % p
    return w, (m*(x-w)-y) % p

@lru_cache(None)
def pt(n):
    if n == 0:
        return None
    if n == 1:
        return G
    if n < 0:
        x, y = pt(-n)
        return x, -y % p
    R = pt(n // 2)
    return add(add(R, R), G if n % 2 else None)

half, t = 197, 1009
Q = 2*half
a, b = pt(half-t)[0], pt(half)[0]
assert a != b
@lru_cache(None)
def r(n):
    R = pt(n + half)
    if R is None:
        return 1
    x = R[0]
    return (x-a)*pow(x-b, -1, p) % p

def rank_kernel(rows):
    work, piv = [row[:] for row in rows], []
    cols = len(rows[0])
    for c in range(cols):
        k = len(piv)
        h = next((i for i in range(k, len(work)) if work[i][c]), None)
        if h is None:
            continue
        work[k], work[h] = work[h], work[k]
        inv = pow(work[k][c], -1, p)
        row = work[k] = [z*inv % p for z in work[k]]
        for i in range(k+1, len(work)):
            x = work[i][c]
            if x:
                work[i] = [(u-x*v) % p for u, v in zip(work[i], row)]
        piv.append(c)
    for f in sorted(set(range(cols)) - set(piv)):
        v = [0]*cols
        v[f] = 1
        for i in reversed(range(len(piv))):
            v[piv[i]] = -sum(a*b for a,b in zip(work[i],v)) % p
        yield v

def test_cartan():
    probes = [107, 419, 1319]
    powers = list(product(range(5),repeat=3))
    points = list(range(2301,2325))
    assert len(set(map(pt,points))) == 24
    assert pt(sum(points)) != pt(4*sum(2*v+Q for v in probes))
    def row(ij):
        i, j = ij
        X, Y, Z = [r(v-i)*r(v-j) % p for v in probes]
        return [pow(X,e,p)*pow(Y,f,p)*pow(Z,g,p) % p for e,f,g in powers]
    mat = [row(ij) for ij in combinations_with_replacement(points,2)]
    vectors = list(rank_kernel(mat))
    print("Three evaluations, 300 x 125 matrix. Rank", 125-len(vectors))
    assert len(vectors) == 1
    rel = vectors[0]
    for k in range(3):
        assert {u[k] for u,w in zip(powers,rel) if w} >= {0,4}
    pairs = [(3031+j,5012+2*j) for j in range(80)]
    for step in (0, Q, -Q, t, Q-t):
        pairs.extend((i, i+step) for i in range(8000,8030))
    for ij in pairs:
        assert sum(x*y for x,y in zip(row(ij),rel)) % p == 0
    print("Multidegree (4,4,4) checked on",len(pairs),
          "additional pairs including collisions and translates.")
    for v in probes:
        for i,j in pairs[:80]:
            assert r(v-i) == r(-Q-v+i)
            K = r(v-i)*r(v-j) % p
            moved = r(v-i-Q)*r(v-j) % p
            assert (moved*r(v-i)-K*r(v-i-Q)) % p == 0

def test_mixed():
    # Endpoints from first lowering i, then raising j. The test values
    # are chosen nonconstant. r(z)=r(-Q-z) in additive coordinates.
    v = 107
    f = lambda x: r(1601-x)
    h = lambda x: r(1617-x)
    for m in range(80):
        D = (7711+m, 8827+2*m)
        K = r(v-D[0])*r(v-D[1]) % p
        result = Counter()
        for i,j in product(range(2),repeat=2):
            mid = list(D)
            mid[i] -= Q
            finish = mid[:]
            finish[j] += Q
            F = h(mid[i]) * (r(D[1]-D[0]) if i == 0 else 1)
            E = f(mid[j]) * (r(mid[1]-mid[0]) if j == 1 else 1)
            result[tuple(finish)] += F*E*(K-r(v-mid[j])*r(v-Q-mid[i]))
        rhs = sum(f(x-Q)*h(x-Q)*r(y-x)*r(v-x)*(r(v-y)-r(v+Q-x))
                  for x,y in (D,D[::-1]))
        assert all((z-(rhs if ij == D else 0)) % p == 0
                   for ij,z in result.items())
    print("Mixed rank-two identity checked on all paths at 80 inputs.")

def test_divisors():
    # z = y/x = q^d T^e. Compute pair factors directly by their divisors.
    for a in range(1,31):
        for b in range(1,a+1):
            C = Counter()
            for i,j in product(range(a),range(b)):
                k = i-j
                if k == 0:
                    C[(1,0)] += 1
                    C[(-1,0)] += 1
                else:
                    sign = 1 if k>0 else -1
                    C[(k,0)] -= 1  # after clearing two diagonal orders
                    for u,v in [(-1,0),(0,1),(1,-1)]:
                        C[(k-sign*u,-sign*v)] += 1
            expected = Counter((d,0) for d in range(-b,a+1)
                               if d < 0 or d > a-b)
            for i,j in product(range(a-1),range(b)):
                expected[(i-j,1)] += 1
                expected[(i-j+1,-1)] += 1
            assert {k:v for k,v in C.items() if v} == dict(expected), (a,b)
    print("All cleared pair divisors checked for 465 length pairs up to 30.")

if __name__ == "__main__":
    test_cartan()
    test_mixed()
    test_divisors()
