#!/usr/bin/env python3
"""Exact tests of preferred lifts at the resonant divisors in ranks 2, 3, 4.

Requires Python 3 and SymPy. The input labels are A_j = height_j*(k-1).
Only differences matter. Coefficients are polynomials in a formal k over
the integers. Matrices are expanded on the whole regular representation
as elements of the permutation group algebra with one common denominator.

For each destination construct a straight gallery using auxiliary real
coordinates. Verify monotonicity, absence of denominators vanishing on
the input, expected rank losses, all adjacent transport equations after
clearing denominators, and compatibility with cyclic shift. The last
tests compare paths even when one direction crosses a singular matrix.
"""
from fractions import Fraction
from itertools import combinations, permutations, product
from random import Random
from sympy import ZZ
from sympy.polys.rings import ring

R, k = ring("k", ZZ)


def require(ok, message):
    if not ok:
        raise AssertionError(message)


def swap(seq, pos):
    return seq[:pos] + (seq[pos+1], seq[pos]) + seq[pos+2:]


def compose(p, q):
    return tuple(p[i] for i in q)


def gallery(order, shifts, rng):
    """Record cyclic moves and index swaps by sorting exact event times."""
    n = len(order)
    for trial in range(100):
        start = sorted(rng.sample(range(1, 100003), n), reverse=True)
        end = sorted(rng.sample(range(1, 100003), n), reverse=True)
        end = [100003*shifts[i]+end[order.index(i)] for i in range(n)]
        # Add coordinate zero to track crossings of an integer.
        x, y = start+[0], end+[0]
        events = []
        for i, j in combinations(range(n+1), 2):
            a, b = x[i]-x[j], y[i]-y[j]
            for m in range(min(a,b)//100003+1, max(a,b)//100003+1):
                t = Fraction(100003*m-a, b-a)
                events.append((t, i, j, 1 if b > a else -1))
        if len(set(t for t,*_ in events)) == len(events):
            return sorted(events)
    raise AssertionError("Failed to separate events")


def left(matrix, p):
    a, denominator = matrix
    return {compose(p,q):v for q,v in a.items()}, denominator


def adj(matrix, p, d):
    """Apply (d P - k)/(d-k), retaining even zero denominators for checks."""
    a, denominator = matrix
    b = {q:-k*v for q,v in a.items()}
    for q,v in a.items():
        w = compose(p,q)
        b[w] = b.get(w, R.zero) + d*v
    return {q:v for q,v in b.items() if v}, denominator*(d-k)


def equal(first, second, tag):
    a, d = first
    b, e = second
    if d == e and a == b:
        return
    for q in a.keys() | b.keys():
        require(a.get(q, R.zero)*e == b.get(q, R.zero)*d, (tag,q))


def height(order, shifts, r, s):
    return shifts[r]-shifts[s]+(order.index(r) < order.index(s))


def test(heights):
    n = len(heights)
    rng = Random(12973+n)
    identity = tuple(range(n))
    pairs = tuple((r,s) for r in identity for s in identity if heights[r]-heights[s] == 1)
    A = tuple(m*(k-1) for m in heights)
    S = [swap(identity,n-2-i) for i in range(n-1)]
    cycle = identity
    for p in S:
        cycle = compose(p,cycle)
    backward = tuple(cycle.index(i) for i in identity)

    def step_to(target, delta):
        order, shifts = identity, [0]*n
        matrix = {identity:R.one}, R.one
        total = {rs:0 for rs in pairs}
        lost = 0
        for t, i, j, direction in gallery(target,delta,rng):
            if j == n:
                if direction > 0:
                    require(i == order[0], "wrong first index")
                    matrix = left(matrix,cycle)
                    order = order[1:] + (i,)
                else:
                    require(i == order[-1], "wrong last index")
                    matrix = left(matrix,backward)
                    order = (i,) + order[:-1]
                shifts[i] += direction
            else:
                pos, last = sorted((order.index(i), order.index(j)))
                require(last == pos+1, "nonadjacent crossing")
                r, s = order[pos], order[last]
                d = A[r]+shifts[r]-A[s]-shifts[s]
                if (r,s) in total:
                    total[r,s] += 1
                if (s,r) in total:
                    total[s,r] += 1
                require(d != k, ("pole in preferred transport", target,delta))
                lost += int(d == -k)
                matrix = adj(matrix, S[pos], d)
                order = swap(order,pos)
        require((order,tuple(shifts)) == (target,delta), "endpoint")
        expected_loss = 0
        for r,s in pairs:
            final = height(target,delta,r,s)
            require(total[r,s] == abs(final - int(r<s)), "nonmonotone")
            expected_loss += int(final >= 2)
        require(lost == expected_loss, "rank loss criterion")
        a, denominator = matrix
        require(denominator and sum(a.values(),R.zero) == denominator, "trivial vector")
        sign = sum((v*(-1)**sum(q[r]>q[s] for r,s in combinations(identity,2))
                    for q,v in a.items()),R.zero)
        require((sign == R.zero) == (lost > 0), "sign line")
        return matrix, lost

    count = losses = poles = cyclic = edges = 0
    # All binary translates, all permutations, and additional longer paths.
    tests = list(product((0,1), repeat=n))
    tests += [tuple(range(n)), tuple(reversed(range(n))),
              tuple(1 if i%2 else -1 for i in identity)]
    tests = list(dict.fromkeys(tests))
    table = {}
    for delta in tests:
        for order in permutations(identity):
            M, lost = step_to(order,delta)
            table[order,delta] = M
            count += 1
            losses += int(lost>0)
    equal_values = {}
    for (order,delta), M in table.items():
        z = tuple(A[i]+delta[i] for i in order)
        # At coincident lifts the stabilizer acts identically.
        key = tuple((heights[i],delta[i]) for i in order)
        if key in equal_values:
            equal(M,equal_values[key],"repeated labels")
        equal_values[key] = M
        for i,p in enumerate(S):
            d = z[i]-z[i+1]
            step = adj(M,p,d)
            equal(step,table[swap(order,i),delta],"cleared adjacent equation")
            edges += 1
            if d == k:
                # The full numerator of the forbidden step must vanish.
                require(not step[0], "residue survived")
                poles += 1
        target = order[1:] + order[:1]
        sh = tuple(m+int(i==order[0]) for i,m in enumerate(delta))
        if (target,sh) in table:
            equal(left(M,cycle),table[target,sh],"cyclic transport")
            cyclic += 1
    require(cyclic and (not pairs or poles), "incomplete checks")
    print("N=%d heights=%s: %d galleries, %d singular endpoints, %d adjacent "
          "equations (%d pole cancellations), %d cyclic equations" %
          (n,heights,count,losses,edges,poles,cyclic),flush=True)


if __name__ == "__main__":
    for test_case in [(1,0), (2,1,0), (0,0,1), (3,2,1,0), (2,1,1,0), (1,1,0,0), (0,0,0,0)]:
        test(test_case)
