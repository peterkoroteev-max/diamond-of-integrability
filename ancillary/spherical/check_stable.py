"""Test the determinant-free Q-shift rule for the spherical DELL current over the rationals.

Use python3 -B check_stable.py in the same directory as check_minors.py.
For this test only, T_i is a nilpotent matrix with T_i X_i = Q X_i T_i.
The two-term columns need no T_i inverse. This tests the crossed-product
cancellation and the column order, not a faithful particle representation.
"""
from functools import lru_cache
from itertools import permutations
from sympy import eye, zeros, diag, Matrix, Integer, kronecker_product
from check_minors import sign, partitions, gaps


def check(n, degree):
    q, t, v = Integer(3), Integer(2), Integer(5)
    dim = 2**n
    one, zero = eye(dim), zeros(dim)
    x = [diag(a,q*a) for a in [5,7,11][:n]]
    u = kronecker_product(*x)
    shift = Matrix([[0,1],[0,0]])
    assert all(shift*a == q*a*shift for a in x)

    @lru_cache(None)
    def col(i,k,z):
        return x[i]**k*(eye(2) + (i+2)*t**k*z*shift)

    @lru_cache(None)
    def det(indices,z):
        return sum((sign(perm)*kronecker_product(
            *(col(i,k,z) for i,k in enumerate(perm)))
            for perm in permutations(indices)), zero)*sign(indices)

    @lru_cache(None)
    def inverse(z):
        return det(tuple(range(n-1,-1,-1)), z).inv()

    @lru_cache(None)
    def B(j,z):
        if not j:
            return one
        if j<0 or j>n:
            return zero
        return inverse(z)*det(tuple(k for k in range(n,-1,-1) if k != n-j),z)

    @lru_cache(None)
    def F(z):
        return u.inv()*B(n,z)

    @lru_cache(None)
    def bar(j,z):
        if j<0 or j>n:
            return zero
        return B(n,z).inv()*B(n-j,z)

    def stable(lam):
        # No rank in this part. B, bar and F are the three input families.
        b, d = len(lam), (lam[0] if lam else 0)
        rows = tuple(range(-b,0)) + tuple(range(1,d+1))
        head = one
        for j in range(1,b+1):
            head = head*F(q**(j-1)*v*t**(-j)).inv()
        states = {0:head}
        for s in range(-b,d):
            new = {}
            for used,partial in states.items():
                h = b - bin(used & ((1<<b)-1)).count('1')
                for j,r in enumerate(rows):
                    if used & (1<<j):
                        continue
                    if r<0:
                        arg = q**(h-1)*v*t**s
                        factor = F(arg)*bar(lam[-r-1]+r-s,arg)
                    else:
                        arg = q**h*v*t**s
                        factor = B(sum(k>=r for k in lam)-r+1+s,arg)
                    if factor == zero:
                        continue
                    mask = used | (1<<j)
                    parity = bin(used >> (j+1)).count('1')
                    new[mask] = new.get(mask,zero) + (-1)**parity * partial*factor
            states = new
        return states.get((1<<len(rows))-1,zero)

    assert B(1,v)*u != u*B(1,v)
    count = 0
    for d in range(degree+1):
        for lam in partitions(d,d):
            h = gaps(n,lam)
            if len(h) != len(set(h)):
                target = zero
            else:
                keep = tuple(k for k in range(n+(lam[0] if lam else 0)-1,
                                              -len(lam)-1,-1) if k not in h)
                target = sign(h)*inverse(v)*det(keep,v)
            assert stable(lam)==target, (n,lam)
            count += 1
    print(f"N={n}, Q={q}, t={t}: {count} determinant-free minors match through degree {degree}.")


if __name__ == "__main__":
    if not __debug__:
        raise RuntimeError("Run without -O to keep checks enabled")
    for rank in (2,3):
        check(rank,8)
