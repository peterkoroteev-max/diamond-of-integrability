"""Exact tests of the Calogero-Moser chamber comparison in ranks 2, 3 and 4.

The chamber has Y_1 >> ... >> Y_N. A tuple m of simple-root coefficients
represents mu=sum m_i(e_i-e_{i+1}), and the corresponding shift is U^(-mu).
Only the quadratic equation is used to build the normalized coefficients.
The remaining tests use all minuscule difference equations, the matching
formula for all differential integrals and simultaneous rescaling. The Gamma
prefactor is handled by exact ratios. Standard Python 3.10+, no dependencies.
"""
from fractions import Fraction as F
from functools import cache
from itertools import combinations, product
from math import prod


def root(m):
    return tuple(a-b for a,b in zip(m+(0,), (0,)+m))


def remove(m, i, j, a):
    return m[:i]+tuple(v-a for v in m[i:j])+m[j:]


@cache
def coefficient(c, h, g, m):
    """Divide by the leading Gamma product before solving the recurrence."""
    if not any(m):
        return F(1)
    mu = root(m)
    den = sum(h*d*(h*d-2*x) for x,d in zip(c,mu))
    assert den, (c,h,g,m)
    total = sum(a*coefficient(c,h,g,remove(m,i,j,a))
                for i,j in combinations(range(len(c)),2)
                for a in range(1, 1+min(m[i:j])))
    return F(2*g*(g-h)*total, den)


def gamma_ratio(c, h, g, I):
    """Product Gamma((c_i-c_j)/h)/Gamma((c_i-c_j+g)/h), shifted by h 1_I."""
    ratio = F(1)
    for i,j in combinations(range(len(c)),2):
        u = c[i]-c[j]
        if i in I and j not in I:
            ratio *= F(u,u+g)
        if j in I and i not in I:
            ratio *= F(u-h+g,u-h)
    return ratio


def difference(c, h, g, m, r):
    # Compare the coefficient of U^(e_1+...+e_r-mu). Every needed lower
    # coefficient lies in the chosen truncation, even on the chamber walls.
    N = len(c)
    left = right = F(0)
    for I in combinations(range(N),r):
        p = tuple(m[j-1]-min(j,r)+sum(i<j for i in I) for j in range(1,N))
        if min(p)<0:
            continue
        shifted = tuple(x+h*(i in I) for i,x in enumerate(c))
        weight = prod(F(c[i]-c[j]+g,c[i]-c[j])
                      for i in I for j in range(N) if j not in I)
        left += weight*gamma_ratio(c,h,g,I)*coefficient(shifted,h,g,p)
        right += coefficient(c,h,g,p)
    assert left == right, ("difference",c,h,g,m,r,left,right)


def differential(c, h, g, m, r):
    # Multiply F by the anti-image of the matching integral. Each matched
    # pair consumes a positive multiple of its root from m. Unmatched
    # vertices give coordinates translated by the incoming shift of F.
    shifted = tuple(x-h*d for x,d in zip(c,root(m)))

    def matching(I,p):
        if not I:
            return coefficient(c,h,g,p)
        i = I[0]
        ans = shifted[i]*matching(I[1:],p)
        for k,j in enumerate(I[1:],1):
            other = I[1:k]+I[k+1:]
            for a in range(1,1+min(p[i:j])):
                ans += g*(g-h)*a*matching(other,remove(p,i,j,a))
        return ans

    lhs = sum(prod(row) for row in combinations(c,r))*coefficient(c,h,g,m)
    rhs = sum(matching(I,m) for I in combinations(range(len(c)),r))
    assert lhs == rhs, ("differential",c,h,g,m,r,lhs,rhs)


def check(c, h=23, g=7, height=5):
    N = len(c)
    tests = dilations = 0
    for m in product(range(height+1), repeat=N-1):
        if sum(m) > height:
            continue
        for r in range(1,N+1):
            difference(c,h,g,m,r)
            differential(c,h,g,m,r)
            tests += 1
        for n in (-2,-1,2):
            # The two series for negative n use the reversed cone.
            scaled = tuple(F(x,n) for x in c)
            assert coefficient(scaled,h,g,m) == coefficient(c,n*h,n*g,m)
            dilations += 1
    print(f"N={N}, height <= {height}: {tests} difference, "
          f"{tests} differential, {dilations} dilation tests passed")


if __name__ == "__main__":
    for N in (2,3,4):
        check((1088,823,521,113)[:N])
