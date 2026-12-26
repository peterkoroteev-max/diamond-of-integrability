"""Finite-field checks of the completed row intertwiner. Python 3.9+, no dependencies.

In the two root cones solve for the normal symbol using one Noumi-Shiraishi
equation per bidegree. Check all equations and symmetry under exchange of the
cones. Separately compare the two-row elliptic gauge with the theta product.
"""
from collections import defaultdict
from itertools import combinations, product

P, Q, t = 1000000007, 5, 3


def inv(a):
    return pow(a, -1, P)


def sub(a, b):
    return tuple(x-y for x, y in zip(a, b))


def symbol(n, bound):
    powers = sorted(product(range(bound+1), repeat=n-1), key=sum)
    zero = (0,)*(n-1)

    def terms(r):
        # Divide H_r by the spectral monomial T_1 ... T_r.
        for I in combinations(range(n), r):
            delta = tuple(sum(j >= i for j in I)-max(0, r-i) for i in range(1, n))
            shift = tuple(int(i+1 in I)-int(i in I) for i in range(n-1))
            coeff = {zero: 1}
            for j in I:
                for i in range(j):
                    if i in I:
                        continue
                    out = defaultdict(int)
                    for a, w in coeff.items():
                        for k in range(bound+1):
                            b = tuple(x+k*(i <= l < j) for l, x in enumerate(a))
                            if max(b) > bound:
                                break
                            # Coefficient of x^k in (1-tx)(1-Qx/t)/((1-x)(1-Qx)).
                            c = 1 if k == 0 else (1+Q-t-Q*inv(t))*(1-Q**k)*inv(1-Q)
                            out[b] = (out[b]+c*w) % P
                    coeff = out
            yield delta, shift, coeff

    H = {r: list(terms(r)) for r in range(1, n)}
    d = {(zero, zero): 1}

    def residual(a, b, r):
        value = 0
        for delta, shift, coeff in H[r]:
            c = sub(b, delta)
            if min(c) < 0:
                continue
            value -= d.get((a, c), 0)
            for u, w in coeff.items():
                j = sub(a, u)
                if min(j) >= 0:
                    degree = sum(x*y for x, y in zip(j, shift))
                    value += d.get((j, c), 0)*w*pow(Q, degree, P)
        return value % P

    # The constant row is fixed by normalization. The leading coefficient
    # at a nonzero position power a is Q^(-a_i)-1 for the (i+1)-st equation.
    for b in powers:
        for a in powers:
            if a != zero:
                i = next(i for i, x in enumerate(a) if x)
                d[a, b] = -residual(a, b, i+1)*inv(pow(Q, -a[i], P)-1) % P
    for a, b in product(powers, repeat=2):
        assert d.get((a, b), 0) == d.get((b, a), 0), (n, a, b)
        for r in H:
            assert not residual(a, b, r), (n, a, b, r)
    print(f"N={n}, bound {bound}, {len(powers)**2} coefficient pairs passed")
    return len(powers)**2


def gauge(order):
    # The diagonal factor j(y) must satisfy (j(Qy)/j(y))^2 = R_omega(y)/R_0(y).
    for y in (7, inv(7*Q)):
        log = [0]*(order+1)
        for m in range(1, order+1):
            q = pow(Q, m, P)
            b = (pow(t, m, P)+pow(Q*inv(t), m, P)-1-q) % P

            def kernel(x):
                return (pow(x, m, P)-pow(x, -m, P))*inv(q-1)

            for k in range(m, order+1, m):
                log[k] -= inv(m)*b*(kernel(Q*y)-kernel(y))
        exp = [1]
        for k in range(1, order+1):
            exp.append(inv(k)*sum(j*log[j]*exp[k-j] for j in range(1, k+1)) % P)

        def theta_tail(factors):
            a = [1]+[0]*order
            for u in factors:
                for v in (u, inv(u)):
                    for k in range(1, order+1):
                        for i in range(order, k-1, -1):
                            a[i] = (a[i]-v*a[i-k]) % P
            return a
        num = theta_tail((t*y, Q*y*inv(t)))
        den = theta_tail((y, Q*y))
        for k in range(order+1):
            assert sum(exp[j]*den[k-j] for j in range(k+1)) % P == num[k], (y, k)
    print(f"Both two-row gauge ratios passed through elliptic order {order}")


if __name__ == "__main__":
    count = sum(symbol(*sample) for sample in [(2, 10), (3, 5), (4, 2)])
    assert count == 2146
    print(f"All {count} normal symbol pairs passed")
    gauge(8)
