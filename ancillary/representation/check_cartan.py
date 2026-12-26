"""Numerical checks of the left KS pencil, Cartan moments and both root minors.

Run with Python 3 and mpmath. Apply the two minors to degree 3 before twisting.
The finite sums and sample parameters give a regression check, not a proof.
"""
from functools import lru_cache
from itertools import combinations_with_replacement, permutations
from mpmath import mp

mp.dps = 60
Q, t, w, v = map(mp.mpf, ("0.67", "0.81", "0.003", "0.37"))


@lru_cache(None)
def jacobi(x):
    # Coefficients of (-z)^k in Theta_w(z*x).
    return {k: w ** (k * (k - 1) // 2) * x**k for k in range(-6, 8)}


def theta(x):
    return mp.fsum((-1)**k * a for k, a in jacobi(x).items())


def alternant(rows, cols, omit):
    # Input m_lambda. Output coefficient of x^(mu+staircase) in the
    # alternating numerator. The common output basis cancels in left ratios.
    n = len(rows[0])
    modes = {k: mp.matrix(len(rows), len(cols)) for k in range(-6*n, 7*n+1)}
    for powers in permutations(i for i in range(n+1) if i != omit):
        sign = (-1)**sum(a < b for i, a in enumerate(powers) for b in powers[i+1:])
        for row, mu in enumerate(rows):
            exps = [mu[i] + n-1-i - h for i, h in enumerate(powers)]
            lam = tuple(sorted(exps, reverse=True))
            if lam not in cols:
                continue
            coeff = {0: sign}
            for a, h in zip(exps, powers):
                out = {}
                for j, b in jacobi(Q**a * t**h).items():
                    for k, c in coeff.items():
                        out[j+k] = out.get(j+k, 0) + b*c
                coeff = out
            for k, c in coeff.items():
                modes[k][row, cols.index(lam)] += c
    return modes


def evaluate(modes):
    return sum(((-v)**k * m for k, m in modes.items()), 0*modes[0])


def weights(lam):
    return [Q**a * t**(len(lam)-1-i) for i, a in enumerate(lam)]


def cartan(lam):
    # Independently exponentiate the two logarithmic moment series by
    # differentiating exp(L). Work in z and w/z, then normalize the product.
    def series(direction):
        b, moments = [mp.mpf(1)], [0]
        for k in range(1, 25):
            moments.append(sum(x**(k*direction) for x in weights(lam))/(1-w**k))
            b.append(-sum(moments[j]*b[k-j] for j in range(1, k+1))/k)
        return b

    plus, minus = series(1), series(-1)
    def mode(r):
        return (-1)**r * sum(plus[j+r]*minus[j]*w**j for j in range(25) if 0 <= j+r < 25)
    raw_ct = mode(0) * mp.fprod(1-w**k for k in range(1, 25))**len(lam)
    assert abs(raw_ct-1) > mp.mpf("0.001")
    return raw_ct, {r: mode(r)/mode(0) for r in range(-1, len(lam)+2)}


def block(n, degree, twist):
    labels = [tuple(a+twist for a in reversed(u))
              for u in combinations_with_replacement(range(degree+1), n) if sum(u) == degree]
    labels.sort(reverse=True)
    d = alternant(labels, labels, n)
    inv = d[0]**-1
    h = inv*d[1]
    p = mp.eye(len(labels))
    for j in range(len(labels)):
        for i in range(j+1, len(labels)):
            p[i,j] = sum(h[i,k]*p[k,j] for k in range(j,i))/(h[j,j]-h[i,i])
    ct, eig = zip(*(cartan(lam) for lam in labels))
    assert max(abs(d[0][j,j]-c) for j,c in enumerate(ct)) < mp.mpf("1e-42")
    error = max(mp.norm(inv*d[r]*p - p*mp.diag([e[r] for e in eig]), mp.inf)
                for r in eig[0])
    return labels, evaluate(d), p, error


def pieri(src, dst, step):
    expected = mp.matrix(len(dst), len(src))
    for col, lam in enumerate(src):
        x = weights(lam)
        for i, xi in enumerate(x):
            mu = tuple(a+step*(j == i) for j, a in enumerate(lam))
            if mu not in dst:
                continue
            if step == 1:
                c = theta(v*t*xi)/theta(v*Q*xi)
                ratios = (xi/xj for xj in x[:i])
            else:
                c = theta(v*xi)/theta(v*t*xi/Q)
                ratios = (xj/xi for xj in x[i+1:])
            for b in ratios:
                c *= theta(t*b)*theta(Q*b/t)/(theta(b)*theta(Q*b))
            expected[dst.index(mu), col] = c
    return expected


def check(n, twist):
    src, _, p, e1 = block(n, 3, twist)
    up, a, p_up, e2 = block(n, 4, twist)
    raising = a**-1 * evaluate(alternant(up, src, n-1))
    err_up = mp.norm(raising*p - p_up*pieri(src, up, 1), mp.inf)

    # The lowered signature may have last part twist-1. A_0 restores the
    # determinant factor, so A_0 and A_1 have the same alternating outputs.
    down, _, p_down, e3 = block(n, 3+n-1, twist-1)
    rows = [tuple(a+1 for a in mu) for mu in down]
    lowering = evaluate(alternant(rows, down, 0))**-1 * evaluate(alternant(rows, src, 1))
    err_down = mp.norm(lowering*p - p_down*pieri(src, down, -1), mp.inf)

    print(f"N={n} twist={twist}  Cartan {mp.nstr(max(e1,e2,e3), 3)}  "
          f"raising {mp.nstr(err_up, 3)}  lowering {mp.nstr(err_down, 3)}")
    assert max(e1,e2,e3,err_up,err_down) < mp.mpf("1e-42")


if __name__ == "__main__":
    for sample in [(2, 0), (3, 0), (3, -1), (4, 0)]:
        check(*sample)
