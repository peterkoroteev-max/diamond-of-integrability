"""Independent high-precision check of the rank-two, one-instanton elliptic line.

The test compares the ADHM plus auxiliary term with the shifted-zero
spectral current modulo a position-independent normalization. Also check
the first-order identity in t for all indicated positive and negative modes.
"""
import mpmath as mp

mp.mp.dps = 65


def check(q_big, t, a, omega):
    Q, t, a, w = map(mp.mpf, (q_big, t, a, omega))
    q, beta, u, v = 1/Q, Q/t, t/Q, 1/t

    def theta(x, deriv=False):
        # Jacobi series, with logarithmic derivative if requested
        return mp.fsum((-x)**k * w**(k*(k-1)//2) *
                       (k if deriv else 1) for k in range(-40, 41))

    def L(x):
        return theta(x, True)/theta(x)

    def h(x):
        return theta(beta*x)/theta(x)

    def e(z):
        return theta(z)*theta(a*z)

    def rho(b):
        return (theta(beta)/theta(1, True) *
                h(q)*h(b)*h(q/b)/beta**2)

    r1, r2 = rho(1/a), rho(a)
    sigma = r1-r2

    def remainder(z):
        # Divide [p] by e(z). The first-order change of a constant-mode
        # normalization is then independent of z.
        wilson = (r1*(L(z*a)-L(q*z*a)) + r2*(L(z)-L(q*z)) +
                  e(u*z)*e(v*z)/(e(q*z)*e(z))-1)
        return wilson - sigma*(L(a*z)-L(z))

    samples = [mp.mpf(s) for s in ("0.59", "0.83", "1.42", "2.31")]
    baseline = remainder(samples[0])
    assert max(abs(remainder(z)-baseline) for z in samples[1:]) < mp.mpf('1e-48')
    root_shift = -r2 - e(u)*e(v)/(e(q)*theta(1, True)*theta(a))
    assert abs(root_shift-sigma) < mp.mpf('1e-48')
    # Frame s2=1. Independent comparison of the linearized pencil gap
    # against the elliptic-genus rectangle formula.
    def mode(j,z,dh=False):
        return mp.fsum(w**(i*(i-1)//2+(j-i)*(j-i-1)//2)*a**(j-i)*
                       z**(2*i-j)*((2*i-j) if dh else 1)
                       for i in range(-38,39))
    E = mode(1,1)/mode(0,1)
    forcing = mode(1,1,True)-E*mode(0,1,True)
    for m in range(1,6):
        for sign in (1,-1):
            z = Q**(m*sign)
            b = a**sign
            rect = theta(1,True)*theta(b)/(theta(Q**m)*theta(b/Q**m))
            gap = mode(1,z)-E*mode(0,z)
            assert abs(gap*rect-sign*forcing) < mp.mpf('1e-46')
    return sigma


if __name__ == '__main__':
    for param in (("2", "3", "5", ".037"), ("1.63", "1.22", "2.71", ".137")):
        print("spectral zero, Wilson section, rectangle modes agree:", mp.nstr(check(*param),15))
