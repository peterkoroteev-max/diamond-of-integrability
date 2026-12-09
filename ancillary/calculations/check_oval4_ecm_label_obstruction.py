"""Exact rank-two test of a stationary spectral-label Schrödinger equation.

Run with Python 3 and SymPy.  Put a=(a1-a2)/2 and l=c1-c2.  The centered
wave has expansion 1 + A(a) l**2 + B(a) l**4 + ... .  The calculation
eliminates both a scalar gauge depending on a and a position potential.
"""
import sympy as sp

k, h, x, u, v = sp.symbols("k h x u v")
# x is the square of the centered beta variable on [-1,1].
# log b(s) = u*s**2 + v*s**4 + ... . Factors constant in x cancel
# between the numerator and denominator of the normalized wave.
weight = (1, 2*(k-1)*u*x,
          (k-1)*v*(12*x+2*x**2) + 2*(k-1)**2*u**2*x**2)


def beta_integral(poly):
    return sp.factor(sum(c*sp.rf(sp.S.Half, j)/sp.rf(k+sp.S.Half, j)
                         for (j,), c in sp.Poly(poly, x).terms()))


def normalized_moment(j):
    den = [beta_integral(w) for w in weight]
    num = [beta_integral(x**j*w) for w in weight]
    out = []
    for i in range(3):
        out.append(sp.factor(num[i] - sum(den[n]*out[i-n]
                                          for n in range(1, i+1))))
    return {2*(j+i): value/sp.factorial(2*j) for i,value in enumerate(out)}


def obstruction_coefficient(A, B, n):
    # [a**n] (A' B'' - A'' B' + B' - A A')
    mixed = sum(i*j*(j-i)*ai*bj for i,ai in A.items() for j,bj in B.items()
                if i+j-3 == n)
    square = sum(i*ai*aj for i,ai in A.items() for j,aj in A.items()
                 if i+j-1 == n)
    return sp.factor(mixed + (n+1)*B.get(n+1, 0) - square)


def main():
    A, B = normalized_moment(1), normalized_moment(2)
    # The first two collision moments fix the spectral eigenvalue slope.
    a2, b4 = A[2], B[4]
    assert sp.factor(8*b4*a2 / (a2**2 - 2*b4)) == 1
    assert all(obstruction_coefficient(A, B, n) == 0 for n in (3, 5))
    leading = obstruction_coefficient(A, B, 7)
    expected = 32*k*(k-1)**2*(u**2+5*v)/((2*k+1)**3*(2*k+3)**2*(2*k+5))
    assert sp.factor(leading - expected) == 0

    # Derive the first elliptic coefficient independently from the triple
    # product. To first order, log b(s) differs from its hyperbolic value
    # by -2*omega*(cosh(h*s)-1). Here y=h*s.
    y = sp.symbols('y')
    log_trig = sp.series(sp.log(sp.sinh(y/2)/(y/2)), y, 0, 6).removeO()
    log_first = sp.series(-2*(sp.cosh(y)-1), y, 0, 6).removeO()
    u0,u1 = (s.coeff(y,2)*h**2 for s in (log_trig,log_first))
    v0,v1 = (s.coeff(y,4)*h**4 for s in (log_trig,log_first))
    assert sp.factor(u0**2 + 5*v0) == 0
    assert sp.factor(2*u0*u1 + 5*v1) == -h**4/2
    print('Coefficient of a^7 in the gauge-free obstruction:', leading)
    print('Coefficient of omega in u^2+5v:', sp.factor(2*u0*u1 + 5*v1))


if __name__ == '__main__':
    main()
