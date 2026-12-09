"""Exact tangent-character calculation for the first interior layer at t=Q^{-1}.

X and Y stand for Q^m and R^m. Treating them as independent variables checks
the three identities for every positive m. Only SymPy is required.
"""
from sympy import cancel, symbols, together

Q, R, V, X, Y = variables = symbols("Q R V X Y", nonzero=True)


def dual(f):
    return f.xreplace({v: 1/v for v in variables})


qrow, rrow = (1-X)/(1-Q), (1-Y)/(1-R)
S = (rrow-qrow)/(R-Q)
W, A = qrow+R*S, V*R/Y


def tangent(w, s):
    return ((1-1/Q)*(w*dual(s)/R-w*dual(w)+s*dual(w)-s*dual(s))
            + V*dual(w)/Q+w+dual(s)/(R*Q)+s/V)


def verify():
    baseline = tangent(W, S)
    for dw, ds, remainder in [
        (Y, Y/R, R/Q + A/(Q*R) + 1/R - A/Q**2),
        (X, X/Q, Q/R),
        (R*V, V, A + 1/R - A/Q),
    ]:
        e = tangent(W+dw, S+ds) - baseline - remainder
        assert cancel(together(e - dual(e)/Q**2)) == 0
    print("Verified the three relative tangent characters over Q(Q,R,V,X,Y).")


if __name__ == "__main__":
    verify()
