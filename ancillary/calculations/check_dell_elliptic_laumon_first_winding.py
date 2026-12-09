"""Check the complete first position-elliptic coefficient, for indeterminate Q^m.
Use PYTHONPATH for python-flint. The independent indeterminates are
the framing ratio a, Q, beta=Q/t, and x. The four partition tails and
the balanced constant-term normalization are those in the rank-two
first-winding calculation in the eRS section, with theta Euler factors.
"""

from argparse import ArgumentParser
from ers_rank_three_field import F, C


def check(W):
    a, _, Q, beta, x = map(F, C.gens())
    b = 1 / beta

    class S:
        def __init__(self, v=0):
            self.c = (
                v
                if isinstance(v, list)
                else [v if isinstance(v, F) else F(v)] + [F(0)] * W
            )

        def __add__(self, z):
            if not isinstance(z, S):
                z = S(z)
            return S([i + j for i, j in zip(self.c, z.c)])

        __radd__ = __add__

        def __neg__(self):
            return S([-i for i in self.c])

        def __sub__(self, z):
            return self + (-z)

        def __rsub__(self, z):
            return -self + z

        def __mul__(self, z):
            if not isinstance(z, S):
                z = S(z)
            return S(
                [
                    sum(self.c[k] * z.c[i - k] for k in range(i + 1))
                    for i in range(W + 1)
                ]
            )

        __rmul__ = __mul__

        def __truediv__(self, z):
            if not isinstance(z, S):
                z = S(z)
            v = []
            for i in range(W + 1):
                v.append(
                    (self.c[i] - sum(z.c[k] * v[i - k] for k in range(1, i + 1)))
                    / z.c[0]
                )
            return S(v)

    def theta(v, der=0):
        z = S()
        for l in range(-W - 2, W + 3):
            k = l * (l - 1) // 2
            if k <= W:
                z.c[k] += (-1 if l % 2 else 1) * l**der * v**l
        return z

    def h(v):
        return theta(beta * v) / theta(v)

    def d(v):
        return theta(beta * v, 1) / theta(beta * v) - theta(v, 1) / theta(v)

    residue = -theta(beta) / theta(F(1), 1)

    def g(v):
        return (
            h(1 / Q)
            / beta**2
            * (
                h(a) * h(1 / (Q * v)) * h(v / a)
                + h(a / (Q * v)) * h(v) * h(1 / a)
                - h(1 / Q) * h(1 / a) * h(a)
                + residue
                * (
                    h(a) * h(1 / (a * Q)) * (d(a / v) - d(a))
                    + h(a / Q) * h(1 / a) * (d(1 / v) - d(a / Q))
                )
            )
        )

    def A(r, v):
        z = S()
        for i in range(-W - 3, W + 4):
            j = r - i
            k = (i * (i - 1) + j * (j - 1)) // 2
            if k <= W:
                z.c[k] += a**j * v ** (i - j)
        return z

    e0 = A(1, F(1)) / A(0, F(1))

    def B(v):
        return A(1, v) - e0 * A(0, v)

    def R(v):
        return h(1 / v) * h(a / v) / beta

    vminus = h(1 / Q) * h(1 / (a * Q)) / beta
    e = -(B(b) * vminus + B(1 / b) * R(Q)) / A(0, F(1))
    boundary = (
        B(Q) * R(Q) * g(Q)
        - B(Q / b) * R(Q**2) * R(Q)
        - e * (A(0, Q) * R(Q) - A(0, b * Q))
    )
    assert not any(boundary.c), "m=1"
    print("Boundary m=1 holds.", flush=True)
    interior = (
        B(x) * (g(x) - g(x / Q))
        - B(x / b) * R(Q * x)
        + B(b * b * x) / (R(x) * R(x / Q))
        - e * (A(0, x) - A(0, b * x) / R(x))
    )
    assert not any(interior.c), "bulk"
    print(
        "All modes in the first winding hold through omega^%d, as a rational identity in Q,t,a,x."
        % W
    )


if __name__ == "__main__":
    p = ArgumentParser(description=__doc__)
    p.add_argument("--omega", type=int, default=2)
    check(p.parse_args().omega)
