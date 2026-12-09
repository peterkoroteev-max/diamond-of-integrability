"""Verify the four-particle two-box formula on all determinant twists of a column.

Only the standard-library theta-product arithmetic from prove_dual_gl3_minor
is used. All arguments are integral characters of independent Q and t. The
four spectral evaluations are exact and are sufficient by the Abel product.
The output-row coefficients of the two-column states use Theorem 2.14.
Run with Python 3.9 or later, without -O so the assertions are enabled.
"""
from prove_dual_gl3_minor import M, mo, plus, prod, q, t, th, zero


def psi(v):
    return (
        th(M((t, 1), (q, -1), (v, 1))) * th(plus(v, t, -1))
        / (th(v) * th(plus(v, q, -1)))
    )


def output_coefficient(a, b, d):
    """Coefficient in alternating row a of the two-column output G_b."""
    return prod(
        mo(q) * th(M((t, b-i), (q, -1))) * th(M((t, d-i-b)))
        / (th(M((t, b-i))) * th(M((t, d-i-b), (q, 1))))
        for i in range(a, b)
    )


def check(n, r):
    comparisons = 0
    for k in range(n+1):
        d = k+r
        u = [M((t, n-1-i), (q, int(i < k))) for i in range(n)]
        for a in range(max(0, d-n), min(r, k)+1):
            for h in range(n):
                z = M((u[h], -1))
                # Strict output forces an increasing assignment of row indices.
                # A descent in the staircase powers cannot be undone by one box.
                lhs = prod(
                    th(M((z, 1), (t, n-1-i+int(i < r)),
                         (q, int(i < a or r <= i < r+k-a))))
                    for i in range(n)
                )
                rhs = zero
                for b in range(a, min(r, k)+1):
                    strip = set(range(b)) | set(range(k, k+r-b))
                    assert len(strip) == r and all(i < n for i in strip)
                    weight = prod(
                        psi(plus(u[i], u[j], -1))
                        for j in strip for i in range(j) if i not in strip
                    )
                    section = prod(
                        th(M((z, 1), (u[i], 1), (t, int(i in strip))))
                        for i in range(n)
                    )
                    rhs += weight * section * output_coefficient(a, b, d)
                assert not (lhs-rhs), (n, r, k, a, h)
                comparisons += 1
    return comparisons


if __name__ == '__main__':
    comparisons = check(4, 2)
    assert comparisons == 36
    print(f"All {comparisons} spectral evaluations of alternating rows cancel exactly.")
