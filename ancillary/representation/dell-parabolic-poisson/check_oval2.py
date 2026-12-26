"""Numerical checks of the DELL position degeneration to oval 2.

Run with Python 3 and mpmath. All additive lifts are kept fixed.
Test the node lines, the central product and the inverse interpolation.
Differentiate the theta determinants term by term, then implicitly
differentiate their simple roots in the centered particle coordinates.
These are finite examples, not proofs.
"""
from itertools import combinations, permutations
import mpmath as mp

mp.mp.dps = 65
I = 2j * mp.pi
tau = mp.mpc('0.097', '0.93')
eta = mp.mpc('0.029', '0.003')
omega = mp.exp(I * tau)
t = mp.exp(I * eta)
cutoff = 12
eps = mp.mpf('1e-39')
weights = [(k, (-1)**k * omega**(k * (k - 1) // 2))
           for k in range(-cutoff, cutoff + 2)]


def theta_jet(s):
    """Multiplicative theta at exp(2 pi i s) and additive derivative."""
    v = mp.exp(I * s)
    a = [c * v**k for k, c in weights]
    return mp.fsum(a), I * mp.fsum(k * u for (k, _), u in zip(weights, a))


def det(rows):
    # Small determinant without division, including at a singular matrix.
    n = len(rows)
    if n == 0:
        return mp.mpf(1)
    if n == 1:
        return rows[0][0]
    terms = []
    for p in permutations(range(n)):
        inversions = sum(p[i] > p[j] for j in range(n) for i in range(j))
        terms.append((-1)**inversions * mp.fprod(rows[i][j] for i, j in enumerate(p)))
    return mp.fsum(terms)


def remove_col(rows, a):
    return [row[:a] + row[a+1:] for row in rows]


def centered(values):
    return values + [-mp.fsum(values)]


def max_minor(M, k):
    if k == 0:
        return mp.mpf(1)
    return max(abs(det([[M[i][j] for j in cols] for i in rows]))
               for rows in combinations(range(len(M)), k)
               for cols in combinations(range(len(M[0])), k))


def run(n):
    r = n - 1
    q = centered([mp.mpc('0.067', '0.012'), mp.mpc('0.315', '-0.005'),
                  mp.mpc('-0.149', '0.009')][:r])
    nu = centered([mp.mpc('0.103', '-0.004'), mp.mpc('0.346', '0.018'),
                   mp.mpc('-0.117', '0.002')][:r])
    xi = [mp.exp(I * a) for a in q]

    def rows(s, k, step):
        entries = [[theta_jet(s + b + j * step) for b in nu] for j in range(k)]
        return tuple([[xi[a]**j * row[a][i] for a in range(n)]
                      for j, row in enumerate(entries)] for i in (0, 1))

    def jet(s, start=0, step=eta):
        """D(s) for start=0 or the cofactor A(s) for start=1.
        Derivatives are ordered by q_1,...,q_r,nu_1,...,nu_r.
        """
        k = n - start
        m, dm = rows(s, k, step)
        m = [row[start:] for row in m]
        dm = [row[start:] for row in dm]
        dq, dv = [mp.mpc(0)]*n, [mp.mpc(0)]*n
        for j in range(k):
            rest = m[:j] + m[j+1:]
            for a in range(k):
                sign_minor = (-1)**(j+a) * det(remove_col(rest, a))
                dq[a+start] += I * j * sign_minor * m[j][a]
                dv[a+start] += sign_minor * dm[j][a]
        return det(m), mp.fsum(dv), [v - z[-1] for z in (dq, dv) for v in z[:-1]]

    def cofactor(s):
        m, _ = rows(s, r, eta)
        return [(-1)**a * det(remove_col(m, a)) for a in range(n)]

    def root(s):
        # Continue the zero -nu_a from zero coupling.
        for fraction in (mp.mpf('0.5'), mp.mpf(1)):
            for _ in range(14):
                value, slope, _ = jet(s, step=eta*fraction)
                assert abs(slope) > mp.mpf('1e-10')
                ds = value / slope
                s -= ds
                if abs(ds) < eps:
                    break
            else:
                raise ArithmeticError('Newton iteration failed')
        return s

    sites = [root(-b) for b in nu]
    assert abs(mp.fsum(sites) + eta*n*r/2) < eps
    assert min(abs(theta_jet(sites[i]-sites[j])[0])
               for j in range(n) for i in range(j)) > mp.mpf('1e-6')
    glues, dlogs, dsites = [], [], []
    errors = []
    for s in sites:
        value, slope, grad = jet(s)
        ds = [-u/slope for u in grad]
        dsites.append(ds)
        at_node, at_infty = cofactor(s), cofactor(s+eta)
        g = at_infty[0] / (xi[0] * at_node[0])
        glues.append(g)
        errors.append(abs(value))
        for a in range(n):
            errors.append(abs(at_infty[a] / xi[a] - g * at_node[a]) /
                          max(1, abs(at_infty[a]/xi[a]), abs(g*at_node[a])))
        a0, a0s, a0d = jet(s, 1)
        a1, a1s, a1d = jet(s+eta, 1)
        dlogs.append([(a1d[b] + a1s*ds[b])/a1 - (a0d[b] + a0s*ds[b])/a0
                      - (I if b == 0 else 0) for b in range(2*r)])

    if n == 2:
        # P is the multiplier of the *trial* line. The section must
        # fit the absolute gluing for the labeled particle, not just
        # the ratio of the two equations (which forgets the label).
        def residual(sign):
            return max(abs(theta_jet(s+eta+sign*b)[0] -
                           twist*g*theta_jet(s+sign*b)[0])
                       for b, twist in zip(nu, xi)
                       for s, g in zip(sites, glues))
        direct, reversed_factor = residual(-1), residual(1)
        print('N=2  theta(v/P) gluing residual=%s  theta(Pv) control=%s'
              % (mp.nstr(direct, 6), mp.nstr(reversed_factor, 6)))
        assert direct < eps and reversed_factor > mp.mpf('1e-8')
        errors.append(direct)

    product_error = abs(mp.fprod(glues) / t**(n*r//2) - 1)
    # Compare all entries of sum_i dlog(g_i) wedge ds_i to
    # sum_a dlog(xi_a) wedge dnu_a on the centered tangent space.
    form_error = []
    for b, c in combinations(range(2*r), 2):
        lhs = mp.fsum(dg[b]*ds[c] - dg[c]*ds[b]
                      for dg, ds in zip(dlogs, dsites))
        rhs = I * (1 + int(b == c-r)) if b < r <= c else 0
        form_error.append(abs(lhs-rhs))

    def interpolation(b, twist):
        # h has period h(omega v)=gamma v^{-r}h(v). Choose one
        # independent Fourier progression for each residue modulo r.
        gamma = (-1)**r * mp.exp(I * (b - eta * (r*(r-1)//2)))
        def basis(m, s):
            v = mp.exp(I * s)
            return mp.fsum(v**(m+r*k) * gamma**(-k) *
                           omega**(k*m + r*(k*(k-1)//2))
                           for k in range(-cutoff, cutoff+2))
        M = [[basis(m, s+eta) - twist*g*basis(m, s)
              for m in range(r)] for s, g in zip(sites, glues)]
        scale = max([mp.mpf(1)] + [abs(a) for row in M for a in row])
        return [[a/scale for a in row] for row in M]

    inverse_errors = []
    for b, twist in zip(nu, xi):
        mat = interpolation(b, twist)
        assert max_minor(mat, r-1) > mp.mpf('1e-10')
        inverse_errors.append(max_minor(mat, r))
    off = max_minor(interpolation(nu[0], xi[0]*mp.mpf('1.12')), r)
    assert off > mp.mpf('1e-10')
    values = (max(errors), product_error, max(form_error), max(inverse_errors))
    print('N=%d  node=%s  product=%s  two-form=%s  interpolation=%s  off-locus minor=%s'
          % ((n,) + tuple(mp.nstr(z, 5) for z in (*values, off))))
    assert max(values) < eps


if __name__ == '__main__':
    for size in (2, 3, 4):
        run(size)
