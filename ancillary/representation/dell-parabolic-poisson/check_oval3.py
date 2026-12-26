"""Oval 3 checks. Run with Python 3 and mpmath, no external data.

The roots are found using the Cramer theta-ratio matrix. We then use a
separate Fourier expansion of the original intertwiner to check all the
retained minors, their Jacobian, the Abel sum and the separated two-form.
Numerical checks at fixed smooth examples are not proofs of genericity.
"""
from itertools import combinations
import mpmath as mp


def check(n, eta, cutoff=10):
    tau = mp.mpc(".131", ".95")
    pi_i = mp.pi * 1j
    theta_param = mp.exp(pi_i*tau)
    theta = lambda z: mp.jtheta(1, mp.pi*z, theta_param)
    # The first particle is the missing column. All other coordinates are
    # independent, and centering is imposed on the lifted logarithms.
    qs = [mp.mpc(".115", ".013"), mp.mpc("-.307", ".032"), mp.mpc(".274", "-.039")][:n-1]
    ps = [mp.mpc(".30", ".15"), mp.mpc("-.24", ".38"), mp.mpc(".055", "-.47")][:n-1]
    q = [-sum(qs)] + qs
    P = [mp.exp(y) for y in [-sum(ps)] + ps]
    m = n-1
    retained = list(range(1, n))

    def basis(z):
        """Return Xi(z) and its spectral derivative from the defining series."""
        X, dX = mp.matrix(n), mp.matrix(n)
        for j in range(n):
            alpha = mp.mpf(1)/2 - mp.mpf(j+1)/n
            for a in range(n):
                phase = z - n*q[a] + mp.mpf(n)/2
                pairs = [(k+alpha, mp.exp(pi_i*((k+alpha)**2*n*tau + 2*(k+alpha)*phase)))
                         for k in range(-cutoff, cutoff+1)]
                X[j,a] = mp.fsum(v for _,v in pairs)
                dX[j,a] = 2*pi_i*mp.fsum(h*v for h,v in pairs)
        return X, dX

    # Independent computation of the eRS coefficient of (-lambda)^k.
    def coefficient(k):
        return mp.fsum(mp.fprod(P[i] for i in I) *
                       mp.fprod(theta(q[i]-q[j]+eta)/theta(q[i]-q[j])
                                for i in I for j in range(n) if j not in I)
                       for I in combinations(range(n), k))

    z0, l0 = mp.mpc(".237", ".063"), mp.mpc(".742", ".101")
    A, _ = basis(z0)
    D, _ = basis(z0-n*eta)
    pencil = mp.det(A-l0*D*mp.diag(P))/mp.det(A)
    total = mp.fsum((-l0)**k * coefficient(k)*theta(z0-k*eta)/theta(z0)
                    for k in range(n+1))
    err_det = abs(pencil-total)/max(1,abs(total))

    # Cramer's rule for A^{-1} D diag(P), with the first column omitted.
    const = [[P[a] * mp.fprod(theta(q[a]+eta-q[b])/theta(q[i]-q[b])
                              for b in range(n) if b != i)
              for a in retained] for i in range(n)]

    def ratio_frame(z, l):
        den = theta(z)
        return mp.matrix([[int(i == a)-l*const[i][a-1]*theta(z-q[a]+q[i]-eta)/den
                           for a in retained] for i in range(n)])

    def minor(M, omit):
        return mp.det(mp.matrix([[M[i,j] for j in range(m)]
                                  for i in range(n) if i != omit]))

    def roots():
        result = []
        for a in retained:
            # At eta=0 the two omitted rows 0,a give a regular local
            # pivot after dividing the second incidence equation by eta.
            def eq(z, l):
                R = ratio_frame(z, l)
                return minor(R, 0), minor(R, a)/eta
            root = mp.findroot(eq, (q[a]-q[0], 1/P[a]), tol=mp.mpf("1e-49"), maxsteps=24)
            result.append((root[0], root[1]))
        return result

    points = roots()
    error_sum = abs(sum(z for z,_ in points) - (n*(n-1)//2)*eta + n*q[0])
    error_product = abs(mp.fprod(l for _,l in points) - P[0])
    if n == 2:
        assert abs(points[0][0] - eta - 2*q[1]) < mp.mpf("1e-40")
        assert abs(points[0][1] - 1/P[1]) < mp.mpf("1e-40")

    interpolation = mp.matrix([[(-l)**k*theta(z-k*eta) for k in range(1,n)]
                                for z,l in points])
    det_interp = abs(mp.det(interpolation))
    # Derivatives use independent rows of the *original* minor equations.
    # Input order (q_2,...,q_N, log P_2,...,log P_N), output (z, log lambda).
    derivative = mp.matrix(2*m, 2*m)
    min_jac = mp.inf
    err_minor = mp.mpf("0")
    for b, (z, l) in enumerate(points):
        A, Az = basis(z)
        D, Dz = basis(z-n*eta)
        W = (A-l*D*mp.diag(P))[:,1:]
        Wz = (Az-l*Dz*mp.diag(P))[:,1:]
        Wl = (-l*D*mp.diag(P))[:,1:]
        err_minor = max(err_minor, max(abs(minor(W, i)) for i in range(n)))
        J = mp.matrix(n,2)
        R = mp.matrix(n, 2*m)
        for i in range(n):
            for a in range(m):
                M = W.copy()
                M[:,a] = Wz[:,a]
                dz = minor(M,i)
                M[:,a] = Wl[:,a]
                dl = minor(M,i)
                J[i,0] += dz
                J[i,1] += dl
                R[i,a] = -n*dz
                R[i,a+m] = dl
        def block(M, ij):
            return mp.matrix([[M[i,j] for j in range(M.cols)] for i in ij])
        pivots = max(combinations(range(n), 2), key=lambda rows: abs(mp.det(block(J,rows))))
        jac = block(J, pivots)
        min_jac = min(min_jac, abs(mp.det(jac)))
        d = -jac**(-1)*block(R, pivots)
        for a in range(2*m):
            derivative[b,a] = d[0,a]
            derivative[b+m,a] = d[1,a]

    spectral = mp.matrix(2*m)
    centered = mp.matrix(2*m)
    for i in range(m):
        spectral[i,i+m], spectral[i+m,i] = -1, 1
        for j in range(m):
            centered[i,j+m], centered[i+m,j] = 1+int(i == j), -1-int(i == j)
    err_form = mp.norm(derivative.T*spectral*derivative - centered, mp.inf)
    print("N =", n, "eta =", mp.nstr(eta, 8), "Fourier cutoff =", cutoff)
    for caption,value in [("relative determinant error",err_det),
                          ("largest retained minor",err_minor),
                          ("absolute Abel sum error",error_sum),
                          ("multiplicative Abel error",error_product),
                          ("smallest pivot Jacobian magnitude",min_jac),
                          ("interpolation determinant magnitude",det_interp),
                          ("maximum error in centered symplectic form",err_form)]:
        print("  " + caption, mp.nstr(value,7))
    assert min_jac > mp.mpf("1e-12") and det_interp > mp.mpf("1e-12")
    assert max(err_det, err_minor, error_sum, error_product, err_form) < mp.mpf("1e-38")
    return points


if __name__ == "__main__":
    mp.mp.dps = 65
    for rank in (2, 3, 4):
        check(rank, mp.mpc(".006", ".001"))
    print("All oval 3 checks passed.")
