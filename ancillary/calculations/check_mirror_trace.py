"""Rank-two site-kernel pullback of the ordinary eRS trace (mpmath only).

The theta convention agrees, up to a constant, with ``jacobi`` in
check_dual_new.py: theta(v) = sum_n (-1)^n Q^(n(n-1)/2)
exp(2*pi*i*(1/2-n)*v), Q = exp(2*pi*i*tau).  The eRS coupling is -h.

We check the exact centered formulas in oval-2-dual-elliptic-rs.tex
independently against the 2-by-2 kernel matrix.  At fixed k and generic T,
the local branch s -> T has

  H = 2*cosh(k) - h^3/(4*sinh(k)) * (theta''/theta)'(2*T) + O(h^4).

This tests the naive identification H = x_1+x_2, with x=(exp(k),exp(-k));
it does not exclude a different Hamiltonian correspondence.  The expansion
is not uniform at k=0.  A separate check below takes the fixed-c
nonrelativistic limit k=h*c directly and compares its energy and momentum
with the differential kernel matrix.  The script writes no files and
prints JSON for ancillary/verify.py.
"""

import json

import mpmath as mp


mp.mp.dps = 65
TAU = mp.mpc(".14", ".94")
NOME = mp.exp(2j * mp.pi * TAU)
K = mp.mpc(".49", ".12")
BASE_H = mp.mpc(".113", ".017")
SAMPLES_T = (mp.mpc(".11", ".15"), mp.mpc(".15", ".12"))
SAMPLES_W = (mp.mpc(".18", ".27"), mp.mpc("-.11", ".31"))


def theta(v, order=0):
    """Odd theta and its analytic derivatives; the tails are below 1e-300."""
    return mp.fsum(
        (-1) ** n * NOME ** (n * (n - 1) // 2)
        * (2j * mp.pi * (mp.mpf(".5") - n)) ** order
        * mp.exp(v * 2j * mp.pi * (mp.mpf(".5") - n))
        for n in range(-16, 18)
    )


def display(value):
    return mp.nstr(value, 25)


def solve(T, h, th=theta, k=K, seed=None):
    """Use the root near T, then compute the exact eRS momentum and trace."""
    first = T - h * mp.coth(k) / 2 if seed is None else seed

    def equation(s):
        return (th(s + T + h / 2) * th(s - T - h / 2)
                - mp.exp(2 * k) * th(s + T - h / 2)
                * th(s - T + h / 2))

    s = mp.findroot(equation, (first, first + h / 100), tol=mp.mpf("1e-55"))
    y = (mp.exp(k) * th(2 * s + h) / th(2 * s - h)
         * th(s + T - h / 2) / th(s + T + h / 2))
    value = (y * th(2 * s - h) / th(2 * s)
             + th(2 * s + h) / (y * th(2 * s)))
    return s, y, value, abs(equation(s))


def kernel_check(T, h, s, y, value, w, k=K):
    """Build the kernel transfer without using the closed trace formula."""
    z = (s - h / 2, -s - h / 2)
    t = (T, -T)
    b = ((1 / theta(z[0] - T), -1 / theta(z[0] + T)),
         (1 / theta(z[1] - T), -1 / theta(z[1] + T)))

    def A(u):
        return mp.matrix([[b[i][a] * theta(z[i] + u - t[a])
                           for a in range(2)] for i in range(2)])

    # M(u)=A(u)diag(exp(c_a*u)), c=(k/h,-k/h).  Cancel the right
    # exponentials exactly to avoid an ill-conditioned small-h inversion.
    u = w + h
    B = A(u + h) * mp.diag((mp.exp(k), mp.exp(-k))) * A(u) ** -1
    normalization = theta(w) / theta(w + h)
    direct_trace = (B[0, 0] + B[1, 1]) * normalization
    direct_y = (B[0, 0] * normalization
                * theta(2 * s) / theta(2 * s - h))
    return {
        "w": display(w),
        "trace_error": float(abs(direct_trace - value)),
        "momentum_error": float(abs(direct_y - y)),
        "determinant_error": float(abs(mp.det(B) - theta(w + 2 * h) / theta(w))),
    }


def cubic_coefficient(T):
    v = 2 * T
    derivative = theta(v, 3) / theta(v) - theta(v, 2) * theta(v, 1) / theta(v) ** 2
    return -derivative / (4 * mp.sinh(K))


def rho(v):
    return theta(v, 1) / theta(v)


def rho_prime(v):
    return theta(v, 2) / theta(v) - rho(v) ** 2


def differential_limit(T, c):
    """Check k=h*c at a regular root, independently of the fixed-k series."""
    equation = lambda s: rho(s + T) - rho(s - T) - 2 * c
    first = T - 1 / (2 * c)
    s0 = mp.findroot(equation, (first, first + mp.mpf(".001")),
                     tol=mp.mpf("1e-55"))
    regularity = abs(rho_prime(s0 + T) - rho_prime(s0 - T))
    assert regularity > 1
    p = rho(2 * s0) - (rho(s0 + T) + rho(s0 - T)) / 2
    energy = p ** 2 + rho_prime(2 * s0)

    # Direct differential connection K=(A'+A diag(c,-c)) A^{-1}-rho(u)I.
    # Its independent invariant is tr(K^2)/2+rho'(u).
    z = (s0, -s0)
    t = (T, -T)
    b = ((1 / theta(z[0] - T), -1 / theta(z[0] + T)),
         (1 / theta(z[1] - T), -1 / theta(z[1] + T)))
    direct_checks = []
    for u in SAMPLES_W:
        A = mp.matrix([[b[i][a] * theta(z[i] + u - t[a])
                        for a in range(2)] for i in range(2)])
        Ap = mp.matrix([[b[i][a] * theta(z[i] + u - t[a], 1)
                         for a in range(2)] for i in range(2)])
        connection = (Ap + A * mp.diag((c, -c))) * A ** -1 - rho(u) * mp.eye(2)
        square = connection * connection
        direct_energy = (square[0, 0] + square[1, 1]) / 2 + rho_prime(u)
        momentum_error = max(abs(connection[0, 0] - p), abs(connection[1, 1] + p))
        energy_error = abs(direct_energy - energy)
        assert max(momentum_error, energy_error) < mp.mpf("1e-48")
        direct_checks.append({"u": display(u), "momentum_error": float(momentum_error),
                              "energy_error": float(energy_error)})

    convergence = []
    for scale in (mp.mpf(".1"), mp.mpf(".01"), mp.mpf(".001")):
        h = BASE_H * scale
        s, y, value, _ = solve(T, h, k=h * c, seed=s0)
        observed = (value - 2) / h ** 2
        observed_p = mp.log(y) / h - rho(2 * s)
        direct = kernel_check(T, h, s, y, value, SAMPLES_W[0], k=h * c)
        assert direct["trace_error"] < 1e-50
        convergence.append({"scale": display(scale), "observed_energy": display(observed),
                            "energy_relative_error": float(abs((observed - energy) / energy)),
                            "momentum_error": float(abs(observed_p - p)),
                            "site_error": float(abs(s - s0)),
                            "kernel_trace_error": direct["trace_error"]})
    assert convergence[-1]["energy_relative_error"] < 1e-6
    assert convergence[-1]["energy_relative_error"] < convergence[0]["energy_relative_error"] / 5000
    return energy, {"T": display(T), "c": display(c), "s0": display(s0),
                    "root_derivative_magnitude": float(regularity),
                    "limiting_momentum": display(p), "limiting_energy": display(energy),
                    "differential_kernel_checks": direct_checks, "convergence": convergence}


def run():
    # Independently check the convention using mpmath's Jacobi theta.
    v, v0 = mp.mpc(".21", ".13"), mp.mpc(".31", ".07")
    q_jacobi = mp.exp(mp.pi * 1j * TAU)
    convention_error = abs(theta(v) / theta(v0)
                           - mp.jtheta(1, mp.pi * v, q_jacobi)
                           / mp.jtheta(1, mp.pi * v0, q_jacobi))
    assert convention_error < mp.mpf("1e-55")
    traces, rows, asymptotics = [], [], []
    for T in SAMPLES_T:
        s, y, value, root_error = solve(T, BASE_H)
        traces.append(value)
        checks = [kernel_check(T, BASE_H, s, y, value, w) for w in SAMPLES_W]
        assert root_error < mp.mpf("1e-50")
        for check in checks:
            assert max(check[key] for key in
                       ("trace_error", "momentum_error", "determinant_error")) < 1e-50
        rows.append({"T": display(T), "s": display(s), "H": display(value),
                     "root_error": float(root_error), "kernel_checks": checks})

        predicted = cubic_coefficient(T)
        rho = theta(2 * T, 1) / theta(2 * T)
        branch_second = -rho / (4 * mp.sinh(K) ** 2)
        convergence = []
        for scale in (mp.mpf(".01"), mp.mpf(".001"), mp.mpf(".0001")):
            h = BASE_H * scale
            s, y, value, _ = solve(T, h)
            observed = (value - 2 * mp.cosh(K)) / h ** 3
            branch_observed = (s - T + h * mp.coth(K) / 2) / h ** 2
            relative_error = abs((observed - predicted) / predicted)
            branch_error = abs((branch_observed - branch_second) / branch_second)
            direct = kernel_check(T, h, s, y, value, SAMPLES_W[0])
            assert direct["trace_error"] < 1e-50
            convergence.append({"scale": display(scale), "observed_h3": display(observed),
                                "relative_error": float(relative_error),
                                "branch_relative_error": float(branch_error),
                                "kernel_trace_error": direct["trace_error"]})
        assert convergence[-1]["relative_error"] < 2e-3
        assert convergence[-1]["branch_relative_error"] < 2e-3
        assert convergence[-1]["relative_error"] < convergence[0]["relative_error"] / 50
        asymptotics.append({"T": display(T), "predicted_h3": display(predicted),
                            "predicted_branch_h2": display(branch_second),
                            "convergence": convergence})

    separation = abs(traces[0] - traces[1])
    assert separation > mp.mpf(".001")
    lower_faces = {}
    for name, th in (("trigonometric", lambda v: mp.sin(mp.pi * v)),
                     ("rational", lambda v: v)):
        _, _, value, _ = solve(SAMPLES_T[0], BASE_H, th)
        error = abs(value - 2 * mp.cosh(K))
        assert error < mp.mpf("1e-50")
        lower_faces[name] = {"naive_trace_error": float(error)}

    c = mp.mpc("9", ".4")
    differential = [differential_limit(T, c) for T in SAMPLES_T]
    energy_separation = abs(differential[0][0] - differential[1][0])
    assert energy_separation > mp.mpf(".01")

    return {"tau": display(TAU), "h": display(BASE_H), "k": display(K),
            "source_trace": display(2 * mp.cosh(K)),
            "theta_convention_error": float(convention_error),
            "fixed_k_trace_separation": float(separation),
            "finite_step": rows, "cubic_asymptotics": asymptotics,
            "lower_face_controls": lower_faces,
            "differential_limit": {"fixed_c_energy_separation": float(energy_separation),
                                   "configurations": [item[1] for item in differential]}}


if __name__ == "__main__":
    print(json.dumps(run(), indent=2))
