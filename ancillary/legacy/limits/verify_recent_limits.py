"""Check the latest DELL and elliptic transport formulas at separated points.

Run with Python 3 and mpmath. The analytic arguments are in ../README.md.
"""

from itertools import permutations

import mpmath as mp


def theta(number, x, tau):
    return mp.jtheta(number, mp.pi * x, mp.exp(mp.pi * mp.j * tau))


def worst_entry(matrix):
    return max(abs(entry) for entry in matrix)


def report(label, residual, tolerance):
    if residual >= tolerance:
        raise AssertionError(f"{label}: {residual}")
    print(f"{label}: {mp.nstr(residual, 8)}")


def check_dell_limits():
    eta = mp.mpc(".07", ".028")
    q = mp.mpc(".14", ".03")
    w = mp.mpf(".04")
    t = mp.exp(2 * mp.pi * mp.j * eta)
    xi = mp.exp(2 * mp.pi * mp.j * q)
    P = mp.exp(2 * mp.pi * mp.j * mp.mpc(".09", ".07"))
    particles = ((q, P), (-q, 1 / P))
    spectral = mp.mpc(".7", ".16")
    fixed_z = mp.mpc(".27", ".11")
    indices = range(-17, 18)

    def momentum_theta(x):
        return mp.fsum((-x)**n * w**(n * (n - 1) // 2) for n in indices)

    def column_entry(row, z, lam, tau, position, momentum, parameter):
        return mp.fsum(
            (-lam * momentum)**n
            * parameter**(n * (n - 1) // 2)
            * theta(row, z - 2 * position - 2 * n * eta, 2 * tau)
            for n in indices
        )

    def wronskian(z, lam, tau, parameter):
        return mp.det(mp.matrix([
            [sign * column_entry(row, z, lam, tau, pos, mom, parameter)
             for pos, mom in particles]
            for row, sign in ((3, 1), (2, -1))
        ]))

    def oval_two(lam):
        a = momentum_theta(lam * P) * momentum_theta(t * lam / P)
        b = momentum_theta(t * lam * P) * momentum_theta(lam / P)
        return a / xi - xi * b

    def relative_error(actual, expected):
        return abs(actual - expected) / max(1, abs(expected))

    # Use a large imaginary coordinate period to test both limiting charts.
    tau = mp.mpc(".17", "16")
    neck_z = mp.mpf(".19") + tau / 2
    row_factor = mp.exp(mp.pi * mp.j * (tau / 2 - neck_z - 1))
    report("DELL to #2, chart at half period",
           relative_error(wronskian(neck_z, spectral, tau, w) / row_factor,
                          oval_two(spectral)),
           mp.mpf("1e-20"))
    fixed_limit = (mp.exp(mp.pi * mp.j * fixed_z) * oval_two(spectral / t)
                   - mp.exp(-mp.pi * mp.j * fixed_z) * oval_two(spectral))
    report("DELL to #2, fixed-z chart",
           relative_error(mp.exp(-mp.pi * mp.j * tau / 2)
                          * wronskian(fixed_z, spectral, tau, w), fixed_limit),
           mp.mpf("1e-40"))
    root = P
    report("#2 Bethe ratio",
           abs(oval_two(root) / oval_two(root / t) - t / xi**2),
           mp.mpf("1e-55"))

    tau = mp.mpc(".17", "1.1")
    position_difference = 2 * q
    h = (P * theta(1, position_difference + eta, tau)
         + theta(1, position_difference - eta, tau) / P)
    h /= theta(1, position_difference, tau)
    characteristic = (
        theta(1, fixed_z, tau)
        - spectral * theta(1, fixed_z - eta, tau) * h
        + spectral**2 * theta(1, fixed_z - 2 * eta, tau)
    ) / theta(1, fixed_z, tau)
    unshifted = mp.det(mp.matrix([
        [sign * theta(row, fixed_z - 2 * pos, 2 * tau) for pos, _ in particles]
        for row, sign in ((3, 1), (2, -1))
    ]))
    report("DELL to #3, ordinary eRS characteristic polynomial",
           relative_error(wronskian(fixed_z, spectral, tau, mp.mpf("1e-14"))
                          / unshifted, characteristic),
           mp.mpf("1e-12"))


def check_exchange_limit():
    z = [mp.mpc(".11", ".07"), mp.mpc(".39", ".12"), mp.mpc(".72", ".05")]
    t = [mp.mpc(".16", ".23"), mp.mpc(".43", ".09"), mp.mpc(".81", ".31")]
    h = [mp.mpc(".73", ".21"), mp.mpc("-.42", ".18"), mp.mpc("1.13", "-.27")]
    tau = mp.mpc(".27", "1.13")
    nu = mp.mpc(".71", ".13")
    count = len(z)
    states = list(permutations(range(count)))
    state_index = {state: index for index, state in enumerate(states)}
    size = len(states)

    def theta_one(x):
        return theta(1, x, tau)

    derivative_at_zero = mp.diff(theta_one, 0)

    def phi(x, y):
        return derivative_at_zero * theta_one(x + y) / (theta_one(x) * theta_one(y))

    def zeta_a(x):
        return mp.diff(theta_one, x) / theta_one(x)

    def swapped(state, i, j):
        result = list(state)
        result[i], result[j] = result[j], result[i]
        return state_index[tuple(result)]

    twist = [h[a] + nu * sum(zeta_a(t[a] - t[b]) for b in range(count) if b != a)
             for a in range(count)]

    def transport(i, eps):
        eta = nu * eps

        def inverse_crossing(j):
            result = mp.matrix(size)
            denominator = phi(z[i] - z[j], eta)
            for row, state in enumerate(states):
                # The auxiliary eRS positions are the negatives of the eCM positions.
                reflected_difference = t[state[j]] - t[state[i]]
                result[row, row] = phi(reflected_difference, eta) / denominator
                result[row, swapped(state, i, j)] = (
                    -phi(reflected_difference, z[j] - z[i]) / denominator
                )
            return result

        result = mp.eye(size)
        for j in range(i + 1, count):
            result = result * inverse_crossing(j)
        result = result * mp.diag([mp.exp(eps * twist[state[i]]) for state in states])
        for j in range(i):
            result = result * inverse_crossing(j)
        scalar = mp.exp(eps * nu * sum(
            zeta_a(z[i] - z[j]) for j in range(count) if j != i
        ))
        return scalar * result

    residuals = []
    eps = mp.mpf("1e-11")
    for i in range(count):
        exchange = mp.matrix(size)
        for row, state in enumerate(states):
            exchange[row, row] = h[state[i]]
            for j in range(count):
                if j != i:
                    exchange[row, swapped(state, i, j)] = nu * phi(
                        z[i] - z[j], t[state[i]] - t[state[j]]
                    )
        derivative = (transport(i, eps) - transport(i, -eps)) / (2 * eps)
        residuals.append(worst_entry(derivative - exchange))
    report("#3 to #6, rank-three normalized transport derivative",
           max(residuals), mp.mpf("1e-18"))


if __name__ == "__main__":
    mp.mp.dps = 65
    check_dell_limits()
    check_exchange_limit()
