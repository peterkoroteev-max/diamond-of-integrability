"""Independent two-site oval 2/3 checks. Run with Python 3 and no dependencies."""

import cmath
import json
import math


PI = math.pi
TWO_PI_I = 2j * PI
TERMS = 24


def theta(index, x, tau):
    if index in (1, 2):
        trig = cmath.sin if index == 1 else cmath.cos
        return sum(
            2 * ((-1) ** n if index == 1 else 1)
            * cmath.exp(1j * PI * tau * (n + 0.5) ** 2)
            * trig(PI * (2 * n + 1) * x)
            for n in range(TERMS)
        )
    assert index == 4
    return 1 + sum(
        2 * (-1) ** n * cmath.exp(1j * PI * tau * n * n)
        * cmath.cos(2 * PI * n * x)
        for n in range(1, TERMS)
    )


def theta1_derivative(x, tau):
    return sum(
        2 * (-1) ** n * cmath.exp(1j * PI * tau * (n + 0.5) ** 2)
        * PI * (2 * n + 1) * cmath.cos(PI * (2 * n + 1) * x)
        for n in range(TERMS)
    )


def eight_vertex(x, gamma, tau):
    """Regular normalized eight-vertex R with the crossing shift -gamma."""
    def h(z):
        return theta(1, z, 2 * tau)

    def k(z):
        return theta(4, z, 2 * tau)

    a = k(x) * k(gamma) / (k(x - gamma) * k(0))
    b = h(x) * k(gamma) / (h(x - gamma) * k(0))
    c = -k(x) * h(gamma) / (h(x - gamma) * k(0))
    d = -h(x) * h(gamma) / (k(x - gamma) * k(0))
    return ((a, 0, 0, d), (0, b, c, 0), (0, c, b, 0), (d, 0, 0, a))


def odd_transfer(v, sites, gamma, tau):
    r1, r2 = (eight_vertex(v - site, gamma, tau) for site in sites)
    odd = ((0, 1), (1, 0))
    return tuple(
        tuple(
            sum(
                (-1) ** a
                * r2[2 * a + j_out][2 * b + j_in]
                * r1[2 * b + i_out][2 * a + i_in]
                for a in range(2)
                for b in range(2)
            )
            for i_in, j_in in odd
        )
        for i_out, j_out in odd
    )


def complex_json(value):
    return [value.real, value.imag]


def relative_error(actual, expected):
    return abs(actual - expected) / max(1, abs(actual), abs(expected))


def q_data(sites, gamma, tau):
    m = (sum(sites) + gamma) / 2
    x = sites[0] - m
    y = x + gamma
    h = cmath.sqrt(
        theta(1, y, tau) * theta(2, y, tau)
        / (theta(1, x, tau) * theta(2, x, tau))
    )
    kappa = h * theta(1, x, tau) / theta(2, y, tau)

    def q(v, sign):
        return theta(1, v - m, tau) + sign * kappa * theta(2, v - m, tau)

    def d(v):
        return math.prod(theta(1, v - site, tau) for site in sites)

    def a(v):
        return d(v - gamma)

    def baxter(v, sign):
        return a(v) * q(v + gamma, sign) - d(v) * q(v - gamma, sign)

    def transfer(v):
        return baxter(v, 1) / q(v, 1)

    return m, h, kappa, q, a, baxter, transfer


def finite_xyz_checks(sites, gamma, tau):
    m, h, kappa, q, a, baxter, transfer = q_data(sites, gamma, tau)
    reference = odd_transfer(sites[0], sites, gamma, tau)
    vectors = {
        sign: (reference[0][1], sign * h - reference[0][0])
        for sign in (1, -1)
    }
    errors = {"direct_xyz": 0.0, "baxter": 0.0, "deck": 0.0, "bloch": 0.0}

    for v in (sites[0], sites[1], 0.29 + 0.031j, -0.13 + 0.05j, 0.41 - 0.09j):
        transverse = odd_transfer(v, sites, gamma, tau)
        physical_value = transfer(v)
        for sign in (1, -1):
            vector = vectors[sign]
            value = sign * physical_value / a(v)
            errors["direct_xyz"] = max(
                errors["direct_xyz"],
                *(relative_error(sum(coef * entry for coef, entry in zip(row, vector)),
                                  value * entry)
                  for row, entry in zip(transverse, vector)),
            )
            errors["baxter"] = max(
                errors["baxter"], relative_error(baxter(v, sign), sign * physical_value * q(v, sign))
            )
            deck = -cmath.exp(TWO_PI_I * (v - m) + 1j * PI * tau) * q(v + tau, sign)
            errors["deck"] = max(errors["deck"], relative_error(deck, q(v, -sign)))
            double_period = cmath.exp(-2 * TWO_PI_I * (v - m + tau))
            errors["bloch"] = max(
                errors["bloch"], relative_error(q(v + 1, sign), -q(v, sign)),
                relative_error(q(v + 2 * tau, sign), double_period * q(v, sign)),
            )

    errors["site_value"] = relative_error(transfer(sites[0]) / a(sites[0]), h)
    assert max(errors.values()) < 2e-11, errors
    return h, {"h": complex_json(h), "kappa": complex_json(kappa), "errors": errors}


def solve_bloch_root(h, gamma, tau):
    """Continue a real root near the first collision to a complex sample."""
    def energy_squared(u, step):
        t = lambda x: theta(1, x, tau)
        return (t(2 * step) * t(u) / t(step)) ** 2 / (t(u - step) * t(u + step))

    left, right = gamma.real + 1e-8, 0.49
    for _ in range(55):
        middle = (left + right) / 2
        if energy_squared(middle, gamma.real).real > h.real ** 2:
            left = middle
        else:
            right = middle
    u = complex((left + right) / 2)
    for _ in range(20):
        value = energy_squared(u, gamma)
        logarithmic_derivative = sum(
            factor * theta1_derivative(z, tau) / theta(1, z, tau)
            for factor, z in ((2, u), (-1, u - gamma), (-1, u + gamma))
        )
        correction = (value - h * h) / (value * logarithmic_derivative)
        u -= correction
        if abs(correction) < 1e-15:
            break
    assert relative_error(energy_squared(u, gamma), h * h) < 2e-12
    return u


def bloch_contour_checks(h, gamma, tau):
    u = solve_bloch_root(h, gamma, tau)
    t = lambda x: theta(1, x, tau)
    c = cmath.log(t(u - gamma) / t(u + gamma)) / (2 * gamma)
    energy = cmath.exp(-gamma * c) * t(2 * gamma) * t(u) / (t(gamma) * t(u + gamma))
    if abs(energy + h) < abs(energy - h):
        c += 1j * PI / gamma
        energy = -energy
    assert relative_error(energy, h) < 2e-12
    x0 = 0.26 + 0.02j
    contour_height = 0.168
    assert abs(gamma.imag) < contour_height < tau.imag - abs(gamma.imag)

    def ap(x):
        return t(x - gamma) / t(x)

    def am(x):
        return t(x + gamma) / t(x)

    def particle(function, x):
        return ap(x) * function(x + gamma) + am(x) * function(x - gamma)

    def transpose(function, x):
        return ap(x - gamma) * function(x - gamma) + am(x + gamma) * function(x + gamma)

    def integrate(function):
        count = 640
        return sum(function((j + 0.5) / count + 1j * contour_height)
                   for j in range(count)) / count

    errors = {"particle": 0.0, "transpose": 0.0, "orbit_sign": 0.0,
              "left_bloch": 0.0, "contour": 0.0, "paired_period": 0.0}
    periods = []
    for sign in (1, -1):
        k = 0 if sign == 1 else 1j * PI / gamma
        cs = c + k

        def w(x):
            return cmath.exp(cs * x - k * x0) * t(x + u) / (t(x - gamma) * t(x + gamma))

        def psi(x):
            return cmath.exp(-cs * x + k * x0) * t(x - u)

        for x in (0.22 + 0.19j, 0.4 + 0.19j, 0.68 + 0.19j):
            errors["particle"] = max(errors["particle"], relative_error(particle(psi, x), sign * h * psi(x)))
            errors["transpose"] = max(errors["transpose"], relative_error(transpose(w, x), sign * h * w(x)))
            b = -cmath.exp(cs * tau + 1j * PI * tau - TWO_PI_I * u + TWO_PI_I * x)
            errors["left_bloch"] = max(
                errors["left_bloch"], relative_error(w(x + 1), -cmath.exp(cs) * w(x)),
                relative_error(w(x + tau), b * w(x)),
            )

        for n in range(-3, 4):
            errors["orbit_sign"] = max(errors["orbit_sign"], abs(cmath.exp(k * n * gamma) - sign ** n))

        # Test adjointness on a Fourier mode that is not the eigenfunction psi.
        def test(x):
            return cmath.exp((1j * PI - cs) * x)

        moment = integrate(lambda x: w(x) * test(x))
        shifted_moment = integrate(lambda x: w(x) * particle(test, x))
        errors["contour"] = max(errors["contour"], relative_error(shifted_moment, sign * h * moment))
        assert abs(moment) > 1e-5
        periods.append(integrate(lambda x: w(x) * psi(x)))

    errors["paired_period"] = relative_error(*periods)
    assert abs(periods[0]) > 1e-5
    assert max(errors.values()) < 2e-11, errors
    sign_character = cmath.exp(1j * PI / gamma)
    assert abs(sign_character - 1) > 1e-2
    return {"u": complex_json(u), "c": complex_json(c), "period": complex_json(periods[0]),
            "ratio_of_source_A_characters": complex_json(sign_character), "errors": errors}


def nodal_checks():
    q = 2 / 3
    mu1, mu2 = 1.0, 3.0
    gamma = cmath.log(q) / TWO_PI_I
    sites = tuple(cmath.log(mu) / TWO_PI_I for mu in (mu1, mu2))
    x = (sites[0] - sites[1] - gamma) / 2
    y = x + gamma
    h = cmath.sqrt(cmath.sin(2 * PI * y) / cmath.sin(2 * PI * x))
    kappa = h * cmath.sin(PI * x) / cmath.cos(PI * y)
    center = cmath.exp(TWO_PI_I * (sum(sites) + gamma) / 2)
    mass, trace = mu1 * mu2, mu1 + mu2
    errors = {"quadratic": 0.0, "baxter_root": 0.0, "wronskian": 0.0,
              "finite_to_nodal": 0.0}
    roots = []
    r = lambda z: (1 - mu1 / z) * (1 - mu2 / z)
    _, elliptic_h, _, elliptic_q, _, _, _ = q_data(sites, gamma, 3j)
    errors["finite_to_nodal"] = relative_error(elliptic_h, h)

    for sign in (1, -1):
        C = sign * h / math.sqrt(q)
        p = mu1 * (1 - C) / (1 / q - C)
        p_plus = q * mass / p
        roots.append({"sign": sign, "p_minus": complex_json(p), "p_plus": complex_json(p_plus)})
        errors["quadratic"] = max(
            errors["quadratic"], abs((1 + 1 / q) * p * p - 2 * trace * p + (1 + q) * mass)
        )
        analytic_root = center * (1j + sign * kappa) / (1j - sign * kappa)
        errors["baxter_root"] = max(errors["baxter_root"], relative_error(p, analytic_root))
        at_site = elliptic_q(sites[0] + gamma, sign) / elliptic_q(sites[0], sign)
        errors["finite_to_nodal"] = max(errors["finite_to_nodal"], relative_error(at_site, sign * h))

        for z in (0.7, 1.4, 3.1):
            wronskian = 0.5 * ((1 - p_plus / z) * (1 - p / (q * z))
                               + (1 - p_plus / (q * z)) * (1 - p / z))
            errors["wronskian"] = max(errors["wronskian"], relative_error(wronskian, r(z)))

    assert max(errors.values()) < 2e-10, errors
    assert relative_error(complex(*roots[0]["p_minus"]), complex(*roots[1]["p_minus"])) > 0.1
    return {"q": q, "sites": [mu1, mu2], "branches": roots, "errors": errors}


def main():
    tau = 0.43j
    gamma = 0.11 * math.sqrt(2) + 0.006j
    sites = (0.15 + 0.007j, -0.03 + 0.003j)
    h, xyz = finite_xyz_checks(sites, gamma, tau)
    results = {"finite_xyz": xyz, "signed_bloch_and_contour": bloch_contour_checks(h, gamma, tau),
               "nodal": nodal_checks()}
    print(json.dumps(results, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
