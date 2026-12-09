"""A rank-three, two-nome test of completion from two retained columns. Requires NumPy."""
import itertools
import json
from math import pi

import numpy as np

N = 3
tau, tau_w, eta = .139 + .923j, .237 + .817j, .079 + .021j
positions = np.array([.073 + .041j, .214 - .063j, -.287 + .022j])
log_momenta = np.array([.081 + .045j, -.202 + .036j, .121 - .081j])
periods = np.array([[tau, -N*eta], [-eta, tau_w]])
freq = 2j*pi


def theta(z):
    k = np.arange(-9, 10) + .5
    return np.exp(freq*(tau*k*k/2 + k*(z+.5))).sum()


def column_family(cutoff):
    modes = np.arange(-cutoff, cutoff+1)
    n, k = np.meshgrid(modes, modes, indexing='ij')
    n, k = n.ravel(), k.ravel()
    s = k[None, :] + (.5-(np.arange(N)+1)/N)[:, None]
    base = n*.5 + tau_w*n*(n-1)/2 + N*tau*s*s/2 + s*(N/2-N*n*eta)
    weights = np.stack([np.exp(freq*(base+n*p-s*N*q))
                        for p, q in zip(log_momenta, positions)], axis=1)

    def columns(point):
        z, y = point
        terms = weights*np.exp(freq*(s*z+n*y))[:, None, :]
        values = terms.sum(axis=-1)
        derivatives = [(terms*(freq*s)[:, None, :]).sum(axis=-1),
                       (terms*(freq*n)).sum(axis=-1)]
        bare = terms[:, :, n == 0].sum(axis=-1)
        return values, derivatives, bare
    return columns


def minors(columns, point):
    v, derivatives, _ = columns(point)
    a, b = v[:, 1], v[:, 2]
    jacobian = np.array([np.cross(m[:, 1], b)+np.cross(a, m[:, 2])
                         for m in derivatives]).T
    return np.cross(a, b), jacobian


def newton(columns, initial):
    point = np.array(initial, dtype=complex)
    for _ in range(45):
        residual, jacobian = minors(columns, point)
        step = np.linalg.lstsq(jacobian, -residual, rcond=None)[0]
        if max(abs(step)) < 1e-14:
            return point if max(abs(residual)) < 1e-10 else None
        point += step*min(1, .3/np.linalg.norm(step))
    return None


def representative(point):
    imag_periods = np.linalg.solve(periods.imag, point.imag)
    real_periods = point.real-periods.real@imag_periods
    return real_periods % 1 + periods@(imag_periods % 1)


def mode_sections(point):
    z, y = point
    # The centered recurrence O_(r+N*j)=omega^(r*j+N*j*(j-1)/2) O_r.
    return np.array([sum(np.exp(freq*((y+.5)*(r+N*j) +
                                       tau_w*(r*j+N*j*(j-1)/2)))
                         * theta(z-(r+N*j)*eta) for j in range(-8, 9))
                     for r in range(N)])


def full_section(columns, point):
    z, _ = point
    v, _, bare = columns(point)
    return theta(z)*np.linalg.det(v)/np.linalg.det(bare)


def main():
    columns = column_family(8)
    nodes = []
    for x, y, b in itertools.product((.05, .35, .65), (.04, .38, .67), (.15, .64)):
        solution = newton(columns, [x+.27j, y+b*1j])
        if solution is not None:
            point = representative(solution)
            if all(np.linalg.norm(other-point) > 1e-6 for other in nodes):
                nodes.append(point)
        if len(nodes) == 2:
            break
    assert len(nodes) == 2
    evaluation = np.stack([mode_sections(point) for point in nodes])
    singular = np.linalg.svd(evaluation, compute_uv=False)
    assert singular[-1] > 1e-4
    coefficients = np.cross(evaluation[0], evaluation[1])
    anchor = (.31+.14j, .17+.13j)
    coefficients *= full_section(columns, anchor)/(mode_sections(anchor)@coefficients)
    errors = {}
    min_derivatives = []
    for i, point in enumerate(nodes, 1):
        f, jacobian = minors(column_family(10), point)
        errors[f"retained minors at orbit {i}"] = float(max(abs(f)))
        min_derivatives.append(float(np.linalg.svd(jacobian, compute_uv=False)[-1]))
    assert min(min_derivatives) > 1e-3
    for i, point in enumerate([(.47+.23j, .61+.15j), (.82+.33j, .24+.41j),
                                (.17+.38j, .39-.13j)], 1):
        answer = full_section(column_family(10), point)
        errors[f"uniquely interpolated Wronskian at test point {i}"] = float(
            abs(mode_sections(point)@coefficients-answer)/max(1, abs(answer)))
    assert max(errors.values()) < 1e-10
    print(json.dumps({"rank":N, "orbits":[[[z.real,z.imag] for z in u] for u in nodes],
                      "quotient_evaluation_singular_values":singular.tolist(),
                      "minor_jacobian_minimum_singular_values":min_derivatives,
                      "residuals":errors,"tolerance":1e-10}, indent=2))


if __name__ == "__main__":
    main()
