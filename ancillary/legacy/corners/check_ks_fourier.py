"""Compare Fourier projection of the ordered rank-two KS current with the lattice formula."""
import cmath
import json
import math

# Finite Laurent probes in the relative coordinate X=x1/x2. Each carries zero total momentum.
CASES = [
    (0.092, 0.061, 0.97 + 0.18j, 1.07 - 0.08j, 1.28 + 0.19j),
    (0.074 + 0.011j, 0.043 - 0.008j, 1.05 - 0.11j, 0.94 + 0.09j, -0.67 + 0.31j),
]
POLYNOMIAL = {-2: 0.21 - 0.07j, -1: -0.43 + 0.31j, 0: 0.84,
              1: 0.16 + 0.37j, 3: -0.095 + 0.01j}
OUTPUT_MODES = [-3, -1, 0, 2, 4]
ROOTS = [cmath.exp(2j * math.pi * j / 64) for j in range(64)]


def ordered_action(X, p, omega, q, t, energy):
    """Compute (O1-E O0)f in position coordinates, theta coefficients to the left."""
    def probe(arg):
        return sum(value * arg**j for j, value in POLYNOMIAL.items())

    def theta(arg):
        return sum((-arg)**k * p**(k*(k-1)) for k in range(-10, 11))

    action = 0j
    for n1 in range(-11, 12):
        for n2 in range(-11, 12):
            s = n1 + n2
            if s not in (0, 1):
                continue
            weight = omega**((n1*(n1-1) + n2*(n2-1))//2)
            action += ((1 if s else -energy) * weight
                       * theta(t**(n1-n2)*X) * probe(q**(n1-n2)*X))
    return action


def lattice_coefficient(m, p, omega, q, t, energy):
    result = 0j
    for j, f_j in POLYNOMIAL.items():
        k = m - j
        U = q**m * (t/q)**k
        odd = sum(omega**(n*(n-1)) * U**(2*n-1) for n in range(-9, 10))
        even = sum(omega**(n*n) * U**(2*n) for n in range(-9, 10))
        result += (-1)**k * p**(k*(k-1)) * (odd - energy*even) * f_j
    return result


def run():
    errors = {}
    for case, parameters in enumerate(CASES, 1):
        samples = [ordered_action(x, *parameters) for x in ROOTS]
        for m in OUTPUT_MODES:
            measured = sum(y*x**(-m) for x, y in zip(ROOTS, samples)) / len(ROOTS)
            predicted = lattice_coefficient(m, *parameters)
            errors[f"case_{case}_mode_{m}"] = abs(predicted - measured)/max(1, abs(measured))
    result = {"description": "Off-shell ordered KS action versus Fourier-mode recurrence",
              "count": len(errors), "tolerance": 5e-13, "max_scaled_residual": max(errors.values()),
              "scaled_errors": errors}
    print(json.dumps(result, indent=2))
    if result["max_scaled_residual"] >= result["tolerance"]:
        raise SystemExit(1)


if __name__ == "__main__":
    run()
