"""Compare the elliptic difference minors with their Fourier expansions in rank three."""
from collections import defaultdict
from itertools import permutations, product
from math import prod
import json

omega = 0.08 + 0.012j
q = 0.88 + 0.18j
z = 1.56 - 0.22j
x = (0.72 - 0.21j, 1.23 + 0.12j, 1.74 - 0.32j)
p = (0.67 + 0.23j, 1.42 + 0.51j, 2.11 - 0.17j)
modes = range(-8, 10)


def theta(w):
    return sum(omega ** (n * (n - 1) // 2) * (-w) ** n for n in modes)


def minor(columns, arg):
    cols = tuple(columns)
    result = 0j
    for perm in permutations(range(len(cols))):
        inversions = sum(a > b for r, a in enumerate(perm) for b in perm[r + 1:])
        result += (-1) ** inversions * prod(
            x[cols[a]] ** r * theta(p[cols[a]] / (q ** r * arg))
            for r, a in enumerate(perm))
    return result


def vandermonde(v):
    return prod(v[b] - v[a] for b in range(len(v)) for a in range(b))


def residual(lhs, rhs):
    return abs(lhs - rhs) / max(abs(lhs), abs(rhs), 1e-12)


errors = {}
for j in (1, 2):
    adj = tuple(range(j - 1)) + (j,)
    lhs = minor(range(j + 1), z) * minor(range(j - 1), q * z)
    rhs = (x[j] * minor(range(j), z) * minor(adj, q * z)
           - x[j - 1] * minor(range(j), q * z) * minor(adj, z))
    errors[f"adjacent minor j={j}"] = residual(lhs, rhs)

omega_n = defaultdict(complex)
for nn in product(modes, repeat=3):
    deg = sum(nn)
    weight = prod(omega ** (n * (n - 1) // 2) * moment ** n for moment, n in zip(p, nn))
    arguments = tuple(pos * q ** (-n) for pos, n in zip(x, nn))
    omega_n[deg] += weight * vandermonde(arguments) / vandermonde(x)

M = q ** (-3) * prod(p)
for n in (-2, -1, 0, 1, 2):
    errors[f"coefficient recurrence n={n}"] = residual(omega_n[n + 3], M * omega ** n * omega_n[n])
for k, arg in enumerate((z, z * (1.16 + 0.09j))):
    exact = minor(range(3), arg) / vandermonde(x)
    fourier = sum(value * (-arg) ** (-n) for n, value in omega_n.items())
    errors[f"theta determinant versus Fourier sum {k}"] = residual(exact, fourier)
    errors[f"top characteristic {k}"] = residual(
        minor(range(3), omega * arg), -omega ** (-3) * M * arg ** (-3) * minor(range(3), arg))

report = {"rank": 3, "tolerance": 1e-10, "scaled_residuals": errors,
          "max_scaled_residual": max(errors.values()), "count": len(errors)}
print(json.dumps(report, indent=2))
if report["max_scaled_residual"] >= report["tolerance"]:
    raise SystemExit(1)
