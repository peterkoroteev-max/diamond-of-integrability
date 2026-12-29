# Quantum separation of variables for DELL

[Read the four-page research note](DELL-separation.pdf) · [LaTeX source](DELL-separation.tex) · [Run the checks](verify.py) · [The Diamond of Integrability, v2](https://arxiv.org/abs/2612.14966v2)

This is a follow-up to Section 1. The theorem numbers in the note refer to v2. The question is whether one operator can separate **all** the double-elliptic Hamiltonians and recover the marked classical points in the semiclassical limit.

For three particles we omit column 1 of the Wronskian. The transform translates the center of the other two particles by a fixed amount and integrates in their relative position. Equation (4) determines ratios of translates of the density. Varying the center in the classical limit forces the remaining columns to be proportional at both separated points. This is how the marking in Theorem 1.10 enters.

For generic continuous framing, equation (5) proposes a factorization of the transformed stationary affine Laumon elliptic genus into $N-1$ Baxter functions, up to a scalar independent of the separated positions. The transform uses the left-normalized modes $H_r=D_0^{-1}D_r$, the forward particle shift and the backward separated shift. The full-flag order is $(2,3,\ldots,N,1)$.

**Scope.** The note sketches a formal argument in the two elliptic parameters. The stronger condition on the retained center requires a separate choice of Fourier normalization. Its all-rank justification, a global quantum kernel respecting both sets of periods, and a contour with inversion remain open. The code supplies finite checks at explicit parameters. The calculations below are separate from the results stated in v2.

## Reproduce the calculations

From the repository root, use Python 3.11 or 3.12 with assertions enabled. The scripts use the standard library, NumPy and mpmath. They generate their own inputs.

```sh
python3 -m venv .venv
. .venv/bin/activate
python -m pip install numpy mpmath
python -B ancillary/dell-separation/verify.py
```

For a single check, run the linked Python file directly. The two commands below use only the standard library. Keep neighboring modules together.

```sh
python3 -B ancillary/dell-separation/laumon-factorization/check_factorization.py
python3 -B ancillary/dell-separation/higher-separation/separation_kernel.py
```

Each program has a matching output file. The reference run used Python 3.12.4, NumPy 1.26.4 and mpmath 1.3.0. Floating-point residuals may vary. From this directory, run `pdflatex DELL-separation.tex` twice to rebuild the note.

## Three particles

| What is checked | Program | Recorded output |
| --- | --- | --- |
| Independent recurrences for the two energies, including the unused scalar branch | [Chamber](infinite-shift/check_chamber.py) | [Rational and finite-field coefficients](infinite-shift/check_chamber.txt) |
| Both rows of (1) for one change of basis at an irrational step | [Fourier sections](infinite-shift/check_orbit.py) | [Residuals on five interior modes](infinite-shift/check_orbit.txt) |
| The two marked points, interpolation and the symplectic form | [Classical map](infinite-shift/check_marked.py) | [Numerical residuals](infinite-shift/check_marked.txt) |
| Density ratios, period multipliers and the original separated rows | [Relative kernel](global-kernel/check_global_kernel.py) | [Theta equations through order five in $\omega$ and rows through order three](global-kernel/check_global_kernel.txt) |
| The product of two scalar waves evaluated independently of the [fixed-point sum](laumon-factorization/laumon_fixed_points.py) | [Factorization](laumon-factorization/check_factorization.py) | [Three coefficient boxes](laumon-factorization/check_factorization.txt) |

## Higher rank and global geometry

| What is checked | Program | Recorded output |
| --- | --- | --- |
| Particle energies against all scalar branches | [Energies](higher-separation/energy_checks.py) | [Ranks 4 to 6](higher-separation/energy_checks.txt) |
| Stationary pole cancellation and agreement with the particle wave | [Localization](higher-separation/localization_checks.py) | [Colored fixed points](higher-separation/localization_checks.txt) |
| The Fourier kernel computed from the operators and then applied to the geometric series | [Product test](higher-separation/separation_kernel.py) | [Ranks 4 to 6](higher-separation/separation_kernel.txt) |
| The stronger center condition in a different normalization | [Center translation](higher-separation/relative_center_checks.py) | [Rank 4 through one winding and order three in $\omega$](higher-separation/relative_center_checks.txt) |
| Ranks of the linearized equations at $p=\omega=0$ | [Jacobians](marked-descent/jacobian_check.py) | [Exact ranks](marked-descent/jacobian_check.txt) |
| Reindexing of shifts and signs under period translations | [Period action](marked-descent/period_check.py) | [Exact identities](marked-descent/period_check.txt) |
| Every retained maximal minor after solving at two center values | [Marked points](marked-descent/marked_minors.py) | [Numerical residuals, ranks 3 to 7](marked-descent/marked_minors.txt) |
| The compensating factor on the Picard cover | [Picard lift](marked-descent/picard_lift.py) | [Transport errors](marked-descent/picard_lift.txt) |

For example, in the four-particle finite-field test, the kernel has 10,000 entries. Its three rows give 30,000 identities. After applying the kernel to a sum over 11,493 colored fixed points and removing the scalar normalization, all 1,024 tested image coefficients agree with a product of three Baxter functions. The rank-six test uses a smaller box. The rank-seven calculations concern the marking and the period action.
