# The Diamond of Integrability

Peter Koroteev. This repository accompanies v1 of the manuscript. [Read the paper](main.pdf), open the [TeX source](main.tex), or use the table below to find an individual calculation. GitHub’s **Code → Download ZIP** includes the paper, sources, figures, scripts, and recorded data.

**[Quantum separation of variables for DELL](ancillary/dell-separation/)** follows [v2 of the paper](https://arxiv.org/abs/2612.14966v2). The [research note](ancillary/dell-separation/DELL-separation.pdf) describes the three-particle kernel, a proposed Baxter factorization in arbitrary rank and open questions about global descent. [Thirteen checks](ancillary/dell-separation/verify.py) test factorization through rank six and the marked geometry through rank seven.

**[Calculations for v2](ancillary/README.md)** include the [spherical DELL current](ancillary/spherical/), [four generators](ancillary/spherical/four-generators/) and [representation theory](ancillary/representation/). The [v2-r4 verification guide](ancillary/VERIFICATION-v2-r4.md) covers the [Hall current and rank bound](ancillary/audit-v2-r3/check_hall_bounds.py), the [66-program suite](ancillary/spherical/verification.txt) and the separate Laumon, Pieri and Wilson calculations. The manuscript files here remain at v1.

The [longer version of Section 1.8](ancillary/evidence/dell-quantum-section-long-version.pdf) preserves the earlier theorem numbers, specializations, and finite-order checks. The [commutator calculations](ancillary/evidence/dell-commutator-calculations.tex) and [rank-two identities](ancillary/evidence/dell-rank-two-specializations.tex) are also available as TeX.

| Result | Longer draft | Current paper |
| --- | --- | --- |
| Commutativity of the normalized DELL modes | Theorem 1.25 | Theorem 1.17 |
| Stationary affine Laumon joint wave | Theorem 1.54 | Theorem 1.18 |
| Odd moments and complementary subsets | 1.48–1.49 | 1.27–1.28 |
| Integer coupling and generic interpolation for two particles | 1.50–1.51 | 1.29–1.30 |
| Framing reflection, odd moments, and the even tests in arbitrary rank | 1.52–1.53 | 1.31–1.32 |
| Two-particle bulk energies and folded residues | Proposition 1.41 | Proposition 1.33 |

## Start with one oval

The section numbers agree with the oval numbers. Each link in the last column opens an independent calculation. Its header, inputs, and assertions specify what is being tested. For the full command list, parameter choices, and optional dependencies, see the [calculation guide](CALCULATIONS.txt).

| Oval | Manuscript | One calculation to start with |
| --- | --- | --- |
| 1 | [Double-elliptic system (DELL)](sections/oval-1-double-elliptic.tex) | [Conjugation at equal coupling and shift](ancillary/calculations/check_dell_equal_shift.py) |
| 2 | [Dual elliptic Ruijsenaars system](sections/oval-2-dual-elliptic-rs.tex) | [Elliptic Pieri branching](ancillary/calculations/check_dual_pieri_branch.py) |
| 3 | [Elliptic Ruijsenaars system](sections/oval-3-elliptic-rs.tex) | [Reconstruction of the separated energies](ancillary/calculations/check_ers_separated_energies.py) |
| 4 | [Dual elliptic Calogero-Moser system](sections/oval-4-dual-elliptic-cm.tex) | [Branching and the spectral expansion](ancillary/calculations/check_oval4_branching_spectral_jet.py) |
| 5 | [Trigonometric Ruijsenaars system](sections/oval-5-trigonometric-rs.tex) | [Flag vertex and Macdonald polynomials](ancillary/calculations/check_macdonald_vertex.py) |
| 6 | [Elliptic Calogero-Moser system](sections/oval-6-elliptic-cm.tex) | [Ordinary elliptic face, including the differential limit](ancillary/calculations/check_ordinary_face.py) |
| 7 | [Rational Ruijsenaars system](sections/oval-7-rational-rs.tex) | [Lower-face Wronskian checks](ancillary/calculations/check_lower_new.py) |
| 8 | [Trigonometric Calogero-Moser system](sections/oval-8-trigonometric-cm.tex) | [Lower-face Wronskian checks](ancillary/calculations/check_lower_new.py) |
| 9 | [Rational Calogero-Moser system](sections/oval-9-rational-cm.tex) | [Lower-face Wronskian checks](ancillary/calculations/check_lower_new.py) |

For the comparisons between ovals, see the [mirror and bispectral section](sections/mirror-bispectral.tex). For oval 4 the [Fourier determinant and an alternative one-row calculation](ancillary/evidence/oval-4-fourier-and-one-row.tex) supplement the interlacing proof. The [elliptic heat-equation check](ancillary/calculations/check_oval4_ecm_heat_link.py) and the [test of a stationary scalar gauge](ancillary/calculations/check_oval4_ecm_label_obstruction.py) concern different questions about ovals 4 and 6.

## Reproduce a calculation

From the repository root, use Python 3.11 or later and create an environment. The commands below use a Unix shell.

```sh
python3 -m venv .venv
. .venv/bin/activate
python -m pip install -r requirements.txt
python -B ancillary/calculations/check_figure_limits.py
python -B ancillary/verify.py --core
```

The first script is a short, standalone check. The final command runs 22 cross-oval and earlier checks. Add `--list` to see their paths without running them. Most scripts print their results to standard output. Some use exact identities, while others evaluate finitely many coefficients or sample numerical parameters. The scope of the proofs is stated in the manuscript.

Some of the specialized symbolic calculations use `python-flint` 0.9 or later. Install it with `python -m pip install 'python-flint>=0.9'` for those commands. The C++ certificates require a C++17 compiler with signed 128-bit integer support. The optional `.wl` scripts use the Wolfram Language. None of these are needed to read or build the paper.

- [Calculations and JSON results](ancillary/calculations/) include the current Python checks, C++ source, and Wolfram Language scripts.
- [Additional calculations in TeX](ancillary/evidence/) give coefficient tables and longer derivations, including the [finite commutator checks for ovals 2 and 4](ancillary/evidence/oval-2-and-4-commutator-checks.tex).
- [Earlier checks and datasets](ancillary/legacy/) cover elliptic opers, Wronskians, and degeneration limits. The files can be opened individually.
- [Figures](figures/) contains the editable TikZ diagrams. [References](references.tex) and [historical references](references-history.tex) contain the bibliography.

To investigate one result with a language model, start with the relevant section and calculation in the table. If a section uses `\input`, include the named TeX file from this repository. Ask which equation the script tests, for what ranks and parameters, and whether the conclusion uses exact arithmetic, a finite expansion, or numerical evaluation.

## Build and cite the version you used

With TeX Live and `latexmk` installed, run the following command from the repository root.

```sh
latexmk -pdf -interaction=nonstopmode -halt-on-error -outdir=build main.tex
```

The rebuilt paper is `build/main.pdf`. The bibliography is included as TeX, and the figures are drawn by TikZ. For a reproducible citation to these files, use the GitHub commit permalink and identify the manuscript version. When reporting a correction, include the equation or theorem, the script and command if relevant, and the commit you checked.
