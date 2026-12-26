# Reproducing the calculations for The Diamond of Integrability, v2-r4

The repository contains the v1 manuscript and calculations for v2. The table references below follow the 504-page v2-r4 draft. The [earlier snapshot](https://github.com/peterkoroteev-max/diamond-of-integrability/tree/4d01382d0c6ab17854d42d4d16e30e38d8358949) preserves the original 413-file manifest and the 66-program suite. The current version adds the Hall script, its output and this guide.

**Proof dependencies.** The general proofs of commutativity, the spherical current, Pieri branching, stationary regularity, the Laumon wave and the Wilson energies are independent of these programs. Some separate finite calculations use exact cancellation or interpolation. Their commands and hypotheses are given below. A rational sample establishes agreement only at the indicated parameters. The calculation instructions for former appendices in the snapshot describe earlier drafts.

## Hall current and the rank bound

Run this independent check from the repository root.

```sh
python3 -B ancillary/audit-v2-r3/check_hall_bounds.py
```

This [standalone script](audit-v2-r3/check_hall_bounds.py) needs only Python 3.10 or later. It compares the scalar ordered minors to signed alternants at distinct integer letters, including repeated gaps, and compares the sum to the truncated product. It then maximizes the initial strip sizes by subset recursion. A separate rational test compares direct products of forward and backward shifts with the predicted shuffle factors. See [the exact counts](audit-v2-r3/results.txt). The script checks 973 alternants, 138 strip maxima and 90 products of mixed shifts. These are finite tests for Theorem 1.48 and Lemma 10.15 in v2-r4.

## Verify the files and run the 66 selected programs

Run the commands from the **repository root**. Keep the directories intact and Python assertions enabled. Use Python 3.11 or 3.12.

```sh
shasum -a 256 -c ancillary/SHA256SUMS
python3 -m venv .venv
. .venv/bin/activate
python3 -m pip install -r requirements.txt
python3 -B ancillary/spherical/verify.py
```

The [manifest](SHA256SUMS) covers 416 files. The selected run ends with `All 66 programs passed.` Compare [the recorded transcript](spherical/verification.txt) for individual paths and versions. Its environment used Python 3.12.4, NumPy 1.26.4, SymPy 1.14.0 and mpmath 1.3.0. The runner selects seven spherical checks, ten cross-oval checks, 43 top-level representation checks, four Bernstein-limit checks and two further representation checks.

For the spherical formula (`dbr:hall-law`), these three commands rerun part of that selection.

```sh
python3 -B ancillary/spherical/check_minors.py
python3 -B ancillary/spherical/check_stable.py
python3 -B ancillary/spherical/check_boundaries.py
```

The first two use finite matrices in ranks two and three. They test ordered complementary minors through partition size six, including a reversed-order control, and the rule for removing the determinant shift through size eight. The third checks selected signed modes at two rational parameter pairs through the mixed term in the two elliptic parameters. The proof of detection in bounded degree uses the full particle action.

## Independent calculations outside the 66-program selection

The tables give individual commands from the repository root. For rows marked **FLINT**, first run `python3 -m pip install 'python-flint>=0.9'`. The C++ check requires a C++17 compiler supporting signed 128-bit integers. Only the optional generic second-winding command needs Wolfram Language.

### Dual elliptic Ruijsenaars and the Pieri rule

| v2-r4 location | Command | Scope |
|---|---|---|
| p. 149, connected interval and (2.22) | `python3 -B ancillary/calculations/verify_connected_five.py` | The interval from (2,2,1) to (4,1,0) in rank three. After one pairwise cancellation the two remaining Laurent calculations go through orders three and one. The valence bound completes this particular check. See `ancillary/evidence/quantum-dual-connected-five.tex`. |
| p. 161, three-particle minors | `python3 -B ancillary/calculations/prove_dual_gl3_minor.py --verbose` | The one-box reduction has 16 signed theta products and 7, 28 and 13 evaluations at successive levels. Complementation gives the other interior minor. See `ancillary/evidence/oval-2-three-particle-interpolation.tex`. |
| p. 161, (2.30), `eq:dual-four-tail-eval` | `python3 -B ancillary/calculations/check_dual_four_tail_two_box.py --width 4` | **FLINT**. All four roots on the generic marked curve for the 35 shapes with last part zero and first part at most four. Further families appear in `ancillary/evidence/oval-2-four-particle-reductions.tex`. The all-partition result follows from the induction in `thm:dual-all-rank-pieri`. |
| p. 162, direct commutators | `python3 -B ancillary/calculations/verify_quantum_dual_boundaries.py` | **C++**. At vanishing position elliptic parameter the defaults test modes (1,2) at momentum orders three and four in rank three and pairs (1,2), (1,3), (2,3) at order one in rank four. |

### Stationary Laumon wave

The proof of `thm:ers-laumon-rank-two` uses the framing induction in `prop:ers-laumon-framing-induction`. The higher-rank proof is `thm:ers-laumon-all-ranks`. The following calculations give separate comparisons with the recurrence `eq:ers-laumon-theta-recursion` and its geometric inputs.

| v2-r4 location | Command | Scope |
|---|---|---|
| Stationary regularity, `thm:ers-laumon-stationary` | `python3 -B ancillary/calculations/check_laumon_tangent_rows.py` | Both ordered ranges against the original strings, for all 3,596 tuples of total size at most six in ranks two through five. |
| p. 203, first winding | `python3 -B ancillary/calculations/check_ers_shiraishi_first_winding.py` | Cleared identities over the rational function field in a, Q, t and x. The separate finite-rotation comparison checks the four shapes for m from 1 through 14 and the endpoints. |
| pp. 203–204, second winding | `python3 -B ancillary/calculations/check_ers_shiraishi_second_winding.py` | Exact in a and x at (Q,t) = (1/2,1/3) and (2/3,3/5). Four and fourteen stable tails at windings one and two. |
| p. 204, symbolic second winding | `python3 -B ancillary/calculations/check_ers_shiraishi_second_winding.py --wolfram /path/to/WolframKernel` | Substitute the local executable path. The driver supplies the generated diagrams to the adjacent `.wl` file. Look for `generic two-instanton wave verified` when Q and t remain indeterminate. |
| p. 204, bulk normalization | `python3 -B ancillary/calculations/check_ers_laumon_bulk_scalar.py` | Exact cancellation of the three polar coefficients for both framing lifts. See the table counts below. |
| p. 205, third winding | `python3 -B ancillary/calculations/check_ers_shiraishi_third_winding_flint.py` | **FLINT**. Forty stable tails, exceptional rows and the rational residual in a, Q, Q/t and x. |
| pp. 205–208, fourth winding, `eq:ers-quartic-grid` | `python3 -B ancillary/calculations/check_ers_la_sum_fourth.py --generic-quartic --jobs 4` | **FLINT**. Boundary rows and a symbolic stable position variable. The 16 direct evaluations give 27 interpolation values using inversion of the 11 constants. |
| pp. 207–208, Macdonald induction, `eq:ers-laumon-pieri-target` | `python3 -B ancillary/calculations/check_ers_macdonald_induction.py` | Two rational triples (Q,t,a) = (4/9,3/5,7/4) and (9/16,4/7,5/2). Each test compares seven energies and 49 coefficients with both cyclic exponents between zero and six. |
| p. 215, fifth winding | `python3 -B ancillary/calculations/check_ers_la_sum_fourth.py --generic-quintic --jobs 4` | **FLINT**. The 17 direct evaluations give 29 values by inversion. At winding five the program checks the four independent positive modes m = 1,2,3,4. The reduction to these modes uses (3.16). |
| pp. 216–218, (3.17)–(3.18) | `python3 -B ancillary/calculations/check_ers_integer_bloch.py` | At Q = 2/3 and a = 7/5, boundary coefficients for r = 1 through 4 and 0 ≤ m ≤ 5r. The finite-rotation test uses κ = 5/4, r = 1,2, −2 ≤ h ≤ 3 and shifted orders zero through three. The extension to general h at finite rotation remains conjectural. |
| p. 218, three-particle rays | `python3 -B ancillary/calculations/check_ers_rank_three_rays.py --width 2` | **FLINT**. Both noncentral equations for (M,b,c), with b,c from zero through two and min(b,c) ≤ 1. The program checks short rows and the symbolic tail. Cyclic rotations follow by relabeling degrees and framings. |

For the **bulk-normalization table**, let ε = κ − 1. In the order p/ε, p²/ε², p²/ε, the reported pairs (expanded terms, groups) are (4,2), (14,3), (148,30) for the lift (κs₁,s₂). Holding the framing fixed changes the last pair to (124,30). The program adds the rational multipliers within each group and requires every sum to vanish. This calculation certifies the displayed polar cancellations through degree two. It does not compare the finite parts.

### Wilson energies

The general argument in `thm:ers-wilson-all-ranks` uses the particle restriction and orbit equations. The alternative Noumi-Sano derivation is in `ancillary/evidence/wilson-noumi-sano.tex`.

| v2-r4 location | Command | Scope |
|---|---|---|
| p. 236, rank three | `python3 -B ancillary/calculations/check_ers_separated_energies.py --generic --degree 3` | **FLINT**. Both noncentral energies from the separated orbits and the chamber recursion through p³, with Q, t, s₁/s₃ and s₂/s₃ indeterminate. |
| p. 236, rank three with localization | `python3 -B ancillary/calculations/check_ers_separated_energies.py --rank 3 --degree 8 --line` | Adds the normalized full-line partition sum. The three calculations are compared through p⁸ at (Q,t) = (1/2,1/3) and s = (5,11,29). |
| p. 239, rank two | `python3 -B ancillary/calculations/check_ers_wilson_rank_two_generic.py --degree 7` | **FLINT**. Full fundamental line and particle energy through p⁷ over the rational function field in Q, t and s₁/s₂. The program also compares the first residue at each newly appearing resonance. |
