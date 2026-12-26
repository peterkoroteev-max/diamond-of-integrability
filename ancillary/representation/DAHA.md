# Fixed-rank calculations

The current results on the spherical algebra appear in §1.13 of v2-r2. The fixed-rank theorem is 1.47, the common Hall current is Theorem 1.48 and the generating set is Corollary 1.49. The marked position pencil appears in §1.14. See the [new spherical checks](../spherical/verification.txt).

## Historical index for v2-r1

The table and commands below retain the earlier numbering for reproducibility. Appendices E and F and the associated claims on ordered generators have been set aside. They supply no input to the spherical proofs.

## How to read the checks

All paths below are relative to this directory. Each added program has a transcript with the same stem and a .txt extension. The 42 DELL programs include exploratory tests of choices of generators, obstructions and low-order terms. The proofs of the general statements are in the manuscript. Some programs include a deliberately incorrect comparison to test that the computed difference is detectable.

| Ovals | Where to read | Program directory or file | Scope |
|---|---|---|---|
| 1 | §1.12 | dell-daha/cherednik-two, cherednik-mixed and row-exchange under dell-daha | Two-particle theta flag, three-particle reflection identities, changes of row order. The rows.py file is a helper. |
| 1 | §§1.13 and 1.14 | dell-daha/bernstein-Y, dell-daha/pbw, dell-daha/cyclic | Finite Hecke columns, extraction of elementary coefficients, determinant normalization, mixed cyclic relation and support. |
| 1 | §1.15 | dell-daha/hecke-relations, dell-daha/mixed-XY, dell-daha/integral-DAHA | Marked position pencil, graph residues and interaction zeros. Some tests explore further position ideals beyond Proposition 1.51. |
| 1 | Appendices E and F | dell-daha/cyclic, dell-daha/spectral-residues | Sharp support, the rank-four order and the two-color calculation for the saturation bound. The polynomial obstruction is an argument in the free completed algebra. |
| 2 and 3 | §§2.18 and 3.10 | dell-daha/bernstein-limits | Specialization before projection, strip gauge and vacuum variation. At oval 3 the spherical action uses symmetric Laurent polynomials completed in p. |
| 4 and 6 | §§4.10, 6.11, 6.20 and 10.17 | oval-46-periods, oval-46-auxiliary | Scalar turns, shifted labels, first derivatives on reflected germs, marked exchanges and finite dilations. The operator centralizers are proved by filtration. |
| 5, 7, 8 and 9 | §§5.7, 7.6, 8.6 and 9.9 | check_lower_daha.py and filtered/check_filtered.py | Earlier spherical and mixed checks, plus the filtered change of basis on all polynomials of degree at most three in ranks two through four at exact rational parameters. |
| 1, 4 and 6 | §10.17 and Appendix E | audit/check_revision.py | Rank-two Taylor coefficients by reflection and by the scalar differential equation through degree 28, Eulerian multiplicities and determinant degrees, first cyclic defects at three rational parameter pairs and finite permutation-orbit checks of the conjugation recursion. |

For Corollary 7.8 the filtered test computes the joint nullspace directly. Through polynomial degree three the ordered dimensions are 2, 6 and 15 for ranks 2, 3 and 4. The invariant part has dimension one in every run. For rank four the full dimension 24 is attained only after including terms through degree six. The program compares with the degree cutoff in the inversion enumerator.

## Appendix F · The integral DELL order

Both calculations use exact arithmetic. The proofs in Appendix F are independent of the finite checks.

- [Rank-four transfer](dell-daha/spectral-residues/check_rank4.py) builds the 24 columns of the filtered orthogonal section at \(t=2\) and tests the transfer at \(Q=3\) and \(\omega=0\). The [output](dell-daha/spectral-residues/check_rank4.txt) covers all six connected profiles with repeated colors, two triples with a separated spectator, and the distinct four-term string. At \(u=(4,4,2,1)\) and \((4,2,1,1)\) the value vanishes but the indicated derivative equals \(704/3645\).
- [Two-color resultant](dell-daha/spectral-residues/check_binary.py) expands the Sylvester determinant, polarizes each monomial and reduces the evaluations in the coinvariant ring. The [rank table](dell-daha/spectral-residues/check_binary.txt) gives full column rank \(\binom{b}{a}\) in all 21 cases with \(1\le a\le b\le6\).

To repeat just these two calculations from the manuscript directory and compare the outputs, run

~~~sh
cd ancillary/representation/dell-daha/spectral-residues
python3 -B check_rank4.py | diff -u check_rank4.txt -
python3 -B check_binary.py | diff -u check_binary.txt -
~~~

## Reproduction

From the directory containing ancillary/, run the following with Python assertions enabled. Python 3.11 or 3.12 with SymPy, mpmath, NumPy and SciPy suffices. The period programs perform numerical integration and can give small platform-dependent differences. Keep the subdirectories separate because a few programs import a helper by its local name.

~~~sh
set -e
cd ancillary/representation
python3 -B check_lower_daha.py
python3 -B audit/check_revision.py
for file in dell-daha/*/check_*.py oval-46-periods/check_*.py oval-46-auxiliary/check_*.py filtered/check_filtered.py
do
    python3 -B "$file"
done
~~~

The earlier suite indexed above comprised 55 programs. The loop now includes the 19 additional checks in the boundary, current, dynamical moment and weight geometry folders. The polynomial checks use exact arithmetic where stated in their source. The scripts do not test convergence for a simultaneous specialization of the two elliptic parameters in the DELL presentation, analytic completeness or a DELL tensor product rule.
