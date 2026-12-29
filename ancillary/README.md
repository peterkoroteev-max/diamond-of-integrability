# The Diamond of Integrability · Calculations

This collection includes the checks accompanying v1 and calculations prepared during work on v2. The manuscript on GitHub is v1. The newer scripts include exploratory tests and counterexamples. Section and theorem numbers in their headers refer to the drafts where the calculations originated.

## DELL separation of variables

The [research note and calculation index](dell-separation/) follow Section 1 of [v2](https://arxiv.org/abs/2612.14966v2). Start with the [three-particle factorization](dell-separation/laumon-factorization/check_factorization.py), the [higher-rank Fourier kernel](dell-separation/higher-separation/separation_kernel.py) or the [marked minors](dell-separation/marked-descent/marked_minors.py). The [center translation test](dell-separation/higher-separation/relative_center_checks.py) checks a separate normalization at rank four. Run all 13 programs from the repository root with `python3 -B ancillary/dell-separation/verify.py`.

## Hall current and rank bound

The [v2-r4 guide](VERIFICATION-v2-r4.md) lists commands, parameter ranges and proof dependencies. For Theorem 1.48 and Lemma 10.15, the [Hall script](audit-v2-r3/check_hall_bounds.py) compares ordered minors with signed alternants, maximizes initial strip sums and tests products of forward and backward shifts. The [recorded output](audit-v2-r3/results.txt) covers 973 alternants in ranks 1 through 7, 138 strip maxima and 90 mixed shifts. This check runs separately from the 66-program suite and needs only the Python standard library.

```sh
python3 -B ancillary/audit-v2-r3/check_hall_bounds.py
```

## Reproduce a check

Run these commands from the directory containing `ancillary/` and `requirements.txt`. Use Python 3.11 or 3.12 with assertions enabled.

```sh
python3 -m venv .venv
. .venv/bin/activate
python -m pip install -r requirements.txt
python -B ancillary/spherical/check_minors.py
python -B ancillary/spherical/verify.py
```

The first calculation compares ordered minors with complementary determinants over the rationals. It also reverses the multiplication order as a control. The [audit runner](spherical/verify.py) runs 66 selected programs, including four checks added since the [62-program audit](spherical/verification-62.txt). The [recorded output](spherical/verification.txt) lists the programs, software versions and bounds for the spherical calculations. Keep neighboring files together because several scripts import local modules.

## Spherical double-elliptic calculations

| Question | Calculation | Output |
| --- | --- | --- |
| Which order of factors gives the complementary minor? | [Ordered minors](spherical/check_minors.py) | [Ranks 2 and 3](spherical/check_minors.txt) |
| Does the rank-independent formula give the same minors? | [Shift rule](spherical/check_stable.py) | [Through degree eight](spherical/check_stable.txt) |
| Do the position and spectral operators agree at the two elliptic limits and at mixed first order? | [Boundary comparison](spherical/check_boundaries.py) | [Rational matrix entries](spherical/check_boundaries.txt) |
| How do the four generators recover the signed modes? | [Word construction](spherical/four-generators/four_words.py) and [round trip](spherical/four-generators/check_words.py) | [Relations](spherical/four-generators/relations_1_1.txt) and [tests](spherical/four-generators/check_words.txt) |
| How do the two signs enter the exchange relation? | [Exchange](spherical/check_exchange.py) | [Edge checks](spherical/check_exchange.txt) |
| How do the elliptic currents give the strips? | [Fusion](spherical/check_fusion.py) | [Strip sizes 1 through 3](spherical/check_fusion.txt) |
| When does a proposed scalar exchange fail? | [Spectral increments](spherical/check_increments.py) and [positive modes](spherical/check_positive.py) | [Increments](spherical/check_increments.txt) and [defects](spherical/check_positive.txt) |

To regenerate the rank-two word table, run `python -B ancillary/spherical/four-generators/four_words.py 1 1`. The two arguments specify the truncations in the position and momentum elliptic parameters.

## Other calculations

- [Nine ovals](calculations/) contains the particle, Bethe, Wronskian, Laumon, Wilson and degeneration checks. The [legacy directory](legacy/) preserves earlier computations and JSON datasets. The [v1 guide](../CALCULATIONS.txt) lists the original commands.
- [Representation theory](representation/) includes the [DAHA index](representation/DAHA.md), [recorded checks](representation/verification.txt) and [surface and transform checks](representation/surface-and-transform.txt).
- [Ordered DELL calculations](representation/dell-daha/) include the [boundary exchanges](representation/dell-daha/boundary-algebroid/), [current algebra](representation/dell-daha/current-algebra/), [dynamical moments](representation/dell-daha/dynamical-moments/) and [weight geometry](representation/dell-daha/weight-geometry/).
- [Additional tests](additional/) cover the marked flag, rank-four wave, cubic shifts and bracket computations. [Derivations and coefficient tables](evidence/) include the three- and four-particle Pieri calculations.

The scripts distinguish finite identities, truncated series and numerical tests. A nonzero defect can be the expected result when a script checks an obstruction. For the precise scope, read the input ranges and assertions in each script. Run `shasum -a 256 -c ancillary/SHA256SUMS` from the directory containing `ancillary/` to verify the calculation files.
