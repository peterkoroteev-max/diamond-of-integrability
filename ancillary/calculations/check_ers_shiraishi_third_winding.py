"""Verify the rank-two cubic eigenfunction over Q(a,Q,b,x), b=Q/t, x=Q^m.

Run with --wolfram /path/to/WolframKernel. Pass --sample to verify instead
at one coupling and shift, keeping a and x indeterminate. Pass --half-shift
to fix Q=1/2 while retaining indeterminate coupling, a and x. Factor tables
are computed directly from Shiraishi's finite-rotation Nekrasov products.
"""

import argparse, subprocess, tempfile
from fractions import Fraction
from pathlib import Path
from math import prod
from itertools import product
from check_ers_shiraishi_wave import factors
from check_ers_wilson_full_line import colors
from check_ers_shiraishi_second_winding import table


def verify_reduction():
    # Compare against the uncompressed definitions at generic finite rotation.
    q, b, a, kappa = map(Fraction, [2, 3, 5, 7])
    h = lambda v: (1 - b * v) / (1 - v)

    def weight(pair):
        n = sum(map(sum, pair))
        return b ** (-n) * prod(
            h(a ** (i - j) * v * kappa**u)
            for i, j in product(range(2), repeat=2)
            for v, u in factors(pair[i], pair[j], j - i, 2, q)
        )

    for m in (0, 1, 2, 3, 4, 5, 7):
        k = 3
        # Independent enumeration over the FULL number of boxes.
        exact = []
        for pair in colors(2, m + 2 * k):
            if sum(pair[0][1::2]) + sum(pair[1][::2]) == k:
                exact.append(weight(pair) / weight((((m,) if m else ()), ())))
        for choice in [m, None] if m >= 3 else [m]:
            compressed = [
                b ** (-2 * k)
                * prod(
                    h(a**i * q ** (d + m * s) * kappa**u) ** n for i, d, s, u, n in row
                )
                for row in table(choice, k)
            ]
            assert sorted(exact) == sorted(compressed)
        assert len(exact) == (27, 36, 39, 40)[min(m, 3)]
    print("Finite-rotation cubic weights agree at m=0,1,2,3,4,5,7.", flush=True)


def verify(kernel, sample, half_shift=False):
    with tempfile.TemporaryDirectory() as directory:
        f = Path(directory) / "shapes.wl"
        fix = "q=1/2;b=3/2;" if sample else "q=1/2;" if half_shift else ""
        lines = [fix, f"isSample={str(bool(fix))};"]
        for k in (1, 2, 3):
            shapes = table(None, k)
            ex = sorted(
                {
                    Fraction(-j, s)
                    for terms in shapes
                    for i, j, s, h, n in terms
                    if i == 0 and s
                }
            )
            assert len(shapes) == (4, 14, 40)[k - 1] and ex == list(range(-k, k))
            print(
                f"k={k}: {len(shapes)} stable pairs, exceptional m in [{-k},{k-1}]",
                flush=True,
            )
            for m in [None, *range(8)]:
                entries = str(table(m, k)).translate(
                    str.maketrans({"[": "{", "]": "}", "(": "{", ")": "}"})
                )
                lines.append(f'rows[{m if m is not None else "All"},{k}]={entries};')
        f.write_text("\n".join(lines))
        script = Path(__file__).resolve().with_suffix(".wl")
        marker = (
            "specialized" if fix else "generic"
        ) + " three-instanton wave verified"
        with subprocess.Popen(
            [kernel, "-noinit", "-noprompt", "-script", str(script)],
            cwd=directory,
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            text=True,
        ) as proc:
            found = False
            for line in proc.stdout:
                print(line, end="", flush=True)
                found |= marker in line
            status = proc.wait()
        if status or not found:
            raise RuntimeError(f"certificate incomplete, exit {status}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--wolfram", required=True)
    group = parser.add_mutually_exclusive_group()
    group.add_argument("--sample", action="store_true")
    group.add_argument("--half-shift", action="store_true")
    args = parser.parse_args()
    verify_reduction()
    verify(args.wolfram, args.sample, args.half_shift)
