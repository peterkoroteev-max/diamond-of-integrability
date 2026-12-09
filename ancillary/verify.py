"""Run the cross-oval calculations in this reader companion."""
import argparse
import os
from pathlib import Path
import subprocess
import sys


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--core", action="store_true", help="run the short cross-oval list and the historical checks")
    parser.add_argument("--list", action="store_true", help="print the selected scripts without executing them")
    args = parser.parse_args()
    root = Path(__file__).resolve().parent
    core = ("check_cofactor_momenta", "check_dual_new", "check_figure_limits", "check_lower_new",
            "check_macdonald_vertex", "check_mirror_poisson", "check_mirror_trace", "check_ordinary_face",
            "check_quantum_dell_first_order", "check_top_new")
    scripts = ([root / "calculations" / (n + ".py") for n in core] if args.core
               else sorted((root / "calculations").glob("check_*.py")))
    scripts += sorted((root / "legacy/corners").glob("*.py"))
    scripts += [root / "legacy" / s for s in (
        "limits/verify_recent_limits.py", "oval23/oval23-checks.py", "elliptic-opers/audit-checks.py",
        "elliptic-opers/sl2-v6-checks.py", "elliptic-sl2/sl2-v5-checks.py")]
    env = dict(os.environ, PYTHONDONTWRITEBYTECODE="1", OPENBLAS_NUM_THREADS="1", VECLIB_MAXIMUM_THREADS="1")
    for path in scripts:
        if args.list:
            print(path.relative_to(root.parent))
            continue
        print("Running", path.relative_to(root.parent), flush=True)
        result = subprocess.run([sys.executable, "-B", path.name], cwd=path.parent, env=env,
                                stdout=subprocess.PIPE, stderr=subprocess.STDOUT)
        if result.returncode:
            sys.stdout.buffer.write(result.stdout)
            sys.exit(result.returncode)
    if not args.list:
        print("Passed", len(scripts), "checks.")


if __name__ == "__main__":
    main()
