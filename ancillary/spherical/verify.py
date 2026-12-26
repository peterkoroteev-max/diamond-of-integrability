"""Run the v2-r2 audit selection with Python, SymPy, mpmath and NumPy."""
from pathlib import Path
import os
import platform
import subprocess
import sys
from concurrent.futures import ThreadPoolExecutor

root = Path(__file__).resolve().parents[1]
rep = root / "representation"
core = ("cofactor_momenta", "dual_new", "figure_limits", "lower_new",
        "macdonald_vertex", "mirror_poisson", "mirror_trace", "ordinary_face",
        "quantum_dell_first_order", "top_new")
files = (sorted((root / "spherical").glob("check_*.py"))
         + [root / "calculations" / ("check_" + name + ".py") for name in core]
         + sorted(rep.glob("check_*.py"))
         + sorted((rep / "dell-daha" / "bernstein-limits").glob("check_*.py"))
         + [rep / "filtered/check_filtered.py", rep / "audit/check_revision.py"])


def run(path):
    env = dict(os.environ, PYTHONDONTWRITEBYTECODE="1", OPENBLAS_NUM_THREADS="1",
               VECLIB_MAXIMUM_THREADS="1", OMP_NUM_THREADS="1", PYTHONOPTIMIZE="")
    result = subprocess.run([sys.executable, "-B", path.name], cwd=path.parent,
                            stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                            text=True, env=env)
    if result.returncode:
        raise RuntimeError(f"{path.name} failed\n{result.stdout}")
    return path.relative_to(root), result.stdout


if __name__ == "__main__":
    import numpy, sympy, mpmath
    print("Python", platform.python_version(), "NumPy", numpy.__version__,
          "SymPy", sympy.__version__, "mpmath", mpmath.__version__)
    with ThreadPoolExecutor(3) as pool:
        for path, output in pool.map(run, files):
            print("Passed", path, flush=True)
            if path.parent == Path("spherical"):
                print(output.rstrip(), flush=True)
    print("All", len(files), "programs passed.")
