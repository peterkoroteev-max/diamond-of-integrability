"""Run the DELL separation checks with assertions enabled, from any directory."""
from pathlib import Path
import os
import subprocess
import sys

ROOT = Path(__file__).resolve().parent
CHECKS = (
    'infinite-shift/check_chamber.py',
    'infinite-shift/check_orbit.py',
    'infinite-shift/check_marked.py',
    'global-kernel/check_global_kernel.py',
    'laumon-factorization/check_factorization.py',
    'higher-separation/energy_checks.py',
    'higher-separation/localization_checks.py',
    'higher-separation/separation_kernel.py',
    'higher-separation/relative_center_checks.py',
    'marked-descent/jacobian_check.py',
    'marked-descent/period_check.py',
    'marked-descent/marked_minors.py',
    'marked-descent/picard_lift.py',
)


def main():
    if not __debug__:
        raise SystemExit('Remove -O and PYTHONOPTIMIZE to run the assertions.')
    env = dict(os.environ, OPENBLAS_NUM_THREADS='1', MKL_NUM_THREADS='1',
               VECLIB_MAXIMUM_THREADS='1')
    for index, name in enumerate(CHECKS, 1):
        path = ROOT / name
        print(f'[{index}/{len(CHECKS)}] {name}', flush=True)
        subprocess.run([sys.executable, '-B', path.name], cwd=path.parent,
                       env=env, check=True)
    print(f'All {len(CHECKS)} DELL separation checks completed.')


if __name__ == '__main__':
    main()
