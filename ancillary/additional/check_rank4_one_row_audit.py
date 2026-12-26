"""Replay two rank-four checks to omega^3 using the submitted exact verifier.
Usage: python3 check_rank4_one_row_audit.py /path/to/manuscript
"""
from fractions import Fraction as F
from pathlib import Path
import sys
root=Path(sys.argv[1]) if len(sys.argv)>1 else Path(__file__).resolve().parents[2]
source=(root/'ancillary/calculations/verify_one_row.py').read_text()
assert source.count('L = 2  # through omega**2')==1
scope={'__name__':'audit_check'}
exec(compile(source.replace('L = 2  # through omega**2','L = 3  # through omega**3'),'<submitted verifier at order three>','exec'),scope)
for m in (0,2):
    scope['check'](tuple(map(F,(2,3,7,13))),m,F(4,7))
print('Passed: N=4, m=0,2, Q=2/3, t=3/5, x=(2,3,7,13), z=4/7, all coefficients through omega^3.')
