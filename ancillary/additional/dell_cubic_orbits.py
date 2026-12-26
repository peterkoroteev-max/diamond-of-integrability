"""Enumerate the exact checks still needed at order omega^3 in three particles.

Run with Python 3.9+ from any directory. This uses the manuscript's shift
enumerator and Prop. 1.21. It does not check the residual Laurent identities.
"""

import sys
from collections import Counter
from functools import reduce
from pathlib import Path

project = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(project / "ancillary" / "calculations"))
from verify_dell_rank_three_second import gram, paths_at_order


def bounds():
    for shift, paths in sorted(paths_at_order(3).items()):
        signed = Counter()
        for sign, den, num in paths:
            signed[tuple(sorted(den.elements())), tuple(sorted(num.elements()))] += sign
        residual = [(Counter(d), Counter(n)) for (d, n), c in signed.items() if c]
        if not residual:
            yield shift, len(paths), 0, None
            continue
        lcd = reduce(lambda a, b: a | b, (d for d, _ in residual))
        numerators = [n + (lcd - d) for d, n in residual]
        common = reduce(lambda a, b: a & b, numerators)
        data = set()
        for numerator in numerators:
            factors = list((numerator - common).elements())
            data.add((len(factors), tuple(map(sum, zip(*factors))), tuple(gram(factors))))
        if len(data) != 1:
            raise ValueError(f"Incompatible theta products at shift {shift}")
        degree, _, matrix = data.pop()
        bound = (sum(matrix[::5]) - degree) // 12
        yield shift, len(paths), len(residual), bound


if __name__ == "__main__":
    print("net shift     shift words    signed products    last required p power")
    rows = list(bounds())
    for shift, words, terms, last in rows:
        print(f"{str(shift):13} {words:8} {terms:18}    {last if terms else 'paired'}")
    print(f"{len(rows)} orbits, {sum(bool(r[2]) for r in rows)} residual identities")
