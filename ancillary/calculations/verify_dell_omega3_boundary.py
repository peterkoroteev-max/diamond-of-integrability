"""Exact cubic full-DELL boundary identities in rank three.

No elliptic parameter is sampled. A unimodular change of the four theta
characters lowers the modular valence bound before exact Laurent expansion.
The largest job is the (4,1,-2) shift. Requires a C++17 compiler.
"""

from collections import Counter
from functools import reduce
from itertools import permutations
from pathlib import Path
from tempfile import TemporaryDirectory
import shutil
import subprocess

from verify_dell_rank_three_second import encode, factored_program, gram, paths_at_order


def shear(a, b, c, d):
    return ((1, 0, 0, 0), (0, 1, 0, 0), (a, b, 1, 0), (c, d, 0, 1))


BASES = {
    (3, 3, -3): shear(0, -2, 0, -1),
    (4, 1, -2): shear(-1, -1, 0, -1),
    (4, 2, -3): ((1, 0, 0, 0), (-1, 1, 0, 0), (-1, -2, 1, 0), (0, -1, 0, 1)),
    (5, -1, -1): shear(-2, 0, -1, 0),
    (5, 0, -2): ((1, 0, 0, 0), (-1, 1, 0, 0), (-2, -1, 1, 0), (-1, 0, 0, 1)),
}


def det(b):
    from math import prod

    return sum(
        (-1) ** sum(v > w for i, v in enumerate(p) for w in p[i + 1 :])
        * prod(b[i][p[i]] for i in range(4))
        for p in permutations(range(4))
    )


def certificate(m, paths):
    sig = Counter()
    for s, d, n in paths:
        sig[tuple(sorted(d.elements())), tuple(sorted(n.elements()))] += s
    terms = [(s, Counter(d), Counter(n)) for (d, n), s in sig.items() if s]
    if not terms:
        assert m == (5, 1, -3)
        return None
    den = reduce(lambda x, y: x | y, (d for _, d, _ in terms))
    nums = [n + (den - d) for _, d, n in terms]
    common = reduce(lambda x, y: x & y, nums)
    b = BASES[m]
    assert abs(det(b)) == 1

    def transform(v):
        return tuple(sum(x * y for x, y in zip(row, v)) for row in b)

    rows = [
        (s, Counter({transform(v): a for v, a in (n - common).items()}))
        for (s, _, _), n in zip(terms, nums)
    ]
    first = list(rows[0][1].elements())
    M, G, lin = len(first), gram(first), tuple(map(sum, zip(*first)))
    bound = (sum(G[::5]) - M) // 12
    # Same safety checks as for the existing C++ integer-polynomial engine.
    choices = [a for a in range(-bound - 1, bound + 3) if a * (a - 1) // 2 <= bound]
    assert sum(abs(s) for s, _ in rows) * len(choices) ** M < 2**127
    for _, fs in rows:
        fs = list(fs.elements())
        assert (len(fs), gram(fs), tuple(map(sum, zip(*fs)))) == (M, G, lin)
        for i in range(4):
            assert 2 * max(map(abs, choices)) * sum(abs(v[i]) for v in fs) < 1024
    ops = factored_program(rows)
    name = ','.join(map(str, m))
    print(f'{m}: {len(paths)} words, M={M}, diagonal={G[::5]}, through p^{bound}', flush=True)
    return '\n'.join([f'{name} {bound} {len(ops)}'] + [f'{op} {v}' for op, v in ops])


def main():
    compiler = shutil.which('clang++') or shutil.which('g++')
    if not compiler:
        raise SystemExit('Use a C++17 compiler with signed __int128 support.')
    paths = paths_at_order(3)
    outer = [m for m in sorted(paths) if m[0] - m[-1] >= 6]
    assert set(outer) == set(BASES) | {(5, 1, -3)}
    jobs = [job for m in outer if (job := certificate(m, paths[m])) is not None]
    with TemporaryDirectory() as tmp:
        binary = Path(tmp) / 'dell_theta'
        source = Path(__file__).with_name('dell_theta_polynomials.cpp')
        subprocess.run([compiler, '-std=c++17', '-O3', str(source), '-o', str(binary)], check=True)
        run = subprocess.run([str(binary)], input='\n'.join(jobs) + '\n', text=True,
                             check=True, capture_output=True)
        assert len(run.stdout.splitlines()) == len(BASES)
    print('All six boundary orbits vanish identically.')


if __name__ == '__main__':
    if not __debug__:
        raise SystemExit('Run without -O.')
    main()
