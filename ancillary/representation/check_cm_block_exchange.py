"""Test elliptic block exchange on columns of the full color orbit.

The checked generator is A_i(v) = alpha(v,d) - beta(v,d) D_i, where
D_i exchanges adjacent slots on the right. Marks move after each crossing.
The tests use a basis of the entire invariant subspace, with no projection
after a crossing. Run with Python 3 and mpmath. Numerical checks only.
"""
from functools import lru_cache
from itertools import permutations

from mpmath import mp

mp.dps = 75
q = mp.expjpi(mp.mpc("0.17", "0.89"))
k = mp.mpc("0.117", "0.061")
top = tuple(mp.mpc(x, y) for x, y in (
    ("0.11", "0.034"), ("0.30", "-0.12"), ("0.72", "0.151")))
colors = tuple(mp.mpc(x, y) for x, y in (
    ("0.58", "-0.072"), ("0.23", "0.15"), ("-0.15", "-0.064"),
    ("0.33", "-0.23"), ("-0.36", "0.13")))
tol = mp.mpf("1e-60")


@lru_cache(None)
def theta(x):
    return mp.jtheta(1, mp.pi*x, q)


@lru_cache(None)
def entries(v, d):
    den = theta(v+k)*theta(d)
    return theta(k)*theta(d+v)/den, theta(v)*theta(d+k)/den


def swap(word, i):
    return word[:i] + (word[i+1], word[i]) + word[i+2:]


def basis(sizes):
    """Rows for all words, columns for the indicators of internal orbits."""
    rows = {}
    for word in permutations(range(sum(sizes))):
        key = tuple(tuple(sorted(word[sum(sizes[:i]):sum(sizes[:i+1])]))
                    for i in range(len(sizes)))
        rows[word] = {key: mp.one}
    return rows


def adjacent(rows, i, v, y):
    out = {}
    for word, row in rows.items():
        other = rows[swap(word, i)]
        d = y[word[i]] - y[word[i+1]]
        alpha, beta = entries(v, d)
        out[word] = {j: alpha*row.get(j, 0) - beta*other.get(j, 0)
                     for j in row.keys() | other.keys()}
    return out


def exchange(rows, blocks, cut, y):
    """Move the right block left, applying the first crossing first."""
    start = sum(map(len, blocks[:cut]))
    left, right = blocks[cut:cut+2]
    marks = [z for block in blocks for z in block]
    for j in range(len(right)):
        for i in reversed(range(start+j, start+j+len(left))):
            rows = adjacent(rows, i, marks[i]-marks[i+1], y)
            marks[i], marks[i+1] = marks[i+1], marks[i]
    target = swap(blocks, cut)
    assert marks == [z for block in target for z in block]
    return rows, target


def distance(left, right):
    return max(abs(left.get(j, 0)-right.get(j, 0))
               for j in left.keys() | right.keys())


def invariant_error(rows, blocks):
    errors = [mp.zero]
    start = 0
    for block in blocks:
        for i in range(start, start+len(block)-1):
            errors.append(max(distance(row, rows[swap(word, i)])
                              for word, row in rows.items()))
        start += len(block)
    return max(errors)


def test(sizes):
    initial = basis(sizes)
    strings = tuple(tuple(z-j*k for j in range(size))
                    for z, size in zip(top, sizes))
    errors = []

    def path(cuts):
        rows, blocks = initial, strings
        for cut in cuts:
            rows, blocks = exchange(rows, blocks, cut, colors)
            # Test each intermediate block invariant subspace directly.
            errors.append(invariant_error(rows, blocks))
        return rows, blocks

    def compare(left, right):
        rows, blocks = left
        target, order = right
        assert blocks == order
        errors.append(max(distance(rows[w], target[w]) for w in rows))

    for cut in range(len(sizes)-1):
        compare(path((cut, cut)), (initial, strings))
    if len(sizes) == 3:
        compare(path((0, 1, 0)), path((1, 0, 1)))
    assert max(errors) < tol, (sizes, max(errors))
    print(f"Blocks {sizes}, {len(initial)} words, "
          f"max residual {mp.nstr(max(errors), 4)}")


def test_detuning():
    # A 2+1 exchange is A_1(v) A_2(w), with A_2(w) applied first.
    z1, z3 = top[:2]
    z2 = z1-k-mp.mpc("0.04", "0.017")
    blocks = ((z1, z2), (z3,))
    v, w = z1-z3, z2-z3
    initial = basis((2, 1))
    rows, target = exchange(initial, blocks, 0, colors)
    defect = invariant_error(rows, target)
    assert defect > mp.mpf("1e-5")

    # For this color orbit beta(v,-k) and alpha(v,-v) vanish. On the
    # column e_123 + e_213 only alpha(v,-k) alpha(w,k-v) survives.
    rows, _ = exchange(initial, blocks, 0, (-v, k-v, mp.zero))
    col = ((0, 1), (2,))
    observed = rows[(0, 1, 2)][col] - rows[(0, 2, 1)][col]
    expected = theta(k)*theta(w+k-v)/(theta(v+k)*theta(w+k))
    assert abs(observed-expected) < tol and abs(expected) > mp.mpf("1e-5")
    print(f"Detuned (2, 1), defect {mp.nstr(defect, 4)}, "
          f"special-orbit formula residual {mp.nstr(abs(observed-expected), 4)}")


if __name__ == "__main__":
    for partition in ((1, 1), (2, 1), (1, 2), (1, 1, 1),
                      (2, 2), (3, 1), (1, 2, 1), (2, 2, 1), (3, 1, 1)):
        test(partition)
    test_detuning()
