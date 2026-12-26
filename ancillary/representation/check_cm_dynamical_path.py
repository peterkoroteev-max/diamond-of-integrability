"""Checked elliptic exchange on paths with repeated colors.

Use the signed column convention. A prefix of weight mu changes the next
dynamical coordinate from lambda to lambda-k*mu. Requires Python and mpmath.
"""
from functools import lru_cache
from itertools import product
from math import comb

from mpmath import mp

mp.dps = 75
q = mp.expjpi(mp.mpc("0.17", "0.89"))
k = mp.mpc("0.117", "0.061")
lam = (mp.mpc("0.58", "-0.072"), mp.mpc("0.23", "0.15"),
       mp.mpc("-0.15", "-0.064"))
v, w = mp.mpc("0.31", "0.13"), mp.mpc("0.24", "-0.065")
tol = mp.mpf("1e-60")


@lru_cache(None)
def theta(x):
    return mp.jtheta(1, mp.pi*x, q)


def exchange(words, i, z, mode="prefix", labels=lam):
    """A_i(z) on all words. Equal letters have coefficient one."""
    indices = {word: j for j, word in enumerate(words)}
    matrix = mp.matrix(len(words))
    for word, j in indices.items():
        a, b = word[i:i+2]
        if a == b:
            matrix[j, j] = 1
            continue
        counted = {"prefix": word[:i], "suffix": word[i+2:], "none": ()}[mode]
        d = labels[a]-labels[b]-k*(counted.count(a)-counted.count(b))
        denom = theta(z+k)*theta(d)
        other = word[:i]+(b, a)+word[i+2:]
        matrix[j, j] = theta(k)*theta(d+z)/denom
        matrix[j, indices[other]] = -theta(z)*theta(d+k)/denom
    return matrix


def braid_difference(words, mode, first=v, labels=lam):
    def A(i, t):
        return exchange(words, i, t, mode, labels)
    return (A(0, first)*A(1, first+w)*A(0, w)
            - A(1, w)*A(0, first+w)*A(1, first))


def test_paths():
    words = list(product(range(3), repeat=3))
    for mode in ("prefix", "suffix", "none"):
        difference = braid_difference(words, mode)
        error = mp.mnorm(difference, mp.inf)
        if mode == "prefix":
            assert error < tol
        else:
            assert error > mp.mpf("0.01")
            # All spectator shifts drop out on words of distinct colors.
            for i, word in enumerate(words):
                if len(set(word)) == 3:
                    assert max(abs(difference[i, j]) for j in range(len(words))) < tol
        print(f"27 words, {mode}, braid residual {mp.nstr(error, 5)}")
    for i in (0, 1):
        inverse = exchange(words, i, -v)*exchange(words, i, v)
        assert mp.mnorm(inverse-mp.eye(len(words)), mp.inf) < tol

    # On 112 with d=-k, first=k the unshifted braid has an exact defect.
    target = words.index((0, 0, 1))
    detuned = (lam[1]-k, lam[1], lam[2])
    actual = braid_difference(words, "none", k, detuned)[target, target]
    expected = -theta(w)/theta(w+2*k)
    assert abs(actual-expected) < tol and abs(expected) > mp.mpf("0.01")
    print("Unshifted 112 defect formula residual", mp.nstr(abs(actual-expected), 5))


def fusion_dimension(words, cuts):
    """Dimension of the common kernel by sparse elimination on stacked rows."""
    pivots = {}
    for i in cuts:
        matrix = exchange(words, i, k)
        for j in range(len(words)):
            row = {l: matrix[j, l] for l in range(len(words)) if abs(matrix[j, l]) > tol}
            while row:
                l = min(row)
                scale = row[l]
                if l not in pivots:
                    pivots[l] = {a: val/scale for a, val in row.items()}
                    break
                for a, val in pivots[l].items():
                    row[a] = row.get(a, 0)-scale*val
                    if abs(row[a]) < tol:
                        del row[a]
    return len(words)-len(pivots)


def test_fusion():
    for length, prefix in ((2, 0), (3, 0), (4, 0), (2, 1), (3, 1)):
        words = list(product(range(3), repeat=prefix+length))
        dim = fusion_dimension(words, range(prefix, prefix+length-1))
        expected = 3**prefix*comb(3, length)
        assert dim == expected
        print(f"Block length {length}, preceding slots {prefix}, kernel dimension {dim}")


if __name__ == "__main__":
    test_paths()
    test_fusion()
