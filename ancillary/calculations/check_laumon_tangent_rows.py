"""Check both ordered row sums in the proof of stationary regularity.

Run with Python 3 from any directory. The only dependencies are the companion
scripts and the standard library. Compare the complete Laurent characters
for every N-tuple of partitions of total size at most six, N=2,...,5.
The reference expands the two Nekrasov products in Definition 1.1 of
Shiraishi, arXiv:1903.07495. The other two computations implement the
ordered row strings before and after telescoping, including the cyclic cut.
"""

from collections import Counter
from fractions import Fraction

from check_ers_shiraishi_wave import colors, factors


def check(parts):
    n = len(parts)
    depth = max(map(len, parts))

    def width(i, l):
        partition = parts[(l - 1) % n]
        return partition[i-l] if 0 <= i-l < len(partition) else 0

    def boxes(i):
        for l in range(i-depth+1, i+1):
            for c in range(width(i, l)):
                yield l, c

    def framing(l, m):
        # The group-ring character s_m/s_l, including the trivial character.
        return ((l-1) % n, (m-1) % n) if (l-m) % n else None

    def add(char, l, m, c, sign=1):
        # u_l^2/u_m^2 times Q^c, including the kappa power of the lifts.
        char[framing(l, m), m-l, c] += sign

    direct = Counter()
    for l, lam in enumerate(parts, 1):
        for m, mu in enumerate(parts, 1):
            for q, h in factors(lam, mu, m-l, n, Fraction(2)):
                # q is a single power of 2 encoding its exact Q exponent.
                power = q.numerator.bit_length() - q.denominator.bit_length()
                direct[framing(l, m), h, power] += 1

    raw = [Counter(), Counter()]
    telescoped = [Counter(), Counter()]
    for i in range(1, n+1):
        for l in range(i-depth+1, i+1):
            for c in range(width(i+1, l), width(i, l)):
                for m in range(l, i+1):
                    add(raw[0], l, m, c-width(i, m))
                for m in range(l+1, i+2):
                    add(raw[1], m, l, width(i+1, m)-1-c)

        for l, c in boxes(i):
            add(telescoped[0], l, i, c)
            add(telescoped[1], i+1, l, -1-c)
            for j, sign in ((i-1, 1), (i, -1)):
                for m, f in boxes(j):
                    group = 0 if l <= m else 1
                    add(telescoped[group], l, m, c-f, sign)
                    add(telescoped[group], l, m, c-f-1, -sign)

    if raw[0] + raw[1] != direct:
        raise AssertionError(("Definition 1.1", parts))
    for index in (0, 1):
        difference = telescoped[index].copy()
        difference.subtract(raw[index])
        if any(difference.values()):
            raise AssertionError(("ordered range", index+1, parts, difference))


if __name__ == "__main__":
    total = 0
    for rank in range(2, 6):
        count = 0
        for degree in range(7):
            for shape in colors(rank, degree):
                check(shape)
                count += 1
        total += count
        print(f"rank {rank}: {count} tuples through size 6")
    print(f"{total} tuples: both ordered ranges and all denominator weights agree.")
