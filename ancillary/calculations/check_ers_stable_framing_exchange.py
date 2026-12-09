"""Exact termwise framing exchange of the relative two-particle Nekrasov character.

A monomial in the interval table is a^i Q^j x^s kappa^d. The framing exchange
replaces a by kappa^2/a and x by kappa*x/a. This script checks the equality
of the resulting signed weight multiplicities, with all parameters independent.
"""
from check_ers_shiraishi_second_winding import shapes, table
from sys import argv


def verify(k):
    rows = {
        (left[1:], right): {
            (a, q, x, c): n for a, q, x, c, n in row
        }
        for (left, right), row in zip(shapes(None, k), table(None, k))
    }
    for (a, b), row in rows.items():
        reflected = {
            (-i-s, j, s, d+2*i+s): n
            for (i, j, s, d), n in row.items()
        }
        assert rows[b, a] == reflected, (k, a, b)
    print(f'winding {k}: characters agree on all {len(rows)} stable pairs', flush=True)


if __name__ == '__main__':
    for k in range(1 + (int(argv[1]) if len(argv) > 1 else 7)):
        verify(k)
