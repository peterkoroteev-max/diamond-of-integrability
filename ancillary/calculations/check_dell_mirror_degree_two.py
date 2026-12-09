"""Check the two monic waves at p=0 in Section 10 using exact rational series."""
from fractions import Fraction as F
from itertools import combinations

from verify_one_row import inv, theta, times


def mixed_coefficient(q, t):
    """Coefficient of x_i x_j for i<j in the monic KS wave P_(2)."""
    return times(times(theta(t), theta(q*q)),
                 inv(times(theta(q), theta(q*t))))


def check(q, t):
    ks = mixed_coefficient(q, t)
    swapped = mixed_coefficient(t, q)
    # The mixed coefficient of E_(2) is two minus the swapped quotient.
    assert ks[0] == 2 - swapped[0] == (1+q)*(1-t)/(1-q*t)
    expected = -(q-t)**2*(q-1)*(t-1)*(q*t+1)/(q*t)**2
    assert ks[1] + swapped[1] == expected
    return expected


if __name__ == '__main__':
    parameters = [F(2, 3), F(3, 5), F(4, 7), F(9, 8), F(11, 6)]
    for q, t in combinations(parameters, 2):
        check(q, t)
    assert check(F(2, 3), F(3, 5)) == F(-7, 1350)
    assert check(F(3, 5), F(3, 5)) == 0
    import json
    print(json.dumps({"degree": 2, "linear_coefficient_at_test_point": str(check(F(2, 3), F(3, 5)))}, indent=2))
