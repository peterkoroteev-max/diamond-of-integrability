"""Check the Poincare multipliers of individual finite Laumon terms.

Run python3 check_laumon_poincare.py next to check_laumon_branch.py.
The framing is specialized only after the determinant is checked.
The two independent elliptic variables in the final check are s=t/Q
and Q. The elliptic parameter omega is held fixed.
"""
from functools import lru_cache

from mpmath import mp

from check_laumon_branch import Q, cases, cotangent, omega, s


@lru_cache(None)
def theta(a, b, mass, shift):
    """Evaluate the two infinite products directly, even at translated lifts."""
    u = mass**a * shift**b
    return mp.qp(u, omega) * mp.qp(omega / u, omega)


def fixed_term(weights, total, mass, shift):
    return mp.fprod(theta(a + 1, b, mass, shift) / theta(a, b, mass, shift)
                    for a, b in weights) / mass**total


def check(mu, degrees):
    n = len(mu)
    tangent_dual = cotangent(degrees)
    d = [0] + list(map(sum, degrees))  # d[0]=d[n]=0
    total = sum(d)
    framing = [0] * n
    power_q = 0
    for i, j, k in tangent_dual:
        framing[i] += 1
        framing[j] -= 1
        power_q += k
    assert framing == [d[i + 1] - d[i] for i in range(n)]
    assert power_q == total + sum(d[i] * (d[i] - d[i + 1]) for i in range(1, n))

    # A_i=(sQ)^i Q^mu[-i-1] in zero-based indexing.
    lam = tuple(v + m for v, m in zip(reversed(mu), framing))
    kappa = sum(x * (x - 1) // 2 for x in lam) - sum(x * (x - 1) // 2 for x in mu)
    weights = [(i - j, i - j + k + mu[-i - 1] - mu[-j - 1])
               for i, j, k in tangent_dual]
    assert sum(a for a, _ in weights) == -total
    assert sum(b for _, b in weights) == kappa

    value = fixed_term(weights, total, s, Q)
    translated_s = fixed_term(weights, total, omega * s, Q)
    translated_q = fixed_term(weights, total, s, omega * Q)
    if value == 0:
        assert translated_s == translated_q == 0
        return None, mp.zero
    err = max(abs(translated_s * Q**kappa / value - 1),
              abs(translated_q * s**kappa / value - 1))
    assert err < mp.mpf("1e-55"), (mu, degrees, kappa, err)
    return kappa, err


if __name__ == "__main__":
    for rank in range(2, 6):
        tested = vanished = nontrivial = 0
        worst, smallest = mp.zero, 0
        for signature, rows in cases(rank):
            exponent, error = check(signature, rows)
            tested += 1
            if exponent is None:
                vanished += 1
            elif exponent:
                nontrivial += 1
                smallest = min(smallest, exponent)
            worst = max(worst, error)
        assert nontrivial > 0 and smallest < 0
        print(f"N={rank}  determinants={tested}  zero={vanished}  "
              f"nonzero with kappa != 0: {nontrivial}  min kappa={smallest}  "
              f"max relative error={mp.nstr(worst, 4)}")
