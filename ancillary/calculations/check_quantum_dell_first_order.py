"""Check the first momentum-nome correction of the normalized KS operators.

These are finite coefficient checks, not a proof of quantum commutativity.
The position-nome-zero checks use exact fractions.  The elliptic checks use
a truncated theta series and compare two truncations at high precision.
The commutator checks use no eigenfunction or symmetric-function restriction.
Separate rank-two checks act on the constant and degree-one symmetric states.
"""
from collections import defaultdict
from fractions import Fraction
from functools import lru_cache
from itertools import combinations, product
import json

import mpmath as mp


def degree(n):
    return sum(a * (a - 1) // 2 for a in n)


def classified_modes(rank):
    zero = set(product((0, 1), repeat=rank))
    first = set()
    for a in range(rank):
        others = [b for b in range(rank) if b != a]
        for bits in product((0, 1), repeat=rank - 1):
            for exceptional in (-1, 2):
                n = [0] * rank
                n[a] = exceptional
                for b, bit in zip(others, bits):
                    n[b] = bit
                first.add(tuple(n))
    return zero, first


def check_classification(rank):
    classified = classified_modes(rank)
    # The larger range also includes the first excluded entries, -2 and 3.
    enumerated = [set(), set()]
    for n in product(range(-2, 4), repeat=rank):
        d = degree(n)
        if d <= 1:
            enumerated[d].add(n)
    assert tuple(enumerated) == classified
    counts = {}
    for r in range(-1, rank + 2):
        actual = {n for n in classified[1] if sum(n) == r}
        expected = set()
        for a in range(rank):
            others = [b for b in range(rank) if b != a]
            for exceptional, size in ((-1, r + 1), (2, r - 2)):
                if 0 <= size <= len(others):
                    for subset in combinations(others, size):
                        n = [0] * rank
                        n[a] = exceptional
                        for b in subset:
                            n[b] = 1
                        expected.add(tuple(n))
        assert actual == expected
        counts[str(r)] = len(actual)
    assert len(classified[0]) == 2 ** rank
    assert len(classified[1]) == rank * 2 ** rank
    assert counts["0"] == rank * (rank - 1)
    if rank == 2:
        assert counts["1"] == 0
    return {"zero_degree_terms": len(classified[0]),
            "first_degree_terms": len(classified[1]),
            "first_degree_mode_counts": counts}


class OrderedCheck:
    def __init__(self, x, t, q, position_nome=None, cutoff=12):
        self.x, self.t, self.q = tuple(x), t, q
        self.rank = len(x)
        self.p, self.cutoff = position_nome, cutoff
        self.zero = Fraction(0) if position_nome is None else mp.mpf(0)
        self.one = self.zero + 1
        modes = classified_modes(self.rank)
        self.modes = [
            {r: tuple(sorted(n for n in rows if sum(n) == r))
             for r in range(-1, self.rank + 2)} for rows in modes
        ]

    def theta(self, u):
        if self.p is None:
            return 1 - u
        return mp.fsum((-u) ** k * self.p ** (k * (k - 1) // 2)
                       for k in range(-self.cutoff, self.cutoff + 1))

    @lru_cache(None)
    def coefficient(self, n, shift):
        x = tuple(self.x[a] * self.q ** shift[a]
                  for a in range(self.rank))
        value = self.one
        for a in range(self.rank):
            for b in range(a + 1, self.rank):
                ratio = x[a] / x[b]
                denominator = self.theta(ratio)
                assert denominator != 0
                value *= (self.t ** n[b]
                          * self.theta(self.t ** (n[a] - n[b]) * ratio)
                          / denominator)
        return value

    @lru_cache(None)
    def multiply(self, labels):
        out = defaultdict(lambda: self.zero)
        rows = [self.modes[d][r] for d, r in labels]
        for terms in product(*rows):
            shift = (0,) * self.rank
            value = self.one
            for n in terms:
                # (a T^n)(b T^m) = a(x) b(q^n x) T^(n+m).
                value *= self.coefficient(n, shift)
                shift = tuple(shift[a] + n[a] for a in range(self.rank))
            out[shift] += value
        return dict(out)

    def commutator(self, r, s, first_order):
        a, b, c = (0, r), (0, s), (1, 0)
        ap, bp = (1, r), (1, s)
        if not first_order:
            products = [(1, (a, b)), (-1, (b, a))]
        else:
            # H_r = D_r^0 + omega (D_r^1 - D_0^1 D_r^0).
            # Keep all eight products; do not assume the order-zero identity.
            products = [(1, (a, bp)), (-1, (bp, a)),
                        (1, (ap, b)), (-1, (b, ap)),
                        (-1, (a, c, b)), (1, (c, b, a)),
                        (-1, (c, a, b)), (1, (b, c, a))]
        out = defaultdict(lambda: self.zero)
        scale = defaultdict(lambda: self.zero)
        for sign, labels in products:
            for shift, value in self.multiply(labels).items():
                out[shift] += sign * value
                scale[shift] += abs(value)
        return dict(out), dict(scale)


SAMPLES = (
    {"x": (2, 3, 5), "t": (7, 11), "q": (13, 17), "p": "0.013"},
    {"x": (3, 7, 11), "t": (4, 9), "q": (5, 8), "p": "0.029"},
    {"x": (2, 3, 5, 7), "t": (7, 11), "q": (13, 17), "p": "0.013"},
)


def exact_check(sample):
    obj = OrderedCheck(tuple(map(Fraction, sample["x"])),
                       Fraction(*sample["t"]), Fraction(*sample["q"]))
    results = {}
    for r, s in combinations(range(1, obj.rank), 2):
        for order in (0, 1):
            values, _ = obj.commutator(r, s, order)
            assert all(value == 0 for value in values.values())
            results[f"H{r},H{s}; omega^{order}"] = {
                "shift_count": len(values), "nonzero_coefficients": 0}
    return results


def elliptic_check(sample):
    args = (tuple(map(mp.mpf, sample["x"])),
            mp.mpf(sample["t"][0]) / sample["t"][1],
            mp.mpf(sample["q"][0]) / sample["q"][1],
            mp.mpf(sample["p"]))
    objects = [OrderedCheck(*args, cutoff=k) for k in (12, 14)]
    results = {}
    for r, s in combinations(range(1, len(sample["x"])), 2):
        for order in (0, 1):
            data = [obj.commutator(r, s, order) for obj in objects]
            relative = max(abs(value) / max(1, scale[shift])
                           for values, scale in data
                           for shift, value in values.items())
            absolute = max(abs(value) for values, _ in data
                           for value in values.values())
            lower, upper = data[0][0], data[1][0]
            truncation = max(abs(lower[shift] - upper[shift])
                             / max(1, data[1][1][shift]) for shift in lower)
            assert relative < mp.mpf("1e-50")
            assert truncation < mp.mpf("1e-50")
            results[f"H{r},H{s}; omega^{order}"] = {
                "shift_count": len(upper),
                "max_absolute_residual": float(absolute),
                "max_relative_residual": float(relative),
                "relative_cutoff_change": float(truncation)}
    return results


def rank_two_states(sample):
    """Compare raw alternant actions with the independent theta eigenvalue.

    This uses direct enumeration and the two-variable alternant coefficient,
    independently of classified_modes and OrderedCheck.  The two states have
    central characters 1 and q, respectively.
    """
    x = tuple(map(Fraction, sample["x"][:2]))
    t, q = Fraction(*sample["t"]), Fraction(*sample["q"])
    vectors = tuple(product(range(-2, 4), repeat=2))

    def act(order, r, wave, point):
        result = Fraction(0)
        for n in vectors:
            if degree(n) == order and sum(n) == r:
                coefficient = ((t ** n[0] * point[0] - t ** n[1] * point[1])
                               / (point[0] - point[1]))
                moved = tuple(point[a] * q ** n[a] for a in range(2))
                result += coefficient * wave(moved)
        return result

    def theta_product_mode(order, r, u):
        # Coefficient of omega^order (-z)^r in Theta(z u) Theta(z).
        return sum((u ** n[0] for n in vectors
                    if degree(n) == order and sum(n) == r), Fraction(0))

    result = {}
    for name, wave, u, center in (
            ("constant", lambda point: Fraction(1), t, Fraction(1)),
            ("degree_one", sum, t * q, q)):
        value = wave(x)
        assert wave(tuple(q * a for a in x)) == center * value
        observed = {(order, r): act(order, r, wave, x) / value
                    for order, r in product((0, 1), repeat=2)}
        predicted = {(order, r): theta_product_mode(order, r, u)
                     for order, r in product((0, 1), repeat=2)}
        assert observed == predicted
        assert observed[0, 0] == 1
        assert observed[0, 1] == 1 + u
        assert observed[1, 0] == u + 1 / u
        assert observed[1, 1] == 0
        first_ratio = (act(1, 1, wave, x)
                       - act(1, 0, lambda point: act(0, 1, wave, point), x)) / value
        theta_ratio = (predicted[1, 1]
                       - predicted[1, 0] * predicted[0, 1])
        assert first_ratio == theta_ratio == -(1 + u) * (u + 1 / u)
        result[name] = {"central_character": str(center), "u": str(u),
                        "D1_order_zero_eigenvalue": str(observed[0, 1]),
                        "D0_order_one_eigenvalue": str(observed[1, 0]),
                        "E1_order_one": str(first_ratio),
                        "raw_action_equals_theta_product": True}
    return result


def main():
    mp.mp.dps = 70
    results = {
        "scope": "Finite coefficient verification; not a commutativity proof.",
        "classification": {f"N={n}": check_classification(n)
                           for n in range(2, 6)},
        "precision_digits": mp.mp.dps,
        "theta_fourier_cutoffs": [12, 14],
        "rank_two_states_exact": [rank_two_states(sample)
                                  for sample in SAMPLES[:2]],
        "samples": [],
    }
    for sample in SAMPLES:
        results["samples"].append({
            "parameters": sample,
            "position_nome_zero_exact": exact_check(sample),
            "position_nome_nonzero": elliptic_check(sample),
        })
    print(json.dumps(results, indent=2))


if __name__ == "__main__":
    main()
