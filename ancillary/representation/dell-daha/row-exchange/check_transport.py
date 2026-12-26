"""Independent checks on ordered inputs for the complete row exchange.

Run python3 -B check_transport.py in the directory containing rows.py.
Each state is the full tuple of (position label, Q exponent) pairs.
Products are read from left to right on the output arguments. No position
or shift support is identified, even when modes are equal.
"""
from fractions import Fraction
from functools import lru_cache
from itertools import permutations, product
from math import prod

from rows import Flag, anchors, apply, distance, move, mp, report, swap, t, values, word


def switch(arg, i):
    return swap(arg, i, i+1)


def transpose(data, i):
    return {switch(a, i): v for a, v in data.items()}


class Transport:
    def __init__(self, flag):
        self.flag = flag

    @lru_cache(None)
    def forward(self, arg, n):
        # Strip only the final shift of the forward row in rows.py.
        return {move(a, -n): c for a, c in self.flag.row(arg, n).items()}

    @lru_cache(None)
    def backward(self, arg, n):
        # Explicit inverse, independently applying bare reverse crossings.
        flag = self.flag
        th, h, T = flag.th, flag.h, t**n
        i = flag.N-len(arg)
        M = len(arg)-1
        x = values(arg)
        X = prod(x)
        z = flag.K[i]*X
        factor = th(z*T**M)*th(z*T)/(th(z)*th(z*T**(M+1)))

        def d(y):
            return h(i, T*y)/h(i, y)*th(z*T)/th(z)

        if not M:
            return {arg: 1/d(x[0])}

        def g(y):
            return h(i+1, y)/(y*h(i, T*y)*th(flag.K[i+1]*X/y))

        data = {arg: factor*g(x[0])}
        for k in range(M, 0, -1):
            a = 1/(z*T**k)

            def cross(state):
                y = values(state)
                u = y[0]/y[k]
                return {state: th(u/T)/th(u),
                        swap(state, 0, k): -th(1/T)*th(a*u)/(th(a)*th(u))}
            data = apply(data, cross)
        return {key: val/(g(values(key)[0])*d(values(key)[0]))
                for key, val in data.items()}

    def F(self, data, ns, indices, inverse=False):
        row = self.backward if inverse else self.forward
        for i in reversed(indices) if inverse else indices:
            def step(arg):
                return {arg[:i]+tail: w for tail, w in row(arg[i:], ns[i]).items()}
            data = apply(data, step)
        return data

    def J(self, data, ns, i, kind='prefix'):
        # Compare three representations. Only 'bare' omits earlier rows.
        indices = {'full': range(len(ns)), 'prefix': range(i+2),
                   'bare': range(i, i+2)}[kind]
        data = self.F(data, switch(ns, i), indices)
        data = transpose(data, i)
        return self.F(data, ns, indices, inverse=True)

    def braid(self, data, ns, letters, kind='prefix'):
        path = []
        for i in letters:
            path.append((ns, i))
            ns = switch(ns, i)
        for modes, i in reversed(path):
            data = self.J(data, modes, i, kind)
        return data

    def C(self, data, ns):
        return apply(data, lambda a: word(a, ns, self.flag.row))


def nonzero(label, err):
    print(f"  {label:<51} {mp.nstr(err, 8)}")
    if err < mp.mpf("1e-10"):
        raise AssertionError((label, err))


def check(N, p, kappa):
    print(f"N={N}, p={p}, kappa={kappa}")
    tr = Transport(Flag(N, p, kappa, anchors))
    start = tuple((j, 0) for j in range(N))
    shifted = tuple((j, j % 3-1) for j in reversed(range(N)))
    errs = []
    for point in (start, shifted):
        for a in permutations(point):
            for i in range(N):
                for n in range(-2, 3):
                    arg = a[i:]
                    for first, second in ((tr.forward, tr.backward), (tr.backward, tr.forward)):
                        result = apply(first(arg, n), lambda u: second(u, n))
                        errs.append(distance(result, {arg: mp.one}))
    report("two inverse orders on all permutations", max(errs))

    samples = (list(product(range(-2, 3), repeat=3)) if N == 3 else
               [(1, -1, 0, 2), (2, 2, -1, 1), (0, 1, 2, 0)])
    print(f"  {len(samples)} mode tuples, two ordered inputs")
    exchange, prefix, inverse, braid, far = [], [], [], [], []
    for arg in (start, shifted):
        seed = {arg: mp.one}
        for ns in samples:
            for i in range(N-1):
                j = tr.J(seed, ns, i)
                prefix.append(distance(j, tr.J(seed, ns, i, 'full')))
                lhs = tr.C(j, ns)
                rhs = transpose(tr.C(seed, switch(ns, i)), i)
                exchange.append(distance(lhs, rhs))
                inverse.append(distance(tr.braid(seed, ns, (i, i)), seed))
            for i in range(N-2):
                left = tr.braid(seed, ns, (i, i+1, i))
                right = tr.braid(seed, ns, (i+1, i, i+1))
                braid.append(distance(left, right))
            if N > 3:
                far.append(distance(tr.braid(seed, ns, (0, 2)), tr.braid(seed, ns, (2, 0))))

    report("J(n) C(n) vs. C(s n) s, full ordered Q shifts", max(exchange))
    report("prefix vs. full F transport", max(prefix))
    report("J(s n) J(n) vs. identity", max(inverse))
    report("braid with prefix", max(braid))
    if far:
        report("distant commutation with prefix", max(far))
    if N == 3:
        ns = (1, 2, -1)
        seed = {start: mp.one}
        j = tr.J(seed, ns, 0)
        nonzero("smallest of six exchange coefficients (nonzero)",
                min(abs(j[a]) for a in permutations(start)))
        bad = tr.J(seed, ns, 1, "bare")
        nonzero("omitted prefix, full exchange defect (nonzero)",
                distance(tr.C(bad, ns), transpose(tr.C(seed, switch(ns, 1)), 1)))
        left = tr.braid(seed, ns, (0, 1, 0), 'bare')
        right = tr.braid(seed, ns, (1, 0, 1), 'bare')
        nonzero("omitted prefix, braid defect (nonzero)", distance(left, right))


def exact_boundary():
    # Rational arithmetic. Each inverse reflection uses T -> 1/T.
    x = tuple(Fraction(v) for v in (1, 3, 5))
    start = {x: Fraction(1)}
    modes = (1, 2, -1)

    def boundary_F(data, ns, start_index=0, reverse=False):
        pairs = [(i, j) for i in range(start_index, 3) for j in range(i+1, 3)]
        for i, j in reversed(pairs) if reverse else pairs:
            T = Fraction(2)**(-ns[i] if reverse else ns[i])
            result = {}
            for arg, weight in data.items():
                a, b = arg[i], arg[j]
                cross = swap(arg, i, j)
                result[arg] = result.get(arg, 0) + weight*(b-T*a)/(b-a)
                result[cross] = result.get(cross, 0) + weight*(T-1)*b/(b-a)
            data = result
        return data

    def boundary_J(data, ns, i, bare):
        k = i if bare else 0
        output = transpose(boundary_F(data, switch(ns, i), k), i)
        return boundary_F(output, ns, k, reverse=True)

    def bare_braid(letters):
        ns = modes
        path = []
        for i in letters:
            path.append((ns, i))
            ns = switch(ns, i)
        out = start
        for ns, i in reversed(path):
            out = boundary_J(out, ns, i, True)
        return out

    J = boundary_J(start, modes, 0, False)
    left = boundary_F(boundary_J(start, modes, 1, True), modes)
    right = transpose(boundary_F(start, switch(modes, 1)), 1)
    coeffs = tuple(32*J[a] for a in permutations(x))
    defect = tuple(32*(left[a]-right[a]) for a in permutations(x))
    braid = bare_braid((0, 1, 0))[x] - bare_braid((1, 0, 1))[x]
    if (coeffs != (-139, 285, 203, -135, -285, 135)
            or defect != (0, 0, -45, 45, 90, -90) or braid != Fraction(-717, 64)):
        raise AssertionError((coeffs, defect, braid))
    print("Exact trigonometric limit, x=(1,3,5), t=2, modes=(1,2,-1)")
    print("  32 times the six J1 coefficients", tuple(map(int, coeffs)))
    print("  32 times the exchange defect without prefix", tuple(map(int, defect)))
    print("  Identity coefficient of the braid defect without prefix", braid)


if __name__ == "__main__":
    exact_boundary()
    for N in (3, 4):
        check(N, mp.mpc(".017", ".003"), mp.mpc(".113", ".022"))
