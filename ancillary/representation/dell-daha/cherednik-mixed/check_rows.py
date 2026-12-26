"""Independent tests of the flag minors and ordered reflection rows.

Run with Python 3.9+ and mpmath. Each argument is an ordered tuple of
(label, exponent) pairs representing Q**exponent * x_label. Only quotient()
identifies permutations. Row indices in the code start at zero.
"""
from collections import defaultdict
from functools import lru_cache
from itertools import permutations, product
from math import prod
from mpmath import mp

mp.dps = 76
Q, t = map(mp.mpf, (".813", "1.177"))
base = tuple(map(mp.mpf, (".731", ".953", "1.237", "1.559", "1.841")))
anchors = tuple(map(mp.mpf, ("2.41", "3.37", "4.21", "5.13")))
extra = tuple(map(mp.mpf, (".38", ".54", ".61", ".47")))
modes = range(-2, 3)


def values(arg):
    return tuple(base[j] * Q**e for j, e in arg)


def swap(arg, i, j):
    a = list(arg)
    a[i], a[j] = a[j], a[i]
    return tuple(a)


def move(arg, n):
    (j, e), *tail = arg
    return ((j, e+n), *tail)


def apply(terms, step):
    result = defaultdict(lambda: mp.zero)
    for a, w in terms.items():
        for b, v in step(a).items():
            result[b] += w*v
    return result


def quotient(terms, start):
    result = defaultdict(lambda: mp.zero)
    for a, w in terms.items():
        result[a[:start] + tuple(sorted(a[start:]))] += w
    return result


def distance(a, b):
    return max(abs(a.get(x, 0)-b.get(x, 0))/(1+abs(b.get(x, 0)))
               for x in a.keys() | b.keys())


def report(label, err):
    print(f"  {label:<51} {mp.nstr(err, 5)}")
    if err >= mp.mpf("1e-54"):
        raise AssertionError((label, err))


class Flag:
    def __init__(self, N, p, kappa, sites):
        self.N, self.p, self.sites = N, p, sites
        self.K = tuple(kappa * prod(sites[:i]) for i in range(N))

    @lru_cache(None)
    def th(self, z):
        p = self.p
        return 1-z if not p else mp.qp(z, p)*mp.qp(p/z, p)

    @lru_cache(None)
    def section(self, k, x):
        # k prescribed zeros followed by N-1-k auxiliary zeros. The last
        # theta factor fixes the multiplier to (-1)**N/(kappa*x**N).
        b = extra[:self.N-1-k]
        if not self.p:
            return prod(1-x/u for u in b)
        zeros = self.sites[:k] + b
        return prod(self.th(x/u) for u in zeros)*self.th(self.K[0]*prod(zeros)*x)

    @lru_cache(None)
    def det(self, xs):
        if not xs:
            return mp.one
        if len(set(xs)) < len(xs):
            return mp.zero
        columns = range(self.N-len(xs), self.N)
        return mp.det(mp.matrix([[self.section(k, x) for k in columns] for x in xs]))

    @lru_cache(None)
    def minor_row(self, arg, n):
        xs = values(arg)
        result = {}
        for j, x in enumerate(xs):
            b = swap(arg, 0, j)
            ratio = self.det((t**n*x, *xs[1:])) / self.det(xs)
            tail = self.det(values(b[1:])) / self.det(xs[1:])
            result[move(b, n)] = (-1 if j else 1)*ratio*tail
        return result

    @lru_cache(None)
    def h(self, i, x):
        return prod(self.th(x/u) for u in self.sites[:i]) if self.p else mp.one

    @lru_cache(None)
    def gate(self, arg, n, k):
        i = self.N-len(arg)
        xs = values(arg)
        x, z, X, T = xs[0], xs[k], prod(xs), t**n
        A = self.K[i]*X*T**k
        th = self.th

        def f(y):
            return self.h(i+1, y)/(self.h(i, T*y)*th(self.K[i+1]*X/y))

        direct = th(T*x/z)/th(x/z)
        cross = -th(T)*th(A*z/x)*f(x)/(th(x/z)*th(A)*f(z))
        return {arg: direct, swap(arg, 0, k): cross}

    @lru_cache(None)
    def row(self, arg, n, flip=None):
        i = self.N-len(arg)
        xs = values(arg)
        x, X, T = xs[0], prod(xs), t**n
        d = self.h(i, T*x)/self.h(i, x)*self.th(self.K[i]*X*T)/self.th(self.K[i]*X)
        order = list(range(1, len(arg)))
        if flip is not None:
            order[flip-1], order[flip] = order[flip], order[flip-1]
        data = {arg: d}
        for k in order:
            data = apply(data, lambda a: self.gate(a, n, k))
        return {move(a, n): w for a, w in data.items()}

    def spectator(self, arg, n, j):
        # R_{j,j+1}(1/T) in the bare frame, continued to n=0.
        xs = values(arg)
        u = xs[j]/xs[j+1]
        T = t**n
        return {arg: self.th(T*u)/self.th(u),
                swap(arg, j, j+1): self.th(T/u)/self.th(1/u)}

    def framed(self, xs, ys):
        def delta(zs):
            return prod(y*self.th(x/y) for i, x in enumerate(zs) for y in zs[i+1:])
        return (self.th(self.K[0]*prod(ys))/self.th(self.K[0]*prod(xs))
                * delta(ys)/delta(xs))


def trig_row(arg, n):
    # Monic Grekov-Zotov factors with coupling t**(-n).
    def step(a):
        xs = values(a)
        x, y, u = xs[0], xs[k], t**(-n)
        return {a: (x-u*y)/(x-y), swap(a, 0, k): (u-1)*y/(x-y)}
    terms = {arg: t**(n*(len(arg)-1))}
    for k in range(1, len(arg)):
        terms = apply(terms, step)
    return {move(a, n): w for a, w in terms.items()}


def word(start, ns, row):
    data = {start: mp.one}
    for i, n in enumerate(ns):
        def step(a):
            return {a[:i]+tail: w for tail, w in row(a[i:], n).items()}
        data = apply(data, step)
    return data


def tuples(N):
    if N < 5:
        return product(modes if N == 3 else range(-1, 2), repeat=N)
    samples = [(-2, -1, 0, 1, 2), (2, 2, -1, 0, 0), (-1,)*5]
    return sorted({ns for sample in samples for ns in permutations(sample)})


def fixed_example(flag, start):
    # In the first row the 12,13 path and the 13 path choose the same
    # coordinate but leave the other two in opposite orders.
    ns = (1, 0, -1)
    a = quotient(word(start, ns, flag.row), 0)
    b = quotient(word(start, ns, flag.minor_row), 0)
    x, y, z = values(start)
    c = (1-t)**2*y*z/((x-y)*(y-z))
    expected = {tuple(enumerate((0, -1, 1))): c, tuple(enumerate((-1, 0, 1))): -c}
    report("fixed (1,0,-1) difference vs. explicit formula",
           distance({u: a[u]-b[u] for u in a.keys() | b.keys()}, expected))


def check(flag):
    N = flag.N
    start = tuple((j, 0) for j in range(N))
    shifted = tuple((j, j % 3-1) for j in reversed(range(N)))
    print(f"N={N}  p={flag.p}")
    minor, spectator, trig = [], [], []
    for a in (start, shifted):
        for i in range(N):
            for n in modes:
                b = a[i:]
                actual = flag.row(b, n)
                target = flag.minor_row(b, n)
                minor.append(distance(quotient(actual, 1), quotient(target, 1)))
                for j in range(1, len(b)-1):
                    lhs = apply(actual, lambda c: flag.spectator(c, n, j))
                    rhs = apply(flag.spectator(b, n, j), lambda c: flag.row(c, n, j))
                    spectator.append(distance(lhs, rhs))
                if not flag.p:
                    trig.append(distance(actual, trig_row(b, n)))
    report("row vs. minors, symmetric remaining arguments", max(minor))
    report("adjacent spectator exchanges, ordered arguments", max(spectator))
    if trig:
        report("monic trigonometric rows, ordered arguments", max(trig))
        if N == 3:
            fixed_example(flag, start)
    gap = distance(flag.row(start, 1), flag.minor_row(start, 1))
    print(f"  {'row vs. minors before restriction (nonzero)':<51} {mp.nstr(gap, 5)}")
    if gap < mp.mpf("1e-10"):
        raise AssertionError("Missing ordered three-cycle")

    sums = defaultdict(lambda: defaultdict(lambda: mp.zero))
    minors = defaultdict(lambda: defaultdict(lambda: mp.zero))
    targets = defaultdict(dict)
    xs = values(start)
    words, ratios = [], []
    for ns in tuples(N):
        actual = quotient(word(start, ns, flag.row), 0)
        reference = quotient(word(start, ns, flag.minor_row), 0)
        words.append(distance(actual, reference))
        orbit = tuple(sorted(ns))
        for a, w in actual.items():
            sums[orbit][a] += w
        for a, w in reference.items():
            minors[orbit][a] += w
        ys = tuple(t**n*x for x, n in zip(xs, ns))
        target = flag.det(ys)/flag.det(xs)
        targets[orbit][tuple(enumerate(ns))] = target
        ratios.append(abs(flag.framed(xs, ys)-target)/(1+abs(target)))
    print(f"  {f'{len(words)} fixed words, max difference (nonzero)':<51} {mp.nstr(max(words), 5)}")
    if max(words) < mp.mpf("1e-10"):
        raise AssertionError("Expected unequal fixed mixed words")
    report(f"{len(targets)} orbit sums, symmetric row vs. minor words",
           max(distance(sums[o], minors[o]) for o in targets))
    report(f"{len(targets)} orbit sums vs. full determinants",
           max(distance(sums[o], targets[o]) for o in targets))
    report("full determinants vs. framed KS coefficients", max(ratios))


def boundary(N):
    # Along p = e**(2N), kappa = e**N, a_j = anchor_j/e each row
    # approaches its trigonometric limit with an O(e) error.
    e = mp.mpf("1e-64")
    flag = Flag(N, e**(2*N), e**N, tuple(a/e for a in anchors))
    start = tuple((j, 0) for j in range(N))
    report("small-p path vs. monic trigonometric rows",
           max(distance(flag.row(start[i:], n), trig_row(start[i:], n))
               for i in range(N) for n in modes))


if __name__ == "__main__":
    for N in (3, 4, 5):
        check(Flag(N, mp.mpf(".017"), mp.mpf(".113"), anchors))
        check(Flag(N, mp.zero, mp.zero, anchors))
        boundary(N)
