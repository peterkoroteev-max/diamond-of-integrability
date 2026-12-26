"""Check position periods and dynamical braids in the global frame of §4.
Uses check_braid.py and check_rows.py from this folder. Run with Python 3.9+.
"""
from math import prod
from itertools import product
from mpmath import mp
from check_braid import Braid, base, swap, Q, t, report
from check_rows import Flag, values

mp.dps = 66
p, kappa = mp.mpc('.037', '.004'), mp.mpc('.173', '.06')
b = mp.sqrt(-1/kappa)


class Lines(Braid):
    def coeff(self, x, lam, i):
        j = i+1
        X = prod(x)
        d = lam[i]-lam[j]
        z = self.k*X*t**sum(lam)
        f, h = self.bare(x[i]/x[j], 1/z, t**d)
        c = self.th(z)/self.th(z/t**d)
        return c*f, c*h*self.frame(x[i], X)/self.frame(x[j], X)

    def frame(self, y, X):
        return self.th(y/b)/(y*self.th(self.k*b*X/y))

    def step(self, arg, lam, i, kind):
        # The order of the support is direct, reflected, as in Braid.step.
        keys = super().step(arg, lam, i, kind).keys()
        x = tuple(base[j]*Q**(e-sum(lam[r+1:])) for r,(j,e) in enumerate(arg))
        return dict(zip(keys, self.coeff(x, lam, i)))


def c(lam, k):
    return sum((i+1)*m for i,m in enumerate(lam))-lam[k]-k*sum(lam)


def periods(S, lam):
    err = mp.zero
    x = tuple(base[j]*Q**(-sum(lam[j+1:])) for j in range(len(lam)))
    for i in range(len(lam)-1):
        perm = swap(tuple(range(len(lam))), i, i+1)
        src = swap(lam, i, i+1)
        a, r = S.coeff(x, lam, i)
        for k, y in enumerate(x):
            ap, rp = S.coeff(x[:k]+(p*y,)+x[k+1:], lam, i)
            err = max(err, abs(ap-a*t**(c(lam,k)-c(src,k)))/(1+abs(ap)),
                      abs(rp-r*t**(c(lam,k)-c(src,perm[k])))/(1+abs(rp)))
    return err


def row_periods(N):
    # Compare the full ordered row coefficients on two period charts.
    # Use the gate definitions with the shift T_i^n stripped off.
    from check_rows import anchors, t as tt
    flag = Flag(N, p, kappa, anchors)
    th = flag.th

    def row(x, i, n):
        T = tt**n
        X = prod(x[i:])
        a = flag.K[i]
        d = flag.h(i, T*x[i])/flag.h(i, x[i])*th(a*X*T)/th(a*X)
        terms = {tuple(range(N)): d}
        for k in range(i+1, N):
            A = a*X*T**(k-i)
            def f(y):
                return flag.h(i+1, y)/(flag.h(i, T*y)*th(flag.K[i+1]*X/y))
            out = {}
            for perm, coeff in terms.items():
                y, w = x[perm[i]], x[perm[k]]
                out[perm] = coeff*th(T*y/w)/th(y/w)
                out[swap(perm, i, k)] = -coeff*th(T)*th(A*w/y)*f(y)/(th(y/w)*th(A)*f(w))
            terms = out
        return terms

    start = values(tuple((j, 0) for j in range(N)))
    err = mp.zero
    for n in [-2, -1, 1, 2]:
        for i in range(N):
            terms = row(start, i, n)
            for k in range(N):
                new = row(start[:k]+(p*start[k],)+start[k+1:], i, n)
                for perm, v in terms.items():
                    target = v*tt**(-N*n*(perm[i] == k))
                    err = max(err, abs(new[perm]-target)/(1+abs(target)))
    return err


if __name__ == "__main__":
    S = Lines(p, kappa)
    from check_braid import distance
    report("N=2 global frame vs. rank-two seed",
           max(S.rank_two(n) for n in range(-2,3)))
    report("N=3 global frame, Q-shifted braid",
           max(distance(S.word(l, (0,1,0), 'shifted'), S.word(l, (1,0,1), 'shifted'))
               for l in product(range(-2,3), repeat=3)))
    for n in (2,3,4,5):
        labels = (product(range(-1,2), repeat=n) if n < 5 else [(2,-1,1,0,-2)])
        report(f"N={n} dynamical line multipliers", max(periods(S, l) for l in labels))
        report(f"N={n} full flag row multipliers", row_periods(n))
