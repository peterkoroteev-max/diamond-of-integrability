"""Checks for the fractional-ideal action and Fourier transform.

Run python3 check_sheaf_actions.py with mpmath. check_laumon_branch.py
provides an independent finite-product evaluator for branching coefficients.
We use pairs (a,b) for characters t^a Q^b to detect exact zeros in Euler
products, even on walls. All numerical comparisons are illustrative.
"""
from functools import lru_cache
from itertools import combinations, combinations_with_replacement, product
from collections import Counter
from mpmath import mp
from check_laumon_branch import theta, f, Q, t, omega

mp.dps = 70
cache = lru_cache(None)
seen, errors = Counter(), []


def check(a, b, name):
    err = abs(a-b) / max(1, abs(a), abs(b))
    assert mp.isfinite(err) and err < mp.mpf("2e-48"), (a, b, name, err)
    errors.append(err)
    seen[name] += 1


def ratio(mu, i, j):
    return j-i, mu[i]-mu[j]


def move(mu, I, sign=1):
    return tuple(k+sign*(i in I) for i, k in enumerate(mu))


def roots(mu):
    return tuple(t**(len(mu)-1-i)*Q**k for i, k in enumerate(mu))


@cache
def B(a, b):
    w = t**a*Q**b
    return mp.qp(w*omega, omega)*mp.qp(omega/w, omega)


@cache
def C(x):
    a, b = x
    return mp.sqrt(B(a+1, b)*B(a-1, b+1)/(B(a, b)*B(a, b+1)))


@cache
def R(x, p=omega):
    a, b = x
    return theta(a+1, b, p)*theta(a-1, b+1, p)/(theta(a, b, p)*theta(a, b+1, p))


def orbital(mu):
    return [(j-i, d) for i, j in combinations(range(len(mu)), 2)
            for d in range(mu[i]-mu[j])]


def nmu(mu):
    return sum(i*a for i, a in enumerate(mu))


@cache
def g(mu, p=omega):
    return t**(-nmu(mu))*mp.fprod(theta(a, b, p)/theta(a+1, b, p)
                                  for a, b in orbital(mu))


@cache
def d(mu):
    return t**(-nmu(mu))*mp.fprod(theta(a-1, b+1, omega)/theta(a, b+1, omega)
                                  for a, b in orbital(mu))


@cache
def J(mu):
    return 1/mp.fprod(C(x) for x in orbital(mu))


@cache
def G(X):
    return mp.exp(mp.fsum(omega**k*(1-t**k)*(1+(Q/t)**k)/(2*k*(1-omega**k)*(Q**k-1))
                    *mp.fsum((x/y)**k for i,x in enumerate(X) for j,y in enumerate(X) if i!=j)
                    for k in range(1, 60)))


def koszul(x):
    # Input is the cotangent character of the smooth Grassmannian.
    # Euler of the Koszul complex divided by the K localization factor.
    a, b = x
    return theta(a+1, b, 0)/theta(a, b, 0)*B(a+1, b)/B(a, b)


def raw(mu, I, sign):
    r = len(I)
    u = [ratio(mu, i, j) if sign == 1 else ratio(mu, j, i)
         for i in I for j in range(len(mu)) if j not in I]
    scalar = t**(r*(r-1)//2 if sign == 1 else 1-len(mu))
    return scalar*mp.fprod(koszul(x) for x in u)


def coeff(mu, I, sign, p=omega):
    return mp.fprod(R(ratio(mu, i, j) if sign == 1 else ratio(mu, j, i), p)
                    for i in I for j in range(len(mu)) if j not in I and sign*(i-j)>0)


@cache
def mac(mu, X):
    # Monic Macdonald branching, independent of the Hecke matrices.
    n = len(mu)-1
    if not n:
        return X[0]**mu[0]
    val = mp.zero
    for row in product(*(range(mu[i+1], mu[i]+1) for i in range(n))):
        coeff0 = mp.fprod(
            f(j-i, row[i]-row[j], 0)*f(j-i, mu[i]-mu[j+1], 0) /
            (f(j-i, mu[i]-row[j], 0)*f(j-i, row[i]-mu[j+1], 0))
            for i in range(n) for j in range(i,n))
        val += coeff0*X[0]**(sum(mu)-sum(row))*mac(row, X[1:])
    return val


def wave(mu, X):
    return mac(mu, X)/(J(mu)*G(X))


def test(n):
    indices = tuple(range(n))
    X = tuple(mp.mpf("0.72")+i*mp.mpf("0.135")+i*i*mp.mpf("0.017") for i in indices)
    zero = (0,)*n
    nu = tuple((n-i)//2 for i in indices)
    for rev in combinations_with_replacement(range(-1, 2), n):
        mu = rev[::-1]
        V = roots(mu)
        check(g(mu, 0)*G(roots(zero))*J(mu), g(mu)*G(V), "vacuum")
        check(g(mu)*wave(mu, roots(nu)),
              G(roots(zero))*g(nu, 0)*mac(nu,V)/(G(roots(nu))*G(V)), "moment")
        for r in range(1, n+1):
            lhs = rhs = rotated = mp.zero
            for I in combinations(indices, r):
                shifted_X = tuple(x*Q**(i in I) for i, x in enumerate(X))
                e = mp.fprod(X[i] for i in I)
                rhs += e*wave(mu,X)
                # D_r(0) conjugated by G checked at generic roots.
                weight = t**(r*(r-1)//2)*mp.fprod((1-t*X[i]/X[j])/(1-X[i]/X[j])
                                                    for i in I for j in indices if j not in I)
                rotated += weight*G(shifted_X)*wave(mu,shifted_X)/G(X)
                for sign in ([1,-1] if r==1 else [1]):
                    to = move(mu, I, sign)
                    # y maps e_i to e_{i-1} exactly when neighboring lengths tie.
                    invariant = all(not (mu[i]==mu[i+1] and
                                    ((i+1 in I and i not in I) if sign==1 else
                                     (i in I and i+1 not in I))) for i in range(n-1))
                    assert invariant == (to == tuple(sorted(to, reverse=True)))
                    value = raw(mu, I, sign)
                    if not invariant:
                        assert not value and not coeff(mu, I, sign)
                        seen["walls"] += 1
                        continue
                    amplitude = value*g(to)/g(mu)
                    check(amplitude, coeff(mu, I, sign), "point")
                    if r==1:
                        check(raw(to,I,-sign)*d(mu)/d(to), amplitude, "function")
                    if sign==1:
                        cut = mp.fprod(C(ratio(mu,i,j)) for i in I for j in indices if j not in I)
                        check(amplitude/cut, coeff(mu,I,1,0)*J(to)/J(mu), "strip")
                        lhs += amplitude*wave(to,X)/cut
            check(lhs, rhs, "Pieri Fourier")
            energy = mp.fsum(mp.fprod(V[i] for i in subset) for subset in combinations(indices,r))
            check(rotated, energy*wave(mu,X), "Cartan Fourier")
    print("N =",n,"  cumulative checks =",sum(seen.values())," worst =",mp.nstr(max(errors),4))


if __name__ == "__main__":
    for rank in range(2,6):
        test(rank)
    print(dict(seen))
