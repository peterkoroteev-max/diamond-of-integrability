"""Ordered elliptic descent of upper strips and the mixed residue formula.

The scalar gauge is evaluated by its gamma shift ratios. The second
check computes a commutator on a test wave and independently compares it
with the residues of a meromorphic differential including both test factors.
"""
from itertools import combinations
from functools import lru_cache
from mpmath import mp

mp.dps = 78
Q, t, p = map(mp.mpf, ("0.61", "0.82", "0.00171"))
counts = {}


@lru_cache(None)
def theta(u):
    return mp.qp(u, p) * mp.qp(p/u, p)


def h(u):
    return theta(t*u)/theta(u)


def R(u, q=Q, mass=t):
    return theta(mass*u)*theta(q*u/mass)/(theta(u)*theta(q*u))


def check(label, a, b):
    err = abs(a-b)/max(1, abs(a), abs(b))
    assert err < mp.mpf("1e-48"), (label, err, a, b)
    counts[label] = counts.get(label, 0)+1


def ordered(X, I):
    return mp.fprod(R(X[i]/X[j]) for i in I for j in range(i) if j not in I)


def move(X, I, q):
    return tuple(x*q if j in I else x for j, x in enumerate(X))


def test(X):
    n = len(X)
    for r in range(1, n+1):
        for I in combinations(range(n), r):
            raw = t**(r*(r-1)//2)*mp.fprod(h(X[i]/X[j]) for i in I for j in range(n) if j not in I)
            step = t**sum(I)
            for i,j in combinations(range(n),2):
                if i in I and j not in I:
                    step *= h(X[i]/X[j])
                if i not in I and j in I:
                    step /= h(X[i]/(Q*X[j]))
            check("gamma gauge", raw/step, ordered(X,I))
            for k in range(n):
                check("deck", ordered(move(X,(k,),p),I), ordered(X,I))
    f = lambda x: R(x*mp.mpf("1.367"))
    g = lambda x: R(x*mp.mpf("0.521"))
    wave = lambda Y: mp.fsum((i+1)*f(y) for i,y in enumerate(Y))**2

    def forward(Y,F):
        return mp.fsum(f(y)*ordered(Y,(i,))*F(move(Y,(i,),Q))
                       for i,y in enumerate(Y))

    def backward(Y,F):
        return mp.fsum(g(y/Q)*mp.fprod(R(z/y) for z in Y[i+1:])*F(move(Y,(i,),1/Q))
                       for i,y in enumerate(Y))

    comm = forward(X,lambda Y:backward(Y,wave))-backward(X,lambda Y:forward(Y,wave))
    def residue(F, x):
        # symmetric samples cancel the linear error in a simple pole limit
        h0 = mp.mpf("1e-28")
        return (F(x*(1+h0))-F(x*(1-h0)))*h0/2
    psi = lambda w: f(w)*g(w)*mp.fprod(R(w/y) for y in X)
    integral = mp.fsum(residue(psi,x) for x in X+tuple(y/Q for y in X))
    check("mixed residue", comm, wave(X)*integral/residue(R,mp.one))
    for i in range(n):
        s = t**(i+1)*Q**(-i)
        check("Q line",R(s*p**(-i),p*Q,t),t*R(s))
        check("t line",R(s*p**(i+1),Q,p*t),Q*R(s)/(p*t**2))


if __name__ == "__main__":
    for rank in range(2,6):
        test(tuple(mp.mpf(138+79*i+3*i*i)/201 for i in range(rank)))
    print(counts)
