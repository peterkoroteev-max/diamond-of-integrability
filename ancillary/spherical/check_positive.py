"""First variation of the positive-mode obstruction, independently of the inverse modes.

Run python3 -B check_positive.py next to check_increments.py and check_boundaries.py.
The first two eRS matrices are obtained directly from the position KS expansion at
omega=0. At this boundary K_2 = H_1^2 - 2 H_2. Compare two active edges with the
same root spectral point, testing the obstruction even to moving that point.
"""
from itertools import combinations, permutations
from sympy import Integer, eye
import check_boundaries as raw
from check_increments import signatures, residue_prediction


def positive(total):
    n = raw.N
    raw.BOX = signatures(total,1)
    raw.L = len(raw.BOX)
    raw.SOURCES = [raw.BOX.index(mu) for mu in signatures(total,0)]
    raw.TARGETS = [tuple(x+n-1-i for i,x in enumerate(mu)) for mu in raw.BOX]
    h = raw.direct_modes()
    h1 = h[1,0,0]
    eigen = [sum(raw.letters(mu)) for mu in raw.BOX]
    assert list(h1.diagonal()) == eigen
    mac = eye(raw.L)
    for j in range(raw.L):
        for i in range(j-1,-1,-1):
            mac[i,j] = sum(h1[i,k]*mac[k,j] for k in range(i+1,j+1))/(eigen[j]-eigen[i])
    inv = mac.inv()
    assert (inv*h[2,0,0]*mac).is_diagonal()
    dh1, dh2 = [inv*h[k,1,0]*mac for k in (1,2)]
    for j in raw.SOURCES:
        mu = raw.BOX[j]
        values = dh1[j,j], 2*(eigen[j]*dh1[j,j]-dh2[j,j])
        assert values == tuple(residue_prediction(mu,k)[0] for k in (1,2))
        yield mu,values


def run(n):
    raw.N,raw.Q,raw.t = n,Integer(3),Integer(2)
    raw.PAIRS = list(combinations(range(n),2))
    raw.MODES = range(-1,n+2)
    raw.ALT = [(d,(-1)**sum(d[i]<d[j] for i,j in raw.PAIRS))
               for d in permutations(range(n-1,-1,-1))]
    data = dict(v for total in range(1,4) for v in positive(total))
    defects = []
    for k in (0,1):
        mu,nu = [(m,k)+(0,)*(n-2) for m in (1,2)]
        x = raw.letters(mu)[0]
        a,b = [hi-lo for hi,lo in zip(data[nu],data[mu])]
        defects.append(b-2*(raw.Q+1)*x*a)
        print(f"N={n}, x={x}, {mu} -> {nu}  positive-mode defect = {defects[-1]}")
    assert defects[0] != defects[1]


if __name__ == '__main__':
    if not __debug__:
        raise RuntimeError("Run with assertions enabled")
    for rank in (2,3):
        run(rank)
    print("All positive-mode tests passed.")
