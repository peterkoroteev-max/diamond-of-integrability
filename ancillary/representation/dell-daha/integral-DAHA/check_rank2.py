"""Two-particle DELL. Numerical checks on exact lifts of reflection walls.

Run with python3 -B check_rank2.py. Requires mpmath. The raw normalized
first mode is tested on symmetric inputs via H_1 e, e=(1+s)/2. Its bare
version on arbitrary inputs serves as a negative control.
"""
from collections import defaultdict
from functools import lru_cache
from mpmath import mp

mp.dps = 160
p, Q, t = mp.mpc('.017', '.003'), mp.mpf('.813'), mp.mpf('1.177')
a, b = mp.mpf('1.03'), mp.mpf('1.67')
y0 = mp.mpc('1.24', '-.28')
K = 2
h = mp.mpf('1e-18')
origin = (0, 0)
cache = lru_cache(None)


def theta(v):
    # Jacobi triple product in Fourier normalization.
    u, w, out = mp.mpc(1), mp.mpc(1), mp.mpc(1)
    pk = mp.mpc(1)
    for k in range(1, 100):
        u *= -v*pk
        pk *= p
        w *= -pk/v
        out += u+w
        if abs(u)+abs(w) < mp.eps/10:
            return out
    raise ArithmeticError('theta tail')


def chart(x):
    return theta(x/(Q*a))*theta(x*Q/b)/(theta(x/a)*theta(x/b))


def reflect(g, ell):
    i, j, s = g
    return j-ell, i+ell, 1-s


def evaluation(x, y):
    """Graph coefficients. Each graph (i,j,s) denotes T1^i T2^j swap^s."""
    X = (x, y)

    @cache
    def coord(slot, n):
        return chart(X[slot]*Q**n)

    @cache
    def phi(r, n):
        u = (x/y)*Q**r
        return theta(t**n*u)/theta(u)

    @cache
    def paths(power, order, source):
        # Solve D_0 H^power = D_1 H^(power-1) at translated positions.
        if power == 0:
            return {source: mp.mpc(1)} if order == 0 else {}
        i, j = source
        graph = defaultdict(mp.mpc)
        for m in (-1, 0, 1, 2):
            k = m*(m-1)
            if k <= order:
                c = t**(1-m)*phi(i-j, 2*m-1)
                for l, u in paths(power-1, order-k, (i+m, j+1-m)).items():
                    graph[l] += c*u
        if order:
            for m in (-1, 1):
                c = t**(-m)*phi(i-j, 2*m)
                for l, u in paths(power, order-1, (i+m, j-m)).items():
                    graph[l] -= c*u
        return graph

    @cache
    def spectral(power, order, normalized):
        # B=t T1 T2 and H=H_1. In the theta convention
        # H=(A+omega^2(A^3/B-3A)+...)/(1+omega(A^2/B-2)+...).
        # Invert to second order. Each pair (m,c) is c H^(1+2m) B^(-m).
        coeff = (((0, 1),), ((0, -2), (1, 1)), ((0, 3), (1, -5), (2, 2)))
        terms = defaultdict(int)
        for d in range(order+1 if normalized else 1):
            for m, c in coeff[d]:
                if power == 1:
                    terms[d, m] += c
                else:
                    for q in range(order+1-d if normalized else 1):
                        for j, b0 in coeff[q]:
                            terms[d+q, m+j] += c*b0
        ans = defaultdict(mp.mpc)
        for (d, s), c in terms.items():
            for (i, j), val in paths(power+2*s, order-d, origin).items():
                ans[i-s, j-s] += c*t**(-s)*val
        return ans

    @cache
    def frame(i, j):
        v1, v2 = 1/coord(0, i), 1/coord(1, j)
        return v1-t*v2, 1/((1+t)*(v1-v2))

    d = frame(*origin)[0]
    result = {}
    for k in range(K+1):
        def remember(label, values):
            result[label, k] = dict(values)
        H = paths(1, k, origin)
        remember('bare H', {(i,j,0): c for (i,j),c in H.items()})
        remember('H e', {(i,j,s): c/2 for (i,j),c in H.items() for s in (0,1)})
        for norm, tag in ((False,'elementary'), (True,'theta')):
            A, A2 = spectral(1,k,norm), spectral(2,k,norm)
            B = {(1,1): t} if k == 0 else {}
            for slot in (0,1):
                # Multiplication matrices in the basis 1,d=v1-t v2.
                # pi_d = (1-s)/((1+t)(v1-v2)), pi_0 = 1-d pi_d.
                Y = defaultdict(mp.mpc)
                for i,j in sorted(set(A) | set(A2) | set(B) | {origin}):
                    l = i,j
                    E = int(k == 0 and l == origin)
                    c = (t*A.get(l,0)+d*E)/(1+t)
                    b1 = (t*A2.get(l,0)-(1+t)**2*B.get(l,0)+d*A.get(l,0))/(1+t)
                    if slot:
                        c = A.get(l,0)-c
                        b1 = d*A.get(l,0)-b1
                    dl, frac = frame(i,j)
                    z = (b1-c*dl)*frac
                    Y[i,j,0] += c+z
                    Y[i,j,1] -= z
                label = f'{tag} Y{slot+1}'
                remember(label,Y)
                for j in (0,1):
                    comm = {}
                    for g, value in Y.items():
                        target = j ^ g[2]
                        comm[g] = value*(coord(target,g[target])-coord(j,0))
                    remember(f'[{label},X{j+1}]',comm)
    return result


def test():
    print('N=2, p=.017+.003i, Q=.813, t=1.177, a=1.03, b=1.67, 160 digits')
    print('Graph (i,j,s) = T1^i T2^j swap^s. Both lifts, all Y and all [Y,X].')
    x = mp.mpc('.71','.26')
    values = evaluation(x,y0)
    mult = mp.mpf(0)
    for slot, shifted in enumerate((evaluation(p*x,y0),evaluation(x,p*y0))):
        for tag, graph in values.items():
            for g,c in graph.items():
                expect = c*t**(g[0]+g[1]-2*g[slot])
                err = abs(shifted[tag][g]-expect)/(1+abs(expect))
                mult = max(mult,err)
    print('maximum scaled line multiplier error', mp.nstr(mult,6))
    assert mult < mp.mpf('1e-130')
    print('x1=Q^ell x2 exp(s), x2=1.24-.28i, s=+/-h,+/-2h, h=1e-18')
    print('ell   nonzero residues at orders 0,1,2    simple-pole test   paired test')
    worst, control = mp.mpf(0), mp.mpf(0)
    for ell in range(-7,8):
        vals = [evaluation(Q**ell*y0*mp.exp(r*h),y0) for r in (1,-1,2,-2)]
        counts = [0]*(K+1)
        pair, simple = mp.mpf(0), mp.mpf(0)
        for key in vals[0]:
            label, k = key
            residues = {}
            for graph in vals[0][key]:
                samples = [r*h*v[key][graph] for r,v in zip((1,-1,2,-2),vals)]
                amp = max(abs(q) for q in samples)
                err = max(abs(q-samples[0]) for q in samples)/(1+amp)
                simple = max(simple,err)
                c = (4*(samples[0]+samples[1])-samples[2]-samples[3])/6
                residues[graph] = c
                if label != 'bare H' and abs(c) > mp.mpf('1e-28'):
                    counts[k] += 1
            for g,c in residues.items():
                cp = residues.get(reflect(g,ell),0)
                err = abs(c+cp)/(1+abs(c)+abs(cp))
                if label == 'bare H':
                    control = max(control,err)
                else:
                    pair = max(pair,err)
        print(f'{ell:3}    {str(counts):28s}      {mp.nstr(simple,5):>11}   {mp.nstr(pair,5):>11}')
        worst = max(worst,pair)
        assert simple < mp.mpf('1e-10') and pair < mp.mpf('1e-47')
        if abs(ell) == 7:
            assert sum(counts) == 0
    print('maximum scaled paired error', mp.nstr(worst,6))
    print('negative control: unaveraged H_1, maximum paired error',mp.nstr(control,6))
    assert control > mp.mpf('.01')
    print('PASS')


if __name__ == '__main__':
    test()
