"""Independent finite-point checks for the differential corners. Python 3."""
import cmath
import itertools
import json
import math

tau = .23 + 1.02j
pi = math.pi


def th(x, order=0):
    return sum(
        -1j * (-1)**n * cmath.exp(1j*pi*tau*(n+.5)**2 + 2j*pi*(n+.5)*x)
        * (2j*pi*(n+.5))**order for n in range(-9, 10)
    )


def za(x):
    return th(x, 1)/th(x)


def wp(x):
    return za(x)**2 - th(x, 2)/th(x) + th(0, 3)/(3*th(0, 1))


def dwp(x):
    return -th(x, 3)/th(x) + 3*za(x)*th(x, 2)/th(x) - 2*za(x)**3


def phi(x, u):
    return th(0, 1)*th(x+u)/(th(x)*th(u))


def det(a):
    n = len(a)
    out = 0
    for p in itertools.permutations(range(n)):
        inv = sum(p[i] > p[j] for i in range(n) for j in range(i+1, n))
        out += (-1)**inv * math.prod(a[i][j] for i, j in enumerate(p))
    return out


def matmul(a, b):
    return [[sum(x*y for x, y in zip(row, col)) for col in zip(*b)] for row in a]


def run():
    residuals = {}
    def check(name, a, b):
        residuals[name] = abs(a-b)/max(1., abs(a), abs(b))

    z1,z2,t = .27+.06j,-.16+.11j,.38+.25j
    s = t - (z1+z2)/2
    bar = z1+z2-t
    Q = za(t-z1)+za(t-z2)
    kappa = Q-2*za(s)
    hd = wp(s)-dwp(s)/kappa
    check('dual site Hamiltonian', hd, wp((z1-z2)/2))
    w0 = -th(0, 1)*th(t-bar)/(th(t-z1)*th(t-z2))
    for k, u in enumerate((.14+.19j,.33+.13j)):
        check(f'Krichever product {k}',phi(z1-z2,u)*phi(z2-z1,u),wp(u)-wp(z1-z2))
        w = th(u-t)*th(u-bar,1)-th(u-t,1)*th(u-bar)-Q*th(u-t)*th(u-bar)
        check(f'two-site Wronskian {k}', w,w0*th(u-z1)*th(u-z2))
        dlog = za(t)+za(u-t)-za(u)
        d2log = wp(u)-wp(u-t)
        check(f'one-root Lame energy {k}', -(dlog*dlog+d2log)+2*wp(u), -wp(t))

    # A symmetric difference tests the first logarithmic coefficient
    # including the signs of the interacting roots and site strings.
    root, other = .37+.15j, -.12+.28j
    sites = [(z1, 3), (z2, 1)]
    def log_ratio(h):
        value = th(other-root-h)/th(other-root+h)
        for xi,weight in sites:
            value *= th(root-xi-(weight+1)*h/2)/th(root-xi+(weight-1)*h/2)
        return cmath.log(value)
    h = 3e-4
    def slope(step):
        return (log_ratio(step)-log_ratio(-step))/(2*step)
    extrapolated = (4*slope(h/2)-slope(h))/3
    desired = 2*za(root-other)-sum(weight*za(root-xi) for xi, weight in sites)
    check('XYZ to Gaudin logarithmic slope',extrapolated,desired)

    nodes = (-2.2+.1j,.8+.5j,3.1-.2j)
    roots = (.13+.06j,.41+.12j,.72+.08j)
    n = len(nodes)
    jmat = [[sum(1/(x-z) for z in nodes if z!=x) if a==b else 1/(y-x)
             for b,y in enumerate(nodes)] for a,x in enumerate(nodes)]
    identity = [[int(i==j) for j in range(n)] for i in range(n)]
    powers = [identity]
    for _ in range(n):
        powers.append(matmul(powers[-1],jmat))
    check('interpolation nilpotence', max(abs(e) for row in powers[n] for e in row), 0)
    delta = math.prod(nodes[b]-nodes[a] for a in range(n) for b in range(a+1,n))
    for k,u in enumerate((.18+.19j,.35+.17j)):
        normal = [[sum(powers[m][a][b] * th(u-roots[b],m)/math.factorial(m) for m in range(n))
                   for b in range(n)] for a in range(n)]
        stripped_jets = [[sum(math.comb(j,m)*c**(j-m)*th(u-v,m) for m in range(j+1))
                          for c,v in zip(nodes,roots)] for j in range(n)]
        check(f'rank-three normal-ordered determinant {k}', det(stripped_jets), delta*det(normal))
    print(json.dumps({'scaled_errors':residuals, 'maximum':max(residuals.values()),'tolerance':1.e-10},indent=2))
    if max(residuals.values())>1.e-10:
        raise SystemExit(1)


if __name__ == '__main__':
    run()
