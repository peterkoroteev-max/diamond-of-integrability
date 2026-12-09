"""Check the two first-Hamiltonian limits on the lower face of the diamond."""
import json
from decimal import Decimal as D, getcontext
from itertools import combinations
from math import prod

getcontext().prec = 64
xs = tuple(map(D, ('-1.30', '0.25', '2.05')))
ps = tuple(map(D, ('0.45', '-0.23', '0.81')))
g = D('0.39')
h = D('1e-9')


def sinh(x):
    return (x.exp() - (-x).exp()) / 2


def hamiltonian(s, b):
    def interaction(x):
        ratio = sinh(b*s*g) / sinh(b*x) if b else s*g/x
        return (1-ratio**2).sqrt()
    return sum((s*p).exp()*prod(interaction(x-y) for y in xs if y != x)
               for x, p in zip(xs, ps))


def cm(b):
    kinetic = sum(p*p for p in ps)/2
    return kinetic - g*g*sum((b/sinh(b*(x-y)) if b else 1/(x-y))**2
                             for x, y in combinations(xs, 2))


def quadratic_coefficient(b):
    return (hamiltonian(h,b)+hamiltonian(-h,b)-2*len(xs))/(2*h*h)


residuals = {
    'trigonometric quadratic coefficient': abs(quadratic_coefficient(D('0.4'))-cm(D('0.4'))),
    'rational quadratic coefficient': abs(quadratic_coefficient(D(0))-cm(D(0))),
    'trigonometric to rational CM': abs(cm(h)-cm(D(0))),
    'trigonometric to rational RS': abs(hamiltonian(D('0.21'),h)-hamiltonian(D('0.21'),D(0))),
}
tol=D('1e-16')
assert all(r < tol for r in residuals.values()), residuals
print(json.dumps({'particles':len(xs),'step':str(h),'tolerance':str(tol),
                  'absolute_residuals':{k:str(v) for k,v in residuals.items()}},indent=2))
