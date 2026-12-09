"""Finite-point two-nome surface tests independent of the source archives."""
from cmath import exp, pi
import itertools
import json
import math

I2 = 2j*pi
ncols = 2
tau, tauw = .12+.80j, .21+.88j
eta = .084+.018j
q = (.117+.051j, -.117-.051j)
momentum = (.90+.19j, 1.23-.16j)
omega = exp(I2*tauw)
z, y = .341+.173j, -.21+.027j


def theta(x, alpha=.5, beta=.5, mod=tau):
    return sum(exp(1j*pi*(r+alpha)**2*mod + I2*(r+alpha)*(x+beta)) for r in range(-9, 10))


def entry(j, a, z, y, nome):
    indices = (0, 1) if nome == 0 else range(-6, 7)
    return sum((-exp(I2*y)*momentum[a])**n * nome**(n*(n-1)//2)
               * theta(z-ncols*(q[a]+n*eta), .5-(j+1)/ncols,ncols/2,ncols*tau)
               for n in indices)


def determinant(rows):
    return rows[0][0]*rows[1][1] - rows[0][1]*rows[1][0]


def current_by_columns(nome):
    base = [[theta(z-ncols*x,.5-(j+1)/ncols,ncols/2,ncols*tau)
             for x in q] for j in range(2)]
    deformed = [[entry(j,a,z,y,nome) for a in range(2)] for j in range(2)]
    return determinant(deformed)/determinant(base)


def current_by_series(nome):
    indices = (0, 1) if nome == 0 else range(-6, 7)
    value = 0
    for powers in itertools.product(indices, repeat=2):
        exponent = sum(r*(r-1)//2 for r in powers)
        value += ((-exp(I2*y))**sum(powers) * nome**exponent
                  * math.prod(p**r for p,r in zip(momentum,powers))
                  * theta(z-eta*sum(powers))/theta(z)
                  * theta(q[0]-q[1]+eta*(powers[0]-powers[1]))/theta(q[0]-q[1]))
    return value


def main():
    errors = {}
    def check(name, a, b):
        errors[name] = abs(a-b)/max(1.,abs(a),abs(b))
    for a,x in enumerate(q):
        j = 1
        weight = exp(1j*pi*j*j*tau/ncols-I2*j*(z+ncols/2)/ncols+I2*j*x)
        check(f'theta-row translation {a}',entry(j,a,z,y,omega),
              weight*entry(0,a,z-j*tau,y+j*eta,omega))
        multiplier=exp(-1j*pi*ncols*tau+I2*(z-ncols*x+ncols/2))
        check(f'full orbit multiplier {a}',entry(0,a,z-ncols*tau,y+ncols*eta,omega),
              multiplier*entry(0,a,z,y,omega))
    for name, nome in [('two-nome determinant',omega),('eRS boundary',0)]:
        check(name,current_by_columns(nome),current_by_series(nome))
    print(json.dumps({'scaled_errors':errors,'maximum':max(errors.values()),'tolerance':1e-10},indent=2))
    if max(errors.values())>=1e-10:
        raise SystemExit(1)


if __name__ == '__main__':
    main()
