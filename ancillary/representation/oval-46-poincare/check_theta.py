#!/usr/bin/env python3
"""Check the theta frame of the ordering bundle for N=2,3 at fixed marks.

Requires Python 3 and mpmath. Positive lambda_i=z_i+i*k (zero-based).
This test uses direct finite Fourier sums on the fixed-determinant abelian
variety and Taylor reduction in the nonreduced fiber. Precisions refer to
these numerical examples, not to arbitrary tau or arbitrary particle number.
"""
from functools import lru_cache
from itertools import combinations, permutations, product
from math import factorial
import mpmath as mp

mp.mp.dps = 65
I = 2j*mp.pi
tau = mp.mpc('0.09', '1.08')
k = mp.sqrt(2)/7
marks = list(map(mp.mpf, ['0.18', '-0.12', '0.07']))
width = 7


def require(ok, message):
    if not ok:
        raise AssertionError(message)


def dot(a,b):
    return sum(i*j for i,j in zip(a,b))


def theta(u):
    return mp.jtheta(1, mp.pi*u, mp.exp(I*tau/2))


def reps(n, r):
    # Z^n/(rC), C=I+11^t. Distinguish residue mod r and sum after
    # division by r mod n+1. Choose short representatives.
    result = {}
    for m in product(range(-3,4), repeat=n):
        key = tuple(a%r for a in m), sum(a//r for a in m)%(n+1)
        if key not in result or dot(m,m)<dot(result[key],result[key]):
            result[key] = m
    require(len(result)==(n+1)*r**n, "wrong quotient size")
    return sorted(result.values())


class Frame:
    def __init__(self,N):
        self.N = N
        self.n = N-1
        self.lam = [marks[i]+i*k for i in range(N)]
        self.mu = [z-self.lam[-1] for z in self.lam[:-1]]
        first = [(1,m) for m in reps(self.n,1)]
        if N == 2:
            self.cols = first
        else:
            # At the triple point all degree-2 products from the
            # degree-1 space lie in its 3-dimensional evaluation span.
            # Use a full jet minor to choose 3 complementary eigenvectors.
            options = [(2,m) for m in reps(self.n,2)]
            def minor(choice):
                cols = first + list(choice)
                A = mp.matrix([self.jet(r,m,0) for r,m in cols])
                return abs(mp.det(A))/mp.fprod(mp.norm(A[i,:]) for i in range(6))
            best = max(combinations(options,3), key=minor)
            self.cols = first+list(best)
        require(len(self.cols)==factorial(N), "rank")

    @lru_cache(None)
    def fourier(self, r, m):
        terms = []
        for p in product(range(-width,width+1), repeat=self.n):
            Cp = tuple(i+sum(p) for i in p)
            f = tuple(i+r*j for i,j in zip(m,Cp))
            # The MINUS sign corresponds to the positive lambda convention.
            c = mp.exp(I*(tau*(r*dot(p,Cp)+2*dot(p,m))/2-dot(p,self.mu)))
            terms.append((c,f))
        return terms

    def section(self,r,m,w):
        return sum(c*mp.exp(I*dot(f,w)) for c,f in self.fourier(r,m))

    @lru_cache(None)
    def jet(self,r,m,deck):
        # y_i=delta_i at the total collision, sum delta=0.
        # Move the last lifted y by deck*tau, so w_i=delta_i-deck*tau/N
        # for i<N. The quotient Sigma(v)/Sigma(w) contributes
        # exp(2*pi*i*deck*delta_N) up to a scalar on this fiber.
        # This shifts every remaining frequency by -r*deck.
        result = [mp.mpc(0)]*factorial(self.N)
        for c,f in self.fourier(r,m):
            c *= mp.exp(-I*sum(f)*deck*tau/self.N)
            a = I*(f[0]-r*deck)
            if self.N == 2:
                coeff = [1,a]  # delta_1^2=0
            else:
                b = I*(f[1]-r*deck)
                # delta_1^2 = -delta_1*delta_2-delta_2^2, delta_2^3=0.
                coeff = [1,a,b,a*b-a*a/2,(b*b-a*a)/2,a*b*(b-a)/2]
            result = [x+c*y for x,y in zip(result,coeff)]
        return tuple(result)

    def matrix_at_collision(self,deck):
        # u=(0,...,0,deck*tau), y lifted exactly as u at the center.
        # Convert the last y slot to its original Poincare frame.
        a = deck*tau/self.N
        return mp.matrix([[mp.exp(I*((sum(m)%self.N)*a-deck*self.lam[-1]))*x
                           for x in self.jet(r,m,deck)]
                          for r,m in self.cols]).T

    def interpolate(self,deck,eps):
        # Use distinct points and ordinary interpolation to approach
        # the full jet basis from a free sheet, including mixed lifts.
        local = [eps,-eps] if self.N==2 else [eps,-eps,mp.mpf(0)]
        u = shift(local,self.N-1,deck*tau)
        artin, values = [], []
        for y in permutations(local):
            a,b = y[:2]
            artin.append([1,a] if self.N==2 else [1,a,b,a*b,b*b,a*b*b])
            lift = shift(y,self.N-1,deck*tau)
            row = mp.exp(-I*deck*self.lam[-1])*self.row(u,lift)
            values.append(row.tolist()[0])
        return mp.matrix(artin)**-1 * mp.matrix(values)

    def row(self,u,y,probe=mp.mpc('0.39','-0.21')):
        a = sum(u)/self.N
        require(abs(sum(y)-sum(u))<mp.mpf('1e-58'), "determinant lift")
        v = [x-a for x in u]
        w = [x-a for x in y]
        ratio = mp.fprod(theta(probe-x) for x in v)/mp.fprod(theta(probe-x) for x in w)
        return mp.matrix([[mp.exp(I*(sum(m)%self.N)*a)*self.section(r,m,w)*ratio**r
                           for r,m in self.cols]])

    def matrix(self,u):
        return mp.matrix([self.row(u,y).tolist()[0] for y in permutations(u)])


def shift(x,i,step):
    return [a+step if j==i else a for j,a in enumerate(x)]


def relative(a,b):
    return mp.norm(a-b)/max(1,mp.norm(a),mp.norm(b))


def normalized_det(M):
    return abs(mp.det(M))/mp.fprod(mp.norm(M[:,j]) for j in range(M.cols))


def check(N):
    T = Frame(N)
    u = [mp.mpc('-0.07','0.02'),mp.mpc('0.31','-0.06'),mp.mpc('0.53','0.04')][:N]
    y = u[1:]+u[:1]
    shifted = shift(shift(y,0,tau),N-1,-tau)
    errors = [relative(T.row(u,shifted),
                       mp.exp(I*(T.lam[0]-T.lam[-1]))*T.row(u,y)),
              relative(T.row(u,shifted),T.row(u,shifted,mp.mpc('0.02','0.16'))),
              relative(T.row(shift(u,N-1,1),shift(y,0,1)),T.row(u,y)),
              relative(T.row(shift(u,0,-1),shift(y,N-1,-1)),T.row(u,y))]
    # Independent verification of the L^r times Poincare section character.
    for r,m in T.cols:
        w = list(y)
        w[-1] = -sum(w[:-1])
        step = shift(w,0,tau)
        step[-1] -= tau
        mult = mp.exp(I*(T.mu[0]-r*(tau+w[0]-w[-1])))
        old, new = T.section(r,m,w), T.section(r,m,step)
        errors.append(abs(new-mult*old)/max(1,abs(new)))
    mats = [T.matrix(u), T.matrix(shift(u,0,tau))]
    jets = [T.matrix_at_collision(l) for l in (-1,0,1)]
    minimum = min(normalized_det(M) for M in mats+jets)
    require(minimum>mp.mpf('1e-18'), "degenerate frame")
    # At the mixed collision, transform two lifted evaluation frames into
    # the original residue basis first. Their deck changes must telescope.
    A,B,C = jets
    errors.append(relative((C**-1*B)*(B**-1*A), C**-1*A))
    print("N=%d, min normalized determinant %s, max relative error %s"
          % (N,mp.nstr(minimum,6),mp.nstr(max(errors),5)), flush=True)
    require(max(errors)<mp.mpf('1e-48'), "lift character or cocycle")
    eps = mp.mpf('1e-14')
    confluent = max(relative(T.interpolate(l,eps),M)
                    for l,M in zip((-1,0,1),jets))
    print("N=%d, free-sheet interpolation at step %s, relative jet error %s"
          % (N,eps,mp.nstr(confluent,5)), flush=True)
    require(confluent<mp.mpf('1e-11'), "confluent interpolation")


if __name__ == '__main__':
    check(2)
    check(3)
