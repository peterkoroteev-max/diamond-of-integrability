"""Rank-two extraction from the divided rotation defect, in exact arithmetic.

Run python3 -B check_extraction.py with SymPy installed and assertions enabled.
The coefficient ring is Q(Q,t)[a^±1,b^±1]. The two-letter ordering is
(a,b), and graph products act on functions, so the left graph is visited first.
"""
from itertools import product
from sympy import Matrix, Poly, Rational, factor, fraction, prod, symbols

a, b, Q, t = symbols('a b Q t')
y = (a, b)
identity, swap = (0, 0), (0, 1)
graphs = tuple(product(range(-2, 3), range(2)))
r = (-1, 1)
u = (1, 0)


def at(expr, point):
    return expr.xreplace({a: point[0], b: point[1]})


def graph(g, point):
    m, flip = g
    z = (Q**m*point[0], Q**(-m)*point[1])
    return z[::-1] if flip else z


def shift(point, i, n):
    return tuple(z*Q**(n if i == j else 0) for j, z in enumerate(point))


def letter(point, i, n):
    """Weights of the spherical sums E (n=-1) and F (n=+1)."""
    x, z = point[i], point[1-i]
    return (t*x-z)/(x-z) if n == 1 else (x-t*z)/(t*(x-z))


def first_variation():
    """Compute the spherical B from both signed commutator paths."""
    B = {-1: 0, 0: -(2-t-1/t)*sum(y), 1: 0}
    for n, i, j in product((1, -1), range(2), range(2)):
        middle = shift(y, i, n)
        end = shift(middle, j, -n)
        m = n*(int(i == 0)-int(j == 0))
        assert end == graph((m, 0), y)
        B[m] += ((1-t**n)/(Q**n-1) * letter(y, i, n)
                 * (sum(middle)-sum(end)) * letter(middle, j, -n))
    return B


def defect():
    """[p omega^0] of sum Y minus Pi (Y2+Q Y1) Pi^-1."""
    output = dict.fromkeys(graphs, 0)
    for m, B in first_variation().items():
        x, z = graph((m, 0), y)
        row = Matrix([[1, a-t*b]])
        inverse = Matrix([[1, x-t*z], [1, z-t*x]]).inv()
        # Matrix variation of M1 divided by B. The term A^2
        # contributes one copy of A at each end of the shift.
        M = Matrix([[t, t*(a+b+x+z)], [0, 1]])/(1+t)
        trace = row*inverse
        y1 = row*M*inverse
        for f in (0, 1):
            g = (m, f)
            output[g] += B*trace[f]
            rot = ((1-m) if f else -m, f)
            v, w = graph(g, (b/Q, a))
            assert graph(rot, y) == (w, Q*v)
            output[rot] -= at(B*(trace[f]+(Q-1)*y1[f]), (b/Q, a))
    return output


E0 = defect()
reversal = factor(at(E0[r], (Q*t, 1/Q)))
assert factor(reversal-t*(Q-1)**3*(Q+1)**2*(t-1)/(Q*(Q*t-1)*(Q**2*t-1))) == 0
assert graph(r, graph(u, y)) == graph(swap, y)
for g in graphs:
    if g != r:
        # P -> P a - g(a) P. These are left/right Laurent multiplications.
        for h in graphs:
            E0[h] *= graph(h, y)[0]-graph(g, y)[0]
assert all(E0[g] == 0 for g in graphs if g != r)
Pu = (b/(Q*a)-t)*(b/(Q**2*a)-t)
c = factor(Pu*at(E0[r], graph(u, y)))
num, den = fraction(c)
assert len(Poly(den, a, b).terms()) == 1   # all spectral poles have canceled
k = factor(at(c, (t, 1)))
expected = ((t-Q)*(Q-1)**7*(Q+1)**3*(t-1)**2*(Q*t-1)*(Q*t+1)*
            (Q*t**2-1)*(Q**3*t-1)*(Q**2+Q+1)/(Q**11*t))
assert factor(k/expected) == 1
assert k.subs({Q: 3, t: 2}) == Rational(-1086525440, 177147)
# The following is the Laurent divisibility test for (c-k b^10)/(a-t b).
assert factor(at(num-k*b**10*den, (t*b, b))) == 0
# Graph coordinates for the identity and the finite transposition.
one = Matrix([1, 0])
s = Matrix([0, 1])
L = t*one+(a-t*b)/(a-b)*(s-one)
strong = (a-b)*(L-t*one)+(a-t*b)*one
assert (strong-(a-t*b)*s).applyfunc(factor) == Matrix([0, 0])
lift = (c*s-((c-k*b**10)/(a-t*b))*strong.applyfunc(factor))/(k*b**10)
assert lift.applyfunc(factor) == s
partial = (one-lift-(t*one-L))/((t-1)*b)
assert (partial-(one-s)/(a-b)).applyfunc(factor) == Matrix([0, 0])
print('Shifted reversal at (Qt,1/Q):', reversal)
print('Isolated r=(-1,1) using nine left/right multiplications.')
print('After left translation, the only graph is s_1.')
print('Laurent regularity and c(tb,b)=k b^10 verified.')
print('k =', k)
print('k at Q=3,t=2 =', k.subs({Q: 3, t: 2}))
print('Strong subtraction, normalized reflection and divided difference verified.')
