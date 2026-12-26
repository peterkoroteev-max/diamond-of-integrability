"""Finite, high-precision checks accompanying the spectral-sheaf note.
Run with python3 and mpmath. These checks do not prove sheaf identities.
"""
from itertools import permutations
import mpmath as mp
mp.mp.dps = 65
I = 2j*mp.pi
T = mp.mpc('.12','.93')
U = mp.mpc('-.28','1.34')
e = mp.mpc('.18','.037')
z = mp.mpc('.237','.07')
y = mp.mpc('.041','.1')
t = mp.exp(I*e)
w = mp.exp(I*U)
v = mp.exp(I*y)
def ex(r):
    return mp.exp(I*r)
def theta3(s):
    return mp.jtheta(3,mp.pi*s,ex(T/2))
def odd(s):
    return -mp.jtheta(1,mp.pi*s,ex(T/2))
def thetaN(N,r,a,c):
    # The Fourier index m lies in residue class r.
    return mp.fsum(ex(U*m*m/(2*N)+m*c)*theta3(a-m*e)
                   for m in range(-24,25) if (m-r)%N==0)
def Fr(N,r):
    return mp.fsum((-v)**(r+N*l)*w**(l*r+N*l*(l-1)//2)*odd(z-(r+N*l)*e)
                   for l in range(-11,12))
def compare(a,b):
    return abs(a-b)/max(1,abs(a),abs(b))
def series(N):
    errors=[]
    for r in range(N):
        base=thetaN(N,r,z,y)
        errors.extend([compare(thetaN(N,r,z+T,y-e),base*ex(-T/2-z)),
                       compare(thetaN(N,r,z-N*e,y+U),base*ex(-N*U/2-N*y))])
        coef=ex(U*(mp.mpf(r)/2-mp.mpf(r*r)/(2*N))+T/8+(z+mp.mpf('.5'))/2)
        errors.append(compare(Fr(N,r),coef*thetaN(N,r,z+(T+1)/2,y+(1-U-e)/2)))
    return max(errors)
def momentum(N):
    # Direct Wronskian entries, keeping the lifted spectral arguments.
    d=mp.mpf('.137')
    q=(1-N)*mp.mpf('.022')
    def W(j,a,c):
        alpha=mp.mpf('.5')-mp.mpf(j+1)/N
        vals=[]
        for n in range(-12,13):
            term=mp.fsum(ex(N*T*(l+alpha)**2/2+(l+alpha)*(a-N*q-N*n*e+mp.mpf(N)/2))
                         for l in range(-10,11))
            vals.append((-c*mp.exp(d))**n*w**(n*(n-1)//2)*term)
        return mp.fsum(vals)
    return max(compare(W(j,z-N*e,w*v),-W(j,z,v)/v/mp.exp(d)) for j in range(N))
def position(N):
    Q=[mp.mpf(2*j+1-N)*mp.mpf('.037') for j in range(N)]
    P=[mp.exp(mp.mpf(2*j+1-N)*mp.mpf('.14')) for j in range(N)]
    def row(j,a):
        return [ex(q*j)*mp.fsum((-p*t**j*a)**n*w**(n*(n-1)//2) for n in range(-14,15))
                for q,p in zip(Q,P)]
    A=[row(j,v) for j in range(N-1)]+[[(-1)**N*x for x in row(-1,v)]]
    B=[row(j,v/t) for j in range(N)]
    return compare(mp.det(mp.matrix(A)),-mp.det(mp.matrix(B)))
def rank(N):
    # Level D=N dimensions and D=N-1 row-annihilator identity
    # at distinct reduced divisors for N=2,3.
    pts=[mp.mpf(i*i+1)/16 for i in range(N)]
    order=list(permutations(range(N)))
    def basis(j,r,D,u):
        a=mp.mpf(j+2)/13+j*e
        return mp.fsum(ex(T*m*m/(2*D)+m*(u-a/D)) for m in range(-20,21) if (m-r)%D==0)
    B=[mp.matrix([[basis(j,r,N,x) for r in range(N)] for x in pts]) for j in range(N)]
    # Lagrange section values on the sheets.
    approx=[M*M**(-1) for M in B]
    V=mp.matrix([[mp.fprod(approx[j][p[j],s[j]] for j in range(N)) for s in order] for p in order])
    a=[]
    for j in range(N):
        mat=mp.matrix([[basis(j,r,N-1,x) for r in range(N-1)] for x in pts])
        a.append([(-1)**i*mp.det(mp.matrix([[mat[h,l] for l in range(N-1)] for h in range(N) if h!=i]))
                  for i in range(N)])
    assert min(abs(k) for row in a for k in row)>mp.mpf('1e-12')
    vals=mp.matrix([[a[j][i]*basis(j,j%(N-1),N-1,x) for i,x in enumerate(pts)] for j in range(N)])
    return max(abs(mp.det(V)-1),max(abs(sum(vals[j,i] for i in range(N))) for j in range(N)))
if __name__=='__main__':
    for N in (2,3,5):
        data=[series(N),momentum(N),position(N)]
        if N<=3:
            data.append(rank(N))
        print('N=%d  theta and periods, momentum, position, ordering (N<=3):'%N,
              *(mp.nstr(x,5) for x in data),flush=True)
        assert max(data)<mp.mpf('1e-43')
