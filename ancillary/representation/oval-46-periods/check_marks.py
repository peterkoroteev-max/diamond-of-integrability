"""Independent numerical examples for the marked position-period transport.

Run python3 -B check_marks.py with mpmath. The labels and marks are
generic lifts unless a collision is specified. All matrix identities
are tested before contracting with any scalar wave.
"""
from itertools import permutations
import mpmath as mp

mp.mp.dps = 75
pi = mp.pi
I = 2j*pi
tau = mp.mpc('0.122', '0.814')
q = mp.exp(pi*1j*tau)
k = mp.sqrt(2)
b = k - 1
tol = mp.mpf('1e-52')
exp = mp.exp
mat = mp.matrix


def theta(x, j=1, p=q, order=0):
    return pi**order*mp.jtheta(j, pi*x, p, order)


def phi(d, v):
    return theta(0, order=1)*theta(d+v)/(theta(d)*theta(v))


errors = {}


def check(label, left, right):
    if isinstance(left, mp.matrix):
        norm = lambda a: max(abs(x) for x in a)
    else:
        norm = abs
    err = norm(left-right)/max(1, norm(left), norm(right))
    assert err < tol, (label, err)
    errors[label] = max(err, errors.get(label, 0))


def A(d, v):
    return mat([[phi(d,v), -phi(d,k)],
                [-phi(-d,k), phi(-d,v)]])/phi(v,k)


def B(w, v):
    # Ordered evaluations of the two level-two sections.
    return mat([[theta(2*y-v+k,j,q*q) for j in (3,2)]
                for y in (w,-w)])


def covariant_B(w, v):
    return theta(k+v)*B(w,v)


def Ajet(v):
    # On the basis 1,d for d=2w. Expand Phi(d,v) at zero.
    zeta = lambda z: theta(z,order=1)/theta(z)
    second = lambda z: theta(z,order=2)/(2*theta(z))
    return mat([[zeta(v)-zeta(k), 2],
                [second(v)-second(k), zeta(v)+zeta(k)]])/phi(v,k)


def Bjet(v):
    return mat([[theta(k-v,j,q*q,r) for j in (3,2)] for r in (0,1)])


def transport(w, wp, v):
    return B(w,v)*B(wp,v)**-1


def rank_two():
    w, v = mp.mpc('0.083','-0.032'), mp.mpc('0.27','0.054')
    X, J = mat([[0,1],[1,0]]), mp.diag([1,-1])
    D = mp.diag([exp(I*(v-k)/2),exp(-I*(v-k)/2)])
    E = mp.diag([exp(I*w),exp(-I*w)])
    scalar = theta(k-v)/theta(k+v)
    check('N=2 exchange', A(2*w,v)*B(w,v),scalar*B(w,-v))
    check('N=2 exchange', A(2*w,v)*covariant_B(w,v),covariant_B(w,-v))
    check('N=2 exchange', A(2*w,-v)*A(2*w,v),mp.eye(2))
    check('N=2 deck', B(w+mp.mpf('0.5'),v),B(w,v)*J)
    check('N=2 deck', B(w+tau/2,v),exp(-I*(tau/4+w))*D*B(w,v)*X)
    check('N=2 deck', B(w,v+1),B(w,v)*J)
    check('N=2 deck', B(w,v+tau),exp(-I*(tau/4+(v-k)/2))*E*B(w,v)*X)
    check('N=2 unit label lift', B(w,v)*J*B(w,v)**-1,
          transport(w,w+mp.mpf('0.5'),v))
    check('N=2 collision', Ajet(v)*Bjet(v),scalar*Bjet(-v))
    check('N=2 collision', Ajet(-v)*Ajet(v),mp.eye(2))
    assert abs(mp.det(Bjet(v))) > mp.mpf('1e-8')
    # Recover the jet by evaluation and first divided difference.
    h = mp.mpf('1e-17')
    def jets(t):
        return mat([[mp.mpf('0.5'),mp.mpf('0.5')],[1/(4*t),-1/(4*t)]])*B(t,v)
    check('N=2 collision', (4*jets(h/2)-jets(h))/3,Bjet(v))
    def ratio(M):
        return M[0,0]*M[1,1]/(M[0,1]*M[1,0])
    gaps = []
    for sign in (1,-1):
        for step in (b,-b,mp.mpf(1),mp.mpf(-1)):
            wp = w+sign*step/2
            T = transport(w,wp,v)
            check('N=2 individual squares',A(2*w,v)*T,
                  transport(w,wp,-v)*A(2*wp,v))
            check('N=2 inverse', T*transport(wp,w,v),mp.eye(2))
            check('N=2 lift', transport(w+tau/2,wp+tau/2,v),
                  exp(-I*(w-wp))*D*T*D**-1)
            check('N=2 lift', transport(w+mp.mpf('0.5'),wp+mp.mpf('0.5'),v),T)
            if abs(step)==b:
                gaps.append(abs(ratio(A(2*w,v))-ratio(A(2*wp,v))))
                Tjet=Bjet(v)*B(wp,v)**-1
                check('N=2 collision square',Ajet(v)*Tjet,
                      Bjet(-v)*B(wp,-v)**-1*A(2*wp,v))
                assert min(abs(T[0,1]),abs(T[1,0]))>mp.mpf('1e-7')
    assert min(gaps)>mp.mpf('1e-6')
    print('N=2 minimum cross-ratio mismatch:',mp.nstr(min(gaps),7))
    print('N=2 absolute jet determinant:',mp.nstr(abs(mp.det(Bjet(v))),7))


PERMS=list(permutations(range(3)))


def exchange(u,z,i):
    M=mp.zeros(6)
    v=z[i]-z[i+1]
    for r,sigma in enumerate(PERMS):
        perm=list(sigma)
        perm[i],perm[i+1]=perm[i+1],perm[i]
        d=u[sigma[i]]-u[sigma[i+1]]
        M[r,r]=phi(d,v)/phi(v,k)
        M[r,PERMS.index(tuple(perm))]=-phi(d,k)/phi(v,k)
    return M


def swapped(z,i):
    w=list(z)
    w[i],w[i+1]=w[i+1],w[i]
    return w


def frames(u,z):
    # A genuine degree-three theta interpolation frame, independent of A_i.
    # A section for root j has zeros at the other two reference roots.
    ref=[mp.mpf(x) for x in ('0.08','0.32','0.67')]
    zero=(1+tau)/2
    def slot(x,i,j):
        a=[r-zero for l,r in enumerate(ref) if l!=j]
        return theta(x-z[i]-i*k+sum(a),3)*mp.fprod(theta(x-t,3) for t in a)
    P=mat([[mp.fprod(slot(u[p[i]],i,r[i]) for i in range(3))
            for r in PERMS] for p in PERMS])
    assert abs(mp.det(P)) > mp.mpf('1e-25')
    def word(indices):
        C,marks=P,z
        for i in indices:
            M=exchange(u,marks,i)
            marks=swapped(marks,i)
            check('N=3 inverse',exchange(u,marks,i)*M,mp.eye(6))
            C=M*C
        return C
    check('N=3 braid',word([0,1,0]),word([1,0,1]))
    return [P,word([0]),word([1])]


def rank_three():
    u=[mp.mpc('0.08','0.011'),mp.mpc('0.32','-0.024'),mp.mpc('0.67','0.002')]
    z=[mp.mpc('0.04','0.018'),mp.mpc('0.2','0.013'),mp.mpc('0.4','0.027')]
    P=frames(u,z)
    for j in range(3):
        for shift in (b,-b):
            up=u[:]
            up[j]+=shift
            Q=frames(up,z)
            T=P[0]*Q[0]**-1
            for i in (0,1):
                check('N=3 individual squares',exchange(u,z,i)*T,
                      P[i+1]*Q[i+1]**-1*exchange(up,z,i))
            vp=up[:]
            vp[(j+1)%3]+=shift
            R=frames(vp,z)
            check('N=3 composition',T*Q[0]*R[0]**-1,P[0]*R[0]**-1)


if __name__=='__main__':
    rank_two()
    rank_three()
    for key,value in errors.items():
        print(key,'maximum relative residual:',mp.nstr(value,7))
