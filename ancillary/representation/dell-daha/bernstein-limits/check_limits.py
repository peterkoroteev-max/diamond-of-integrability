"""Tests for the two boundaries of the marked DELL Bernstein action.

Run python3 -B check_limits.py with SymPy and mpmath. Exact interpolation
at rational spectral tuples determines all matrix polynomials and the
first-order normalized-theta change of center. Test every mixed commutator
coefficient through omega^1 at p=0, small p, and a generic complex p.
The omega test uses formal coefficients only, with no assertion of
analytic convergence of a series in omega.
"""
from collections import defaultdict
from functools import lru_cache
from itertools import combinations, permutations, product
from math import prod
import sympy as sp
from mpmath import mp

mp.dps = 85
cache = lru_cache(None)
ts = sp.Rational(7,6)
t = mp.mpf(7)/6
Q = mp.mpf(13)/16
a,b = map(mp.mpf, ("1.09","1.72"))
x = tuple(map(mp.mpf, ("0.73","1.23","2.13")))
p0 = mp.mpc("0.013","0.002")
tiny = mp.mpf("1e-31")
precision = mp.mpf("1e-58")

def es(y):
    return tuple(sum(prod(z) for z in combinations(y,k)) for k in range(1,len(y)+1))

def frame(y,s):
    if len(y)==2:
        return [1,y[0]-s*y[1]]
    u,v,w=y
    E,F,_=es(y)
    d=s*s+s+1
    return [1,u-s*s*E/d,v-s*E/d,v*w-F/d,u*w-s*F/d,(u-s*v)*(u-s*w)*(v-s*w)]

def perm(y,pi):
    return tuple(y[i] for i in pi)

def to_mp(q):
    q=sp.Rational(q)
    return mp.mpf(int(q.p))/int(q.q)

def exact(N):
    """Recover the center polynomials by interpolation of orbit evaluations.
    Also recover e_N times the first-order inverse theta correction by
    explicit enumeration of the theta powers at the same rational tuples.
    """
    P=list(permutations(range(N)))
    size=len(P)
    degrees=[0,1] if N==2 else [0,1,1,2,2,3]
    modes=[v for v in product(range(-1,3),repeat=N) if sum(i*(i-1)//2 for i in v)==1]
    samples=[]
    for j in range(1,22):
        y=tuple(sp.Integer(i) for i in (2*j+1,j*j+12,j**3+5*j+61)[:N])
        if len(set(y))<N:
            continue
        V=sp.Matrix([frame(perm(y,pi),ts) for pi in P])
        W=V.inv()
        M=[W*sp.diag(*(y[pi[i]] for pi in P))*V for i in range(N)]
        assert all(A*B==B*A for A,B in combinations(M,2))
        D=[sum(prod(u**h for u,h in zip(y,v)) for v in modes if sum(v)==r)
           for r in range(N+1)]
        E=es(y)
        corrections=[(D[0]*E[r-1]-D[r])*E[-1] for r in range(1,N+1)]
        samples.append((E,M,corrections))

    @cache
    def system(d):
        words=[tuple(i+1 for i in range(N) for _ in range(mult[i]))
               for mult in product(range(d+1),repeat=N)
               if sum((i+1)*c for i,c in enumerate(mult))==d]
        mat=sp.Matrix([[prod(E[r-1] for r in w) for w in words] for E,M,c in samples])
        rows=mat.T.rref()[1]
        assert len(rows)==len(words)<len(samples)
        return words,mat,mat[list(rows),:].inv(),list(rows)

    def fit(d,values):
        if not any(values):
            return {}
        words,mat,inv,rows=system(d)
        answer=inv*sp.Matrix([values[i] for i in rows])
        assert mat*answer==sp.Matrix(values)
        return {w:to_mp(q) for w,q in zip(words,answer) if q}

    out=[]
    for i in range(N):
        d=defaultdict(lambda:mp.matrix(size))
        for j,k in product(range(size),repeat=2):
            vals=[M[i][j,k] for E,M,c in samples]
            for w,r in fit(1+degrees[k]-degrees[j],vals).items():
                d[w][j,k]=r
        out.append(dict(d))
    correction={r:{w+(-N,):val for w,val in fit(r+N,[c[r-1] for E,M,c in samples]).items()}
                for r in range(1,N+1)}
    assert not correction[N]
    return out,correction

def add(u,v):
    return tuple(i+j for i,j in zip(u,v))

def scale(a,b):
    return abs(a-b)/max(1,abs(a),abs(b))

def distance(A,B):
    return max(scale(A.get(i,0),B.get(i,0)) for i in A.keys()|B.keys())

def calculate(N,polys,corr,p,boundary):
    """boundary='2' uses rational Vandermonde and rational marked pencil;
    boundary='3' uses only the elliptic subset shifts. The other cases
    use the original KS Vandermonde, including the left pivot at order one.
    """
    origin=(0,)*N
    P=list(permutations(range(N)))
    size=len(P)
    pairs=list(combinations(range(N),2))
    moves=defaultdict(list)
    for n in product(range(-1,3),repeat=N):
        k=sum(j*(j-1)//2 for j in n)
        if k<=1:
            moves[sum(n),k].append(n)

    @cache
    def theta(u):
        v=1-u
        z=p
        while abs(z)*max(abs(u),1/abs(u))>mp.eps/10:
            v*=(1-z*u)*(1-z/u)
            z*=p
        return v

    def chart(u):
        if boundary=='2':
            return (u-Q*a)*(u-b/Q)/((u-a)*(u-b))
        return theta(u/(Q*a))*theta(Q*u/b)/(theta(u/a)*theta(u/b))

    @cache
    def point(l):
        return tuple(u*Q**h for u,h in zip(x,l))

    @cache
    def marked(l):
        return tuple(map(chart,point(l)))

    @cache
    def Hecke(l,i):
        A=mp.matrix(size)
        for r,pi in enumerate(P):
            y=perm(marked(l),pi)
            u,v=y[i:i+2]
            a=(t*u-v)/(u-v)
            dest=list(pi)
            dest[i],dest[i+1]=dest[i+1],dest[i]
            A[r,r]=t-a
            A[r,P.index(tuple(dest))]=a
        return A

    @cache
    def weight(l,n):
        y=point(l)
        if boundary=='3':
            assert set(n)<={0,1}
            r=sum(n)
            return t**(r*(r-1)//2)*prod(theta(t*y[i]/y[j])/theta(y[i]/y[j])
                  for i in range(N) if n[i] for j in range(N) if not n[j])
        z=tuple(u*t**h for u,h in zip(y,n))
        if boundary=='2':
            return prod((z[j]-z[i])/(y[j]-y[i]) for i,j in pairs)
        return prod(z[j]*theta(z[i]/z[j])/(y[j]*theta(y[i]/y[j])) for i,j in pairs)

    @cache
    def symbol(word,k,l=origin):
        if not word:
            return {l:mp.mpf(1)} if k==0 else {}
        if word[0]==-N:
            return {end:v/t**len(pairs) for end,v in
                    symbol(word[1:],k,add(l,(-1,)*N)).items()}
        d=defaultdict(mp.mpc)
        for deg in range(k+1):
            for n in moves[word[0],deg]:
                for end,v in symbol(word[1:],k-deg,add(l,n)).items():
                    d[end]+=weight(l,n)*v
        if k==1:
            for n in moves[0,1]:
                for end,v in symbol(word,0,add(l,n)).items():
                    d[end]-=weight(l,n)*v
        return dict(d)

    @cache
    def inverse_change(word):
        ans=defaultdict(mp.mpc)
        for j,r in enumerate(word):
            for extra,scale in corr[r].items():
                for end,v in symbol(word[:j]+extra+word[j+1:],0).items():
                    ans[end]+=scale*v
        return dict(ans)

    @cache
    def V(l):
        return mp.matrix([frame(tuple(1/u for u in perm(marked(l),pi)),t) for pi in P])

    @cache
    def W(l):
        return V(l)**-1

    @cache
    def C(l,j):
        E=es(tuple(1/u for u in marked(l)))
        M=mp.matrix(size)
        for word,B in polys[j].items():
            M+=B*prod(E[r-1] for r in word)
        return M**-1

    output={}
    worst=0
    for k in range(1 if boundary=='3' else 2):
        for normalized in ([False,True] if k else [False]):
            # M_i(A) at each shift, before the two orbit matrices.
            matrices=[]
            support=set()
            for i in range(N):
                mat=defaultdict(lambda:mp.matrix(size))
                for w,B in polys[i].items():
                    for l,v in symbol(w,k).items():
                        mat[l]+=v*B
                    if normalized:
                        for l,v in inverse_change(w).items():
                            mat[l]+=v*B
                matrices.append(mat)
                support.update(mat)
            records={}
            for j in range(N):
                records['X',j]=marked(origin)[j]
            for j in range(N-1):
                for u in range(size):
                    records['T',j,u]=Hecke(origin,j)[0,u]
            for l in sorted(support):
                F=V(origin)
                G=W(l)
                B=[F*D[l]*G for D in matrices]
                for i in range(N-1):
                    left=Hecke(origin,i)*B[i+1]*Hecke(l,i)
                    right=t*B[i]
                    worst=max(worst,mp.norm(left-right,mp.inf)/max(1,mp.norm(right,mp.inf)))
                for i in range(N):
                    row=F[0,:]*matrices[i][l]
                    for r in range(size):
                        records['Y',l,i,r]=B[i][0,r]
                    for j in range(N):
                        matrix=(row*C(l,j)-F[0,:]*C(origin,j)*matrices[i][l])*G
                        for r,pi in enumerate(P):
                            direct=B[i][0,r]*(marked(l)[pi[j]]-marked(origin)[j])
                            worst=max(worst,scale(matrix[r],direct))
                            records['mixed',l,i,j,r]=direct
            output[k,normalized]=records
    assert worst<precision, (N,p,worst)
    return output,worst

def test(N):
    M,C=exact(N)
    ref2,e2=calculate(N,M,C,0,'2')
    ref3,e3=calculate(N,M,C,p0,'3')
    std,e=calculate(N,M,C,p0,'full')
    near,en=calculate(N,M,C,tiny*p0,'full')
    direct,ed=calculate(N,M,C,mp.mpf(0),'full')
    print('N =',N)
    print('  Finite Hecke/Y Bernstein relation and mixed commutator matrix vs graph, max scaled error',
          mp.nstr(max(e2,e3,e,en,ed),6))
    for key,A in ref2.items():
        count=sum(1 for j,v in A.items() if j[0]=='mixed' and abs(v)>mp.mpf('1e-52'))
        err=distance(A,direct[key])
        small=distance(A,near[key])
        assert err<precision and small<tiny*mp.mpf('1e7')
        print('  p -> 0, order',key[0],('theta' if key[1] else 'elementary'),
              'nonzero mixed coefficients',count,'rational vs direct',mp.nstr(err,6),
              'small-p error',mp.nstr(small,6))
    A=ref3[0,False]
    err=distance(A,std[0,False])
    assert err<precision
    print('  omega -> 0, subset vs direct',mp.nstr(err,6))
    for normalized in (False,True):
        deriv=std[1,normalized]
        # X and the finite Hecke operators are independent of omega.
        at_eps={j:A.get(j,0)+tiny*v for j,v in deriv.items() if j[0] in ('Y','mixed')}
        at_eps={**A,**at_eps}
        delta=distance(A,at_eps)
        assert tiny*mp.mpf('1e-10')<delta<tiny*mp.mpf('1e12')
        print('  omega^1 truncation at small omega,',('theta' if normalized else 'elementary'),
              'error from specialization',mp.nstr(delta,6))

if __name__=='__main__':
    print('Q=13/16, t=7/6, x=(0.73,1.23,2.13) truncated to N, fixed marks a=1.09 b=1.72.')
    print('p0=0.013+0.002i, small p=p0*1e-31, small omega=1e-31, 85 digits.')
    for N in (2,3):
        test(N)
    print('PASS')
