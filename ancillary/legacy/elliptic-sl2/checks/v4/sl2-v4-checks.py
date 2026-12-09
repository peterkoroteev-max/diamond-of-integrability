"""Independent finite-theta checks for the v4 local exchange conventions."""
import cmath as cm
import math
import json

pi=math.pi
tau=.17+1.2j
gam=.21+.04j
z=.31+.23j
w=.13-.06j
lam=.29+.17j

def th(x,T=tau):
    return -sum(cm.exp(pi*1j*(n+.5)**2*T+2*pi*1j*(n+.5)*(x+.5)) for n in range(-18,19))
def th4(x,T):
    return sum((-1)**n*cm.exp(pi*1j*n*n*T+2*pi*1j*n*x) for n in range(-18,19))
def mul(A,B):
    return [[sum(A[i][k]*B[k][j] for k in range(len(B))) for j in range(len(B[0]))] for i in range(len(A))]
def err(A,B):
    return max(abs(a-b) for ra,rb in zip(A,B) for a,b in zip(ra,rb))
def scale(A,c):return [[c*x for x in r] for r in A]
def diag(a,b):return [[a,0],[0,b]]
def Sh(s,l):
    return [[th(-s-l+.5,2*tau),th(s-l+.5,2*tau)],
            [th4(-s-l+.5,2*tau),th4(s-l+.5,2*tau)]]
def al(s,l):return th(l+gam)*th(s)/(th(l)*th(s-gam))
def be(s,l):return -th(s+l)*th(gam)/(th(l)*th(s-gam))
def R(s,l):
    return [[1,0,0,0],[0,al(s,l),be(s,l),0],
            [0,be(s,-l),al(s,-l),0],[0,0,0,1]]
def det2(A):return A[0][0]*A[1][1]-A[0][1]*A[1][0]
def eye(n):return [[int(i==j) for j in range(n)] for i in range(n)]

checks={}
xx=.47-.11j
F=[[th(xx-z+gam)*th(xx-w+lam)],[th(xx-w)*th(xx-z+lam+gam)]]
G=[[th(xx-z)*th(xx-w+lam+gam)],[th(xx-w+gam)*th(xx-z+lam)]]
RR=R(z-w,lam)
checks['degree2_basis_exchange']=err(mul([RR[1][1:3],RR[2][1:3]],F),G)
checks['mixed_determinant']=abs(det2([RR[1][1:3],RR[2][1:3]])-th(z-w+gam)/th(z-w-gam))
P=[[1,0,0,0],[0,0,1,0],[0,1,0,0],[0,0,0,1]]
checks['unitarity']=err(mul(RR,mul(P,mul(R(w-z,lam),P))),eye(4))

def emb(s,l,ij,shift=None):
    out=[[0j]*8 for _ in range(8)]
    for col in range(8):
        bits=[(col>>2)&1,(col>>1)&1,col&1]
        lc=l if shift is None else l-gam*(1 if bits[shift]==0 else -1)
        mat=R(s,lc)
        local=2*bits[ij[0]]+bits[ij[1]]
        for a in range(2):
            for b in range(2):
                dest=bits.copy();dest[ij[0]]=a;dest[ij[1]]=b
                row=4*dest[0]+2*dest[1]+dest[2]
                out[row][col]=mat[2*a+b][local]
    return out
u=.18+.09j;v=.26-.05j
left=mul(emb(u,lam,(0,1),2),mul(emb(u+v,lam,(0,2)),emb(v,lam,(1,2),0)))
right=mul(emb(v,lam,(1,2)),mul(emb(u+v,lam,(0,2),1),emb(u,lam,(0,1))))
checks['full_8_by_8_DYBE']=err(left,right)

D=diag(-1,1);X=[[0,1],[1,0]];S=Sh(z,lam)
checks['S_period_z_1']=err(Sh(z+1,lam),mul(D,S))
checks['S_period_z_tau']=err(Sh(z+tau,lam),scale(mul(X,mul(S,diag(cm.exp(-pi*1j*lam),cm.exp(pi*1j*lam)))),cm.exp(-pi*1j*(z+tau/2))))
checks['S_period_lambda_1']=err(Sh(z,lam+1),mul(D,S))
checks['S_period_lambda_tau']=err(Sh(z,lam+tau),scale(mul(X,mul(S,diag(cm.exp(-pi*1j*z),cm.exp(pi*1j*z)))),cm.exp(-pi*1j*(lam+tau/2))))
kappa=det2(S)/(th(z)*th(lam))
checks['S_determinant_divisor']=abs(det2(Sh(w,lam+.07))/(th(w)*th(lam+.07))/kappa-1)

def kron1(S):return [[S[i//2][j//2]*(i%2==j%2) for j in range(4)] for i in range(4)]
def kron2(S):return [[S[i%2][j%2]*(i//2==j//2) for j in range(4)] for i in range(4)]
X1=[[Sh(z,lam-gam*(1 if j%2==0 else -1))[i//2][j//2]*(i%2==j%2) for j in range(4)] for i in range(4)]
X2=[[Sh(w,lam-gam*(1 if j//2==0 else -1))[i%2][j%2]*(i//2==j//2) for j in range(4)] for i in range(4)]
s=z-w;h=lambda a:th(a,2*tau);k=lambda a:th4(a,2*tau)
a=k(s)*k(gam)/(k(s-gam)*k(0));b=h(s)*k(gam)/(h(s-gam)*k(0))
c=-k(s)*h(gam)/(h(s-gam)*k(0));d=-h(s)*h(gam)/(k(s-gam)*k(0))
RV=[[a,0,0,d],[0,b,c,0],[0,c,b,0],[d,0,0,a]]
RFt=[list(a) for a in zip(*RR)]
checks['vertex_face_transpose_convention']=err(mul(RV,mul(kron2(Sh(w,lam)),X1)),mul(mul(kron1(Sh(z,lam)),X2),RFt))


# Actual Cartan transport and intrinsic flag-compatible local lattices.
def r(delta, center, x):
    return th(x-center+delta)/th(x-center)
def U(delta, a, x):
    return th(x+a+delta)*th(a)/(th(x+a)*th(a+delta))
a0=.19+.08j;delta=.07-.02j;eps=-.11+.03j;center=.23+.04j
checks['moving_center_cocycle']=abs(r(eps,center-delta,xx)*r(delta,center,xx)-r(delta+eps,center,xx))
checks['Poincare_normalized_cocycle']=abs(U(eps,a0+delta,xx)*U(delta,a0,xx)-U(delta+eps,a0,xx))
checks['Poincare_unit_at_origin']=abs(U(delta,a0,0)-1)
kappa=lambda x:r(eps,center,x)*r(delta,center,x)/r(delta+eps,center,x)
checks['fixed_center_cocycle_formula']=abs(kappa(xx)-th(xx-center+delta)*th(xx-center+eps)/(th(xx-center)*th(xx-center+delta+eps)))
# A strictly nonconstant value records the obstruction; it is not an error.
nonconstant_gap=abs(kappa(xx)-kappa(xx+.057))

# p: source basis f,s; new lattice <f+c/t s,s>.
local_t=.037+.011j;eta=.23-.08j
Gp=lambda t:[[1,0],[-eta/t,1]]
Gp_inv=lambda t:[[1,0],[eta/t,1]]
avec=1.17+.02j;A=[[avec,.29-.03j],[0,1/avec]]
Ap=mul(Gp(local_t+gam),mul(A,Gp_inv(local_t)))
checks['p_lattice_unimodular']=abs(det2(Gp(local_t))-1)
checks['p_oper_line_fixed']=err(mul(Gp(local_t),[[0],[1]]),[[0],[1]])
checks['p_oper_wedge_preserved']=abs(Ap[0][1]-A[0][1])
# q: F=e1, L=e1+t b(t)e2 has simple contact.
bfun=lambda t:.91+.13*t
Gq=lambda t:[[t*bfun(t),-1],[0,1/(t*bfun(t))]]
sq=lambda t:[[1],[t*bfun(t)]]
checks['q_lattice_unimodular']=abs(det2(Gq(local_t))-1)
checks['q_oper_line_primitive']=err(mul(Gq(local_t),sq(local_t)),[[0],[1]])
checks['q_Miura_positive_order']=err(mul(Gq(local_t),[[1],[0]]),[[local_t*bfun(local_t)],[0]])
for mu in [-1,1]:
    qpoint=.31+.07j;ppoint=qpoint+gam*mu/2
    anew=a0+ppoint-qpoint
    checks[f'intrinsic_FV_root_shift_{mu}']=abs((-2*anew)-((-2*a0)-gam*mu))

# Three-site incidence sections: adjacent exchange, including height shift.
def incidence(points,i,t,l):
    ans=th(t-points[i]+l+(1-i)*gam)
    for j,p in enumerate(points):
        if j<i:ans*=th(t-p+gam)
        elif j>i:ans*=th(t-p)
    return ans
points=[.11+.02j,.37+.08j,.62-.03j]
for i in [0,1]:
    old=[incidence(points,j,xx,lam) for j in range(3)]
    reordered=points.copy();reordered[i],reordered[i+1]=reordered[i+1],reordered[i]
    new=[incidence(reordered,j,xx,lam) for j in range(3)]
    rr=R(points[i]-points[i+1],lam-i*gam)
    checkmixed=[rr[2][1:3],rr[1][1:3]]
    expected=mul(checkmixed,[[old[i+1]],[old[i]]])
    checks[f'three_site_incidence_exchange_{i}']=err([[new[i+1]],[new[i]]],expected)
    checks[f'three_site_other_section_{i}']=abs(new[2 if i==0 else 0]-old[2 if i==0 else 0])

# Residue/constant-term invariance under changing the principal-part frame.
def cterm(f, radius=.015, modes=256):
    return sum(f(radius*cm.exp(2j*pi*j/modes)) for j in range(modes))/modes
fun=lambda c:c*c+2+.3/c+.2/(c-(.7+.1j))
frame_scale=1.7+.3j
checks['residue_frame_invariance']=abs(cterm(fun)-cterm(lambda c:fun(frame_scale*c)))
checks['residue_unit']=abs(cterm(lambda c:1)-1)
result={'errors':checks,'tolerance':1e-10,
        'nonconstant_fixed_center_gap':nonconstant_gap,
        'all_pass':all(v<1e-10 for v in checks.values()) and nonconstant_gap>1e-5,
        'scope':'local lattice identities, moment shifts, incidence exchange, DYBE, and vertex-face; not a proof of a global oper RLL action'}
print(json.dumps(result,indent=2))
assert result['all_pass']
