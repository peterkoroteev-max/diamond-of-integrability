"""Test the rank-two partition transform against both ungauged eRS operators."""
from functools import lru_cache
from fractions import Fraction as F
import json
from verify_one_row import L, zero, one, plus, scale, times, inv, theta
from check_ers_lattice_observables import moves, wave


def test(Q, t, largest_gap=8):
    def ratio(u,v):
        return times(theta(u), inv(theta(v)))

    def a(d):
        return ratio(t*t*Q**d,t*Q**d)

    def b(d):
        return scale(ratio(Q**d,t*Q**d),t)

    def u(d):
        return scale(times(a(d-1),b(d)),1/t)

    @lru_cache(None)
    def C(d,k):
        if k<0 or 2*k>d: return zero
        if k==0: return one
        z=zero
        for j in range(min((d-1)//2,k)+1):
            aa=moves(d-1-2*j,Q,t)
            if 0<=k-j<len(aa):
                z=plus(z,times(C(d-1,j),aa[k-j]))
        return plus(z,scale(times(u(d-1),C(d-2,k-1)),-1))

    @lru_cache(None)
    def gauge(m,n):
        v=scale(one,t**-n)
        for j in range(m-n):
            v=times(v,inv(a(j)))
        return v

    count=0
    for x,y in ((F(2),F(5)), (F(3),F(11))):
        @lru_cache(None)
        def electric_wave(m,n):
            d=m-n
            value=zero
            for j in range(d//2+1):
                value=plus(value,times(C(d,j),wave(m-j,n+j,Q,t,x,y)))
            return times(gauge(m,n),value)

        for n in (0,1,2):
            for d in range(largest_gap+1):
                m=n+d
                first=times(a(d),electric_wave(m+1,n))
                if d:
                    first=plus(first,times(b(d),electric_wave(m,n+1)))
                assert first==scale(electric_wave(m,n),x+y)
                assert scale(electric_wave(m+1,n+1),t)==scale(electric_wave(m,n),x*y)
                count+=1
    assert C(2,1)[1]==(Q-t)**2*(Q-1)*(t-1)*(Q*t+1)/(Q**2*t**2)
    return count


def shifted_test(Q, t, u0, order=4):
    """Compare both orders of operator composition, one shift at a time."""
    def ratio(v,w):
        return times(theta(v),inv(theta(w)))

    @lru_cache(None)
    def coefficient(k,z):
        if k<0: return zero
        if k==0: return one
        u=u0*Q**z
        return times(coefficient(k-1,z),
                     times(ratio(t*Q**(k-1),Q**k),ratio(u*Q**(1-k),t*u*Q**(-k))))

    @lru_cache(None)
    def lower(z):
        u=u0*Q**z
        return times(ratio(t*t*u/Q,t*u/Q),ratio(u,t*u))

    @lru_cache(None)
    def w(k,z):
        v=coefficient(k,0)
        if k==0: return v
        for h in range(min(0,z),max(0,z)):
            inc=plus(w(k-1,h),scale(times(lower(h),w(k-1,h-1)),-1))
            v=plus(v,scale(inc,1 if z>0 else -1))
        return v

    @lru_cache(None)
    def S(k,z):
        if k<0: return zero
        v=w(k,z)
        for j in range(k):
            v=plus(v,scale(times(S(j,z),coefficient(k-j,z-2*j)),-1))
        return v

    @lru_cache(None)
    def shifts(k,z):
        v=plus(coefficient(k,z),coefficient(k-1,z))
        for j in range(k):
            v=plus(v,scale(times(shifts(j,z),coefficient(k-j,1+z-2*j)),-1))
        return v

    count=0
    for z in (-2,-1,0,1,2):
        for k in range(order+1):
            v=plus(S(k,z+1),times(lower(z),S(k-1,z-1)))
            rhs=zero
            for j in range(k+1):
                rhs=plus(rhs,times(S(j,z),shifts(k-j,z-2*j)))
            assert v==rhs
            if k:
                assert w(k,z)==plus(w(k,z+1),
                    plus(times(lower(z),w(k-1,z-1)),scale(w(k-1,z),-1)))
            else:
                assert w(k,z)==one
            count+=1
    assert S(1,0)==zero and S(1,1)[1]!=0
    return count


if __name__=='__main__':
    count=sum(test(Q,t) for Q,t in ((F(2,3),F(3,5)),(F(3,4),F(5,7))))
    shifted=sum(shifted_test(Q,t,u) for Q,t,u in ((F(2,3),F(3,5),F(7,11)),(F(3,4),F(5,7),F(11,13))))
    print(json.dumps({"joint_evaluations":count,"shifted_orbit_intertwiner_checks":shifted,"highest_chamber_gap":8,
                      "elliptic_order":L,"degree_two_mixing_verified":True}))
