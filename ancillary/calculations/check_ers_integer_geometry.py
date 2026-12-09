"""Test finite-rotation integer-coupling identities from the raw fixed-point sum.
Use SymPy rational functions to check Laurent polynomiality in the entire position exponent,
its PBW involution, and the stronger proposed reflection for each fixed bulk partition pair.
No sampling in the position variable is used.
"""
from itertools import product
from math import prod
from sympy import QQ
from sympy.polys.fields import field
from check_ers_shiraishi_second_winding import shapes, table
from check_ers_wilson_full_line import colors
from check_ers_shiraishi_wave import factors
import sympy as sp
from collections import defaultdict
from functools import lru_cache
@lru_cache(None)
def get(k,a,c,r,q):
 K,X=field('x',QQ);q,a,c=map(K,[q,a,c]);b=q**-r;h=lambda v:(1-b*v)/(1-v)
 C=X**r*prod((1-q**-j/X)*(1-a*q**-j/X/c)/(1-q**-j)/(1-a*q**-j/c) for j in range(1,r+1))
 def rowfactor(row,x):
  return b**(-2*k)*prod(h(a**i*q**j*x**s*c**d)**n for i,j,s,d,n in row)
 cs,bnd=defaultdict(int), defaultdict(dict)
 for (l,u),row in zip(shapes(None,k),table(None,k)):
  g=tuple(v for _,v in l[1::2]),tuple(v for _,v in u[::2]);cs[g]+=C*rowfactor(row,X) 
 for g,v in cs.items():
  scaled=v*X**r
  assert scaled.denom.degree()==0 and scaled.numer.degree()<=2*r,(r,k,g)
 cs={g:{i:sp.expand(v.as_expr()*v.field.symbols[0]**r).coeff(v.field.symbols[0],i+r) for i in range(-r,r+1)} for g,v in cs.items()}
 # The PBW involution of the sum of all strings is x -> a/(kappa*t*x).
 v=a.as_expr()/(c.as_expr()*q.as_expr()**(r+1))
 for i in range(1,r+1):
  assert sum(d[-i] for d in cs.values())==v**i*sum(d[i] for d in cs.values())
 for m in range(-k,k):
  for l,u in colors(2,m+2*k):
   if sum(l[1::2])+sum(u[::2])!=k:continue
   g=l[1::2],u[::2];w=b**(-m-2*k)
   for i,j in product(range(2),repeat=2):
    for v,d in factors((l,u)[i],(l,u)[j],j-i,2,q):
     w*=h(v*c**d*a**(i-j))
   bnd[g][m]=bnd[g].get(m,0)+w.as_expr()
 return bnd,cs
def wave(k,a,c,r,q,y):
 b,cs=get(k,a,c,r,q)
 return {g:sum(w*(q**j*y)**k/(1-q**j*y) for j,w in v.items())+sum(w*y**m for m,w in b[g].items()) for g,v in cs.items()}
if __name__=="__main__":
 q,a,c=map(sp.Rational,(2,7,11))
 y=sp.Symbol("y")
 for r in (1,2):
  # At p=0 inversion of the one-row rational function fixes the scalar.
  x=q**(-r-1)
  scalar= -x**r*prod((1-q**(-j)/x)*(1-a*q**(-j)/(c*x))/
                     ((1-q**(-j))*(1-a*q**(-j)/c)) for j in range(1,r+1))
  for k in range(5):
   left=wave(k,a,c,r,q,1/y)
   right=wave(k,c*c/a,c,r,q,y)
   for g,v in left.items():
    assert sp.cancel(v-scalar*y**(r+1)*right[g[::-1]])==0,(r,k,g)
   print(f'r={r} k={k}: all {len(left)} conditional rational functions satisfy reflection',flush=True)
