(* Exact check of the Laumon numerator with its position-constant denominator.
   input rows generated from the two Nekrasov products before specialization. *)
Get["shapes.wl"];
cl[v_]:=Factor[Together[v]];
ck[v_,tag_]:=If[cl[v]=!=0,Print["FAILED ",tag];Quit[3]];
(* u = log kappa. Extract [u^j] of each raw weight divided by c_m(kappa).
   Only three relative Taylor coefficients beyond the leading term are needed. *)
rawTerms[m_,k_,ac_]:=rawTerms[m,k,ac]=Table[Module[{n,h,z,d,d2,d3,l,f,u,v,M,C,rj,j},
 d=0;d2=0;d3=0;l=b^(-2k);f=0;
 Do[z=ac^w[[1]] q^w[[2]] x^w[[3]];h=w[[4]];n=w[[5]];
 If[z===1,
   If[h==0,Print["constant singularity"];Quit[4]];
   l*=((b-1)/h)^n;C=(1+b)/(2(b-1));d+=n h C;d2+=n h^2(1/12-C^2/2);d3+=n h^3(C^3/3-C/12); f-=n,
   u=b*z;v=z;l*=((1-u)/(1-v))^n;
   d+=n h(v/(1-v)-u/(1-u));
   d2+=n h^2(v/(1-v)^2-u/(1-u)^2)/2;
   d3+=n h^3(v(1+v)/(1-v)^3-u(1+u)/(1-u)^3)/6],
 {w,term}];
 If[f< -k,Print["FAILED pole bound"];Quit[3]];
 (* only form the derivatives relevant at the given degree *)
 rj[0]=1;rj[1]=d;rj[2]:=d2+d^2/2;rj[3]:=d3+d d2+d^3/6;
 Table[If[0<=j-f<=3,l*rj[j-f],0],{j,-k,3-k}]],{term,rows[m,k]}];
raw[m_,k_,ac_,j_]:=raw[m,k,ac,j]=If[j< -k || j>3-k,0,cl[Total[rawTerms[m,k,ac][[All,1+k+j]]]]];
(* position constant division. Only normalized coefficients of lower p
   degree known to be regular are used; check negative powers first. *)
gg[m_,0,ac_,j_]:=Boole[j==0];
gg[m_,k_,ac_,j_]:=gg[m,k,ac,j]=If[m===0,0,cl[raw[m,k,ac,j]-raw[0,k,ac,j]-Sum[raw[0,l,ac,v]gg[m,k-l,ac,j-v],{l,1,k-1},{v,-l,Min[j,3-l]}]]];
valid[m_,k_,ac_]:=valid[m,k,ac]=Module[{d},If[m=!=0,Do[ck[gg[m,d,ac,j],{"pole",m,d,j}],{d,k},{j,-d,-1}]];True];
rr[v_,ac_]:=(1-b/v)/(1-1/v)(1-b ac/v)/(1-ac/v)/b;
ff[m_,k_,ac_]:=Which[k<0,0,m<0,ff[-m,k+m,1/ac],k==0,Product[rr[q^j,ac],{j,m}],True,valid[m,k,ac];gg[m,k,ac,0]Product[rr[q^j,ac],{j,m}]];
aa[j_,v_]:=a(b/q)^j/v+(q/b)^j v;
hh[j_]:=j(j-1)/2;
js[k_]:=Select[Range[-2,3],hh[#]<=k&];
en[0]=1+a;
res[k_,m_]:=Sum[(-1)^j(aa[j,q^(m-j)]ff[m-j,k-hh[j],a]-Sum[en[l]ff[m-j,k-hh[j]-l,a],{l,0,If[m==0,k-1,k]}]),{j,js[k]}];
Do[en[k]=cl[res[k,0]];Print["energy ",k," clear"];Do[If[m!=0,ck[res[k,m],{"boundary",k,m}]],{m,-k,3}];Print["boundary ",k," clear"],{k,3}];
valid[All,3,a];Print["stable poles clear"];
Do[G[l]=gg[All,l,a,0];Print["g",l," formed"],{l,0,3}];
rel[j_]:=Which[j<0,Product[rr[x q^i,a],{i,1,-j}],j==0,1,True,1/Product[rr[x/q^i,a],{i,0,j-1}]];
Rterm[j_]:=rel[j] (aa[j,x/q^j]*(G[3-hh[j]]/.x->x/q^j)-Sum[en[l](G[3-hh[j]-l]/.x->x/q^j),{l,0,3-hh[j]}]);
ck[Sum[(-1)^j Rterm[j],{j,js[3]}],"stable cubic spectral identity"];
Print[If[TrueQ[isSample],"specialized three-instanton wave verified","generic three-instanton wave verified"]];Quit[];
