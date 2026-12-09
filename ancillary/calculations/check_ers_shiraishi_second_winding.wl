Get["shapes.wl"];
cl[v_]:=Factor[Together[v]];  ck[v_]:=If[cl[v]=!=0, Print["FAILED rational identity"];Quit[3]];
(* beta=b; x=Q^m. Each term has a pole of order at most two in log kappa. *)
raw[m_,k_,K_]:=raw[m,k,K]=Module[{list,term,f,l,d,dd,z,n,j,hh,dm,mass,den,tt},
 list=Table[f=0;l=b^(-2k);d=0;dd=0;
  Do[{z,j,hh,n}= {K^tt[[1]] q^tt[[2]] x^tt[[3]],tt[[2]],tt[[4]],tt[[5]]};
  If[z===1,
    l*=((b-1)/hh)^n; dm=(1+b)/(2(b-1));d+=n hh dm;dd+=n hh^2(1/12-dm^2/2);f-=n,
    mass=1-b z;den=1-z;l*=(mass/den)^n;
    d+=n hh(z/den-b z/mass);
    dd+=n hh^2(z/den^2-b z/mass^2)/2];,
   {tt,term}];
  If[f< -k,Print["FAILED pole bound"];Quit[3]];
  Table[If[0<=j-f<=2,l*{1,d,dd+d^2/2}[[1+j-f]],0],{j,-2,1}],
  {term,rows[m,k]}];
 cl /@ Total[list]];
rawv[m_,k_,a_,d_]:=raw[m,k,a][[d+3]];
diff[m_,k_,aa_,d_]:=rawv[m,k,aa,d]-rawv[0,k,aa,d];
gg[m_,0,aa_]:=1;
gg[m_,1,aa_]:=gg[m,1,aa]=(ck[diff[m,1,aa,-1]];cl[diff[m,1,aa,0]]);
gg[m_,2,aa_]:=gg[m,2,aa]=(ck[diff[m,2,aa,-2]];ck[diff[m,2,aa,-1]-rawv[0,1,aa,-1]gg[m,1,aa]]; cl[diff[m,2,aa,0]-rawv[0,1,aa,-1]diff[m,1,aa,1]-rawv[0,1,aa,0]gg[m,1,aa]]);
rr[v_,aa_]:=(1-b/v)/(1-1/v)(1-b aa/v)/(1-aa/v)/b;
aa[j_,v_]:=a(q/b)^j/v+(q/b)^(-j)v-a-1;
ff[m_,k_,ac_]:=Which[k<0,0, m<0,ff[-m,k+m,1/ac],True,gg[m,k,ac] Product[rr[q^j,ac],{j,m}]];
Do[Do[v=q^m;der=aa[0,v]ff[m,k,a]-aa[-1,v/q]ff[m-1,k,a]+aa[-2,v/q^2]ff[m-2,k-1,a]-aa[1,q*v]ff[m+1,k-1,a] - Sum[en[j](ff[m,k-j,a]-ff[m-1,k-j,a]+ff[m-2,k-1-j,a]-ff[m+1,k-1-j,a]),{j,1,If[m==0,k-1,k]}];
 If[m==0,en[k]=cl[der],ck[der]];Print[k," ",m," clear"],{m,Prepend[DeleteCases[Range[-k,3],0],0]}],{k,2}];
g1=gg[All,1,a];g2=gg[All,2,a];Print["tail formed"];
ck[aa[0,x](g2-(g2/.x->x/q))+aa[-2,x/q^2](g1/.x->x/q^2)/(rr[x,a]rr[x/q,a])-aa[1,q x]rr[q x,a](g1/.x->q*x)-en[1](g1-(g1/.x->x/q)/rr[x,a]+1/(rr[x,a]rr[x/q,a])-rr[q x,a])-en[2](1-1/rr[x,a])];
Print["generic two-instanton wave verified"];Quit[];
