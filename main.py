import json,os,lzma
from base64 import b85decode as B
from bisect import bisect_right as R
from struct import unpack_from as U
from math import log as L,exp as E,sqrt as Q,log2 as G
rg=range;so=sorted;mn=lambda v:sum(v)/len(v)if v else 0.
cl=lambda v,a,b:min(b,max(a,v))
def md(v):
 o=so(v);m=len(o)//2
 return(o[m]if len(o)%2 else(o[m-1]+o[m])/2)if o else 0.
def sd(v):
 if not v:return 0.
 u=mn(v);return Q(sum((x-u)**2 for x in v)/len(v))
def sr(y):
 n=len(y);x=(n-1)/2;u=mn(y);s=sum((i-x)*(t-u)for i,t in enumerate(y));d=n*(n*n-1)/12;t=sum((v-u)**2 for v in y)
 return(s/d if d else 0.),(cl(s*s/(d*t),-1,1)if d*t>1e-12 and n>2 else 0.)
def pj(lv,g,dc):
 c=lv;t=0.
 for _ in rg(30):c*=E(g);t+=c;g*=dc
 return t
def feats(d):
 rs=[]
 for g in d["games"]:
  i=g["id"];e=g.get;s=[float(x)for x in e("daily_visits")];dy=e("days_since_release")
  if 1<=dy<len(s):s=s[-dy:]
  while len(s)>1 and s[0]==0.:s=s[1:]
  n=len(s);vs=float(g["visits"]);y=[L(v+1)for v in s];a,r2v=sr(y);a7=sr(y[-7:])[0];a3=sr(y[-3:])[0]
  ss3=sum(s[-3:]);m3s=ss3/max(min(n,3),1);lv=.65*m3s+.35*mn(s[-7:]);pk=max(s or[0.])
  pi=s.index(pk)if s else 0;pp=n-1-pi if s else 0
  df=[y[i]-y[i-1]for i in rg(1,n)];nb=s[max(0,pi-2):pi]+s[pi+1:pi+3]
  tsv=md([(y[j]-y[i])/(j-i)for i in rg(n)for j in rg(i+1,n)])if n>1 else 0.
  rs.append((i,vs,dy,n,a,a7,a3,lv,sum(s[i]>s[i-1]for i in rg(1,n))/(n-1)if n>1 else 0.,(sd(df)or 1.)if len(df)>1 else 0.,e("favorites")/vs if vs>0 else 0.,e("avg_session_min"),r2v,tsv,sr(y[pi:])[0],L((pk+1)/(md(nb)+1))if nb else 0.,L((m3s+1)/(pk+1))/max(pp,1)if pk>0 else 0.,ss3/(sum(s)+1),s))
 if not rs:return 0.,[],[]
 dr=md([r[4]for r in rs if r[1]>=25000]);fv=[r[10]for r in rs];sv=[r[11]for r in rs];fm=mn(fv);sm=mn(sv);fd=sd(fv)or 1.;szd=sd(sv)or 1.
 rs=[r+(x,y,.5*(x+y))for r in rs for x,y in[((r[10]-fm)/fd,(r[11]-sm)/szd)]]
 el=[r for r in rs if r[1]<25000];n=len(el)
 if not n:return dr,el,[]
 sll=so(r[7]for r in el);s7l=so(r[5]for r in el);pp=[]
 for r in el:
  lv=r[7];nd=max(100000-r[1],1);a,a7,a3=cl(r[4],-.1,.3),cl(r[5],-.1,.3),cl(r[6],-.15,.4);dc=cl(.9+.045*r[21],.8,.985)
  P=lambda g,lv=lv,dc=dc,nd=nd:L((pj(lv,g,dc)+1)/nd)
  pp.append((r,nd,lv/(nd/30),a,a7,a3,P(a+.5*dr),P(a7+.5*dr),L((lv*30+1)/nd),P))
 sm7=so(p[7]for p in pp);sst=so(p[0][21]for p in pp);out=[]
 for r,nd,nr,a,a7,a3,mg,m7,mf,P in pp:
  fz,sz,st=r[19:22];dy,ns,lv=r[2],r[3],r[7];up,vo=r[8],r[9];r2v,tsv,slp,shp,dcp,z3=r[12:18];s=r[18]
  yg=dy<14;rc=cl(r2v,-1,1);tc=cl(tsv,-.1,.3)
  out.append([L(nr+.01),a,a-dr,st,mg,min(60,dy)/60,vo,mf,R(sll,lv)/n,R(s7l,r[5])/n,L(min(dy,365)+1),cl(a*Q(ns if ns>1 else 1)/max(vo,.02),-5,5),r2v,cl(slp,-.3,.3),shp,cl(dcp,-1,1),R(sm7,m7)/n,R(sst,st)/n,a*fz,dr*mg,dr*a7,yg*a7,z3,cl(tsv-dr,-.2,.3),P(a*ns/(ns+6)+.5*dr),P(tc+.5*dr),P(min(a7,a3)+.5*dr),rc*up,rc*up*tc,yg*min(fz,sz),st if ns<=3 else 0.,L((min(s[-3:])+1)/(lv+1))if s else 0.,mg*rc])
 return dr,el,out
def dec(R_):
 nf=R_[0];lo,hi=[list(U("<%de"%nf,R_,1+2*nf*i))for i in(0,1)];o=1+4*nf
 nt,tb,lb=U("<HBB",R_,o);o+=4;fb=(nf-1).bit_length();tm=(1<<tb)-1;hf=1<<(lb-1)
 nb=(nt*(15*(fb+tb)+16*lb)+7)//8;v=int.from_bytes(R_[o:o+nb],"big");o+=nb;t=8*nb;p=[0]
 def g(n):p[0]+=n;return v>>(t-p[0])&((1<<n)-1)
 T=[]
 for _ in rg(nt):
  ft=[g(fb)for _ in rg(15)];th=[lo[q]+g(tb)/tm*(hi[q]-lo[q])for q in ft];T.append((ft,th,[g(lb)-hf for _ in rg(16)]))
 return T,list(U("<%de"%(nf+1),R_,o))
def rp(v):
 r=[0.]*len(v)
 for p,i in enumerate(so(rg(len(v)),key=lambda i:-v[i])):r[i]=len(v)-p
 return r
def pred(d,M):
 dr,el,X=feats(d)
 if dr<-.017 or not X:return[]
 T,lg=M;rr=[]
 for x in X:
  s=0
  for ft,th,lf in T:
   i=0
   while i<15:i=2*i+1 if x[ft[i]]<=th[i]else 2*i+2
   s+=lf[i-15]
  rr.append(s)
 n=len(X);cb=[a+b for a,b in zip(rp(rr),rp([lg[0]+sum(a*b for a,b in zip(lg[1:],x))for x in X]))]
 od=so(rg(n),key=lambda i:(-cb[i],i));ex=min(12 if dr>.02 else 7 if dr>.002 else 5 if dr>-.005 else 3,10);gn=0.;bl=0;bv=0.
 for i in rg(min(10,n)):
  gn+=cb[od[i]]/G(i+2);v=gn/sum(1/G(j+2)for j in rg(max(i+1,ex)))
  if v>bv:bv,bl=v,i+1
 return[el[i][0]for i in od[:bl]]
def main():
 D=os.path.dirname(os.path.abspath(__file__))+"/";M=dec(lzma.decompress(B(json.load(open(D+"m"))["b"].encode())))
 I=os.environ.get("MAKEFUN_INPUT_DIR","/input");O=os.environ.get("MAKEFUN_OUTPUT_DIR","/output");os.makedirs(O,exist_ok=True)
 for nm in so(os.listdir(I)):
  if nm[-3:]==".in":json.dump(pred(json.load(open(I+"/"+nm,encoding="utf-8-sig")),M),open(O+"/"+nm[:-3]+".out","w"))
if __name__=="__main__":main()
