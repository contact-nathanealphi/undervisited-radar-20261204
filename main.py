# Undervisited Radar
import json,math,struct,base64,lzma,os
from bisect import bisect_right as BR
L=math.log;E=math.exp;SQ=math.sqrt;U=struct.unpack_from
def ok(v):return type(v)in(int,float)and math.isfinite(v)
def nz(v):return float(v)if ok(v)else 0.
def cl(v,a,b):return a if v<a else b if v>b else v
def mn(v):return sum(v)/len(v)if v else 0.
def md(v):
 if not v:return 0.
 o=sorted(v);m=len(o)//2
 return float(o[m])if len(o)%2 else(o[m-1]+o[m])/2
def sd(v):
 if not v:return 0.
 u=mn(v);return SQ(sum((x-u)**2 for x in v)/len(v))
def sr(s):
 y=[L(v+1)for v in s];x=(len(s)-1)/2;u=mn(y)
 n=sum((i-x)*(t-u)for i,t in enumerate(y));d=sum((i-x)**2 for i in range(len(s)))
 o=n/d if d else 0.;t=sum((v-u)**2 for v in y)
 return o,(cl(1-sum((v-(u-o*x+o*i))**2 for i,v in enumerate(y))/t,-1,1)if t>1e-12 and len(s)>2 else 0.)
def rec(g):
 raw=g.get("daily_visits");s=[max(0.,nz(x))for x in raw]if isinstance(raw,list)else[]
 rd=g.get("days_since_release");dy=int(rd)if ok(rd)and int(rd)>0 else len(s)
 if 1<=dy<len(s):s=s[-dy:]
 while len(s)>1 and s[0]==0.:s=s[1:]
 n=len(s);vs=float(g["visits"]);a,r2v=sr(s);a7=sr(s[-7:])[0];a3=sr(s[-3:])[0]
 lv=.65*mn(s[-3:])+.35*mn(s[-7:]);mv=md(s);pk=max(s or[0.]);lt=(s or[0.])[-1]
 pi=s.index(pk)if s else 0;pp=n-1-pi if s else 0
 df=[L(s[i]+1)-L(s[i-1]+1)for i in range(1,n)]
 nb=s[max(0,pi-2):pi]+s[pi+1:pi+3]
 return[g["id"],vs,dy,n,a,a7,a3,lv,mv,md(s[-3:]),pk,lt,pp,
  1. if mv>0 and pk>2.2*mv and lt<.55*pk else 0.,
  sum(s[i]>s[i-1]for i in range(1,n))/(n-1)if n>1 else 0.,
  (sd(df)or 1.)if len(df)>1 else 0.,mn(s[-3:])/(mn(s[-7:-3])+1)if n>=7 else 1.,
  nz(g.get("favorites"))/vs if vs>0 else 0.,nz(g.get("avg_session_min")),r2v,
  sr(s[pi:])[0],L((pk+1)/(md(nb)+1))if nb else 0.,
  L((mn(s[-3:])+1)/(pk+1))/max(pp,1)if pk>0 else 0.,
  L((mn(s[-5:])+1)/(mn(s[-10:-5])+1))if n>=10 else 0.,
  min(df[-6:])if df else 0.,sum(s[-3:])/(sum(s)+1),s.count(0.)/max(n,1),s]
def games(d):
 gs=d.get("games")if isinstance(d,dict)else d if isinstance(d,list)else[]
 out=[];seen=set()
 for g in gs if isinstance(gs,list)else[]:
  i=g.get("id")if isinstance(g,dict)else None
  if isinstance(i,str)and i and i not in seen and ok(g.get("visits")):seen.add(i);out.append(rec(g))
 return out
def pj(lv,g,dc):
 c=lv;t=0.
 for _ in range(30):c*=E(g);t+=c;g*=dc
 return t
def feats(rs):
 dr=md([r[4]for r in rs if r[1]>=25000])
 fv=[r[17]for r in rs];sv=[r[18]for r in rs]
 fm=mn(fv);sm=mn(sv);fd=sd(fv)or 1.;szd=sd(sv)or 1.
 for r in rs:
  fz=(r[17]-fm)/fd;sz=(r[18]-sm)/szd;r[27:27]=[fz,sz,.5*(fz+sz)]
 el=[r for r in rs if r[1]<25000];n=len(el)
 if not n:return dr,el,[]
 ss=sorted(r[4]for r in el);sll=sorted(r[7]for r in el);s7l=sorted(r[5]for r in el)
 pp=[]
 for r in el:
  lv=r[7];st=r[29];nd=max(100000-r[1],1)
  a,a7,a3=cl(r[4],-.1,.3),cl(r[5],-.1,.3),cl(r[6],-.15,.4);dc=cl(.9+.045*st,.8,.985)
  mg=L((pj(lv,a+.5*dr,dc)+1)/nd);m7=L((pj(lv,a7+.5*dr,dc)+1)/nd)
  pp.append((r,nd,lv/(nd/30),a,a7,a3,mg,m7,L((lv*30+1)/nd),dc))
 sm7=sorted(p[7]for p in pp);sst=sorted(p[0][29]for p in pp)
 out=[]
 for r,nd,nr,a,a7,a3,mg,m7,mf,dc in pp:
  fz,sz,st=r[27],r[28],r[29];dy,ns=r[2],r[3];lv,mv,m3,pk,lt,ppa=r[7:13]
  sp,up,vo,rr=r[13:17];r2v,slp,shp,dcp,gr5,mndf,z3,zf=r[19:27];s=r[30]
  yg=1. if dy<14 else 0.;gr=L(max(nd,1)/max(lv*30,1))/15;sh=ns/(ns+6);rc=cl(r2v,-1,1)
  out.append([0. if math.isnan(v)else(1e6 if v>0 else-1e6)if math.isinf(v)else float(v)for v in
   [L(nr+.01),a,a-dr,a7,st,sp,up,mg,L(lv+1),min(60,dy)/60,dr,a7-a,a3,L(rr+.05),vo,fz,sz,m7,mf,
    BR(ss,r[4])/n,BR(sll,lv)/n,BR(s7l,r[5])/n,lt/pk if pk>0 else 0.,ppa/14,yg,L(min(dy,365)+1),a*st,mg*st,
    cl(a*SQ(max(ns,1))/max(vo,.02),-5,5),r2v,cl(slp,-.3,.3),shp,cl(dcp,-1,1),gr5,a3-a7,a7-gr,
    BR(sm7,m7)/n,BR(sst,st)/n,a*fz,a*sz,dr*mg,dr*a7,yg*a7,L(m3+1),cl(mndf,-1,1),z3,zf,
    L((lt+1)/(mv+1)),
    a*sh,L((pj(lv,a*sh+.5*dr,dc)+1)/nd),
    L((pj(lv,min(a7,a3)+.5*dr,dc)+1)/nd),rc*up,min(fz,sz),st*sh,
    yg*min(fz,sz),st if ns<=3 else 0.,1. if ns<=2 else 0.,
    L((min(s[-3:])+1)/(lv+1))if s else 0.,a3*(ns/(ns+3)),mg*rc]])
 return dr,el,out
def B(R,o):
 v=int.from_bytes(R[o:],'big');t=8*(len(R)-o);p=[0]
 def g(n):p[0]+=n;return v>>(t-p[0])&((1<<n)-1)
 return g,p
def dec(R):
 nf=R[0];o=1;fi=list(R[o:o+nf]);o+=nf
 lo=list(U("<%de"%nf,R,o));o+=2*nf
 hi=list(U("<%de"%nf,R,o));o+=2*nf
 nr=R[o];nc=R[o+1];o+=2;fb=max(1,(nf-1).bit_length());E=[]
 for _ in range(nr+nc):
  nt,dp,tb,lb,bs,lr,ls=U("<HBBBfff",R,o);o+=17
  g,p=B(R,o);ct=[0,0]
  def pa(d):
   if g(1)==0 or d==dp:ct[0]+=1;return 0
   ct[1]+=1;return(pa(d+1),pa(d+1))
  S=[pa(0)for _ in range(nt)];nl,nsp=ct;o+=(p[0]+7)//8
  g,p=B(R,o);F=[g(fb)for _ in range(nsp)];o+=(p[0]+7)//8
  cn=[0]*nf
  for q in F:cn[q]+=1
  g,p=B(R,o);tg=[[g(tb)for _ in range(cn[q])]for q in range(nf)];o+=(p[0]+7)//8
  g,p=B(R,o);L2=[g(lb)-(1<<(lb-1))for _ in range(nl)];o+=(p[0]+7)//8
  it2=[iter(t)for t in tg];SP=[(q,next(it2[q]))for q in F]
  tm=(1<<tb)-1;si=iter(SP);li=iter(L2)
  def bd(nd):
   if nd==0:return next(li)/ls
   q,w=next(si);return(fi[q],lo[q]+w/tm*(hi[q]-lo[q]),bd(nd[0]),bd(nd[1]))
  E.append((bs,lr,[bd(s)for s in S]))
 o+=1
 return(fi,E,nr,U("<3f",R,o))
def eraw(e,X):
 bs,lr,T=e;o=[]
 for x in X:
  s=bs
  for t in T:
   while type(t)is tuple:t=t[2]if x[t[0]]<=t[1]else t[3]
   s+=lr*t
  o.append(s)
 return o
def rp(v):
 n=len(v);r=[0.]*n
 for pos,i in enumerate(sorted(range(n),key=lambda i:(-v[i],i))):r[i]=1-pos/n
 return r
def pred(d,M):
 rs=games(d)
 if not rs:return[]
 dr,el,X=feats(rs)
 if dr<-.017 or not X:return[]
 fi,EN,nr,w=M;n=len(X)
 rr=rp([sum(v)/nr for v in zip(*[eraw(e,X)for e in EN[:nr]])])
 cp=[0.]*n
 for e in EN[nr:]:
  rw=eraw(e,X)
  for i,v in enumerate(rw):cp[i]+=1/(1+E(-cl(v,-30,30)))/len(EN[nr:])
 cr=rp(cp)if len(EN)>nr else[0.]*n
 cb=[w[0]*rr[i]+w[1]*cr[i]for i in range(n)]
 od=sorted(range(n),key=lambda i:(-cb[i],i))
 ex=12 if dr>.02 else 7 if dr>.002 else 5 if dr>-.005 else 3
 gn=0.;bl=0;bv=0.
 for i in range(min(10,n)):
  gn+=cb[od[i]]/math.log2(i+2);v=gn/sum(1/math.log2(j+2)for j in range(max(i+1,min(ex,10))))
  if v>bv:bv,bl=v,i+1
 return[el[i][0]for i in od[:bl]]
def main():
 J=os.path.join
 with open(J(os.path.dirname(os.path.abspath(__file__)),"model.json"))as f:M=dec(lzma.decompress(base64.b85decode(json.load(f)["b"].encode())))
 inp=os.environ.get("MAKEFUN_INPUT_DIR","/input");out=os.environ.get("MAKEFUN_OUTPUT_DIR","/output")
 os.makedirs(out,exist_ok=True)
 for name in sorted(os.listdir(inp)):
  if name.endswith(".in"):
   with open(J(inp,name),encoding="utf-8-sig")as f:d=json.load(f)
   with open(J(out,name[:-3]+".out"),"w")as f:f.write(json.dumps({"ranked":pred(d,M)}))
if __name__=="__main__":main()
