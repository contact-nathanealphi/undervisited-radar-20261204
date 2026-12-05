"""Undervisited Radar v4: compact distilled regime-blend breakout ranker.
Ranks undervisited Roblox games (<25k visits) by breakout likelihood
(100k in 30 days) from snapshot JSON (*.in -> *.out); a drift estimate
selects a 50- or 28-feature distilled GBM student blended with logistic
regression. Quantized weights: base85 blob in model.json. Stdlib only.
"""
import base64,json,os,struct
from math import *
from bisect import bisect_right as br
DG=[1.0,1.631,2.131,2.562,2.948,3.305,3.638,3.953,4.254,4.544]
def isn(v):return type(v) in(int,float) and isfinite(v)
def nz(v):return float(v) if isn(v) else 0.0
def cl(v,a,b):return a if v<a else b if v>b else v
def mn(v):return sum(v)/len(v) if v else 0.0
def md(v):
 o=sorted(v);m=len(o)//2
 return (float(o[m]) if len(o)%2 else (o[m-1]+o[m])/2.0) if o else 0.0
def sd(v):
 mu=mn(v);return sqrt(sum((x-mu)**2 for x in v)/len(v)) if v else 0.0
def ls(s):return [log(v+1.0) for v in s]
def _ln(s):
 ys=ls(s);xb=(len(s)-1)/2.0;yb=mn(ys)
 return sum((i-xb)*(y-yb) for i,y in enumerate(ys)),sum((i-xb)*(i-xb) for i in range(len(s))),ys,yb,xb
def sl(s):
 if len(s)<2:return 0.0
 num,den,_,_,_=_ln(s);return num/den if den else 0.0
def r2f(s):
 if len(s)<3:return 0.0
 num,den,ys,yb,xb=_ln(s)
 so=num/den if den else 0.0
 ic=yb-so*xb
 st=sum((y-yb)**2 for y in ys)
 if st<=1e-12:return 0.0
 return cl(1.0-sum((y-(ic+so*i))**2 for i,y in enumerate(ys))/st,-1.0,1.0)
def brc(g):
 raw=g.get("daily_visits")
 s=[max(0.0,nz(x)) for x in raw] if isinstance(raw,list) else []
 rd=g.get("days_since_release")
 days=int(rd) if isn(rd) and int(rd)>0 else len(s)
 if 1<=days<len(s):s=s[-days:]
 while len(s)>1 and s[0]==0.0:s=s[1:]
 n=len(s);vs=float(g["visits"])
 slp=sl(s);s7=sl(s[-7:]);s3=sl(s[-3:])
 lv=.65*mn(s[-3:])+.35*mn(s[-7:])
 mdv=md(s);pk=max(s) if s else 0.0;lt=s[-1] if s else 0.0
 pi=s.index(pk) if s else 0;pp=n-1-pi if s else 0
 spk=1.0 if mdv>0 and pk>2.2*mdv and lt<.55*pk else 0.0
 ups=sum(1 for i in range(1,n) if s[i]>s[i-1])/(n-1) if n>=2 else 0.0
 df=[log(s[i]+1.0)-log(s[i-1]+1.0) for i in range(1,n)]
 vol=sd(df) or 1.0 if len(df)>1 else 0.0
 rr=mn(s[-3:])/(mn(s[-7:-3])+1.0) if n>=7 else 1.0
 fr=nz(g.get("favorites"))/vs if vs>0 else 0.0
 se=nz(g.get("avg_session_min"))
 ppk=sl(s[pi:])
 nb=[s[k] for k in range(max(0,pi-2),min(n,pi+3)) if k!=pi]
 prm=log((pk+1.0)/(md(nb)+1.0)) if nb else 0.0
 dcr=log((mn(s[-3:])+1.0)/(pk+1.0))/max(pp,1) if pk>0 else 0.0
 l5=log((mn(s[-5:])+1.0)/(mn(s[-10:-5])+1.0)) if n>=10 else 0.0
 ys=ls(s)
 ts=md([(ys[j]-ys[i])/(j-i) for i in range(n) for j in range(i+1,n)])
 return [g["id"],vs,days,n,slp,s7,s3,lv,mdv,md(s[-3:]),pk,lt,pp,spk,ups,vol,rr,fr,se,r2f(s),ts,ppk,prm,dcr,l5,min(df[-6:]) if df else 0.0,sum(s[-3:])/(sum(s)+1.0),sum(1 for v in s if v==0.0)/max(n,1)]
def pg(data):
 if isinstance(data,dict):
  gs=data.get("games")
  if not isinstance(gs,list):gs=[]
 elif isinstance(data,list):gs=data
 else:gs=[]
 recs,seen=[],set()
 for g in gs:
  if not isinstance(g,dict):continue
  gid=g.get("id")
  if not isinstance(gid,str) or gid=="" or gid in seen or not isn(g.get("visits")):continue
  seen.add(gid);recs.append(brc(g))
 return recs
def pj(l,g,d):
 c,t=l,0.0
 for _ in range(30):c*=exp(g);t+=c;g*=d
 return t
def bf(el,drift):
 n=len(el)
 ss=sorted(r[4] for r in el);sll=sorted(r[7] for r in el);s7l=sorted(r[5] for r in el)
 prep=[]
 for r in el:
  lv,st=r[7],r[30]
  need=max(100000-r[1],1)
  slc=cl(r[4],-.1,.3);s7c=cl(r[5],-.1,.3);s3c=cl(r[6],-.15,.4)
  dc_=cl(.9+.045*st,.8,.985)
  mg=log((pj(lv,slc+.5*drift,dc_)+1.0)/need)
  mg7=log((pj(lv,s7c+.5*drift,dc_)+1.0)/need)
  prep.append((r,need,lv/(need/30.0),slc,s7c,s3c,mg,mg7,log((lv*30.0+1.0)/need)))
 sm7=sorted(p[7] for p in prep);sst=sorted(p[0][30] for p in prep)
 feats=[]
 for r,need,nr,slc,s7c,s3c,mg,mg7,mf in prep:
  st,fz,sz=r[30],r[28],r[29]
  dy,pk=r[2],r[10]
  yg=1.0 if dy<14 else 0.0
  base=[log(nr+.01),slc,slc-drift,s7c,st,r[13],r[14],mg,log(r[7]+1.0),min(60,dy)/60.0,drift,s7c-slc,s3c,log(r[16]+.05),r[15],fz,sz,mg7,mf,br(ss,r[4])/n,br(sll,r[7])/n,br(s7l,r[5])/n,r[11]/pk if pk>0 else 0.0,r[12]/14.0,yg,log(min(dy,365)+1.0),slc*st,mg*st]
  gr=log(max(need,1)/max(r[7]*30.0,1))/15.0
  tsv=cl(slc*sqrt(max(r[3],1))/max(r[15],.02),-5.,5.)
  extra=[tsv,r[19],cl(r[21],-.3,.3),r[22],cl(r[23],-1.,1.),r[24],s3c-s7c,s7c-gr,br(sm7,mg7)/n,br(sst,st)/n,slc*fz,slc*sz,drift*mg,drift*s7c,yg*s7c,log(r[9]+1.0),cl(r[25],-1.,1.),r[26],r[27],log((r[11]+1.0)/(r[8]+1.0)),cl(r[20],-.1,.3),cl(r[20]-drift,-.2,.3)]
  feats.append([0.0 if isnan(v) else (1e6 if v>0 else -1e6) if isinf(v) else float(v) for v in base+extra])
 return feats
def dc(sub,nf):
 if not isinstance(sub,dict):return None
 b,nt,dp,bs,lr,mode=sub.get("b"),sub.get("nt"),sub.get("depth"),sub.get("base"),sub.get("lr"),sub.get("mode","i16")
 if not isinstance(b,str) or type(nt) is not int or not 1<=nt<=100000 or type(dp) is not int or not 1<=dp<=8 or not isn(bs) or not isn(lr) or mode not in("i16","i8"):return None
 lo=hi=None
 if mode=="i8":
  fr=sub.get("fr")
  if not isinstance(fr,list) or len(fr)!=2:return None
  lo,hi=fr
  if not isinstance(lo,list) or not isinstance(hi,list) or len(lo)!=nf or len(hi)!=nf or not all(isn(v) for v in lo+hi):return None
 it=(1<<dp)-1;lv=1<<dp
 tb=3*it+2*lv if mode=="i16" else 2*it+lv
 lc=3*nf+1
 try:raw=base64.b85decode(b.encode("ascii"))
 except Exception:return None
 if len(raw)!=nt*tb+2*lc:return None
 up=struct.unpack_from
 trees,off=[],0
 for _ in range(nt):
  ft=list(raw[off:off+it]);off+=it
  if any(f>=nf for f in ft):return None
  if mode=="i16":
   th=[q/1024.0 for q in up("<%dh"%it,raw,off)];off+=2*it
   lf=[q/4096.0 for q in up("<%dh"%lv,raw,off)];off+=2*lv
  else:
   tq=raw[off:off+it];off+=it
   th=[lo[j]+(q/255.0)*(hi[j]-lo[j]) for j,q in zip(ft,tq)]
   lf=[q/32.0 for q in up("<%db"%lv,raw,off)];off+=lv
  trees.append((ft,th,lf))
 v=up("<%dh"%lc,raw,off)
 return (float(bs),float(lr),it,trees,[q/4096.0 for q in v[:nf+1]],[q/2048.0 for q in v[nf+1:2*nf+1]],[max(q,1)/2048.0 for q in v[2*nf+1:]])
def tv(t,it,x):
 ft,th,lf=t;i=0
 while i<it:i=2*i+1 if x[ft[i]]<=th[i] else 2*i+2
 return lf[i-it]
def sg(z):return 1.0/(1.0+exp(-z)) if z>=0 else exp(z)/(1.0+exp(z))
def mc(sub,feats,bg,bl):
 n=len(feats)
 if n==0:return [],[]
 bs,lr,it,trees,lw,mu,sdv=sub
 raw=[bs+lr*sum(tv(t,it,x) for t in trees) for x in feats]
 sr,sp=[0.0]*n,[0]*n
 for pos,idx in enumerate(sorted(range(n),key=lambda i:(-raw[i],i))):sr[idx]=1.0-pos/n;sp[idx]=pos
 pr=[]
 for x in feats:
  z=lw[0]
  for j in range(len(x)):z+=lw[j+1]*(x[j]-mu[j])/sdv[j]
  pr.append(sg(cl(z,-30.0,30.0)))
 lrk=[0.0]*n
 for pos,idx in enumerate(sorted(range(n),key=lambda i:(-pr[i],i))):lrk[idx]=1.0-pos/n
 cb=[bg*sr[i]+bl*lrk[i] for i in range(n)]
 return cb,sorted(range(n),key=lambda i:(-cb[i],sp[i]))
def ch(cb,drift):
 ex=12 if drift>.02 else 7 if drift>.002 else 5 if drift>-.005 else 3
 gn,bl_,bv=0.0,0,0.0
 for i in range(min(10,len(cb))):
  gn+=cb[i]/log2(i+2)
  v=gn/DG[max(i+1,min(ex,10))-1]
  if v>bv:bv,bl_=v,i+1
 return bl_
def cr(data,model):
 if not model:return []
 recs=pg(data)
 if not recs:return []
 big=[r[4] for r in recs if r[1]>=25000]
 drift=md(big) if big else 0.0
 if drift<model["zero_gate"]:return []
 fv=[r[17] for r in recs];sv=[r[18] for r in recs]
 fm,sm=mn(fv),mn(sv);fd,sdv=sd(fv) or 1.0,sd(sv) or 1.0
 for r in recs:
  fz=(r[17]-fm)/fd;sz=(r[18]-sm)/sdv;r+=[fz,sz,.5*(fz+sz)]
 el=[r for r in recs if r[1]<25000]
 if not el:return []
 feats=bf(el,drift)
 if drift>model["regime_threshold"]:sub,vecs=model.get("v3"),feats
 else:sub,vecs=model.get("v2"),[v[:28] for v in feats]
 if not sub:return []
 cb,order=mc(sub,vecs,model["blend_gbm"],model["blend_log"])
 best=ch([cb[i] for i in order],drift)
 return [el[i][0] for i in order[:best]]
def lm():
 here=os.path.dirname(os.path.abspath(__file__))
 for path in (os.path.join(here,"model.json"),"model.json"):
  try:
   with open(path,encoding="utf-8-sig") as h:raw=json.load(h)
  except Exception:continue
  if not isinstance(raw,dict):continue
  m={}
  for k in ("blend_gbm","blend_log","regime_threshold","zero_gate"):
   if not isn(raw.get(k)):return None
   m[k]=float(raw[k])
  m["v3"]=dc(raw.get("v3"),50);m["v2"]=dc(raw.get("v2"),28)
  return m
 return None
def main():
 in_dir=os.environ.get("MAKEFUN_INPUT_DIR") or "/input"
 out_dir=os.environ.get("MAKEFUN_OUTPUT_DIR") or "/output"
 try:os.makedirs(out_dir,exist_ok=True)
 except Exception:return
 model=lm()
 try:names=sorted(n for n in os.listdir(in_dir) if n.endswith(".in"))
 except Exception:return
 for name in names:
  try:
   with open(os.path.join(in_dir,name),encoding="utf-8-sig") as h:data=json.load(h)
   ranked=cr(data,model)
  except Exception:ranked=[]
  try:
   with open(os.path.join(out_dir,name[:-3]+".out"),"w",encoding="utf-8") as h:h.write(json.dumps({"ranked":ranked})+"\n")
  except Exception:continue
if __name__=="__main__":
 main()
