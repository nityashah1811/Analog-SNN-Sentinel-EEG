# python tr2.py name fold threads '{"ch":"8","bands":[1,2],...}'
import sys,json,time,math
from pathlib import Path
from lib import *
import torch,torch.nn.functional as TF
sys.path.insert(0,R);import sentinel_snn as m
CH8=[0,1,2,3,4,8,13,14];CACHE=R+"cache_bands/";FSB,W=64,256
C0=dict(ch="8",bands=[1,2],hid=16,tau_o=.5,epochs=30,patience=8,batch=256,lr=5e-3,neg=5,pw=3.,aug=.15,drop=.03,rate=.02,seed=0)
@torch.jit.script
def sim(I,beta,off,thr,reset,noise,W2,bo,offo,rail:float,slope:float):
    v=torch.zeros_like(I[0]);o=torch.zeros(I.shape[1],1);outs=[];rate=torch.zeros(1)
    for t in range(I.shape[0]):
        v=beta*v+I[t]+off;v=v+(v.clamp(-rail,rail)-v).detach();x=v-thr+noise[t]
        g=x/(1.0+slope*x.abs());spk=g+((x>0).to(x.dtype)-g).detach();v=v-spk*reset
        o=bo*o+spk@W2+offo;o=o+(o.clamp(-rail,rail)-o).detach();outs.append(o);rate=rate+spk.mean()
    return torch.stack(outs).squeeze(-1),rate/I.shape[0]
class Net(torch.nn.Module):
    def __init__(s,ni,h,tau_o):
        super().__init__();s.w1=torch.nn.Parameter(torch.randn(ni,h)*.2);s.w2=torch.nn.Parameter(torch.randn(h,1)*.4);s.tau_o=tau_o
    def lv(s,w):
        q=w.clamp(-1,1)*15;return (q+(q.round()-q).detach())*m.LEVEL_V
    def chip(s):
        i,h=s.w1.shape;g=lambda e,*n:1+e*torch.randn(*n);E=m.ERR
        return dict(w1=g(E["weight"],i,h),w2=g(E["weight"],h,1),p1=g(E["pulse"],i,1)*g(.05,i,1),p2=g(E["pulse"],h,1),thr=g(E["threshold"],h),leak=g(E["leak"],h),lo=g(E["leak"],1),off=E["offset_v"]*torch.randn(h),oo=E["offset_v"]*torch.randn(1))
    def forward(s,x,c=None):
        x=x.float().transpose(0,1);h=s.w1.shape[1];one=torch.ones(1);n=c is not None
        c=c or dict(w1=one,w2=one,p1=one,p2=one,thr=one,leak=one,lo=one,off=0*one,oo=0*one)
        b=torch.exp(-1/(FSB*m.R_HID*m.CAP*c["leak"])).expand(h);bo=torch.exp(-1/(FSB*s.tau_o*c["lo"]))
        ns=m.ERR["comparator_v"]*torch.randn(x.shape[0],x.shape[1],h) if n else torch.zeros(x.shape[0],1,1)
        return sim(x@(s.lv(s.w1)*c["w1"]*c["p1"]),b,c["off"]*(1-b),m.V_TH*c["thr"],(m.V_TH*c["p2"]).reshape(-1).expand(h),ns,s.lv(s.w2)*c["w2"]*c["p2"],bo,c["oo"]*(1-bo),m.RAIL,5.)
class Dat:
    def __init__(s,pats,cols):
        s.M=Meta(pats);s.x=[np.load(CACHE+r["file"],mmap_mode="r") for r in s.M.recs];s.cols=cols
        s.off=np.r_[0,np.cumsum(np.bincount(s.M.rec))]
    def get(s,it):return torch.from_numpy(np.stack([s.x[r][t:t+W] for r,t in it])[:,:,s.cols])
    def epoch(s,rng,ratio,hard):
        pos=[];rec=s.M.recs
        for r,q in enumerate(rec):
            N=q["samples"]//4
            for b,e in q["seizures"]:
                lo,hi=max(0,b*64-128),min(N-W,e*64-128)
                if hi>lo:pos+=[(r,int(t)) for t in rng.integers(lo,hi,max(1,round((e-b)/4)))]
        p=np.array([q["samples"] for q in rec],float);p/=p.sum();neg=list(hard)
        while len(neg)<ratio*len(pos):
            r=int(rng.choice(len(p),p=p));t=int(rng.integers(0,rec[r]["samples"]//4-W+1))
            if not any(t+W>b*64 and t<e*64 for b,e in rec[r]["seizures"]):neg.append((r,t))
        it=[(q,1.) for q in pos]+[(q,0.) for q in neg];return [it[i] for i in rng.permutation(len(it))]
    @torch.no_grad()
    def score(s,net,light=False,chip=None):
        """peak output per 4 s window, one file at a time"""
        out=[]
        keep=[r for r,q in enumerate(s.M.recs) if not light or q["seizures"] or r%4==0];buf=[];n=0
        def fl():
            if buf:out.append(net(torch.from_numpy(np.concatenate(buf)),chip)[0].amax(0).numpy());buf.clear()
        for r in keep:
            k=s.off[r+1]-s.off[r];buf.append(np.asarray(s.x[r][:k*W])[:,s.cols].reshape(k,W,-1));n+=k
            if n>3000:fl();n=0
        fl();return np.concatenate(out).astype(float),np.isin(s.M.rec,keep)
class Sub:  # window table restricted to some windows
    def __init__(s,M,k):
        s.n=M.n;s.win=M.win;s.on=M.on
        for a in("rec","t","neg","sid"):setattr(s,a,getattr(M,a)[k])
        p=M.pat[k];s.new=np.r_[True,p[1:]!=p[:-1]]
def adapt(M,z,init=None):
    init=init or (float(np.median(z)),float(np.abs(z-np.median(z)).mean()));a,b=base(z,M.new,225,init[0],init[1],75.);return (z-a)/(b+.02),init
def vs(M,z):
    q,_=adapt(M,z);sn=[ev(M,q,thr(M,q,b))[0]/M.n for b in B[:4]]
    y=(M.sid>=0)[np.argsort(-q,kind="stable")];ap=(np.cumsum(y)/np.arange(1,len(y)+1))[y].mean();return np.mean(sn)+.1*ap,sn,ap
def main(name,k,cfg,test=True):
    a={**C0,**cfg};out=Path("runs")/name/f"f{k}";out.mkdir(parents=True,exist_ok=True)
    if (out/"res.json").exists():return
    ch=CH8 if a["ch"]=="8" else list(range(18));cols=[b*18+c for b in a["bands"] for c in ch]
    vp=F[(k+1)%5];tp=[p for i,f in enumerate(F) if i not in(k,(k+1)%5) for p in f]
    torch.manual_seed(100*a["seed"]+k);rng=np.random.default_rng(100*a["seed"]+k)
    T,V=Dat(tp,cols),Dat(vp,cols);net=Net(len(cols),a["hid"],a["tau_o"]);opt=torch.optim.Adam(net.parameters(),lr=a["lr"]);sc=torch.optim.lr_scheduler.CosineAnnealingLR(opt,a["epochs"],a["lr"]*.05)
    best=-1;wait=0;hard=[]
    for ep in range(a["epochs"]):
        t0=time.time();it=T.epoch(rng,a["neg"],hard);tot=0;nn=[]
        for i in range(0,len(it),a["batch"]):
            b=it[i:i+a["batch"]];y=torch.tensor([q[1] for q in b]);x=T.get([q[0] for q in b]).float()
            if a["aug"]:x=x*torch.exp(a["aug"]*torch.randn(len(b),1,x.shape[2]))
            if a["drop"]:x=x*(torch.rand(len(b),1,len(ch))>a["drop"]).float().repeat(1,1,len(a["bands"]))
            vo,rt=net(x,net.chip());pk=vo.topk(6,dim=0).values.mean(0)
            loss=TF.binary_cross_entropy_with_logits(3*(pk-m.V_TH),y,pos_weight=torch.tensor(a["pw"]))
            opt.zero_grad();(loss+a["rate"]*rt.sum()).backward();torch.nn.utils.clip_grad_norm_(net.parameters(),1.);opt.step()
            with torch.no_grad():net.w1.clamp_(-1,1);net.w2.clamp_(-1,1)
            tot+=loss.item()*len(b);nn+=[(p,q[0]) for p,q in zip(pk.tolist(),b) if q[1]==0]
        nn.sort(key=lambda n:-n[0]);hard=[q for _,q in nn[:len(nn)//5]];sc.step()
        z,kp=V.score(net,True);v,sn,ap=vs(Sub(V.M,kp),z)
        print(f"ep{ep+1} loss {tot/len(it):.3f} val {v:.3f} "+"/".join(f"{q:.2f}" for q in sn)+f" ap {ap:.2f} rate {rt.item():.3f} {time.time()-t0:.0f}s",flush=True)
        if v>best:best=v;wait=0;torch.save(net.state_dict(),out/"best.pt")
        else:
            wait+=1
            if wait>=a["patience"]:break
    net.load_state_dict(torch.load(out/"best.pt"));z,_=V.score(net);np.save(out/"val.npy",z.astype("f4"));q,init=adapt(V.M,z);nz=int((net.w1*15).round().ne(0).sum()+(net.w2*15).round().ne(0).sum())
    json.dump(dict(cfg=a,best=best,init=init,nz=nz,plain=[ev(V.M,z,thr(V.M,z,b))[0] for b in B],adapt=[ev(V.M,q,thr(V.M,q,b))[0] for b in B],n=V.M.n),open(out/"res.json","w"));print("VAL",open(out/"res.json").read(),flush=True)
if __name__=="__main__":
    torch.set_num_threads(int(sys.argv[3]));main(sys.argv[1],int(sys.argv[2]),json.loads(sys.argv[4]))
