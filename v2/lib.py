import json,numpy as np
from numba import njit
R="C:/Users/nitya/Downloads/Analog-SNN-Sentinel-EEG/"
F=json.load(open(R+"runs_10min/folds.json"));IDX=json.load(open(R+"cache_10min/index.json"))
B=[.01,.02,.05,.1,.2]
class Meta:
    """window table for a patient list, same order as Data.grid()"""
    def __init__(s,pats,win=4):
        s.recs=[r for r in IDX if r["patient"] in pats and r["samples"]>=1024];s.win=win
        rec=[];t=[];neg=[];sid=[];s.dur=[];s.on=[];n=0;s.new=[]
        last=None
        for ri,r in enumerate(s.recs):
            k=r["samples"]//256//win if win!=4 else (r["samples"]-1024)//1024+1
            a=np.arange(k)*win;g=np.ones(k,bool);q=np.full(k,-1)
            for b,e in r["seizures"]:
                o=(a+win>b)&(a<e);g&=~o;q[o]=n;s.on.append(b);n+=1
            rec.append(np.full(k,ri));t.append(a);neg.append(g);sid.append(q);nw=np.zeros(k,bool);nw[0]=r["patient"]!=last;last=r["patient"];s.new.append(nw)
        s.rec,s.t,s.neg,s.sid,s.new=map(np.concatenate,(rec,t,neg,sid,s.new));s.n=n;s.on=np.array(s.on);s.start=np.r_[True,s.rec[1:]!=s.rec[:-1]]
        s.pat=np.array([r["patient"] for r in s.recs])[s.rec]
def peak(M,z):
    p=np.full(M.n,-1e9);o=M.sid>=0;np.maximum.at(p,M.sid[o],z[o]);return p
def thr(M,z,b):return np.quantile(z[M.neg],1-b,method="higher")
def ev(M,z,v):
    p=peak(M,z);f=z>v;d=[]
    o=np.where((M.sid>=0)&f)[0]
    if len(o):
        u,i=np.unique(M.sid[o],return_index=True);d=(M.t[o[i]]+M.win-M.on[u]).tolist()
    return int((p>v).sum()),M.n,float(f[M.neg].mean()),d
@njit
def ema(x,start,a):
    y=np.empty_like(x);v=x[0]
    for i in range(len(x)):
        v=x[i] if start[i] else a*v+(1-a)*x[i]
        y[i]=v
    return y
@njit
def base(x,new,tau,m0,s0,warm):
    # causal running mean and mean abs deviation, carried over a patient's files, starts from training averages
    m=np.empty_like(x);d=np.empty_like(x);a=m0;b=s0;n=warm
    for i in range(len(x)):
        if new[i]:a=m0;b=s0;n=warm
        m[i]=a;d[i]=b
        n=min(n+1,tau);g=1.0/n
        b+=g*(abs(x[i]-a)-b);a+=g*(x[i]-a)
    return m,d
