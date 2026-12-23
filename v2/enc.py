# band-energy encoder: causal bandpass -> rectify -> divide by patient's 10 min mean -> integrate and fire. One spike line per channel-band.
import sys,json,numpy as np
from pathlib import Path
from numba import njit
from scipy.signal import butter,sosfilt
R="C:/Users/nitya/Downloads/Analog-SNN-Sentinel-EEG/";sys.path.insert(0,R);import sentinel_snn as m
D=Path("C:/Users/nitya/Downloads/chbmit-1.0.0");OUT=Path(R+"cache_bands")
EDF={p.stem:p for p in D.rglob("*.edf")}
BANDS=[(1,4),(8,13),(25,50)];SOS=[butter(2,b,"band",fs=256,output="sos") for b in BANDS]
GAIN,TAU,FLOOR,CAP=.5/4,600*256,.3,8   # 0.5 spikes per 15.6 ms step at the patient's average level, at most 8 per step
@njit
def enc(y,m,n):
    C,T=y.shape;K=T//4;o=np.zeros((K,C),np.uint8)
    for c in range(C):
        a=0.;mu=m[c];k=n[c]
        for i in range(K):
            s=0
            for j in range(4):
                r=abs(y[c,i*4+j]);k=min(k+1,TAU)
                e=r if (k<30*256 or r<4*mu) else 4*mu      # clamp so a seizure can't drag the average up quickly
                mu+=(e-mu)/k
                a+=GAIN*r/max(mu,FLOOR)
            s=int(a)
            if s>CAP:s=CAP;a=0.
            else:a-=s
            o[i,c]=s
        m[c]=mu;n[c]=k
    return o
def pat(rs):
    mu=np.zeros(54);n=np.zeros(54)
    for r in rs:
        x=m.read_edf(EDF[Path(r["file"]).stem]).astype("f8")
        y=np.concatenate([sosfilt(s,x-x[:,:1],axis=1) for s in SOS]);np.save(OUT/r["file"],enc(y,mu,n))
    return rs[0]["patient"],mu.reshape(3,18).mean(1).round(2)
if __name__=="__main__":
    from multiprocessing import Pool
    OUT.mkdir(exist_ok=True);I=json.load(open(R+"cache_10min/index.json"));P={}
    for r in I:P.setdefault(r["patient"],[]).append(r)
    with Pool(8) as p:
        for q in p.imap_unordered(pat,sorted(P.values(),key=lambda v:-sum(r["samples"] for r in v))):print(*q,flush=True)
    assert len(list(OUT.glob("*.npy")))==len(I);print("done")
