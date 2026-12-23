import sys
from tr2 import *
k=int(sys.argv[1]);torch.set_num_threads(3)
def rd(n):return json.load(open(f"runs/{n}/f{k}/res.json"))
main_=max(("c8b3s","c8b3s_s1"),key=lambda n:rd(n)["best"])
V=Meta(F[(k+1)%5]);res={}
def full(M,z,v):
    c,n,fw,d=ev(M,z,v);return dict(caught=c,n=n,fw=fw,neg=int(M.neg.sum()),delays=d)
for tag,n in(("main",main_),("light","c8b3s_h8")):
    a=rd(n)["cfg"];cols=[b*18+c for b in a["bands"] for c in CH8];T=Dat(F[k],cols);net=Net(len(cols),a["hid"],a["tau_o"]);net.load_state_dict(torch.load(f"runs/{n}/f{k}/best.pt"))
    zv=np.load(f"runs/{n}/f{k}/val.npy").astype(float);qv,init=adapt(V,zv)
    z,_=T.score(net);np.save(f"runs/{n}/f{k}/test.npy",z.astype("f4"));q,_=adapt(T.M,z,init);r=dict(name=n,nz=rd(n)["nz"])
    vr={b:thr(V,qv,b) for b in B};r["adapt"]={b:full(T.M,q,vr[b]) for b in B};r["plain"]={b:full(T.M,z,thr(V,zv,b)) for b in B};r["chips"]=[]
    torch.manual_seed(1000+k)
    for i in range(5):
        c,_=T.score(net,chip=net.chip());c,_=adapt(T.M,c,init);r["chips"].append({b:full(T.M,c,vr[b]) for b in B})
    res[tag]=r
for tag in("f8","c18"):   # old models: fixed Vref, and with the same self-adjusting Vref
    T=Meta(F[k]);zv=np.load(f"s_{tag}_{k}_val.npz")["s"].astype(float);z=np.load(f"s_{tag}_{k}_test.npz")["s"].astype(float);qv,init=adapt(V,zv);q,_=adapt(T,z,init)
    res[tag]=dict(plain={b:full(T,z,thr(V,zv,b)) for b in B},adapt={b:full(T,q,thr(V,qv,b)) for b in B})
json.dump(res,open(f"test_{k}.json","w"));print(k,"ok",main_)
