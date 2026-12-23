import json,numpy as np
r=[json.load(open(f"test_{k}.json")) for k in range(5)]
def l(n,g):
    o=[]
    for b in("0.01","0.02","0.05","0.1","0.2"):
        m=[g(x)[b] for x in r];c=sum(x["caught"] for x in m);N=sum(x["neg"] for x in m);fw=sum(x["fw"]*x["neg"] for x in m)/N;d=[y for x in m for y in x["delays"]];o.append(f"{c}/{sum(x['n'] for x in m)} {100*fw:.1f}% {np.median(d):.0f}s")
    print(f"{n:18}"," | ".join(o))
for t in("f8","c18","light","main"):
    for w in("plain","adapt"):l(t+" "+w,lambda x:x[t][w])
for t in("light","main"):
    for i in range(5):l(f"{t} chip{i}",lambda x:x[t]["chips"][i])
print([x["main"]["name"] for x in r])
for b in("0.01","0.05","0.2"):print(b,"per fold main",[(x["main"]["adapt"][b]["caught"],x["main"]["adapt"][b]["n"],round(100*x["main"]["adapt"][b]["fw"],1)) for x in r],"old",[(x["f8"]["plain"][b]["caught"],round(100*x["f8"]["plain"][b]["fw"],1)) for x in r])
