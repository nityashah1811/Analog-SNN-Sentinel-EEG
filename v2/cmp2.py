import json,glob,numpy as np,os
for n in sorted(os.listdir("runs")):
    r=[json.load(open(f)) for f in sorted(glob.glob(f"runs/{n}/f*/res.json"))]
    if r:print(f"{n:8} folds {len(r)} n {sum(x['n'] for x in r)} best {np.mean([x['best'] for x in r]):.3f} plain {np.sum([x['plain'] for x in r],0)} adapt {np.sum([x['adapt'] for x in r],0)} nz {[x['nz'] for x in r]}")
