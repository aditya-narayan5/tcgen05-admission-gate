# Spread of the final-refill waiter's memory timestamp across the 148 SMs, per rep, 4,736-CTA run.
import collections
import sys; from pathlib import Path; sys.path.insert(0, str(Path(__file__).parent))
from _paths import DATA, PROBE_4736, rows, fast_sms_cliff_lab
fast=fast_sms_cliff_lab()
D=collections.defaultdict(list)
for r in rows(PROBE_4736):
    if r['variant']=='EARLY_RELINQUISH': D[(int(r['ncols']),int(r['rep']),int(r['smid']))].append((int(r['t_pre']),int(r['t_alloc'])))
K={32:17,64:25,128:29,256:31,512:31}
for n in (32,64,128,256,512):
  for rep in (0,1,2):
    z={0:[],1:[]}
    for (nn,rr,s),v in D.items():
      if nn==n and rr==rep: v.sort(); z[0 if s in fast else 1].append(v[K[n]-1][1])
    allz=z[0]+z[1]; m=min(allz)
    c=collections.Counter((x-m) for x in allz)
    print(n,'rep',rep,'fast',sorted(set(x-m for x in z[0])),'slow',sorted(set(x-m for x in z[1])))
