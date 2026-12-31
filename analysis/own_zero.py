# Per-SM "own zero" tables for the 4,736-CTA run (blog §3, "Why Did the Split Disappear at 256 Columns?").
import collections,statistics as st
import sys; from pathlib import Path; sys.path.insert(0, str(Path(__file__).parent))
from _paths import DATA, PROBE_4736, rows, fast_sms_cliff_lab
fast=fast_sms_cliff_lab()
D=collections.defaultdict(list)
for r in rows(PROBE_4736):
    if r['variant']!='EARLY_RELINQUISH': continue
    D[(int(r['ncols']),int(r['rep']),int(r['smid']))].append((int(r['t_pre']),int(r['t_alloc']),int(r['t_rel']),int(r['t_del'] or r['t_exit'])))
for v in D.values(): v.sort()
K={32:17,64:25,128:29,256:31,512:31}
for n in (512,256,128):
  k=K[n]
  for rep in (0,1,2):
    for s in (2,0):
      v=D[(n,rep,s)]; z=v[k-1][1]
      arr=[(i+1,v[i][0]-z) for i in range(k,len(v))]
      extra=''
      if n==128 and s==0:
        p,a,rl,e=v[k]
        extra=f' | CTA30 wait {a-p}, alloc->rel {rl-a}, rel->arr31 {v[k+1][0]-rl}, CTA26 exit->alloc30 {a-v[25][3]}'
      print(n,'rep',rep,'SM',s,'fast' if s in fast else 'slow', 'zero=%.2fus'%(z/1e3), arr, extra)
# every refill even? count arrivals per SM before each of its waiters got memory
print('\nper-refill evenness (arrivals before waiter r gets memory, distinct values across 148 SMs)')
for n,C in ((32,16),(64,8),(128,4),(256,2),(512,1)):
  bad=0; tot=0
  for rep in (0,1,2):
    sms=[s for (nn,rr,s) in D if nn==n and rr==rep]
    r=0
    while True:
      w=C+1+r*C   # index (1-based) of r-th refill waiter
      if w>K[n]: break
      vals=set()
      for s in sms:
        v=D[(n,rep,s)]; z=v[w-1][1]
        vals.add(sum(1 for x in v if x[0]<z))
      tot+=1; bad+= (vals!={w})
      r+=1
  print(n,'cols: refills checked',tot,'uneven',bad)
