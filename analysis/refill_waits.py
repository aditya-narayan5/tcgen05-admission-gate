# Allocator wait (t_alloc - t_pre) of each final-refill CTA on SM 2 and SM 0, all reps, 4,736-CTA run.
import collections
import sys; from pathlib import Path; sys.path.insert(0, str(Path(__file__).parent))
from _paths import DATA, PROBE_4736, rows, fast_sms_cliff_lab
D=collections.defaultdict(list)
for r in rows(PROBE_4736):
    if r['variant']=='EARLY_RELINQUISH' and int(r['smid']) in (0,2):
        D[(int(r['ncols']),int(r['rep']),int(r['smid']))].append((int(r['t_pre']),int(r['t_alloc']),int(r['t_rel']),int(r['t_del'] or r['t_exit'])))
K={128:29,256:31,512:31}
for n in (512,256,128):
  for rep in (0,1,2):
    for s in (2,0):
      v=sorted(D[(n,rep,s)])
      print(n,rep,'SM',s,[(i+1,a-p if a-p<10**5 else 'ms', rl-a) for i,(p,a,rl,e) in enumerate(v) if i>=K[n]-1])
