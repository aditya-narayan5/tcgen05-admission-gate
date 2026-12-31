# Final-round admissions by die in the cliff_lab perf-cliff traces. Usage: sround_cliff_lab.py [cliff_ctas.csv.gz]
import sys,collections,statistics as st
import sys; from pathlib import Path; sys.path.insert(0, str(Path(__file__).parent))
from _paths import DATA, rows as read_rows
rows=collections.defaultdict(list)
for r in read_rows(sys.argv[1] if len(sys.argv)>1 else DATA/'cliff_lab_20261213'/'cliff_ctas.csv.gz'):
    if r['variant']!='EARLY_32': continue
    rows[(int(r['bps']),int(r['work_us']))].append(r)
for (b,w),rs in sorted(rows.items()):
    if w==5: continue
    per=collections.defaultdict(list)
    for r in rs: per[(int(r['die']),int(r['smid']))].append((int(r['t_pre_ns']),int(r['t_alloc_ns'])))
    cnt={0:collections.Counter(),1:collections.Counter()}
    for (d,s),v in per.items(): cnt[d][len(v)]+=1
    # final round: entries with t_pre > last-round start (waiter alloc of previous round)
    off={0:[],1:[]}
    # global final round start: median of max t_alloc among long waiters per SM
    wait_allocs=[a for v in per.values() for p,a in v if a-p>w*500]
    t_fr=max(wait_allocs) if wait_allocs else None
    for (d,s),v in per.items():
        fr=sorted(p for p,a in v if t_fr and p>=t_fr-w*500)
    print(b,w,'slow die0',dict(cnt[0]),'fast die1',dict(cnt[1]))
    # final-round entries per SM: t_pre after last waiter's wake
    steps={0:collections.defaultdict(list),1:collections.defaultdict(list)}
    ws=sorted(wait_allocs)
    if not ws: continue
    last_wake=st.median([a for v in per.values() for p,a in v if a-p>w*500 and a>ws[-1]-w*500])
    for (d,s),v in per.items():
        fr=sorted(p for p,a in v if p>last_wake-200)
        for i,p in enumerate(fr): steps[d][i].append(p-last_wake)
    for d in (1,0):
        print('  ', 'fast' if d else 'slow', [ (i,int(st.median(x)),len(x)) for i,x in sorted(steps[d].items())])
