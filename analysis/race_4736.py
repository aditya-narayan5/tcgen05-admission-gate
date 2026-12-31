# First-wave admission cadence and final-round entries by die, 4,736-CTA run.
import collections,statistics as st
import sys; from pathlib import Path; sys.path.insert(0, str(Path(__file__).parent))
from _paths import DATA, PROBE_4736, rows, fast_sms_cliff_lab
D=collections.defaultdict(lambda: collections.defaultdict(list))
for r in rows(PROBE_4736):
    if r['rep']!='0': continue
    D[(r['exp'],r['variant'],int(r['ncols']))][int(r['smid'])].append(tuple(int(r[k] or -1) for k in ('t_pre','t_alloc','t_exit')))
dr=D[('E','DORMANT_RELINQUISH',0)]
def iv(v): t=sorted(x[0] for x in v)[:12]; return st.median(b-a for a,b in zip(t,t[1:]))
fast={s for s,v in dr.items() if iv(v)<480}
print('SM0 fast?',0 in fast,' SM2 fast?',2 in fast)
for key in [('A','EARLY_RELINQUISH',32),('F','EARLY_RELINQUISH',64),('A','EARLY_RELINQUISH',128),('F','EARLY_RELINQUISH',256),('F','EARLY_RELINQUISH',512)]:
    d=D[key]; C=512//key[2]
    # first-wave admission cadence (entry-to-entry within the first C+1 CTAs)
    cad={g:st.median(st.median(b-a for a,b in zip(sorted(x[0] for x in d[s])[:C+1],sorted(x[0] for x in d[s])[1:C+1])) for s in d if (s in fast)==(g=='fast')) for g in ('fast','slow')} if C>=2 else {}
    print(f"\n== ncols={key[2]} C={C} first-wave entry interval: {cad}")
    # final round: CTAs with t_pre after last round boundary
    last_start=max(max(x[0] for x in v) for v in d.values())
    rb=(last_start//1_000_000)*1_000_000
    for g in ('fast','slow'):
        wake=[];entries=collections.defaultdict(list)
        for s in d:
            if (s in fast)!=(g=='fast'): continue
            v=sorted(d[s]); fr=[x for x in v if x[0]>=rb]
            # waiter = CTA that entered before rb but allocated after rb
            w=[x for x in v if x[0]<rb and x[1]>=rb]
            if w: wake.append(w[0][1])
            for j,x in enumerate(fr): entries[j].append(x[0])
        print(f"  {g}: waiter alloc (us) med {st.median(wake)/1e3:.3f}  | final-round entries: "+"  ".join(f"#{j+1}: med {st.median(t)/1e3:.3f} (n={len(t)})" for j,t in sorted(entries.items())))
    for sm in (2,0):
        v=sorted(d[sm]); print(f"  SM{sm} ({'fast' if sm in fast else 'slow'}) n={len(v)} last 4 CTAs (t_pre,t_alloc) us:",[(round(a/1e3,2),round(b/1e3,2)) for a,b,c in v[-4:]])
