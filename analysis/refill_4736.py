# Final-refill checks for the 4,736-CTA run (blog §3, "Accounting for the last few admissions").
import collections,statistics as st
import sys; from pathlib import Path; sys.path.insert(0, str(Path(__file__).parent))
from _paths import DATA, PROBE_4736, rows as read_rows, fast_sms_cliff_lab
rows=list(read_rows(PROBE_4736))
# fast/slow from DORMANT_RELINQUISH arrival intervals, rep 0
per=collections.defaultdict(list)
for r in rows:
    if r['variant']=='DORMANT_RELINQUISH' and r['rep']=='0': per[int(r['smid'])].append(int(r['t_pre']))
iv={s:st.median([b-a for a,b in zip(sorted(v)[:8],sorted(v)[1:9])]) for s,v in per.items()}
fast={s for s,x in iv.items() if x<480}
print('fast SMs',len(fast),'slow',148-len(fast),' SM2 fast?',2 in fast,' SM0 fast?',0 in fast)
K={32:17,64:25,128:29,256:31,512:31}
for nc in (32,64,128,256,512):
  C=512//nc
  for rep in ('0','1','2'):
    sm=collections.defaultdict(list)
    for r in rows:
        if r['variant']=='EARLY_RELINQUISH' and r['ncols']==str(nc) and r['rep']==rep:
            sm[int(r['smid'])].append((int(r['t_pre']),int(r['t_alloc'])))
    k=K[nc]; ok=0; bad=[]; wakes={'f':[],'s':[]}; final={'f':collections.Counter(),'s':collections.Counter()}
    offs={'f':collections.defaultdict(list),'s':collections.defaultdict(list)}
    for s,v in sm.items():
        v.sort(); g='f' if s in fast else 's'
        final[g][len(v)]+=1
        pre_k,alloc_k=v[k-1]
        waited = alloc_k-pre_k > 500_000
        # population check: entries with arrival before own waiter got memory == k, and waiter waited
        n_before=sum(1 for p,a in v if p<alloc_k)
        if waited and n_before==k: ok+=1
        else: bad.append((s,n_before,waited))
        wakes[g].append(alloc_k)
        for i,(p,a) in enumerate(v[k:]): offs[g][i+1].append(p-alloc_k)
    line=f"{nc:3d}c rep{rep} k={k}: SMs with exactly {k} arrivals before own waiter got memory (waiter waited>0.5ms): {ok}/148"
    if bad: line+=f" bad={bad[:4]}"
    print(line)
    print(f"      final counts fast {dict(final['f'])} slow {dict(final['s'])};  newly admitted fast {sorted(set(n-k for n in final['f'].elements()))} slow {sorted(set(n-k for n in final['s'].elements()))}")
    if rep=='0':
        for g in ('f','s'):
            o=offs[g]
            print(f"      {'fast' if g=='f' else 'slow'} arrivals after OWN waiter got memory (ns, median [min..max]):",
                  [f"{int(st.median(o[i]))} [{min(o[i])}..{max(o[i])}] n={len(o[i])}" for i in sorted(o)][:6])
        wf,ws=wakes['f'],wakes['s']
        print(f"      waiter-gets-memory time (global timer, ns): fast med {st.median(wf)} range {max(wf)-min(wf)}; slow med {st.median(ws)} range {max(ws)-min(ws)}")
