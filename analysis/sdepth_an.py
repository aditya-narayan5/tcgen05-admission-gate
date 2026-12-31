# Final-refill depth s test (data/sdepth_20261230). Usage: sdepth_an.py [DIR]
import collections,statistics as st,sys
import sys; from pathlib import Path; sys.path.insert(0, str(Path(__file__).parent))
from _paths import DATA, rows as read_rows
R=Path(sys.argv[1]) if len(sys.argv)>1 else DATA/'sdepth_20261230'
summ=list(read_rows(R/'sdepth_summary.csv'))
rows=collections.defaultdict(list)
for r in read_rows(R/'sdepth_ctas.csv.gz'):
    rows[(int(r['ncols']),int(r['bps']),int(r['work_us']),int(r['rep']))].append(r)
spans={(int(s['ncols']),int(s['bps']),int(s['work_us']),int(s['rep'])):float(s['span_us']) for s in summ}
# cadence check on first wave: median gap between successive t_pre per SM for first C CTAs, per die
print('key            s  fast(die0):count hist        slow(die1):count hist      span  | final-round req offsets (ns, med) fast / slow')
for key in sorted(rows):
    nc,b,w,rep=key; C=512//nc; s=(b-C-1)%C
    per=collections.defaultdict(list)
    for r in rows[key]: per[(int(r['die']),int(r['smid']))].append((int(r['t_pre_ns']),int(r['t_alloc_ns'])))
    h={0:collections.Counter(),1:collections.Counter()}
    for (d,sm),v in per.items(): h[d][len(v)]+=1
    line=f'{nc:3d}c bps{b:2d} W{w} r{rep} s={s}  {dict(sorted(h[0].items()))!s:28} {dict(sorted(h[1].items()))!s:28} {spans[key]:7.1f}'
    if w==50 and rep==0:
        # final round: wake = median alloc time of the last long waiters
        waits=[a for v in per.values() for p,a in v if a-p>w*500]
        last=max(waits); wake=st.median([a for a in waits if a>last-w*500])
        off={0:collections.defaultdict(list),1:collections.defaultdict(list)}
        for (d,sm),v in per.items():
            fr=sorted(p for p,a in v if p>wake-100)
            for i,p in enumerate(fr): off[d][i].append(p-wake)
        f=[int(st.median(x)) for i,x in sorted(off[0].items())]; sl=[int(st.median(x)) for i,x in sorted(off[1].items())]
        line+=f' | {f} / {sl}'
    print(line)
