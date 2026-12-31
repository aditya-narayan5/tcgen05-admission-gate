# Sleep-vs-spin hold comparison (data/hold_20261230). Usage: hold_an.py [DIR]
import collections,statistics as st,sys
import sys; from pathlib import Path; sys.path.insert(0, str(Path(__file__).parent))
from _paths import DATA, rows as read_rows
R=Path(sys.argv[1]) if len(sys.argv)>1 else DATA/'hold_20261230'
summ={ (s['variant'],int(s['bps']),int(s['work_us']),int(s['rep'])):s for s in read_rows(R/"hold_summary.csv")}
rows=collections.defaultdict(list)
for r in read_rows(R/'hold_ctas.csv.gz'):
    rows[(r['variant'],int(r['bps']),int(r['work_us']),int(r['rep']))].append(r)
def wake_and_offsets(rs,w):
    per=collections.defaultdict(list)
    for r in rs: per[(int(r['die']),int(r['smid']))].append((int(r['t_pre_ns']),int(r['t_alloc_ns'])))
    waits=sorted(a for v in per.values() for p,a in v if a-p>w*500)
    cl=[[waits[0]]]
    for a in waits[1:]:
        (cl[-1].append(a) if a-cl[-1][-1]<w*300 else cl.append([a]))
    # final refill = last cluster holding >=140 waiters (full round), skip a trailing stolen-waiter cluster
    full=[c for c in cl if len(c)>=140]
    wake=st.median(full[-1])
    off={0:collections.defaultdict(list),1:collections.defaultdict(list)}
    for (d,sm),v in per.items():
        fr=sorted(p for p,a in v if wake-100<p<wake+w*500)
        for i,p in enumerate(fr): off[d][i].append(p-wake)
    h={0:collections.Counter(),1:collections.Counter()}
    for (d,sm),v in per.items(): h[d][len(v)]+=1
    return h,[int(st.median(x)) for i,x in sorted(off[0].items())],[int(st.median(x)) for i,x in sorted(off[1].items())]
for key in sorted(rows, key=lambda k:(k[0].split('_')[1],k[1],k[2],k[0],k[3])):
    v,b,w,rep=key; s=summ[key]
    h,f,sl=wake_and_offsets(rows[key],w)
    thieves=sum(n for c,n in h[0].items() if c>b)
    line=f"{v:10} bps{b:2d} s={s['s']:>2} W{w:4d} r{rep} span {float(s['span_us']):8.1f}  fast-thieves {thieves:2d}/70  fast {dict(sorted(h[0].items()))!s:20} slow {dict(sorted(h[1].items()))!s:20}"
    if rep==0: line+=f" | fast {f[:5]} slow {sl[:4]}"
    print(line)
