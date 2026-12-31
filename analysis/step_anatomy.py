# Anatomy of the first final-refill step at 128 cols (4,736-CTA run + data/hold_20261230).
import collections,statistics as st
import sys; from pathlib import Path; sys.path.insert(0, str(Path(__file__).parent))
from _paths import DATA, PROBE_4736, rows, fast_sms_cliff_lab
def load_hold():
    out=collections.defaultdict(list)
    for r in rows(DATA/'hold_20261230'/'hold_ctas.csv.gz'):
        if r['variant'] in ('SPIN_128','NSLEEP_128') and r['bps']=='32' and r['rep']=='0':
            out[(r['variant']+' W'+r['work_us'])].append((int(r['smid']),int(r['die']),int(r['t_pre_ns']),int(r['t_alloc_ns']),int(r['t_rel_ns']),int(r['t_exit_ns'])))
    return out, {0:'fast',1:'slow'}
def load_4736():
    fast=fast_sms_cliff_lab()
    out=collections.defaultdict(list)
    for r in rows(PROBE_4736):
        if r['variant']=='EARLY_RELINQUISH' and r['ncols']=='128' and r['rep']=='0':
            s=int(r['smid'])
            out['4736-run NSLEEP W1000'].append((s,0 if s in fast else 1,int(r['t_pre']),int(r['t_alloc']),int(r['t_rel']),int(r['t_del'] or r['t_exit'])))
    return out,{0:'fast',1:'slow'}
k,C=29,4
for data,lab in (load_4736(),load_hold()):
  for cfg,rows in sorted(data.items()):
    per=collections.defaultdict(list)
    for s,d,p,a,rl,e in rows: per[(d,s)].append((p,a,rl,e))
    print('==',cfg)
    for d in (0,1):
        A=collections.defaultdict(list)
        for (dd,s),v in per.items():
            if dd!=d: continue
            v.sort(); wake=v[k-1][1]
            p1,a1,r1,e1=v[k]                     # CTA k+1 (30)
            A['arrive30'].append(p1-wake); A['wait30 (alloc-arrive)'].append(a1-p1)
            # which earlier CTA's release enabled CTA 30's alloc: latest exit <= a1
            rel=[(e,i+1) for i,(p,a,rl,e) in enumerate(v[:k]) if e<=a1]
            e_last,idx=max(rel); A['enabler idx'].append(idx); A['alloc30 - enabler exit'].append(a1-e_last)
            if len(v)>k+1:
                p2=v[k+1][0]; A['arrive31'].append(p2-wake); A['step30->31'].append(p2-p1); A['relinq30 -> arrive31'].append(p2-r1)
            # spacing of the previous round's 1st/2nd holder allocs (CTAs k-C+1, k-C+2 = 26,27? ) and exits
            A['prev-round holder exit gap (26-25)'].append(v[k-C][3]-v[k-C-1][3])
        print('  ',lab[d], {key:(int(st.median(x)), min(x), max(x)) for key,x in A.items()})
