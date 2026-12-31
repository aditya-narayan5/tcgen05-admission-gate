# Builds data/hero_toggles_20261228/hero_toggles.csv (the three relinquish placements of §1) from the two probe CSVs.
# Usage: make_hero_toggles_csv.py [DIR]
import csv,sys,collections,statistics as st
import sys; from pathlib import Path; sys.path.insert(0, str(Path(__file__).parent))
from _paths import DATA, PROBE_4736, rows, fast_sms_cliff_lab
d=sys.argv[1] if len(sys.argv)>1 else str(DATA/'hero_toggles_20261228')
src={'beginning':('probe_grid768W2000.csv','A','EARLY_RELINQUISH'),
     'halfway':  ('probe_grid768W1000.csv','C','SPLIT_SLEEP'),
     'end':      ('probe_grid768W2000.csv','A','LATE_RELINQUISH')}
rows={}
for tog,(fn,exp,var) in src.items():
    rows[tog]=[r for r in csv.DictReader(open(f'{d}/{fn}')) if r['exp']==exp and r['variant']==var and r['ncols']=='32']
I=lambda r,c:int(r[c]) if r[c] else None
# per-SM gap: next CTA t_pre - previous CTA t_rel, same SM & rep
gaps=collections.defaultdict(lambda:collections.defaultdict(list)); prev_of={}
for tog,L in rows.items():
    by=collections.defaultdict(list)
    for r in L: by[(r['rep'],int(r['smid']))].append(r)
    for (rep,sm),S in by.items():
        S.sort(key=lambda r:(I(r,'t_pre'),int(r['block'])))
        for i,r in enumerate(S):
            r['order_on_sm']=i
            if i: 
                g=I(r,'t_pre')-I(S[i-1],'t_rel'); r['gap_prev_rel_ns']=g; r['prev_block']=S[i-1]['block']
                gaps[tog][sm].append(g)
# die class from the halfway (SPLIT_SLEEP) gaps: split SMs at midpoint of per-SM medians
med={sm:st.median(v) for sm,v in gaps['halfway'].items()}
thr=(min(med.values())+max(med.values()))/2
die={sm:('fast' if m<thr else 'slow') for sm,m in med.items()}
print('die split threshold',thr,collections.Counter(die.values()))
for tog in src:
    for cls in ('fast','slow'):
        v=[g for sm,G in gaps[tog].items() if die[sm]==cls for g in G]
        print(f'{tog:9s} {cls}: n={len(v)} median={st.median(v)} p5={sorted(v)[len(v)//20]} p95={sorted(v)[len(v)*19//20]} hist={sorted(collections.Counter(v).items())}')
    L=rows[tog]; span=[max(I(r,'t_exit') for r in L if r['rep']==k) for k in '012']
    print(f'   span ns per rep {span}; lifetime(exit-pre) median {st.median(I(r,"t_exit")-I(r,"t_pre") for r in L)}; max CTAs/SM',
          max(r['order_on_sm'] for r in L)+1)
out=open(f'{d}/hero_toggles.csv','w',newline='')
cols=['toggle','variant','hold_us','rep','block','smid','die_class','order_on_sm','t_pre','t_alloc','t_rel','t_del','t_exit','prev_block','gap_prev_rel_ns']
w=csv.writer(out); w.writerow(cols)
for tog in src:
    for r in sorted(rows[tog],key=lambda r:(r['rep'],int(r['smid']),r['order_on_sm'])):
        w.writerow([tog,r['variant'],r['hold_us'],r['rep'],r['block'],r['smid'],die[int(r['smid'])],r['order_on_sm'],
                    r['t_pre'],r['t_alloc'],r['t_rel'],r['t_del'],r['t_exit'],r.get('prev_block',''),r.get('gap_prev_rel_ns','')])
out.close()
