# Compare the fast-SM sets of every dataset with per-SM data (blog §3, "Why These Particular SMs?").
import csv,gzip,collections,statistics as st
import sys; from pathlib import Path; sys.path.insert(0, str(Path(__file__).parent))
from _paths import DATA, PROBE_4736
B=str(DATA)+'/'
def cad_fast(path, sel, smc='smid', tc='t_pre', opener=open, k=8):
    per=collections.defaultdict(list)
    for r in csv.DictReader(opener(path,'rt') if opener is gzip.open else open(path)):
        if sel(r): per[int(r[smc])].append(int(r[tc]))
    med={}
    for s,v in per.items():
        v=sorted(v)[:k]; d=[b-a for a,b in zip(v,v[1:])]
        med[s]=st.median(d) if d else None
    vals=sorted(x for x in med.values() if x)
    # split at largest gap
    gaps=[(b-a,(a+b)/2) for a,b in zip(vals,vals[1:])]; thr=max(gaps)[1]
    return frozenset(s for s,x in med.items() if x and x<thr), thr, len(med)
sets={}
sets['Oct probe768 (580.95, us-east)']=cad_fast(B+'probe_grid768W1000.csv', lambda r:r['exp']=='A' and r['variant']=='RELINQUISH_ONLY' and r['rep']=='0' if False else (r['variant']=='EARLY_RELINQUISH' and r['ncols']=='32' and r['rep']=='0' and r['exp']=='A'))
sets['Dec 8 perf_cliff']=cad_fast(B+'perf_cliff_ctas_14_15_16.csv', lambda r:r['variant']=='DORMANT_RELINQUISH' and r['blocks_per_sm']=='16' and r['work_us']=='50')
sets['Dec13 part2 cadence (GPU A)']=(frozenset(int(r['smid']) for r in csv.DictReader(open(B+'part2/cadence_procs_gpuA_70_78.csv')) if r['proc_id']=='0' and r['fast']=='1'),None,148)
sets['Dec13 part2 cadence (GPU B)']=(frozenset(int(r['smid']) for r in csv.DictReader(open(B+'part2/cadence_procs_gpuB_74_74.csv')) if r['proc_id']=='0' and r['fast']=='1'),None,148)
sets['Dec13 part2 sym ping (GPU C)']=(frozenset(int(r['smid']) for r in csv.DictReader(open(B+'part2/die_ping_sym_gpuC.csv')) if r['flag_die']=='fast_die_L2' and r['fast']=='1'),None,148)
sets['Dec13 4736 probe']=cad_fast(PROBE_4736, lambda r:r['variant']=='DORMANT_RELINQUISH' and r['rep']=='0', opener=gzip.open)
sets['Dec13 perf_cliff confirm']=cad_fast(B+'timing_confirm_20261213/perf_cliff_ctas_14_15_16.csv', lambda r:r['variant']=='DORMANT_RELINQUISH' and r['blocks_per_sm']=='16' and r['work_us']=='50')
sets['Dec13 cliff_lab ping']=(frozenset(int(r['smid']) for r in csv.DictReader(open(B+'cliff_lab_20261213/die_map.csv')) if r['die']=='1'),None,148)
sets['Dec28 hero_toggles']=(frozenset(int(r['smid']) for r in csv.DictReader(open(B+'hero_toggles_20261228/hero_toggles.csv')) if r['die_class']=='fast'),None,148)
sets['Dec30 sdepth ping']=(frozenset(int(r['smid']) for r in csv.DictReader(open(B+'sdepth_20261230/die_map.csv')) if r['die']=='0'),None,148)
sets['Dec30 hold ping']=(frozenset(int(r['smid']) for r in csv.DictReader(open(B+'hold_20261230/die_map.csv')) if r['die']=='0'),None,148)
# Dec 31 admit_lab: per-SM median entry-to-entry interval, EMPTY 32 threads gate 2 (every rep gives the same set)
sets['Dec31 admit_lab']=(frozenset(int(r['smid']) for r in csv.DictReader(open(B+'admit_20261231/admit_per_sm.csv')) if r['kernel']=='EMPTY' and r['threads']=='32' and r['gate']=='2' and r['rep']=='0' and float(r['interval_med_ns'])<=400),None,148)
names=list(sets)
uniq={}
for n in names:
    s=sets[n][0]; key=None
    for u,us in uniq.items():
        if us==s: key=u
    if key is None: key=f"mask{len(uniq)+1}"; uniq[key]=s
    print(f"{n:32} fast={len(s):3d} thr={sets[n][1]} -> {key}")
print()
for u,s in uniq.items(): print(u, len(s), sorted(s)[:20],'...')
allsm=frozenset(range(148)); a=sets['Dec31 admit_lab'][0]
for u,s in uniq.items(): print(f"admit_lab fast vs {u}: |fast & {u}|={len(a & s)}  |slow(admit_lab) & {u}|={len((allsm - a) & s)}")
