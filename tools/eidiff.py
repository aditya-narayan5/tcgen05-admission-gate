#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""Print the EIATTR attributes that differ between two `cuobjdump -elf` dumps of single-kernel cubins.

usage: eidiff.py A.elf.txt B.elf.txt

Each line is tagged `layout` (instruction offsets, parameter bank, barrier counts: they move whenever the code
changes) or `SEMANTIC` (everything else). Used by scripts/isolation_check.sh for blog section 2.
"""
import sys,re
def parse(p):
    t=open(p).read()
    m=re.search(r'^\.nv\.info\._Z\S+\n(.*?)(?=^\.(?:nv|text|section))',t,re.S|re.M)
    out={};
    for blk in re.split(r'\n\s*<0x[0-9a-f]+>\n',m.group(1)):
        a=re.search(r'Attribute:\s*(\S+)',blk)
        if not a: continue
        v=re.search(r'Value:\s*(.*)',blk,re.S)
        val=' '.join(v.group(1).split()) if v else '(present)'
        k=a.group(1)
        out[k]=out[k]+' | '+val if k in out else val
    return out
a,b=parse(sys.argv[1]),parse(sys.argv[2])
layout={'EIATTR_COOP_GROUP_INSTR_OFFSETS','EIATTR_EXIT_INSTR_OFFSETS','EIATTR_PARAM_CBANK','EIATTR_INT_WARP_WIDE_INSTR_OFFSETS','EIATTR_COOP_GROUP_MASK_REGIDS','EIATTR_CRS_STACK_SIZE','EIATTR_NUM_BARRIERS'}
for k in sorted(set(a)|set(b)):
    va,vb=a.get(k,'—'),b.get(k,'—')
    if va==vb: continue
    tag='layout' if k in layout else 'SEMANTIC'
    print(f"{tag:8s} {k:38s} plain={va:22s} dormant={vb}")
