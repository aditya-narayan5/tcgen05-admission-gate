#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""Walk the raw EIATTR records of one ELF section of a cubin, with file offsets.

usage: walk_nvinfo.py FILE.cubin SECTION [ATTR_HEX ...]
       walk_nvinfo.py k.cubin .nv.merc.nv.info._Z18tmem_probe_dormantP3Recyi 4a
       walk_nvinfo.py k.cubin KERNEL            (every .nv.info._Z* section)

Each record is printed as fmt (01 NVAL, 02 BVAL, 03 HVAL, 04 SVAL), attribute id and raw bytes. This is how the post
found EIATTR_VRC_CTA_INIT_COUNT (attribute 0x4a) twice: in .nv.info.<kernel> and in .nv.merc.nv.info.<kernel>.
"""
import sys,struct
def sections(path):
    b=open(path,'rb').read()
    shoff,=struct.unpack_from('<Q',b,0x28); shentsize,shnum,shstrndx=struct.unpack_from('<HHH',b,0x3a)
    sh=[struct.unpack_from('<IIQQQQIIQQ',b,shoff+i*shentsize) for i in range(shnum)]
    stro=sh[shstrndx][4]
    nm=lambda o:b[stro+o:b.index(b'\0',stro+o)].decode()
    return b,[(nm(s[0]),s[4],s[5]) for s in sh]
FMT={1:'NVAL',2:'BVAL',3:'HVAL',4:'SVAL'}
want={int(x,16) for x in sys.argv[3:]} if len(sys.argv)>3 else None
b,secs=sections(sys.argv[1])
for name,off,size in secs:
    if name!=sys.argv[2] and not (sys.argv[2]=='KERNEL' and name.startswith('.nv.info._Z')): continue
    p=off; print(f'# {name}  file_off=0x{off:x} size=0x{size:x}')
    while p<off+size:
        fmt,attr=b[p],b[p+1]
        if fmt==4: ln,=struct.unpack_from('<H',b,p+2); rec=b[p:p+4+ln]
        else: rec=b[p:p+4]
        if want is None or attr in want:
            print(f'  file_off=0x{p:04x} sec_off=0x{p-off:03x}  fmt=0x{fmt:02x}({FMT.get(fmt)}) attr=0x{attr:02x}  bytes: {rec.hex(" ")}')
        p+=len(rec)
