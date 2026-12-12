"""Check benchmark identities, row coverage and rounded cycle rates; print review tables."""
from pathlib import Path
import re, math
root=Path(__file__).resolve().parent
for n in (10,16,24,32):
    logs=list(root.glob(f'N{n}*stdout.log'))
    logs=[p for p in logs if 'Done.' in p.read_text(encoding='utf-8-sig')]
    assert len(logs)==1,logs
    s=logs[0].read_text(encoding='utf-8-sig')
    assert f'BPTT, {n} steps)' in s and 'Warmup: 20, Timed: 100' in s and 'Resident chunk: 512 slots' in s
    rows=[]
    for line in s.splitlines():
        if re.fullmatch(r'\s*\d+(?:\s+\d+\.\d+){6}\s*', line):
            count,f,b,win,work,rate,bw=map(float,line.split()); count=int(count)
            assert min(f,b,win,work,rate,bw)>0
            lo=1e6/(count*(work+.005)); hi=1e6/(count*(work-.005))
            assert lo<=rate+.051 and hi>=rate-.051,(n,count,lo,rate,hi)
            rows.append((count,win,work,rate,n/work))
    assert [r[0] for r in rows]==[2**k for k in range(15)]
    print(n,logs[0].name,'nets / win / workload / batch Hz / million net-steps/s', [r for r in rows if r[0] in (1,1024,8192,16384)],'MAC',[(10912+x)*n for x in (13824,15744)], 'sparse+bootstrap',(10912+13824)*n+2704)
