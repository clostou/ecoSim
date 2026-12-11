"""Run sequential same-window old C/new PCA experiments. Never overwrite a result.

matrix writes one validated CSV per shape/variant (plus the experiment manifest).
Use --resume ONLY in the same uninterrupted GPU lease with unchanged binaries.
profile captures the two primary shapes separately from the timed repetitions.
accuracy runs the same 100 deterministic train/project steps in both binaries.
"""
import argparse
import csv
import datetime
import hashlib
import json
import math
import os
from pathlib import Path
import platform
import shutil
import subprocess
import sys
import tempfile

VARIANTS = ('OldC', 'Exact', 'Fast')
SHAPES = [(d, k) for d in (2688, 5000) for k in (2, 8, 32)]
STAGES = ('warm_start', 'train', 'publish', 'project', 'periodic')


def check(ok, why):
    if not ok:
        raise ValueError(why)


def binary(root, v):
    suffix = {'OldC': 'OldC', 'Exact': 'Exact', 'Fast': ''}[v]
    return root.resolve() / ('benchStreamPca' + suffix + ('.exe' if os.name == 'nt' else ''))


def records(path):
    with path.open(newline='') as f:
        return list(csv.DictReader(f))


def validate(path, variant, d, k):
    rows = records(path)
    check(len(rows) == 25, f'{path}: expected 25 groups; got {len(rows)}')
    for i, r in enumerate(rows):
        stage, g = STAGES[i // 5], 1 + i % 5
        n = 1 if stage == 'warm_start' else 20
        end = 20 * g
        pubs = {'warm_start': 1, 'publish': n, 'periodic': end//16 - (end-n)//16}.get(stage, 0)
        updates = end if stage in ('train', 'publish', 'periodic') else 0
        ver = 1 + {'periodic': end//16, 'publish': end}.get(stage, 0)
        check((r['variant'], r['stage']) == (variant, stage), f'{path}: wrong stage or variant')
        expected = dict(d=d, k=k, group=g, repeats=n, publishes=pubs, updates_end=updates,
                        version_end=ver, seen_end=512+128*updates, diagnostics_supported=int(variant!='OldC'),
                        timed_rows=n*{'warm_start':512,'train':128,'publish':0,'project':10000,'periodic':128}[stage],
                        untimed_train_rows=128*n if stage=='publish' else 0)
        for key, value in expected.items():
            check(int(r[key]) == value, f'{path}:{i+2} {key} != {value}')
        for field in ('warning_bits_end', 'fallback_count_end'):
            value = int(r[field])
            check(value >= 0, f'{path}:{i+2} invalid {field}')
            if value:
                print(f'NUMERIC WARNING {path}:{i+2} {field}={value}', file=sys.stderr)
        ms, mean = float(r['total_ms']), float(r['mean_ms'])
        check(math.isfinite(ms) and ms > 0 and abs(ms/n-mean) < 1e-8, f'{path}: invalid time')


def gpu_id():
    return subprocess.check_output(['nvidia-smi', '--query-gpu=uuid,name,driver_version',
                                    '--format=csv,noheader'], text=True).strip()


def matrix(args):
    out = args.out
    manifest = out / 'matrix_manifest.json'
    identity = dict(host=platform.node(), gpu=gpu_id(), old_commit='6099a0325ddaf7eba0fdd7de5c7c6bb3d16275eb',
                    exe_sha256={v:hashlib.sha256(binary(args.bin_dir,v).read_bytes()).hexdigest() for v in VARIANTS})
    if args.resume:
        check(json.loads(manifest.read_text())['identity'] == identity, 'matrix build/device changed')
    else:
        with manifest.open('x') as f:
            json.dump(dict(identity=identity,start_utc=datetime.datetime.now(datetime.timezone.utc).isoformat()), f,indent=2)
    for i, (d,k) in enumerate(SHAPES):
        for v in VARIANTS[i%3:] + VARIANTS[:i%3]:
            path=out/f'{v}_{d}_{k}.csv'
            if not (args.resume and path.exists()):
                # Persist failed partial files for investigation, never reuse as a result.
                partial=path.with_suffix('.'+os.urandom(4).hex()+'.partial')
                check(not path.exists(), f'refusing to overwrite {path}')
                subprocess.run([binary(args.bin_dir,v), 'matrix', partial,str(d),str(k)],check=True)
                validate(partial,v,d,k)
                partial.rename(path)
            else:
                validate(path,v,d,k)


def profile(args):
    nsys = args.nsys or shutil.which('nsys')
    check(nsys,'nsys not found: supply --nsys')
    for d in (2688,5000):
        for v in VARIANTS:
            prefix=args.out/f'profile_{v}_{d}_32'
            check(not any(args.out.glob(prefix.name+'*')), f'refusing to overwrite {prefix}')
            subprocess.run([nsys,'profile','--trace=cuda,nvtx','--sample=none','--capture-range=cudaProfilerApi',
                            '--capture-range-end=stop','-o',prefix,binary(args.bin_dir,v),'profile',str(d)],check=True)
            subprocess.run([nsys,'stats','--report','nvtx_kern_sum','--format','csv','--output',prefix,
                            prefix.with_suffix('.nsys-rep')],check=True)
            names={r['NVTX Range'].split(':')[-1] for r in records(Path(str(prefix)+'_nvtx_kern_sum.csv'))}
            check(names.issuperset(STAGES),f'incomplete profile ranges: {names}')


def metrics(fr,er):
    d,k=33,8
    bases=[[float(row[f'w{i}']) for i in range(d*k)] for row in (fr,er)]
    def basis_stats(w):
        orth=math.sqrt(sum((sum(w[j*k+a]*w[j*k+b] for j in range(d))-(a==b))**2
                           for a in range(k) for b in range(k)))
        proj=[sum(w[a*k+c]*w[b*k+c] for c in range(k)) for a in range(d) for b in range(d)]
        return proj,orth
    (p,fo),(q,eo)=map(basis_stats,bases)
    pd=math.sqrt(sum((a-b)**2 for a,b in zip(p,q)))
    ratios=[]
    for r in (fr,er):
        total,projected,ratio=map(float,(r['total_energy'],r['projected_energy'],r['ratio']))
        check(total>0 and 0<ratio<=1 and abs(projected/total-ratio)<1e-12,'invalid energy/ratio')
        ratios.append(ratio)
    return pd,fo,eo,abs(ratios[0]-ratios[1])


def accuracy(root,out):
    files=[]
    for v in ('Fast','Exact'):
        path=out/f'accuracy_{v}.csv'
        subprocess.run([binary(root,v),'accuracy',path],check=True)
        files.append(records(path))
    check(all(len(data)==100 for data in files),'paired accuracy requires 100 steps')
    maxima=[0.]*4
    with (out/'accuracy_paired.csv').open('x',newline='') as f:
        writer=csv.writer(f); writer.writerow(('step','projector_frobenius','fast_orth_frobenius','exact_orth_frobenius','ratio_abs_error'))
        for step,(fr,er) in enumerate(zip(*files),1):
            for r in (fr,er):
                check(int(r['step'])==step and not int(r['warning_bits']) and not int(r['fallback_count']),f'bad step {step}')
            val=metrics(fr,er); writer.writerow((step,*val))
            check(all(x<t for x,t in zip(val,(1e-4,1e-5,1e-5,1e-4))),f'accuracy failed at {step}: {val}')
            maxima=list(map(max,maxima,val))
    print('100 paired steps; max (projector, fast orth, exact orth, ratio):',maxima)


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('mode',choices=('matrix','profile','accuracy'))
    p.add_argument('--bin-dir',type=Path,required=True)
    p.add_argument('--out',type=Path,help='output directory; accuracy alone defaults to temporary storage')
    p.add_argument('--nsys'); p.add_argument('--resume',action='store_true')
    args=p.parse_args()
    if args.out is None and args.mode=='accuracy':
        with tempfile.TemporaryDirectory() as temp: accuracy(args.bin_dir,Path(temp))
        return
    if args.out is None: p.error('--out is required')
    args.out.mkdir(parents=True,exist_ok=True)
    if args.mode=='accuracy': accuracy(args.bin_dir,args.out)
    elif args.mode=='matrix': matrix(args)
    else: profile(args)


if __name__=='__main__': main()
