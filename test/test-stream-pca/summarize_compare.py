"""Validate all 450 measured groups from compare.cu and summarize paired means.

Usage: python summarize_compare.py INPUT_DIR REPORT_DIR
"""
import argparse
import csv
import itertools
import math
from pathlib import Path
from statistics import mean, stdev

SHAPES = list(itertools.product((2688, 5000), (2, 8, 32)))
VARIANTS = ('OldC', 'Exact', 'Fast')
STAGES = ('warm_start', 'train', 'publish', 'project', 'periodic')


def collect(root):
    groups, rows = {}, []
    for (d, k), v in itertools.product(SHAPES, VARIANTS):
        with (root / f'{v}_{d}_{k}.csv').open(encoding='utf-8-sig', newline='') as f:
            for row in csv.DictReader(f):
                t, g = row['stage'], int(row['group'])
                key = (d, k, v, t, g)
                def fail():
                    raise ValueError(f'invalid benchmark sample {key}: {row}')
                if ((int(row['d']), int(row['k']), row['variant']) != (d, k, v)
                        or t not in STAGES or not 1 <= g <= 5 or key in groups):
                    fail()
                repeat = 1 if t == 'warm_start' else 20
                updates = repeat*g if t in ('train','periodic','publish') else 0
                publications = (1 if t == 'warm_start' else repeat if t == 'publish' else
                                updates//16 - (updates-repeat)//16 if t == 'periodic' else 0)
                version = 1 + (updates if t == 'publish' else updates//16 if t == 'periodic' else 0)
                expected = {'repeats':repeat, 'timed_rows': repeat*{'train':128, 'periodic':128, 'warm_start':512, 'publish':0, 'project':10000}[t],
                            'untimed_train_rows': repeat*128 if t=='publish' else 0,'publishes':publications,
                            'updates_end':updates, 'seen_end':512+updates*128, 'version_end':version,
                            'diagnostics_supported':int(v != 'OldC')}
                if any(int(row[k])!=n for k,n in expected.items()): fail()
                ms = float(row['mean_ms']); total=float(row['total_ms'])
                if not math.isfinite(ms) or ms<=0 or not math.isclose(ms*repeat,total,abs_tol=2e-8):fail()
                groups[key] = ms
                rows.append(row)
    if len(groups)!=450:raise ValueError(f'Expected 450 measured groups, found {len(groups)}')
    return groups,rows


def summarize(root, dst):
    groups,rows=collect(root);dst.mkdir(exist_ok=True,parents=True)
    with (dst/'groups.csv').open('w',encoding='utf-8',newline='') as f:
        w=csv.DictWriter(f,fieldnames=rows[0].keys());w.writeheader();w.writerows(rows)
    with (dst/'summary.csv').open('w',encoding='utf-8',newline='') as f:
        w=csv.writer(f);w.writerow(['d','k','stage','variant','mean_ms','group_sd_ms','old_over_new','exact_over_new','warnings_or','max_count_end'])
        for (d,k),t in itertools.product(SHAPES,STAGES):
            obs={v:[groups[d,k,v,t,g] for g in range(1,6)] for v in VARIANTS}
            for v,ms in obs.items():
                sel=[r for r in rows if int(r['d'])==d and int(r['k'])==k and r['stage']==t and r['variant']==v];bits=0
                for r in sel:bits |= int(r['warning_bits_end'])
                w.writerow([d,k,t,v,f'{mean(ms):.9g}',f'{stdev(ms):.9g}',f'{mean(obs["OldC"])/mean(ms):.7g}',f'{mean(obs["Exact"])/mean(ms):.7g}',bits if v!='OldC' else '',max(int(r['fallback_count_end']) for r in sel) if v!='OldC' else ''])


if __name__=='__main__':
    cli=argparse.ArgumentParser(description=__doc__);cli.add_argument('input',type=Path);cli.add_argument('output',type=Path);a=cli.parse_args();summarize(a.input,a.output)
