"""Validate the matched benchmark groups and draw nine-shape mean ± 1 SD curves.

Usage: python plot_performance.py build/pca_opt/results output_dir
Inputs and summary use milliseconds; publish counts are not sample throughput.
The SVG is self-contained; no plotting package or external fonts are needed.
"""
import argparse
import csv
from collections import defaultdict
from itertools import product
from math import isfinite, log10
from pathlib import Path
from xml.sax.saxutils import escape
from statistics import mean, stdev

DS = (1000, 3000, 5000)
KS = (2, 16, 32)
STAGES = {'warm_start': 'Warm start (512 rows)', 'train': 'Online training (128 rows)',
          'publish': 'Publish one changed snapshot', 'project': 'Project 10,000 rows + norms + ratio',
          'periodic': 'Train including publish every 16 updates'}
COLORS = ('#13746a', '#aa4e13', '#4246a6')


def load(root):
    groups = defaultdict(dict)
    rows = []
    for variant, part in [('A', 'primary'), ('B', 'primary'), ('C', 'primary'), ('A', 'scan'), ('C', 'scan')]:
        with (root / f'{variant}_{part}.csv').open(encoding='utf-8-sig', newline='') as stream:
            for row in csv.DictReader(stream):
                d, k, g, n = map(int, (row['d'], row['k'], row['group'], row['repeats']))
                stage, ms = row['stage'], float(row['mean_ms'])
                key = (variant, d, k, stage)
                if not (row['variant'] == variant and d in DS and k in KS and stage in STAGES
                        and 1 <= g <= 5 and g not in groups[key] and isfinite(ms) and ms > 0
                        and ((d, k) == (5000, 32)) == (part == 'primary')
                        and n == (1 if stage == 'warm_start' else 20)):
                    raise ValueError(f'Invalid or duplicate timing row: {row}')
                cumulative = g * n
                expected = {'warm_start': (1, 0, 1), 'train': (0, n, 1),
                            'publish': (n, n, 1 + cumulative), 'project': (0, 0, 1),
                            'periodic': (cumulative//16 - (cumulative-n)//16, n, 1 + cumulative//16)}
                observed = tuple(int(row[name]) for name in ('publishes', 'updates', 'version_end'))
                if observed != expected[stage]:
                    raise ValueError(f'Publication/update trajectory differs: {row}')
                groups[key][g] = ms
                rows.append(row)
    required = set(product('AC', DS, KS, STAGES)) | {('B', 5000, 32, stage) for stage in STAGES}
    if set(groups) != required or any(len(v) != 5 for v in groups.values()):
        raise ValueError('Incomplete benchmark: expected 95 series and 475 groups')
    return {key: (mean(v.values()), stdev(v.values())) for key, v in groups.items()}, rows


def draw(stats, out, gpu='NVIDIA GeForce RTX 2060', variants='AC'):
    svg = ['<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 1250 1100" width="1250" height="1100">',
           '<rect width="1250" height="1100" fill="#fff"/><g font-family="Arial,sans-serif" fill="#1c2633">']
    def text(x, y, value, size=15, anchor='start', bold=False):
        svg.append(f'<text x="{x}" y="{y}" font-size="{size}" text-anchor="{anchor}" font-weight="{700 if bold else 400}">{value}</text>')
    def line(x1, y1, x2, y2, color, width=1, dash=''):
        svg.append(f'<line x1="{x1}" y1="{y1}" x2="{x2}" y2="{y2}" stroke="{color}" stroke-width="{width}" stroke-dasharray="{dash or "none"}"/>')
    text(44, 46, 'GPU streaming PCA  |  shape scaling', 30, bold=True)
    text(44, 77, f'Release · {escape(gpu)} · GPU elapsed time (ms, log scale) · error bars: ±1 group SD', 18)
    for i, (color, k) in enumerate(zip(COLORS, KS)):
        x = 45 + i*120; line(x, 109, x+24, 109, color, 3); text(x+32,115,f'K={k}')
    text(440, 114, 'Production C only; matched A/B/C primary comparison in report' if variants=='C' else 'Dashed: A (dynamic baseline)     Solid: C (optimized static)', 16)
    for idx, (stage, title) in enumerate(STAGES.items()):
        ox, oy = 38 + idx%2*620, 155 + idx//2*308
        left, right, top, bottom = ox+80, ox+534, oy+40, oy+240
        text(ox, oy+12,title,21,bold=True)
        vals = [stats[v,d,k,stage] for v,d,k in product(variants,DS,KS)]
        low = min(max(mu-sd,mu*.05) for mu,sd in vals); high=max(mu+sd for mu,sd in vals)
        lo, hi=log10(low)-.1,log10(high)+.1
        if hi-lo < .5: lo-=.2; hi+=.2
        def yy(z): return bottom-(log10(z)-lo)/(hi-lo)*(bottom-top)
        def xx(d): return left+(d-1000)/4000*(right-left)
        for i in range(5):
            logv=lo+(hi-lo)*i/4; y=yy(10**logv); line(left,y,right,y,'#dce2e8');text(left-8,y+5,f'{10**logv:.3g}',14,'end')
        for d in DS: text(xx(d), bottom+25,str(d),15,'middle')
        text((left+right)/2,bottom+49,'Input dimension D',15,'middle')
        for k,color in zip(KS,COLORS):
            for v in variants:
                pts=[]
                for d in DS:
                    mu,sd=stats[v,d,k,stage]; x=xx(d);y=yy(mu);pts.append((x,y))
                    a,b=yy(mu+sd),yy(max(mu-sd,mu*.05));line(x,a,x,b,color);line(x-3,a,x+3,a,color);line(x-3,b,x+3,b,color)
                    svg.append(f'<circle cx="{x}" cy="{y}" r="3.6" fill="{color if v=="C" else "white"}" stroke="{color}"/>')
                for p,q in zip(pts,pts[1:]):line(*p,*q,color,2.2,'6,5' if v=='A' else '')
    text(660,845,'How to read',21,bold=True)
    for i,s in enumerate(('Lower is faster. Lines connect measured shapes only.',
                          'Each steady-state point: 10 warm-ups, then 5 × 20 calls.',
                          'Warm start: 1 warm-up, then 5 independent initializations.',
                          'Static-only B is measured at D=5000, K=32 (see CSV).')):
        text(660,887+i*28,s,16)
    svg.append('</g></svg>');out.write_text('\n'.join(svg),encoding='utf8')


def main():
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument('root',type=Path);parser.add_argument('out',type=Path);parser.add_argument('--gpu',default='GPU not specified',help='Measured device name (plot annotation)');args=parser.parse_args()
    stats, rows=load(args.root);args.out.mkdir(parents=True,exist_ok=True)
    with (args.out/'groups.csv').open('w',newline='',encoding='utf8') as f:
        w=csv.DictWriter(f,fieldnames=rows[0].keys());w.writeheader();w.writerows(rows)
    with (args.out/'summary.csv').open('w',newline='',encoding='utf8') as f:
        w=csv.writer(f);w.writerow(['variant','d','k','stage','mean_ms','group_sd_ms','speedup_vs_A'])
        for (v,d,k,t),(mu,sd) in sorted(stats.items()): w.writerow([v,d,k,t,f'{mu:.9g}',f'{sd:.9g}',f'{stats["A",d,k,t][0]/mu:.6g}'])
    draw(stats,args.out/'shape-scaling.svg',args.gpu)
    draw(stats,args.out/'production-scaling.svg',args.gpu,variants='C')

if __name__=='__main__':main()
