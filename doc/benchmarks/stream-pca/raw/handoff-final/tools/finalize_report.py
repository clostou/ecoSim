from pathlib import Path
import csv,sys,collections,re,shutil
sys.path.insert(0,'test/test-stream-pca');from summarize_compare import summarize,SHAPES,STAGES
out=Path('doc/benchmarks/stream-pca/handoff');src=Path('build/pca_handoff/final/measure');summarize(src,out)
s={(int(r['d']),int(r['k']),r['stage'],r['variant']):r for r in csv.DictReader((out/'summary.csv').open())};profiles={}
with (out/'profile.csv').open('w',newline='') as f:
 w=csv.writer(f);w.writerow(['variant','d','k','stage','kernel','ms','fraction_of_stage'])
 for p in sorted(src.glob('*_nvtx_kern_sum.csv')):
  _,v,d,k,*_=p.stem.split('_');g=collections.defaultdict(list)
  for r in csv.DictReader(p.open(encoding='utf-8-sig')):
   names=re.findall(r'stream_pca::(?:detail|train_stage|project_stage|publish_stage)::([A-Za-z_]\w*)',r['Kernel Name']);name=next((n for n in names if n not in ('map','warm_map','Mem')),r['Kernel Name']);g[r['NVTX Range'].split(':')[-1]].append((name,float(r['Total Time (ns)'])/1e6))
  for t,entries in g.items():
   tot=sum(x[1] for x in entries);profiles[v,int(d),t]=entries
   for name,ms in entries:w.writerow([v,d,k,t,name,ms,ms/tot]);
assert len(profiles)==30
shutil.copyfile('build/pca_handoff/final/accuracy/accuracy_paired.csv',out/'accuracy.csv'); metrics=list(csv.DictReader((out/'accuracy.csv').open()));assert len(metrics)==100
md=['# Stream PCA 交接优化：同卡同窗口验收','', '对照：OldC 固定为 `6099a032`；新版 Exact 保留 FP64 点积及 Jacobi，Fast（默认）运行受保护的 FP32 点积与六步 Newton–Schulz。两种新模式共享动态尺寸、Split-D、发布短路及存档保护。本轮加速比只使用同窗口重测的 OldC，不使用此前报告的绝对时间。','','## 主点结果（ms/次）','','| D | 操作（K=32） | OldC | Exact | Fast | OldC/Fast |','|---:|---|---:|---:|---:|---:|']
labels=dict(zip(STAGES,['热启动 512 行','训练 128 行','发布变化后的快照','投影 10,000 行（坐标、残差模长、解释比）','训练含每 16 次发布（每批平均）']))
for d in (2688,5000):
 for t in STAGES:
  vs=[float(s[d,32,t,v]['mean_ms']) for v in ('OldC','Exact','Fast')];md.append('| {} | {} | {:.3f} | {:.3f} | {:.3f} | {:.2f}× |'.format(d,labels[t],*vs,vs[0]/vs[2]))
md+=['','## 六个形状的收益（OldC/Fast，越大越快）','','| D | K | 热启动 | 训练 | 发布 | 投影 | 周期训练 |','|---:|---:|---:|---:|---:|---:|---:|']
for d,k in SHAPES: md.append(f'| {d} | {k} | '+' | '.join(f'{float(s[d,k,t,"Fast"]["old_over_new"]):.2f}×' for t in STAGES)+' |')
md+=['','## 耗时归因','','下列是 D=5000/K=32 的 Fast 单次有效调用中时间最长的三项。百分比是本阶段 GPU kernel 时间之和的比例；绝对时间不是五组均值。','','| 阶段 | 主要 kernel：ms（阶段占比） |','|---|---|']
for t in STAGES[:4]:
 es=profiles['Fast',5000,t];total=sum(ms for _,ms in es);md.append('| '+labels[t]+' | '+'；'.join(f'`{n}` {ms:.3f} ({ms/total:.1%})' for n,ms in sorted(es,key=lambda x:-x[1])[:3])+' |')
md+=['','热启动仍采用样本空间 FP64 Jacobi，不能把存档免热启动等同于热启动核加速。稳态的结构收益来自沿 D 确定性归约和 `alpha=1` 避免第二次极收缩；发布仍需真正做 Procrustes 对齐并验证候选正交性。投影也包含输入校验，其代价随行数与 D 增长。若某个形状低于 1×，那是端到端退化，不能用局部 kernel 的收益代替。','','## 准确性与故障边界','',f'100 步漂移输入（D=33/K=8）逐步比较两条模式：投影矩阵差最大 {max(float(r["projector_frobenius"]) for r in metrics):.3g}（Frobenius），整体解释比绝对差最大 {max(float(r["ratio_abs_error"]) for r in metrics):.3g}，Fast 显示基正交误差最大 {max(float(r["fast_orth_frobenius"]) for r in metrics):.3g}。该轨迹检查了每步告警及计数为零。幅值/NS 的已登记回退计数不包含静默逐坐标相消修复或近平面精算；零告警不是“没有执行过任何 FP64 计算”。','', 'Debug、Release 的两套单元回归及成对精度比较均运行；Release 两种模式均经 Compute Sanitizer memcheck。测试包括强消去、极端幅值、非有限输入、过大输出风险、空批、分块能量、弱奇异轴、反射、失败回滚、计数耗尽、损坏/伪造快照、同模式稳态与部分热启动续跑。FP32 点积的相消保护是工程判据，不是对所有输入的误差证明；需严格 FP64 运算时显式使用 Exact。','', '投影预检为 FP32 输出留余量：若任何中心化分量绝对值大于 `0.5*FLT_MAX/sqrt(d)`，在写入任意输出前拒绝该批。这是保守边界，可能拒绝某些实际上可表示的输入。','', '## 复现条件','','RTX 2060，CUDA 13.1，SM75，Windows，Release。各形状内轮换三版本的执行顺序；热启动 1 次预热、5 次独立重置；稳态 10 次预热、5 组 × 20 次。每次独立发布都在计时外先更新学习基。CUDA events 计时不含采集、工作区分配、主机拷贝及 profiler；100 批周期训练应恰好发布 6 次。六个形状、三个版本、五项操作、五组共 450 组。只测试独立 PCA，不推断与 AttnLSTM 共卡的性能。','','[审阅与差异](../handoff-review.md) · [原始组数据](groups.csv) · [均值与组间标准差](summary.csv) · [逐核归因](profile.csv) · [逐步精度](accuracy.csv) · [构建与运行](../../../../test/test-stream-pca/README.md)']
(out/'report.md').write_text('\n'.join(md)+'\n',encoding='utf8');print('\n'.join(md[:31]));print('\n'.join(md[34:40]))
