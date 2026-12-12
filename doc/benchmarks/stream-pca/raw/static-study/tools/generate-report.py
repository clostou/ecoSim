from pathlib import Path
import csv,collections,statistics,xml.etree.ElementTree as ET
from PIL import Image,ImageDraw,ImageFont
p=Path('doc/benchmarks/stream-pca'); rows=list(csv.DictReader((p/'summary.csv').open()));stats={(r['variant'],int(r['d']),int(r['k']),r['stage']):float(r['mean_ms']) for r in rows}
q=ET.parse(p/'shape-scaling.svg').getroot();im=Image.new('RGB',(1250,1100),'white');di=ImageDraw.Draw(im)
for el in q.iter():
 tag=el.tag.split('}')[-1];a=el.attrib
 if tag=='text':
  font=ImageFont.truetype('C:/Windows/Fonts/'+('arialbd.ttf' if a['font-weight']=='700' else 'arial.ttf'),int(a['font-size']));di.text((float(a['x']),float(a['y'])),el.text or '',font=font,fill='#1c2633',anchor={'start':'ls','end':'rs','middle':'ms'}[a['text-anchor']]);
 elif tag=='circle':
  x,y,r=(float(a[k]) for k in ('cx','cy','r'));di.ellipse((x-r,y-r,x+r,y+r),fill=a['fill'],outline=a['stroke'])
 elif tag=='line':
  x,y,X,Y=(float(a[k]) for k in ('x1','y1','x2','y2'));w=max(1,round(float(a['stroke-width'])));color=a['stroke'];dash=a['stroke-dasharray'];
  if dash=='none':di.line((x,y,X,Y),fill=color,width=w)
  else:
   from math import hypot
   n=hypot(X-x,Y-y);pos=0
   while pos<n:
    h=min(n,pos+6);di.line((x+(X-x)*pos/n,y+(Y-y)*pos/n,x+(X-x)*h/n,y+(Y-y)*h/n),fill=color,width=w);pos+=11
im.save(p/'shape-scaling.png')
stages={'warm_start':'热启动（512 行）','train':'在线更新（128 行）','publish':'发布一次变化后的快照','project':'投影、残差模长、解释比（10,000 行）','periodic':'训练含每 16 次发布（每批平均）'}
md=['# 固定形状在线 PCA：RTX 2060 性能实验','', '## D=5000，K=32：连续同窗口复测','', '下表为 GPU 时间均值，单位 ms。A 是动态基线，B 仅固定形状和超参，C 加上并行求解、热启动补全与矩阵核重写。A/C 大于 1 表示加速。','', '| 操作 | A 动态 | B 仅模板 | C 最终版 | A/B | B/C | A/C |','|---|---:|---:|---:|---:|---:|---:|']
for t,label in stages.items():
 a,b,c=[stats[v,5000,32,t] for v in 'ABC'];md.append(f'| {label} | {a:.3f} | {b:.3f} | {c:.3f} | {a/b:.2f}× | {b/c:.2f}× | {a/c:.2f}× |')
md+=['','## 尺寸曲线','','![五项操作的尺寸曲线](shape-scaling.png)','','横轴为 D，颜色区分 K，纵轴是毫秒对数刻度；虚线为 A，实线为 C。误差线为五个组均值的一个样本标准差，不是置信区间。九点扫描中 A、C 不同时运行，且八个非主点不是紧邻配对的测量；桌面负载和频率变化可能放大跨窗口差异。应以同窗口主点比较来判断版本改动的效果，不要将一次扫描拟合成硬件无关的缩放定律。','','## 归因和边界','','旧版有效热启动主要花在单块顺序 pivot Jacobi 和单线程基底补全，不是显式的 D×D 协方差。新版使用并行的不冲突旋转与块协作正交化；大矩阵热启动按当前 GPU 的协作启动能力及占用率选择实现。小 K 的 Polar 有闭式路径，中小阶对称求解使用共享内存，较大非常用阶数保留通用求解器。','', '投影的主成本是样本数 × D × K 的点积。融合能量计算减少一次输入扫描，并改进归约；K>2 的最终版保留 FP64 点积。一次 FP32 分块尝试会把抵消后的坐标 1 算成 0.5，故未使用其速度作为结果。保留可选残差与谱不改变坐标，并为近平面行显式重构。K 小时的优势不代表大 K 或其他显卡同样获益。','','每 16 次更新发布是调度策略，不是数值求解器的加速。周期测试连续 100 次更新，在第 16、32、48、64、80、96 次发布；单次发布的耗时单独测量。','','## 测试条件和复现','','- NVIDIA GeForce RTX 2060 (SM 7.5)、Windows WDDM、驱动 591.44、CUDA 13.1、Release。桌面 GPU 非独占，未锁频；未停止用户进程。三个主点版本连续运行，仍受温度和负载影响，不按最佳样本选数。','- 热启动独立重置，1 次预热后正式测 5 次。其余操作 10 次预热后恢复相同就绪快照，正式运行 5 组 × 20 次；组间状态连续。每次独立发布都在事件外先学习新的 128 行。','- 使用 CUDA events，数据准备、显存分配、主机拷贝和 profiler 不计入。正式投影含坐标、残差模长、总体解释比，不请求全残差向量或 Ritz 谱。','- 仅在上述显卡实测；另为 SM86/89 编译并通过 cuobjdump 确认包含两种 cubin，不能替代目标卡运行测试。','', '[构建与复现步骤](../../../test/test-stream-pca/README.md) · [475 组原始数据](groups.csv) · [均值、组间 SD 与加速比](summary.csv) · [可缩放矢量图](shape-scaling.svg)']
(p/'report.md').write_text('\n'.join(md)+'\n',encoding='utf8')
