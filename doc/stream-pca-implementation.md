# Stream-PCA CUDA 在线主成分分析：架构演进、实测基准与接入参考

> **实现基线**：[agent/include/common/stream-pca.cuh](../agent/include/common/stream-pca.cuh)（封版提交 `eea68763`，C++17 / CUDA 17 单头文件库，零外部数学库依赖）
> **前置理论专著**：[PCA 算法深度解析.md](PCA%20算法深度解析.md)
> **文档定位**：版本发布总结、架构实现说明（Explanation）与生产接入参考（Reference & How-to）
> **目标读者**：负责维护 `stream_pca` CUDA 算子，或将其集成至 `ecoSim` 智能体演化主循环与离线采样管线的算法及系统工程师

---

## 章节导览

本文档完整汇总了从《PCA 算法深度解析》理论设计出发，历经四轮架构迭代、对抗性数值验证与同卡同窗口性能实测，直至最终生产封版的全部工程结论与接口规范。

| 章节 | 核心内容 | 查阅场景 |
| :--- | :--- | :--- |
| **1. 演进脉络与核心改动** | 四阶段迭代路径，以及在原理论文档基础上新增的 **8 项算法修正与工程加固** | 了解“为什么最终代码这样设计”、查证数值边界防线 |
| **2. 性能与精度实测报告** | RTX 2060 两阶段完整实测数据、Kernel 耗时归因、100 步成对精度与智能体共卡开销账本 | 评估实时帧率预算、核查不同维度（$D, K$）的真实耗时 |
| **3. 程序框架与算法映射** | 显存工作区静态布局、无阻塞设备门控流水线，以及各 CUDA Kernel 与理论公式的精确对应 | 阅读或维护 `stream-pca.cuh` 源码 |
| **4. 输入、输出与状态契约** | 全部公开 API、张量内存步长契约、零行与越界拒绝行为、6 类事务状态码与 4 类告警位掩码 | 编写调用代码、处理异常回滚与宿主日志对接 |
| **5. 可配置参数全集** | 编译宏、模板容量、运行时形状与动力学超参的默认值、可选行为差异及配置方式 | 调优遗忘率、步长、显示平滑度或切换精确/快路径 |
| **6. `ecoSim` 接入最简四步定式** | 面向 `AttnLSTM` 的 `Wico` 单层选型、分块轮询削峰、存档续跑与可直接复用的完整接入代码 | 将 `stream_pca` 快速集成进主仿真与 UI 监控 |

---

## 1. 从理论蓝图到最终封版：演进脉络与核心改动

### 1.1 四阶段演进路线

`stream_pca` 的核心数学路线严格遵循 [PCA 算法深度解析.md §4–§6](PCA%20算法深度解析.md) 确立的工业级子空间追踪方案：**绝不显式构造 $D \times D$ 协方差矩阵**，采用 **首批样本热启动（Burn-in） $\to$ 慢速 EMA 去中心化 $\to$ Mini-batch k-top Oja 隐式协方差更新 $\to$ Polar Retraction 极分解流形收缩 $\to$ 迹归一化自适应步长 $\to$ 学习/显示双状态 Orthogonal Procrustes 对齐发布**。

围绕该数学内核，工程实现经历了四次关键迭代才收敛到最终形态：

```mermaid
flowchart LR
    V1["阶段 A: 动态原型 (cba14bfa)<br>运行时形状 / 单块串行 Jacobi<br>单线程正交补全 / 全 FP64"] --> V2["阶段 B: 纯模板对照 (e58556a9)<br>尺寸与超参全编译期静态化<br>保留原 Kernel 验证静态化收益"]
    V2 --> V3["阶段 OldC: 并行重构版 (6099a032)<br>跨 SM 协作圆环 Jacobi + 块协作 MGS2<br>能量融合扫描 + 近平面残差重构"]
    V3 --> V4["最终版 Fast/Exact (eea68763)<br>静态容量与动态尺寸解耦 + Split-D Gram<br>K=2/8/32 专核 + alpha=1 短路<br>受保护 FP32 点积 & 6 步 NS + 紧凑存档"]
```

### 1.2 相比《PCA 算法深度解析》新引入的 8 项算法与工程修正

在将理论公式落地为消费级 GPU 生产代码的过程中，实测与边界单测暴露出若干理论估算未覆盖的数值陷阱与系统瓶颈。最终版引入了以下 8 项关键修正：

| 编号 | 议题（对应理论章节） | 理论文档原始建议 | 实测暴露的问题 | 最终版工程与算法方案 |
| :--- | :--- | :--- | :--- | :--- |
| **1** | **热启动求解器**<br>（§1.1 & §6.3） | 收集首批 $B_0=512$ 行调用经济型 SVD（避免 Gram 法平方条件数）。 | 引入 `cuSOLVER` 会破坏单头文件零外部依赖，且存在额外显存暂存与主机同步门控复杂度。 | **样本空间对偶 Gram + 跨 SM 并行圆环 Jacobi + MGS2 秩亏补全**：分解中心化内积阵 $\tilde{X}_0\tilde{X}_0^T \in \mathbb{R}^{B_0 \times B_0}$，用 $\tilde{X}_0^T U$ 提升回 $D$ 维后按奇异值尺度判秩，执行两遍修正 Gram-Schmidt（MGS2）并在秩亏时用标准坐标轴确定性补齐 $K$ 列正交基。 |
| **2** | **动静参数边界**<br>（§6.3） | 固定尺寸估算（$D=5000, B=128, A=10000$）。 | `A vs B` 对照实验证实**把行数和标量超参做成编译期常量仅带来 `0.98×~1.09×` 变化（无性能收益）**，却导致无法处理生态模拟中动态变化的活体数 $A(t)$。 | **静态容量 + 动态运行参数解耦**：模板 `Config` 仅规定内存上界与专核阶数 `K`；实际特征数 `d`（行紧凑跨度）、热启动行数 `burn`、每次调用行数 `rows`、发布周期与全部浮点超参均恢复为运行时参数，并在控制块输出单批分子/分母能量以支持分块投影精确汇总 $\rho_k$。 |
| **3** | **混合精度点积与三道防相消防线**<br>（§6.3） | 主体矩阵乘走纯 FP32 GEMM，仅 $K \times K$ Gram 用 FP64。 | 纯 FP32 分块点积在遇到大均值偏置、$\pm 2^{25}$ 强正负抵消或窗内抵消 `(4096, 2^-16, -4096, 2^-16)` 时，会把真值坐标算错 **50%**；全改 FP64 又在消费级显卡（1:32 FP64 算力比）上慢数倍。 | 默认启用 **受保护快路径（`STREAM_PCA_FAST_PATH=1`）**：① **FP64 减均值**消除直流偏置后再转 FP32 `fmaf` 分块乘加；② **行峰值幅值窗 $[10^{-6}, 10^4]$ 检测**，越出极大/极小安全窗时置告警位并当场回退 FP64；③ **逐坐标相对消去静默复算**（当 $|y_{r,c}| < 3 \times 10^{-5}\|v_r\|_2$ 时单列回退 FP64 重算），彻底封死窗内相消漏洞。 |
| **4** | **平面外残差 $r_i$ 与输入溢出预检**<br>（§6.3） | 用勾股公式 $\sqrt{\max(0, \|\theta_i-\mu_D\|_2^2 - \|u_i\|_2^2)}$ 零成本求残差。 | 显示基 $W_D$ 以 FP32 存储存在 $10^{-7}$ 级舍入非正交误差，贴近主子空间的样本用平方差求残差会发生灾难性相消；超大有限输入还可能令 FP32 输出溢出为 `Inf` 污染调用方缓冲。 | ① **近平面显式重构**：当 $E_r - P_r \le 0.02 E_r$ 时，快路径先用 FP64 精算该行全部坐标，再显式构造 $D$ 维正交残差向量求模长；② **整批原子预检 `validate_rows`**：投影写入前校验 $|x - \mu_D| \le \frac{0.5 \cdot \text{FLT\_MAX}}{\sqrt{d}}$，超界则整批拒绝（`status=1`），绝不写脏输出缓冲。 |
| **5** | **极分解流形收缩（Polar Solve）**<br>（§4.2 & §6.3） | $K=1,2$ 闭式求解；$K=3\text{–}32$ 单块 Jacobi 或 `cusolverDnDsyevd`。 | $32 \times 32$ 块内并行 Jacobi 每轮含 31 步配对与 62 次 `__syncthreads()`，受限于同步延迟链，单次求解耗时达 `~1.0–3.4 ms`。 | **盖尔圆门控 6 步耦合 Newton-Schulz（NS）+ 同核 Jacobi 兜底**：稳态候选基满足 $\hat{M} \approx I_K$，先用盖尔圆定理验证特征值位于 $[0.15, 2.20]$，通过后用 6 步纯矩阵乘耦合 NS 二次收敛求 $M^{-1/2}$ 并复核残差 $\le 10^{-10}$（耗时压至 `~0.2 ms`）；越界或未达残差时置告警位并在同核内无缝回退 Jacobi。 |
| **6** | **显示对齐与 `alpha=1` 短路**<br>（§5.2 & §5.3） | Procrustes 对齐后与旧基按 $\alpha_{\text{vis}}$ 插值，再做二次 Polar。 | 默认 `alpha=1.0` 时不与旧基混合，二次 Polar 浪费近半发布时间；此外新旧子空间接近正交时，$H^T H$ 会丢失弱奇异轴精度。 | ① 将持久学习基 `learn` 升级为 **FP64**；`alpha == 1.0` 时跳过 `mix` 与二次极分解，验证候选正交性后直接写出 `float(W_L R^*)`（发布提速 **2.3×～6.9×**）；② 当 $H^T H$ 存在弱尾谱时启动**单边 Jacobi（`refine_svd_tail`）**直接精修 $HV$，保留合法镜面反射 $O(K)$。 |
| **7** | **并行归约与 `K=2/8/32` 专核**<br>（§6.3） | 建议对齐到 Warp 宽度 32。 | 按 $K^2$ 启动的朴素 Gram 核仅占满极少数 SM；32 列分块核在 $K=8$ 时浪费 75% 通道；`gradient_tiles` 在 $K=2, 8$ 时有 75%/50% 的 Warp 空转。 | ① **确定性 Split-D Gram**：固定切 32 个特征片并行归约，在单块求解核入口按固定次序汇总（快 10×～20× 且无原子乱序误差）；② 针对 **`K <= 2`（按行 Warp 归约）、`2 < K <= 8`（`TileK = 8` 子 Warp 分块）、`K > 8`（`TileK = 32` 全 Warp 分块）** 及梯度核二维铺展专门适配，实现核心档位 100% Warp 满载。 |
| **8** | **紧凑存档与静默宿主诊断**<br>（工程新增） | 未规定在线 PCA 自身状态的二进制存档格式与设备告警通道。 | 整块转储 `workspace` 含 90%+ 临时垃圾内存（20+ MB）且缺乏防篡改校验；设备端 `printf` 会导致寄存器膨胀并污染 GUI 标准输出。 | ① **紧凑小端快照 `SPCA2602`**：仅导出 160 B 头 + 持久基/均值/角度（或未满热启动前缀），稳态仅 **1.08～1.96 MB**，加载前严格验证 FNV-1a64 哈希、计数因果界与基底正交性；② **零设备 `printf`**：统一通过 `Control::warnings` 位掩码与 `pull_diagnostics` 由 Host 侧按需拉取写日志。 |

---

## 2. 性能与数值精度实测报告

所有基准测试均在 **NVIDIA GeForce RTX 2060（Turing SM 7.5，30 SM，FP64:FP32 吞吐比 1:32）**、Windows WDDM、CUDA 13.1 Release 配置下通过独立工程 `test/test-stream-pca` 采集。计时采用 CUDA Events（不含主机数据生成、显存分配与 Profiler 开销）；热启动为 1 次预热 + 5 次独立重置均值，稳态操作均为 10 次预热 + **5 组 × 20 次连续调用均值**。

### 2.1 第一阶段里程碑：验证算法并行化 vs. 纯模板静态化（$D=5000, K=32$）

首轮对照实验在同一负载窗口下比较了动态原型 `A`、仅将形状/超参改为编译期常量的 `B`、以及重写并行圆环 Jacobi 与分块归约核的 `OldC`（`6099a032`）：

| 操作阶段（$D=5000, K=32$） | `A` 动态原型 (ms) | `B` 仅静态模板 (ms) | `OldC` 并行重写 (ms) | `A / B`（纯模板收益） | `A / OldC`（算法重构收益） |
| :--- | ---: | ---: | ---: | ---: | ---: |
| **热启动**（512 行） | 18549.383 | 17916.943 | 745.292 | `1.04×` | **`24.89×`** |
| **单批在线训练**（128 行） | 24.136 | 22.044 | 7.321 | `1.09×` | **`3.30×`** |
| **发布一次变化后的快照** | 29.665 | 29.884 | 6.184 | `0.99×` | **`4.80×`** |
| **万行投影 + 残差 + 解释比**（10,000 行） | 103.786 | 100.625 | 58.652 | `1.03×` | **`1.77×`** |
| **周期训练**（含每 16 次更新自动发布，每批平均） | 24.836 | 25.343 | 8.027 | `0.98×` | **`3.09×`** |

* **核心实证结论**：`A / B` 全线停留在 `0.98× ~ 1.09×`，直接证明了**将调用行数与标量超参硬编码为模板常量并不能加速 GPU 执行**，从而确立了最终版“仅保留内存容量与 `K` 为编译期常量，其余全部恢复动态参数”的接口架构。

### 2.2 第二阶段最终封版实测：`OldC` vs. 新版 `Exact` vs. 默认 `Fast`

第二轮验收在每个形状内部**交替轮换运行 `OldC`（`6099a032`）、新版 `Exact`（`STREAM_PCA_FAST_PATH=0`）与默认新版 `Fast`（`STREAM_PCA_FAST_PATH=1`）**，消除桌面 GPU 跨时段频率波动，同时覆盖 `AttnLSTM` 真实接入维度 **`D = 2688`（Actor `Wico` 层）** 与基准维度 **`D = 5000`**：

#### 1. 核心高维配置（$K = 32$）绝对耗时对比（单位：ms / 次）

| 特征维 $D$ | 操作阶段（$K = 32$） | `OldC` 基线 | 新版 `Exact` | **最终默认 `Fast`** | 相对 `OldC` 加速比 |
| ---: | :--- | ---: | ---: | ---: | ---: |
| **2688**<br>*(Actor Wico)* | 热启动（512 行，仅首次开局一次） | 301.460 | 296.219 | **295.236** | `1.02×` *(读档续跑为 0 ms)* |
| **2688** | 单批在线训练（128 行） | 2.167 | 1.872 | **1.115** | **`1.94×`** |
| **2688** | 发布变化后的显示快照（`alpha=1`） | 2.375 | 1.052 | **1.023** | **`2.32×`** |
| **2688** | **万行活体投影**（10,000 行：坐标 + $r_i$ + $\rho_k$） | 12.336 | 11.598 | **4.986** | **`2.47×`** |
| **2688** | **周期训练**（含每 16 批自动发布，每批均摊） | 2.393 | 1.972 | **1.201** | **`1.99×`** |
| **5000** | 热启动（512 行） | 326.769 | 325.934 | **331.215** | `0.99×` |
| **5000** | 单批在线训练（128 行） | 3.096 | 2.699 | **2.324** | **`1.33×`** |
| **5000** | 发布变化后的显示快照（`alpha=1`） | 2.818 | 1.078 | **1.158** | **`2.43×`** |
| **5000** | **万行活体投影**（10,000 行：坐标 + $r_i$ + $\rho_k$） | 23.082 | 21.465 | **10.832** | **`2.13×`** |
| **5000** | **周期训练**（含每 16 批自动发布，每批均摊） | 3.404 | 2.774 | **2.157** | **`1.58×`** |

#### 2. 六种典型形状（$D \in \{2688, 5000\} \times K \in \{2, 8, 32\}$）综合加速矩阵

下表给出最终默认版 `Fast` 的稳态绝对耗时及相对同窗口 `OldC` 的加速倍数（括号内为 `OldC / Fast`，大于 `1×` 表示提速）：

| $D$ | $K$ | 单批训练 (128行) | 快照发布 (1次) | 周期训练 (每批平均) | 万行投影 (10,000行) |
| ---: | ---: | ---: | ---: | ---: | ---: |
| **2688** | **2** | **0.183 ms** (`1.71×`) | **0.068 ms** (`3.97×`) | **0.211 ms** (`1.93×`) | **2.983 ms** (`0.82×`) |
| **2688** | **8** | **0.546 ms** (`0.93×`) | **0.132 ms** (`3.77×`) | **0.513 ms** (`1.20×`) | **3.689 ms** (`3.31×`) |
| **2688** | **32** | **1.115 ms** (`1.94×`) | **1.023 ms** (`2.32×`) | **1.201 ms** (`1.99×`) | **4.986 ms** (`2.47×`) |
| **5000** | **2** | **0.276 ms** (`1.50×`) | **0.062 ms** (`6.86×`) | **0.300 ms** (`1.62×`) | **5.191 ms** (`0.81×`) |
| **5000** | **8** | **0.857 ms** (`0.91×`) | **0.125 ms** (`5.87×`) | **0.924 ms** (`0.97×`) | **7.048 ms** (`3.23×`) |
| **5000** | **32** | **2.324 ms** (`1.33×`) | **1.158 ms** (`2.43×`) | **2.157 ms** (`1.58×`) | **10.832 ms** (`2.13×`) |

#### 3. 最终版 `Fast` 内部 Kernel 耗时占比归因与边界说明

对 $D=5000, K=32$ 的单次有效调用进行 Nsight Systems 逐核采样，各阶段前三大热点占比如下：
* **热启动**：`large_jacobi` 占 **79.6%**，`burn_gram` 占 **16.6%**，`cooperative_burn_complete` 占 **2.7%**（热启动坚持全 FP64 精确分解以保证初始基底质量；工程上通过 `save_state / load_state` 在续跑时彻底绕开该成本）。
* **在线训练**：`matrix_dots`（批次投影分数与能量）占 **55.4%**，`gradient_tiles`（梯度与均值更新）占 **25.4%**，`split_polar_solve`（6 步耦合 NS 极分解）已从旧版 Jacobi 的 **34.2% 大幅压缩至 11.1%**（且 Split-D Gram `split_d_parts` 仅占 **2.7%**，约 `0.05 ms`）。
* **快照发布（`alpha=1`）**：`split_align_solve`（Procrustes 对齐与正交性守门）占 **87.1%**，`split_d_parts`（交叉内积）占 **8.9%**，`commit_direct` 占 **3.9%**（原本占比超 40% 的第二次极分解已被完全省去）。
* **万行投影**：`matrix_dots`（坐标点积与总能量）占 **83.5%**，新增的输入安全预检核 `validate_rows` 占 **15.7%**（$D=2688$ 下约 `0.88 ms`），`finish_rows`（残差模长）占 **0.7%**。
  * *注*：上表中 $K=2$ 万行投影之所以比 `OldC` 慢约 `0.54 ms`（`0.82×`），正是因为新版新增了 `validate_rows` 独立预检一遍显存（`OldC` 无此保护），以换取“非法或超界输入在改写任何外部输出缓冲区之前被整批原子拒绝”的安全契约；在 $K=8$ 与 $K=32$ 下，专核与快路径点积省下的时间远超预检开销，端到端仍提速 **2.1×～3.3×**。

### 2.3 数值精度验证与智能体共卡预算账本

1. **成对轨迹精度与内存安全**：
   * 在 100 步非平稳旋转漂移流（$D=33, K=8$）上逐步比对 `Fast` 与 `Exact`：子空间投影矩阵 Frobenius 范数差最大仅 **`1.66e-7`**，种群解释方差比 $\rho_k$ 绝对差最大仅 **`1.52e-8`**，`Fast` 显示基正交误差 $\|W_D^T W_D - I_K\|_F \le \mathbf{7.7 \times 10^{-8}}$，全程零告警触发。
   * Debug 与 Release 下的单元回归（含 $\pm 2^{25}$ 强抵消、窗内抵消、$10^{-8}$ 极弱奇异轴、`1048576` 大直流偏置近平面残差、`cap=2e7` 病态步长回退、伪造哈希的非正交损坏存档拦截）及 **Compute Sanitizer `memcheck` 全部零错误通过**。
2. **与 `AttnLSTM` 智能体共卡吞吐影响（RTX 2060）**：
   * 同卡上 8,192 个 `AttnLstm` 网络完成一个完整强化学习周期（10 步前向 + 深度 10 BPTT + GAE）实测耗时 **`40.80 ms`**（24.5 周期/秒）。
   * 采用 `D = 2688 (Wico), K = 32` 默认 `Fast` 配置：即便高频运行（每 4 个智能体周期训练 1 批 PCA、每 8 个周期完成 1 万个活体的全量 32 维投影），串行均摊开销仅为 $\frac{1.201}{4} + \frac{4.986}{8} = \mathbf{0.923\text{ ms/周期}}$，**仅占智能体主训练周期的 `2.26%`**（若按每 8 周期训练、每 32 周期投影，占比更是低至 **`0.75%`**），优于理论文档设定的 `2%–5%` 验收线。

---

## 3. 基本程序框架与《PCA 算法深度解析》算法映射

### 3.1 显存布局与零阻塞设备门控流水线

`stream_pca` 采用 **“宿主轻量描述符 + 调用方持有单一连续显存工作区 + 纯流序（Stream-ordered）设备门控执行”** 架构：

1. **零运行时分配与单一工作区（`detail::Mem`）**：
   调用方通过 `workspace_bytes(s)` 一次性申请对齐的 GPU 显存块并赋给 `s.workspace`。该显存块头部为 `detail::Control` 控制结构，其后紧接持久状态区与瞬态计算暂存区：
   * **持久状态区**（跨调用存活）：`Control`（样本/版本/更新计数、迹 $m_t$、步长 $\eta_t$、漂移量、错误码与告警位掩码）、显示基 `display`（`float[MaxD, K]`）、学习基 `learn`（`double[MaxD, K]`）、显示均值 `dm`（`double[MaxD]`）、学习均值 `lm`（`double[MaxD]`）、上次发布主角余弦 `angles`（`double[K]`），以及热启动未满时的收集区 `burnx`（`float[MaxBurnRows, MaxD]`）。
   * **瞬态暂存区**（单次调用内部复用，不持久化）：Split-D 局部内积切片 `gram_parts`（`double[64, K, K]`）、热启动种子基 `seed`、候选未收缩基 `raw`、回拉候选基 `trial`、候选均值 `sm / tm`、特征分解缓冲 `mat / vec / jacobi`、旋转因子 `cross / rot`、批投影分数 `y`（`double[MaxCapacity, K]`）与行能量 `energy`（`double[2 * MaxCapacity]`）。
2. **无 D2H 同步的设备标志门控**：
   `train` 在同一 `cudaStream_t` 上一次性按序排入“热启动路径 + 在线 Oja 路径 + 条件自动发布路径”的全部 Kernel，**绝不等待 GPU 读回阶段标志**。由首核 `train_stage::begin` 在 GPU 端计算本次输入中有多少行属于热启动收集前缀（`prefix`）、是否恰好凑满热启动边界（`crossing`）、剩余多少行转入在线更新（`online`），后续各核在第一行检查设备控制字（如 `if (!m.h->crossing || m.h->error) return;`），不适用阶段在微秒级空返回；末尾若满足 `updates % publish_every == 0` 则置位 `publishing = 1` 自动触发快照对齐发布。

```mermaid
flowchart TD
    subgraph TRAIN["train(s, x, rows, stream) 异步入队流水线"]
        TB["begin & collect<br>绑定校验 / 有限性检查 / 写入 burnx 前缀"] --> GateCross{"crossing == 1 ?<br>(刚好凑满 burn 行)"}
        GateCross -->|"是"| Burn["burn_mean → burn_gram → warm_solver<br>→ burn_lift → cooperative_burn_complete<br>(产出首版 seed, sm, 初始迹)"]
        GateCross -->|"否 (空返回)"| GateOnline{"online > 0 ?"}
        Burn --> GateOnline
        GateOnline -->|"是"| Online["matrix_dots (scores) → step → gradient_tiles<br>→ split_d_parts + split_polar_solve → retract<br>(产出候选 trial, tm, next_trace, next_eta)"]
        GateOnline -->|"否"| Commit["commit & metadata<br>无错误时原子提交 display/learn/version/updates"]
        Online --> Commit
        Commit --> GatePub{"updates % publish_every == 0 ?"}
        GatePub -->|"是 (publishing=1)"| AutoPub["进入 publish 流水线 (失败置 status=5)"]
    end

    subgraph PUB["publish(s, stream) 显示对齐发布流水线"]
        PB["split_d_parts (correlation: W_Lᵀ W_D)<br>→ split_align_solve (Procrustes R* & 漂移角)"] --> GateAlpha{"s.alpha == 1.0 ?"}
        GateAlpha -->|"是 (默认快路径)"| Direct["正交性守门校验 → commit_direct<br>一步写入 W_D = float(W_L R*), μ_D = μ_L"]
        GateAlpha -->|"否 (0 <= alpha < 1)"| Blend["mix 插值 → split_d_parts + split_polar_solve<br>→ commit 二次极收缩写回"]
        Direct --> PM["metadata: ++version, 更新 drift"]
        Blend --> PM
    end

    subgraph PROJ["project(s, x, rows, ...) 活体只读推理流水线"]
        PRB["begin (检查 version>=1) → validate_rows (溢出/NaN 预检)"] --> PRD["matrix_dots<br>K<=2 按行归约 / K<=8 Tile8 / K>8 Tile32<br>输出 coords 与行总能量 E"]
        PRD --> PRF["finish_rows (近平面重构残差模长 norms)<br>→ energy_ratio (汇总 ratio ρ_k 与分块 P, E)"]
        PRF --> PRS["可选: mean → covariance → spectrum<br>(计算投影批 K 个降序 Rayleigh-Ritz 特征值)"]
    end
```

### 3.2 代码算子与《PCA 算法深度解析》数学公式对照表

| 所属阶段 | 核心 Kernel / 设备函数 | 对应理论文档章节与数学运算 |
| :--- | :--- | :--- |
| **热启动** | `burn_mean` / `burn_gram` | **§1.1 & §6.3**：计算首批均值 $\mu_0 = \frac{1}{B_0}\sum x_i$ 与样本空间中心化 Gram 矩阵 $G_0 = \tilde{X}_0 \tilde{X}_0^T \in \mathbb{R}^{B_0 \times B_0}$。 |
| **热启动** | `large_jacobi` / `small_warm_solve` | **§6.3**：并行圆环调度对称 Jacobi 特征分解 $G_0 = U \Lambda_0 U^T$（$B_0 > 48$ 时按设备能力自动启用跨 SM 协作网格）。 |
| **热启动** | `burn_lift` / `cooperative_burn_complete` | **§3.1 & §4.3**：右奇异方向恢复 $\tilde{X}_0^T U_{:, 1:K}$，特征空间两遍修正 Gram-Schmidt（MGS2）重正交与零空间标准基补全，同时初始化能量迹 $m_0 = \frac{1}{B_0}\operatorname{tr}(G_0)$。 |
| **在线训练** | `matrix_dots<true>` (`matrix_narrow` / `matrix_tiled`) | **§4.1 Mini-batch Oja 第一步**：以旧学习均值中心化 $R_t = X_t - \mathbf{1}\mu_L^T$，计算投影分数 $Y_t = R_t W_L \in \mathbb{R}^{n \times K}$ 与每行残差能量 $E_i = \|r_i\|_2^2$。 |
| **在线训练** | `train_stage::step` | **§4.3 迹归一化自适应步长**：按批次样本数 $n$ 折算保留率 $a_{\text{tr}} = 1 - \gamma^n$，更新 $m_t = (1-a_{\text{tr}})m_{t-1} + a_{\text{tr}}\frac{1}{n}\sum E_i$，取带离群峰值保护的步长 $\eta_t = \min\!\big(\frac{c}{m_t+\epsilon},\; \frac{c_{\max}}{\max_i E_i + \epsilon}\big)$。 |
| **在线训练** | `gradient_tiles` (`matrix_gradient`) | **§1.2 & §4.1 Mini-batch Oja 第二步**：计算无约束子空间更新候选基 $\tilde{W} = W_L + \eta_t (\frac{1}{n} R_t^T Y_t)$，并按批次遗忘权重 $1-(1-a)^n$ 更新慢速 EMA 学习均值 $\mu_L$。 |
| **在线训练** | `split_d_parts` $\to$ `split_polar_solve` $\to$ `retract` | **§4.2 Polar Retraction**：分段并行计算 $M = \tilde{W}^T \tilde{W} \in \mathbb{R}^{K \times K}$；$K=1,2$ 闭式求 $M^{-1/2}$，$K \ge 3$ 默认用盖尔圆门控 6 步耦合 NS（回退 Jacobi）求 $P = M^{-1/2}$；最后由 `retract` 计算 $W_{L,\text{new}} = \tilde{W} P \in \operatorname{St}(d, K)$。 |
| **快照发布** | `split_d_parts` $\to$ `split_align_solve` | **§5.2 Orthogonal Procrustes 对齐与漂移监测**：计算 $H = W_L^T W_D$，恢复最优正交对齐阵 $R^* = U V^T \in O(K)$，提取主角度余弦 $S_{jj} = \cos\vartheta_j$ 与子空间漂移量 $\|W_A W_A^T - W_D W_D^T\|_F^2 = 2K - 2\sum S_{jj}^2$。 |
| **快照发布** | `commit_direct` *(或 `mix` $\to$ 二次 Polar $\to$ `commit`)* | **§5.3 双状态解耦平滑**：`alpha == 1` 时直接发布 $W_D = W_L R^*, \mu_D = \mu_L$；`alpha < 1` 时先混合 $\tilde{W}_D = (1-\alpha)W_D + \alpha W_L R^*$ 再经一次 Polar Retraction 恢复严格正交并推进 `version`。 |
| **活体投影** | `validate_rows` $\to$ `matrix_dots<false>` $\to$ `finish_rows` $\to$ `energy_ratio` | **§6.3 活体只读推理与重影监控**：输出投影坐标 $u_i = W_D^T(\theta_i - \mu_D)$、平面外正交残差模长 $r_i$（近平面显式重构）与整体实时解释方差比 $\rho_k = \frac{\sum \|u_i\|_2^2}{\sum \|\theta_i - \mu_D\|_2^2}$；请求 `eigenvalues` 时额外由 `mean/covariance/spectrum` 输出子空间内 $K \times K$ 样本协方差的降序 Rayleigh-Ritz 特征值（**§3.2**）。 |

---

## 4. 输入、输出与状态码契约参考

### 4.1 公开接口总览

所有接口均位于命名空间 `stream_pca`（头文件 `<common/stream-pca.cuh>`，由 `.cu` 源文件包含）：

| 函数 / 访问器 | 调用端 | 同步属性 | 功能简述 |
| :--- | :--- | :--- | :--- |
| `size_t workspace_bytes(State<C> s)` | Host | 纯计算 | 返回所需显存工作区字节数；形状越界或整数溢出时返回 `0`。 |
| `cudaError_t initialize(State<C> &s, stream)` | Host | 异步入队 | 绑定 `s.d` 与 `s.burn`，异步重置设备控制块（此时 `version == 0`，未就绪）。 |
| `cudaError_t warm_start(State<C> s, x, rows, stream)` | Host | 异步入队 | 向刚初始化的**空实例**一次性提交 `rows == s.burn` 行完成热启动并发布 `version = 1`。 |
| `cudaError_t train(State<C> s, x, rows, stream)` | Host | 异步入队 | 提交 `0 <= rows <= MaxTrainRows` 行训练样本（自动处理热启动跨批收集、在线更新与周期自动发布）。 |
| `cudaError_t publish(State<C> s, stream)` | Host | 异步入队 | 手动将最新学习状态对齐发布为新显示快照（不重置 `updates` 自动发布节拍）。 |
| `cudaError_t project(State<C> s, x, rows, coords, norms, ratio, residual, eigenvalues, stream)` | Host | 异步入队 | 用当前不可变显示快照对 `0 <= rows <= MaxProjectRows` 行做只读投影与残差/解释比诊断。 |
| `double coordinate(State<C> s, row, c)` | Device | 设备内联 | 供任意外部自定义 CUDA Kernel 单线程直接计算某一行在第 `c` 显示轴上的 FP64 坐标。 |
| `cudaError_t pull_diagnostics(s, &out, clear, stream)` | Host | **流同步** | 同步 `stream`，拷回完整状态码、告警位、回退计数、极值与最近一次投影的分母/分子能量，可选清零告警位。 |
| `cudaError_t clear_warnings(State<C> s, stream)` | Host | 异步入队 | 异步清零设备端 `warnings` 位掩码（保留累计回退计数与历史极值）。 |
| `size_t snapshot_max_bytes(const State<C> &s)` | Host | 纯计算 | 查询当前运行时形状序列化存档所需的最大主机缓冲区字节数。 |
| `cudaError_t save_state(s, buf, bytes, &written, stream)` | Host | **流同步** | 同步 `stream` 并将一致的持久状态编码为小端紧凑字节流（`SPCA2602`）。 |
| `cudaError_t load_state(s, buf, bytes, stream)` | Host | **流同步** | 全量校验魔数、长度、FNV-1a64 哈希、计数与基底正交性后，恢复设备状态并同步更新 `s` 的动态参数。 |
| `s.display_basis()` / `principal_cosines(s)` | Host/Device | 返回设备指针 | 分别返回设备端显示基 `float[s.d, K]`（行主序）与最近一次发布的 `double[K]` 主角度余弦首地址。 |
| `s.status()` / `s.warnings()` / `s.version()` / `s.updates()` / `s.samples()` | Device *(或同步后的 Managed Memory)* | 直接解引用 | 读取设备控制块字段；若 `workspace` 由普通 `cudaMalloc` 分配，Host 侧应使用 `pull_diagnostics` 而非直接调用这些解引用方法。 |

### 4.2 输入与输出张量内存布局规约

> [!IMPORTANT]
> **紧凑行跨度契约（Packed Stride）**：所有外部二维数组均采用 **C 行主序（Row-Major）连续存储**。当运行时特征数 `s.d < C::max_d` 时，输入 `x` 与可选输出 `residual` 的行跨度均为**实际特征数 `s.d`**（形状 `[rows, s.d]`），**不需要也禁止补零填充到 `MaxD`**。基矩阵 `display` 的有效形状同样为 `[s.d, K]`（元素 `(f, c)` 位于 `f * K + c`）。

| 接口 | 参数名 | 读写 | 类型与紧凑形状 | 必选 / 可选与边界语义 |
| :--- | :--- | :---: | :--- | :--- |
| `warm_start` / `train` | `x` | 只读 | `const float[rows, s.d]` | `rows > 0` 时必非空；任一元素含 `NaN/Inf` 时置 `status = 1` 并整批回滚（不消费任何前缀）。`train(..., 0)` 允许 `x == nullptr` 且不入队任何工作。 |
| `project` | `x` | 只读 | `const float[rows, s.d]` | `rows > 0` 时必非空；若存在非有限值或任一分量满足 $\|x_{r,f} - \mu_{D,f}\| > \frac{0.5 \cdot \text{FLT\_MAX}}{\sqrt{s.d}}$，`validate_rows` 置 `status = 1` 并在改写任何输出前整批中止。 |
| `project` | `coords` | 只写 | `float[rows, K]` | `rows > 0` 时必非空（`rows == 0` 可传 `nullptr`）；输出样本在当前显示快照下的 $K$ 维投影坐标 $u_i$。 |
| `project` | `norms` | 只写 | `float[rows]` | `rows > 0` 时必非空；输出每行在主子空间外的正交残差欧氏模长 $r_i \ge 0$。 |
| `project` | `ratio` | 只写 | `double[1]` | **始终必非空**（即使 `rows == 0` 也必须有效）；输出本批总体实时解释方差比 $\rho_k \in [0, 1]$（零能量批或 `rows == 0` 时写 `0.0`）。 |
| `project` | `residual` | 只写 | `float[rows, s.d]` | **可选**（默认 `nullptr` 跳过写回）；非空时输出完整的 $D$ 维平面外正交残差向量 $(x_i - \mu_D) - W_D u_i$，且保证开启与否绝不改变 `coords`。 |
| `project` | `eigenvalues` | 只写 | `double[K]` | **可选**（默认 `nullptr` 跳过 3 个谱统计核）；非空时输出当前投影批在显示子空间内中心化总体协方差（除以 `rows`）的 $K$ 个降序 Rayleigh-Ritz 特征值（`rows == 0` 时写 $K$ 个 `0.0`）。 |

* **指针别名与生命周期约束**：同一次调用传入的所有设备指针必须互不重叠（Disjoint），也不可指向 `s.workspace` 内部；在绑定的 `cudaStream_t` 完成该次异步操作前，调用方不得释放或并发覆写这些缓冲区。同一 `workspace` 上的操作须按 Stream 或 `cudaEvent_t` 严格串行化。

### 4.3 事务状态码（`Diagnostics::status`）与快路径告警位（`WarningFlags`）

1. **致命事务状态码 `status`（`0` 为正常，非 `0` 表示当次操作被拦截回滚）**：
   * `0`（**OK**）：操作正常完成并提交。
   * `1`（**Nonfinite / Overflow Risk**）：输入包含 `NaN`、`Inf`，或 `project` 输入超出 FP32 安全输出界。持久状态与输出保持原状，修正输入数据后可直接重试。
   * `2`（**Solver / Binding / Counter Failure**）：Jacobi 64 轮未收敛、候选 Gram 奇异退化、描述符 `s.d/s.burn` 与 `initialize` 绑定值不符，或 64 位计数器耗尽。原持久状态未被破坏。
   * `3`（**Not Ready**）：在尚未完成热启动（`version == 0`）的实例上调用了 `publish` 或 `project`。
   * `4`（**Warm-start on Nonempty State**）：对已经消费过样本（`seen > 0`，哪怕尚在部分收集阶段）的实例调用了 `warm_start`。轨迹保持不变。
   * `5`（**Automatic Publish Failed after Training Committed**）：`train` 的在线学习步**已成功提交**（`seen` 与 `updates` 已推进），但随后的周期自动发布求解失败，旧显示快照维持上一版本不变。**处置规则：切勿重放刚才那批训练数据，仅需单独重试 `publish(s, stream)`**。
2. **非致命快路径回退告警掩码 `warnings`（仅在 `STREAM_PCA_FAST_PATH == 1` 下可能置位，不影响 `status == 0`）**：
   * `WARN_FAST_EXTREME_LARGE (1u)`：某行存在 $|x_f - \mu_f| > \text{fast\_max\_abs}$，该行/批点积已自动回退 FP64。
   * `WARN_FAST_EXTREME_SMALL (2u)`：某非零行的最大残差峰值满足 $0 < \max_f |x_f - \mu_f| < \text{fast\_min\_abs}$，该行/批点积已自动回退 FP64。
   * `WARN_FAST_NS_DOMAIN_FALLBACK (4u)`：候选 Gram 越出盖尔圆安全区间 $[0.15, 2.20]$，本次极分解已同核自动回退 Jacobi。
   * `WARN_FAST_NS_RESIDUAL_FALLBACK (8u)`：6 步耦合 NS 后正交残差未达 $10^{-10}$，本次极分解已同核自动回退 Jacobi。

---

## 5. 程序可配置参数全集（默认行为、可选行为与配置方式）

### 5.1 全局编译期宏（Preprocessor Macro）

在包含 `<common/stream-pca.cuh>` 之前定义（或通过 CMake `target_compile_definitions` 传入）。**注意 C++ 单一定义规则（ODR）：同一个可执行文件或动态库内的所有编译单元必须使用相同的宏取值**。

| 宏名称 | 默认值与默认行为 | 可选值与可选行为 | 核心区别与适用场景 |
| :--- | :--- | :--- | :--- |
| `STREAM_PCA_FAST_PATH` | **`1`（默认开启受保护简化快路径）**：<br>• FP64 减均值 + FP32 分块 `fmaf` 点积（配幅值窗回退 + 逐坐标相消 FP64 复算 + 近平面精算）；<br>• $K \ge 3$ 极分解采用盖尔圆门控 6 步 FP64 耦合 NS（越界同核回退 Jacobi）。 | **`0`（强制无条件原始精确路径）**：<br>• 全链路共享内存与寄存器均采用 IEEE-754 **FP64** 点积乘加；<br>• $K \ge 3$ 极分解无条件执行块内并行圆环 **Jacobi** 特征分解；<br>• 不触发任何 `WARN_FAST_*` 标志。 | 在常规神经网络权重流下，两者 100 步子空间误差仅 $10^{-7}$ 量级，但 **`1` 在消费级显卡上投影与训练快 `1.6×~2.5×`**。生产仿真保持默认 `1`；仅在需要无启发式纯 FP64 学术严格对标或回归对照测试时编译 `0`。 |

### 5.2 编译期模板容量参数（`stream_pca::Config`）

配置方式：`using MyCap = stream_pca::Config<MaxD, K, MaxTrainRows, MaxProjectRows, MaxBurnRows>;`

| 模板形参 | 默认值 | 约束条件 | 作用与选型差异说明 |
| :--- | :---: | :---: | :--- |
| `MaxD` | *必填* | `MaxD >= K` | 特征维度最大容量。若只观测固定层（如 `Wico` 2688），直接设为 `2688` 以最小化显存占用。 |
| `K` | *必填* | `K >= 1` | **保留的主子空间维数，同时决定 GPU 核函数微架构几何**：<br>• `K = 1, 2`：零共享内存按行 Warp 归约 + 闭式极分解/对齐（速度极快，适合纯 1D/2D 视图）；<br>• `K = 8`（涵盖 `3..8`）：`TileK = 8` 子 Warp 分块核 + 64 线程块内求解（适合 2D 视图 + 高维残差预警，兼顾低开销与强表达力）；<br>• `K = 32`（涵盖 `> 8` 按 32 分块）：`TileK = 32` 全 Warp 分块核 + 256 线程块内求解（适合高维在线采样与离线 PaCMAP 对照）。 |
| `MaxTrainRows` | `256` | `> 0` | 单次 `train` 允许传入的最大样本行数上限。 |
| `MaxProjectRows` | `16384` | `> 0` | 单次 `project` 允许传入的最大活体行数上限（与 `MaxTrainRows` 的较大值决定 `y` 和 `energy` 工作区大小；采用分块轮询投影时可缩至 `2048` 节省数 MB 显存）。 |
| `MaxBurnRows` | `512` | `>= 2` | 热启动最大样本容量上限（决定 `burnx` 与 $B_0 \times B_0$ 热启动特征分解暂存大小）。 |

### 5.3 运行时实例参数与超参数（`stream_pca::State<C>` 成员变量）

配置方式：在声明 `stream_pca::State<MyCap> s;` 后直接赋值修改。其中 **`s.d` 与 `s.burn` 必须在计算 `workspace_bytes(s)` 和调用 `initialize(s)` 之前设好**（初始化后锁定，除非重新 `initialize` 或 `load_state`）；**其余调度与超参数均可在任意两次调用之间动态调整**，无需重新分配显存。

| 字段名 | 默认值 | 合法范围 | 默认行为 vs. 调整后的可选行为差异 |
| :--- | :---: | :---: | :--- |
| `d` | `C::max_d` | `[C::k, C::max_d]` | 实际紧凑特征维数。设为 `< MaxD` 时，允许同一大容量模板实例处理较窄的特征子集，外部输入按 `d` 紧凑排列。 |
| `burn` | `C::max_burn_rows` | `[2, C::max_burn_rows]` | 热启动样本门槛 $B_0$。默认攒满 `512` 行做首次精确分解发布 `version = 1`；调小（如 `128`）可加快开局出图并缩短热启动耗时（$O(B_0^3)$），但初始子空间统计方差增大。 |
| `publish_every` | `16` | `>= 0` | **自动发布节拍**：默认每 `16` 次成功在线训练自动在流尾对齐发布新版显示快照；设为 **`0` 则关闭自动发布**，完全由宿主按渲染帧或固定物理时钟手动调用 `publish(s, stream)`。 |
| `alpha` | `1.0` | `[0.0, 1.0]` | **显示快照平滑系数 $\alpha_{\text{vis}}$**：<br>• **默认 `1.0`（推荐）**：消除虚假内部旋转（Procrustes）后零滞后直切最新主子空间，并**触发 Host 短路省去二次 Polar 分解**（发布快 ~2.4×）；<br>• **可选 `(0.0, 1.0)`（如 `0.25`）**：当发布间隔极长或物种剧烈突变导致帧间真实主子空间倾角跳变明显时，开启指数阻尼平滑过渡，此时自动走完整的 `mix + 二次 Polar` 慢路径（设为 `0.0` 则冻结显示基）。 |
| `forgetting` | `1e-5` | `[0.0, 1.0]` | **单样本均值 EMA 遗忘率 $a$**：批次大小 $n$ 下等效权重为 $1-(1-a)^n$。默认 `1e-5` 对应约 6.9 万个死亡事件的均值半衰期，适合追踪宏观演化漂移；种群快速突变期可调大至 `1e-4 ~ 1e-3`，设为 `0` 则锁定热启动初始均值。 |
| `gamma` | `0.999` | `[0.0, 1.0]` | **单样本能量迹保留因子 $\gamma$**：用于平滑步长分母中的协方差总迹估计 $m_t$（稳态有效样本窗口约 1999 个样本），通常保持默认即可。 |
| `step` | `0.02` | `(0, DBL_MAX]` | **迹归一化基础无量纲步长 $c$**：决定稳态子空间追踪灵敏度（$\eta_t \le \frac{c}{m_t+\epsilon}$）。调大（如 `0.05`）追踪漂移更快但随机噪声略增；调小（如 `0.005`）基底更平稳。 |
| `cap` | `0.1` | `(0, DBL_MAX]` | **单步离群保护上限 $c_{\max}$**：强制 $\eta_t \cdot \max_i \|r_i\|_2^2 \le c_{\max}$，防止单个权重爆炸的异常死亡个体一脚踢飞整个主子空间，同时保证候选基落在 Newton-Schulz 快速收敛域内。 |
| `epsilon` | `1e-24` | `(0, DBL_MAX]` | 步长分母防除零保护常数（样本全为常数零方差时将步长安全限制为零步）。 |
| `fast_max_abs`<br>`fast_min_abs` | `1e4`<br>`1e-6` | `0 < min <= max` | 快路径点积的行级安全幅值窗口 $[\tau_{\min}, \tau_{\max}]$。神经网络权重通常在 $[-10, 10]$ 内，无需改动；若输入特征物理量纲极大或极小，可按特征典型标准差同比例平移该窗口以避免频繁触发回退告警。 |

---

## 6. `ecoSim` 上层接入最简四步定式（最佳实践与完整示例）

结合 [attn-lstm-implementation-v3.md](attn-lstm-implementation-v3.md) 的网络结构与共卡性能评估，接入 `ecoSim` 时**无需修改 `stream-pca.cuh` 内核，也不必引入复杂的多 Stream 抢占调度**，直接采用以下四步极简定式即可将单帧 GPU 停顿控制在 **`~1 ms`**、总吞吐损失压在 **`< 2.5%`**：

1. **定特征与单实例容量**：剔除不直接决定存活行为的 Critic（833 维）与各层偏置，只取 **Actor 的 LSTM 三门核心权重矩阵 `Wico`（单智能体内连续 `2688` 个 `float`）**，既覆盖记忆/生理/注意力三路汇聚咽喉，又天然免去跨层尺度加权。根据下游需求固定实例化 `K = 8`（仅实时 2D 散点 + 高维残差染色）或 `K = 32`（联动 32 维新颖性采样器）。
2. **死亡攒批异步训练**：预分配 `[128, 2688]` 紧凑设备缓冲。智能体死亡时，将其稳定版本的 `2688` 个 `Wico` 权重拷入槽位；每攒满 `128` 个死亡事件调用一次 `train(pca, d_death_batch, 128, sim_stream)`（耗时 `0.5~1.2 ms`，每 16 批自动对齐发布新快照）。
3. **活体分块轮询投影（削平尾延迟 + 精确汇总全局 $\rho_k$）**：将 `MaxProjectRows` 设为 `2048`，不要在同一帧一次性投影 10,000 个活体。固定同一显示 `version` 期间，每个周期轮询收集最多 `2048` 个活体的 `Wico` 切片调用 `project`（单次仅 `~0.7–1.0 ms`），并紧跟一条 16 字节异步拷贝记录该分块的 `(last_proj_energy, last_total_energy)`；轮询完一圈后用 $\frac{\sum P_b}{\sum E_b}$ 计算无偏全局解释方差比 $\rho_k$。
4. **存档免热启动续跑与低频宿主日志**：仿真保存/加载存档时直接调用 `save_state` / `load_state`（稳态仅 `1.08 MB`），读档后零热启动延迟无缝续跑；不在每帧热路径同步 GPU，仅在低频 UI 统计刷新（如每秒 1 次）或存档点调用 `pull_diagnostics` 检查并向宿主日志写入告警或错误。

### 完整接入参考代码（CUDA C++17）

```cuda
#include <common/stream-pca.cuh>
#include <cstdio>
#include <vector>

// 第 1 步：固定容量（Actor Wico = 2688 维，K = 32 维子空间，训练批上限 128，分块投影上限 2048）
using EcoPcaCap = stream_pca::Config<2688, 32, 128, 2048, 512>;

struct EcoPcaTracker {
  stream_pca::State<EcoPcaCap> pca{};
  double *d_dummy_ratio = nullptr; // project 必传的设备端单标量分块比值输出

  // 初始化（新开局调用 init，读档续跑则在分配 workspace 后直接调用 load_from_archive）
  cudaError_t init(cudaStream_t stream) {
    pca.d = 2688;
    pca.burn = 512;
    pca.publish_every = 16; // 每 16 批（2048 次死亡）自动对齐更新一次显示坐标系
    pca.alpha = 1.0;        // 默认短路直切，省去二次极分解
    pca.bytes = stream_pca::workspace_bytes(pca);
    if (!pca.bytes) return cudaErrorInvalidValue;

    cudaError_t e = cudaMalloc(&pca.workspace, pca.bytes);
    if (e != cudaSuccess) return e;
    e = cudaMalloc(&d_dummy_ratio, sizeof(double));
    if (e != cudaSuccess) return e;
    return stream_pca::initialize(pca, stream);
  }

  void destroy() {
    if (d_dummy_ratio) cudaFree(d_dummy_ratio);
    if (pca.workspace) cudaFree(pca.workspace);
    d_dummy_ratio = nullptr;
    pca.workspace = nullptr;
  }

  // 第 2 步：死亡事件攒满 batch_rows (如 128) 个紧凑 Wico 切片 [batch_rows, 2688] 时提交学习
  // 注：前 4 批（4 * 128 = 512 行）将由内部自动收集并在第 4 批触发热启动发布 version = 1
  cudaError_t on_death_batch(const float *d_death_wico, int batch_rows,
                             cudaStream_t stream) {
    return stream_pca::train(pca, d_death_wico, batch_rows, stream);
  }

  // 第 3 步：分块轮询投影活体（例如每次 chunk_rows <= 2048 行），异步记录分块分子/分母能量
  // host_chunk_pe 建议指向 Pinned Memory 中的 double[2]，在同一显示 version 的一轮轮询结束后同步汇总
  cudaError_t project_alive_chunk(const float *d_alive_wico, int chunk_rows,
                                  float *d_coords_out, float *d_residual_norms_out,
                                  double *pinned_chunk_pe_out,
                                  cudaStream_t stream) {
    cudaError_t e = stream_pca::project(pca, d_alive_wico, chunk_rows,
                                        d_coords_out, d_residual_norms_out,
                                        d_dummy_ratio, nullptr, nullptr, stream);
    if (e != cudaSuccess || !pinned_chunk_pe_out) return e;
    // 零阻塞异步拷出本分块的 (last_proj_energy, last_total_energy) 共 16 字节
    return cudaMemcpyAsync(pinned_chunk_pe_out,
                           &pca.control()->last_proj_energy,
                           2 * sizeof(double), cudaMemcpyDeviceToHost, stream);
  }

  // 一轮分块全部完成后（已流同步），由各分块能量精确计算全局解释方差比 ρ_k = ΣP / ΣE
  static double compute_global_explained_ratio(const double (*chunk_pe)[2],
                                               int num_chunks) {
    double sum_p = 0.0, sum_e = 0.0;
    for (int i = 0; i < num_chunks; ++i) {
      sum_p += chunk_pe[i][0];
      sum_e += chunk_pe[i][1];
    }
    return sum_e > 0.0 ? (sum_p < sum_e ? sum_p / sum_e : 1.0) : 0.0;
  }

  // 第 4 步（A）：低频健康巡检与宿主日志输出（如每秒 1 次，切勿每帧调用）
  cudaError_t poll_and_log(cudaStream_t stream) {
    stream_pca::Diagnostics diag{};
    cudaError_t e = stream_pca::pull_diagnostics(pca, &diag, /*clear=*/true, stream);
    if (e != cudaSuccess) return e;

    if (diag.status == 5) {
      // 训练已成功提交但自动发布失败：切勿重放训练批，单独重试一次发布即可
      std::fprintf(stderr, "[ecoSim][PCA] Auto-publish failed; retrying publish.\n");
      return stream_pca::publish(pca, stream);
    }
    if (diag.status != 0 && diag.status != 3) {
      std::fprintf(stderr, "[ecoSim][PCA][ERROR] Transaction status=%d at seen=%llu\n",
                   diag.status, diag.seen);
    }
    if (diag.warnings != stream_pca::WARN_NONE) {
      std::fprintf(stderr,
                   "[ecoSim][PCA][WARN] Fast-path fallback mask=0x%x (total=%u, "
                   "max_abs=%.3g, min_peak=%.3g, min_gersch=%.3g)\n",
                   diag.warnings, diag.fallback_count, diag.max_abs_centered,
                   diag.min_nonzero_row_peak, diag.min_ns_gerschgorin);
    }
    return cudaSuccess;
  }

  // 第 4 步（B）：仿真存档导出与读档免热启动续跑（稳态仅约 1.08 MB）
  cudaError_t save_to_archive(std::vector<unsigned char> &out_blob,
                              cudaStream_t stream) const {
    size_t cap = stream_pca::snapshot_max_bytes(pca), written = 0;
    if (!cap) return cudaErrorInvalidValue;
    out_blob.resize(cap);
    cudaError_t e = stream_pca::save_state(pca, out_blob.data(), out_blob.size(),
                                           &written, stream);
    if (e == cudaSuccess) out_blob.resize(written);
    return e;
  }

  cudaError_t load_from_archive(const void *blob, size_t blob_bytes,
                                cudaStream_t stream) {
    return stream_pca::load_state(pca, blob, blob_bytes, stream);
  }
};
```
