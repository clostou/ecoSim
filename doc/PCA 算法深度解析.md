# 在线主成分分析与流形子空间追踪：从离线基准到生态仿真工程实践

> **文档定位**：原理解释（Explanation）与系统架构参考
> **目标读者**：具备线性代数、机器学习与高性能数值计算（C++/CUDA）背景的算法及系统工程师
> **核心主线**：以“认知问题链”串联标准 PCA、精确增量更新、Oja/Krasulina 随机近似、流形收缩（QR / Polar Retraction）、动态基底对齐，最终落地于万级神经网络智能体生态模拟（ecoSim）的实时 1–32 维 CUDA 降维与离线全量 PaCMAP 可视化。

[toc]

## 认知链导读与章节地图

读完一篇好的原理专著，章节的推进顺序应当恰好回应读者在脑中依次冒出的疑问。本文不是把 9 个算法名词机械罗列成词典，而是按下面这条完整的认知问题链逐层展开：

| 章节 | 回应的核心问题 | 覆盖算法与概念 | 章节功能 | 
| ----- | ----- | ----- | ----- | 
| **导论：厘清边界与统一符号** | 市面上这么多“在线 PCA”名词，哪些是问题域、哪些是具体算法、彼此怎么重叠？ | 全局分类谱系、统一数学符号表 | 建立认知框架 | 
| **第一章：离线基准与精确增量更新的边界** | 批量 PCA 为什么在流式数据上失效？精确的在线统计与特征分解修正能走多远？ | 1\. 标准 PCA；2. 在线（增量）PCA；精确 EMA 均值与协方差递推；3. Rank-one EVD update；截断增量 SVD | 建立基准与问题引入 | 
| **第二章：一维随机近似与非平稳流适配** | 如何放弃显式协方差，把单步开销压到 $O(D)$？数据非零均值且随时间漂移时怎么办？ | 4\. Oja 与 Krasulina 算法；5. EMA 更新均值 + Oja 第一主成分 | 突破复杂度与现实约束 | 
| **第三章：从单向量到多主成分与流形子空间** | 同时跑 $k$ 个 Oja 为何会坍缩？为什么把目标从“找有序向量”升维到“追踪子空间”更稳健？ | 6\. Oja + Gram-Schmidt 正交化与 Sanger/GHA；7. 在线多主成分分析（Online k-PCA / Subspace Tracking） | 视角升维与概念重构 | 
| **第四章：矩阵化并行、流形收缩与自适应步长** | 瞬时样本噪声大、$D \times D$ 协方差存不下、正交性会漂移、步长难调，怎么一次根治？ | 8\. 多维 / k-top Oja（不含/含 EMA 协方差）；9. k-top Oja + QR / Polar Retraction + 自适应学习率 | 收敛到工业级稳健形态 | 
| **第五章：动态基底漂移、对齐与版本管理** | 在线基底一直在缓慢旋转，如何保证下游可视化画面不闪烁、坐标变化可解释？ | 四项漂移分解、Orthogonal Procrustes 对齐、学习/显示双状态解耦、历史坐标近似转换 | 打通算法到系统的桥梁 | 
| **第六章：工程实践——生态模拟下的实时与离线双轨可视化** | 面对一万个 5000 参神经网络智能体，如何用 CUDA 做 1–32 维实时监控，并用离线全量 PCA + PaCMAP 重建演化史？ | ecoSim 双轨架构、CUDA $k=1\text{–}2$ 与 $k=3\text{–}32$ 实现、三层采样与异步落盘、离线 PaCMAP 与定量评估 | 工程落地与决策指南 | 
| **附录：全文符号与算子对照表** | 阅读各章公式时，如何快速查阅特定符号的维度、含义以及跨章复用符号的区别？ | 基础统计、流形算子、步长监控、生态与 PaCMAP 符号及消歧说明 | 快速查阅参考 | 

## 导论：先厘清概念边界，再统一符号

工程团队在调研在线降维时，最容易陷入名词迷宫：标准 PCA、在线 PCA、Rank-one EVD、Oja、Krasulina、Gram-Schmidt、子空间追踪、k-top Oja、QR Retraction、Polar Retraction……它们常被并列写在一张调研清单上，但**它们并不处在同一个抽象层级**。

按本质拆解，这些概念分属三个清晰层次：

1. **问题域总称（并非单一算法）**：**在线（增量）PCA**与**在线多主成分分析（Online k-PCA / Online Subspace Tracking）**定义的是“在流式约束下持续维护低维主结构”这一类问题。两者的细微边界在于：Online k-PCA 更强调恢复**按特征值降序排列的单个特征向量**，而 Online Subspace Tracking 只强调追踪**张成前** $k$ **维主子空间的任意一组标准正交基**。

2. **两条底层求解路线**：

   * **精确代数路线**：代表为 **Rank-one EVD update** 与工程截断版**增量 SVD（Incremental SVD）**。它维护显式矩阵因子，新样本到来时做确定性代数分解修正。

   * **随机近似路线**：起点为 **Oja / Krasulina 算法**。它放弃特征分解，把 PCA 转化为球面或流形上的期望优化，用一阶随机梯度逐步逼近。

3. **Oja 家族在四个正交维度上的模块化演进**：后续的 EMA 均值、Gram-Schmidt、多维 Oja、EMA 协方差、QR/Polar Retraction 与自适应学习率，并不是互不相干的新算法，而是围绕 Oja 逐步装配的工程模块。

```mermaid
flowchart TD
    Root["1. 标准 PCA (批量离线基准)"] --> Prob["2 & 7. 在线 PCA / 在线子空间追踪 (问题域总称)"]
    Prob --> AlgPath["路线 A: 精确代数更新"]
    Prob --> StochPath["路线 B: 随机近似 / 流形一阶优化"]

    AlgPath --> ExactCov["精确 EMA 均值与协方差递推"]
    ExactCov --> Rank1["3. Rank-one EVD update (全量 O(D^2)/O(D^3))"]
    Rank1 --> IncSVD["截断增量 SVD / Brand (低秩 O(Dk+k^3))"]

    StochPath --> Oja1D["4. Oja / Krasulina (一维 O(D))"]
    Oja1D --> EMAMean["5. + EMA 去中心化 (适配非平稳漂移)"]
    EMAMean --> MultiDim["扩展至 k 维: 解决多向量坍缩"]

    MultiDim --> Ordered["有序特征向量: 6. Oja + Gram-Schmidt / Sanger"]
    MultiDim --> Subspace["子空间矩阵化: 8. k-top Oja (单样本 / EMA 协方差 / Mini-batch)"]

    Ordered --> Retract["9. 流形收缩 + 自适应步长"]
    Subspace --> Retract
    Retract --> QR["QR Retraction (有序 / CholeskyQR2)"]
    Retract --> Polar["Polar Retraction (最小帧间旋转 / 零符号闪烁)"]
    Retract --> Adapt["自适应学习率 (AdaOja / EMA-AdaOja / 迹归一化)"]


```

为保证全文公式连贯、无歧义，所有章节统一采用下表符号：

| 符号 | 维度 / 类型 | 含义 | 
| ----- | ----- | ----- | 
| $D$ | 正整数 | 原始输入特征维度（例如神经网络参数量 $D = 5000$） | 
| $k$ | 正整数 | 保留的主成分维度（$1 \le k \ll D$） | 
| $x_t$ | $\mathbb{R}^D$ | 第 $t$ 步到达的样本向量 | 
| $\mu_t$ | $\mathbb{R}^D$ | 第 $t$ 步的在线均值估计 | 
| $\delta_t, r_t$ | $\mathbb{R}^D$ | 相对旧均值的偏差 $\delta_t = x_t - \mu_{t-1}$；相对当前均值的残差 $r_t = x_t - \mu_t$ | 
| $\Sigma, C_t$ | $\mathbb{R}^{D \times D}$ | 总体协方差矩阵与第 $t$ 步经验/EMA 协方差矩阵 | 
| $\lambda_1 \ge \dots \ge \lambda_D \ge 0$ | 标量 | 协方差矩阵按降序排列的特征值 | 
| $w_t$ | $\mathbb{R}^D$ | 第一主方向估计（理想状态下 $\Vert{}w_t\Vert{}_2 = 1$） | 
| $W_t$ | $\mathbb{R}^{D \times k}$ | 前 $k$ 维正交基矩阵（位于 Stiefel 流形 $\operatorname{St}(D, k) = \{W : W^T W = I_k\}$） | 
| $u_t = W_t^T (x_t - \mu_t)$ | $\mathbb{R}^k$ | 样本在 $k$ 维主子空间中的投影坐标 | 
| $\gamma \in (0, 1),\, a = 1 - \gamma$ | 标量 | EMA 遗忘因子（旧状态权重为 $\gamma$，新样本权重为 $a$） | 
| $\eta_t > 0$ | 标量 | 随机近似更新步长（学习率） | 

> 以上为贯穿全篇的核心主符号；各章推导、流形收缩、Procrustes 对齐与生态仿真中引入的完整符号及复用消歧，详见文末**附录：全文符号与算子对照表**。

## 第一章：离线基准与精确增量更新的边界

本章回答两个基础问题：标准 PCA 在数学上到底优化什么、为何在流式数据上失效？如果我们沿着经典线性代数的思路做精确在线更新，会撞上哪面工程墙？

### 1.1 标准 PCA：方差最大化与最小重构误差

给定一组中心化后的 $N$ 条样本 $\{x_i - \mu\}_{i=1}^N$，其经验协方差矩阵为 $C = \frac{1}{N} \sum_{i=1}^N (x_i - \mu)(x_i - \mu)^T$。标准 PCA 寻找一组 $k$ 维标准正交基 $W \in \mathbb{R}^{D \times k}$，使投影后的总方差最大：

$$
\max_{W^T W = I_k} \operatorname{tr}(W^T C W)
$$

这一目标与“最小化线性重构均方误差”完全等价：

$$
\min_{W^T W = I_k} \frac{1}{N} \sum_{i=1}^N \big\Vert{}(x_i - \mu) - W W^T (x_i - \mu)\big\Vert{}_2^2
$$

由于协方差矩阵 $C$ 对称半正定，它拥有实正交特征分解 $C = U \Lambda U^T$。最优解由前 $k$ 个最大特征值对应的特征向量张成，即 $W^* = U_{:, 1:k}$。在数值实现中，离线批量计算通常直接对中心化数据矩阵 $\tilde{X} \in \mathbb{R}^{N \times D}$ 执行经济型 SVD（$\tilde{X} = U_X S V^T$），取 $W^* = V_{:, 1:k}$，避免显式构造 $\tilde{X}^T \tilde{X}$ 导致条件数平方级恶化。

标准 PCA 是所有在线方法的精度标尺，但它的资源开销在流式场景下直接失控：显式构造协方差加特征分解耗时 $O(ND^2 + D^3)$，经济型 SVD 耗时 $O(\min(ND^2, N^2 D))$，且必须持有全量数据或 $O(D^2)$ 矩阵。面对无限到达的样本流、上千维的输入空间，以及随时间缓慢漂移的数据分布，批量重算不可行。

### 1.2 在线统计基石：指数加权均值与协方差的精确递推

进入在线（增量）PCA 后，系统每步只能看到新样本 $x_t$，并且通常需要遗忘久远的历史以追踪分布变化。设定遗忘因子 $\gamma \in (0, 1)$ 与新样本权重 $a = 1 - \gamma$，初始化 $\mu_1 = x_1, C_1 = 0$。

均值的指数移动平均（EMA）更新非常直接：

$$
\delta_t = x_t - \mu_{t-1}, \qquad \mu_t = \mu_{t-1} + a \delta_t
$$

协方差的递推则隐藏着一个工程上极易写错的细节。如果把旧分布的整体权重乘以 $\gamma$、新样本权重设为 $a$，在中心从 $\mu_{t-1}$ 移动到 $\mu_t$ 时，旧分布内部的一阶中心矩为零，由平行轴定理可得：

$$
C_t = \gamma \big(C_{t-1} + a^2 \delta_t \delta_t^T\big) + a \gamma^2 \delta_t \delta_t^T
$$

合并同类项，得到指数加权协方差的**精确递推公式**：

$$
\boxed{C_t = \gamma C_{t-1} + a \gamma \, \delta_t \delta_t^T}
$$

等价写法为 $C_t = \gamma C_{t-1} + a (x_t - \mu_{t-1})(x_t - \mu_t)^T$。很多工程代码习惯直接写 $C_t = \gamma C_{t-1} + a (x_t - \mu_t)(x_t - \mu_t)^T$，但这只是对各时刻残差外积做 EMA，并非所有历史样本相对于当前均值 $\mu_t$ 的精确中心二阶矩。若坚持用当前残差 $r_t = x_t - \mu_t = \gamma \delta_t$ 书写，精确新增项应为 $\frac{a}{\gamma} r_t r_t^T$。

同理，当数据以批次形式到达（新批次均值 $m$、批内中心协方差 $B$、批次总权重 $a$）时，精确合并公式为：

$$
C' = \gamma C + a B + a \gamma (m - \mu)(m - \mu)^T
$$

关于遗忘速度，三个常用统计量不可混为一谈：

* **半衰期**：权重衰减为一半所需步数 $h = \frac{\ln 0.5}{\ln \gamma}$；

* **时间常数**：$\tau \approx \frac{1}{1 - \gamma}$；

* **稳态有效样本量**（独立同分布权重口径）：$N_{\text{eff}} = \frac{1 + \gamma}{1 - \gamma}$。

| 遗忘因子 $\gamma$ | 新样本权重 $a = 1-\gamma$ | 半衰期（事件数） | 稳态有效样本量 $N_{\text{eff}}$ | 
| ----- | ----- | ----- | ----- | 
| 0.900 | 0.100 | 6.58 | 19 | 
| 0.990 | 0.010 | 68.97 | 199 | 
| 0.999 | 0.001 | 692.80 | 1999 | 

若希望按物理仿真时间而非事件次数遗忘，可设 $\gamma_t = e^{-\Delta t / \tau}$，但同一仿真步内到达的多个事件必须按批次权重合并，不能因为 $\Delta t = 0$ 就令其权重归零。若需等权统计全历史，只需取 $a_t = 1/t$ 与 $\gamma_t = (t-1)/t$，上述精确递推依然成立。

### 1.3 精确代数路线：Rank-one EVD update 与截断增量 SVD

由上节可知，新样本对协方差矩阵的影响是一个对称秩一扰动：

$$
C_t = \gamma C_{t-1} + \rho v_t v_t^T \qquad (\rho = a\gamma,\; v_t = \delta_t)
$$

假设上一时刻已知完整特征分解 $C_{t-1} = Q \Lambda Q^T$，令 $z = Q^T v_t$，则 $C_t = Q (\gamma \Lambda + \rho z z^T) Q^T$。问题转化为求“对角矩阵 + 秩一外积”的特征分解（Bunch-Nielsen-Sorensen / Gu-Eisenstat 算法）。

根据矩阵行列式引理，非退化的新特征值 $s$ 满足**久期方程（Secular Equation）**：

$$
f(s) = 1 + \rho \sum_{i=1}^D \frac{z_i^2}{\gamma \lambda_i - s} = 0
$$

对于正秩一扰动（$\rho > 0$），新旧特征值满足严格的**交错性质**：$\gamma \lambda_i \le s_i \le \gamma \lambda_{i-1}$。每个根都落在确定的单调区间内，可用有理插值法在极少步内求到机器精度。得到 $s_j$ 后，新特征向量拥有闭式解：

$$
h_j = (\gamma \Lambda - s_j I)^{-1} z, \qquad q_j^{\text{new}} = Q \frac{h_j}{\Vert{}h_j\Vert{}_2}
$$

**为何它在高维工程中触及天花板？**
尽管 Rank-one EVD 在数学上极为优雅，但它存在三个硬伤：

1. **内存墙与算力墙**：必须维护完整的 $Q \in \mathbb{R}^{D \times D}$（$O(D^2)$ 内存），更新全体特征向量 $Q_{\text{new}} = Q H$ 的朴素矩阵乘法代价高达 $O(D^3)$。

2. **数值退化处理复杂**：当 $\vert{}z_i\vert{} \approx 0$ 或相邻特征值几乎重合（$\lambda_i \approx \lambda_{i+1}$）时，直接求 $(\gamma \Lambda - s_j I)^{-1} z$ 会发生灾难性相消，必须先用 Givens 旋转做严格降阶（Deflation）。

3. **只保留 Top-**$k$ **无法精确封闭**：如果截断掉后 $D - k$ 个特征向量，那些被丢弃的方向在未来可能因分布漂移重新崛起为主方向，截断后的更新不再等价于精确 EVD。

**精确路线的实用妥协：截断增量 SVD（Brand 算法）**
在低中维高精度场景下，工程上通常放弃完整 Rank-one EVD，改用秩-$k$ 截断增量 SVD：只保留 $W \in \mathbb{R}^{D \times k}$ 与奇异值对角阵 $S \in \mathbb{R}^{k \times k}$。新样本到来时，将其拆分为子空间内投影 $p = W^T v_t$ 与正交残差 $e = v_t - W p$，构造一个 $(k+1) \times (k+1)$ 的极小核心矩阵做精确 SVD，再截断回前 $k$ 维。单步复杂度降至 $O(Dk + k^3)$，但它仍需维护奇异值缩放逻辑，且在超高维高并发流下不如一阶随机方法轻便。

## 第二章：一维随机近似与非平稳流适配

为了彻底甩掉 $O(D^2)$ 内存和显式特征分解，我们切换范式：不再“先算协方差再分解”，而是把求主成分写成在线优化问题，每来一个样本直接微调主方向向量。

### 2.1 Oja 与 Krasulina 算法：从瑞利商优化到随机幂迭代

先聚焦第一主成分（$k = 1$）。它的等价优化目标是最大化瑞利商（Rayleigh Quotient）：

$$
\max_{w \in \mathbb{R}^D \setminus \{0\}} R(w) = \frac{w^T \Sigma w}{w^T w}
$$

对 $R(w)$ 直接求梯度，可得：

$$
\nabla R(w) = \frac{2}{\Vert{}w\Vert{}_2^2} \left(\Sigma w - \frac{w^T \Sigma w}{\Vert{}w\Vert{}_2^2} w\right)
$$

两条经典的一维随机更新律由此诞生：

* **Krasulina 算法（1969）**：直接用单样本外积 $r_t r_t^T$ 替代 $\Sigma$，将常数 $2$ 吸收进步长 $\eta_t$，得到瑞利商的随机梯度上升：

$$
w_{t+1} = w_t + \eta_t (w_t^T r_t) \left(r_t - \frac{w_t^T r_t}{\Vert{}w_t\Vert{}_2^2} w_t\right)
$$

几何直觉极为纯粹：括号中的向量与 $w_t$ **严格正交**。Krasulina 本质上是在以 $w_t$ 为半径的球面切空间里迈出一步。

* **Oja 算法（1982）**：从带显式归一化的随机幂迭代（归一化 Hebbian 规则）出发，令 $y_t = w_t^T r_t$：

$$
w_{t+1} = \frac{w_t + \eta_t y_t r_t}{\Vert{}w_t + \eta_t y_t r_t\Vert{}_2}
$$

在 $\Vert{}w_t\Vert{}_2 = 1$ 的前提下，分母平方为 $1 + 2\eta_t y_t^2 + \eta_t^2 y_t^2 \Vert{}r_t\Vert{}_2^2$。对分母倒数做关于 $\eta_t$ 的一阶泰勒展开，舍去 $O(\eta_t^2)$ 高阶项，便得到著名的显式 Oja 规则：

$$
\boxed{w_{t+1} = w_t + \eta_t y_t (r_t - y_t w_t)}
$$

```mermaid
flowchart LR
    Curr["当前单位向量 w_t"] --> Hebb["无约束 Hebbian 步: w_t + η y_t r_t"]
    Hebb --> Radial["减去沿 w_t 的径向分量 (-η y_t^2 w_t)"]
    Radial --> Tangent["切空间更新: Oja / Krasulina 方向"]
    Tangent --> NormDrift["未归一化: 模长存在 O(η^2) 偏移"]
    Hebb --> DirectNorm["显式归一化: 除以 ||w_t + η y_t r_t||"]
    DirectNorm --> Sphere["严格落回单位球面 w_{t+1}"]


```

**Oja 与 Krasulina 的精确异同**
当 $\Vert{}w_t\Vert{}_2 = 1$ 时，两个公式的更新方向和步长**完全一致**。它们的差别仅在 $\Vert{}w_t\Vert{}_2 \ne 1$ 时显现：

* **Krasulina** 的更新向量严格垂直于 $w_t$，由勾股定理 $\Vert{}w_{t+1}\Vert{}_2^2 = \Vert{}w_t\Vert{}_2^2 + \eta_t^2 \Vert{}\Delta_t\Vert{}_2^2$，模长只会单调缓慢膨胀，没有向单位球面拉回的机制；

* **Oja** 省略了分母 $\Vert{}w_t\Vert{}_2^2$，当模长略大于 $1$ 且步长足够小时，$-y_t^2 w_t$ 项会提供微弱的**自归一化恢复力**。但在遇到离群大样本或偏大步长时，这种一阶恢复力瞬间失效，极易导致数值溢出。

**工程建议**：在生产代码中，**不要裸跑无归一化的加法 Oja**。直接执行显式归一化版（$w_{t+1} = \frac{w_t + \eta_t y_t r_t}{\Vert{}w_t + \eta_t y_t r_t\Vert{}_2 + \epsilon}$），单步复杂度依然保持在极致的 $O(D)$，却彻底杜绝了模长发散。

### 2.2 EMA 更新均值 + Oja 在线更新第一主成分

原始 Oja 隐含零均值假设（$\mathbb{E}[x_t] = 0$）。在真实流式系统中，数据均值不仅非零，还会随时间漂移。若不去做中心化，Oja 最大化的是二阶原点矩 $\mathbb{E}[x x^T] = \Sigma + \mu \mu^T$，主方向会被均值向量 $\mu$ 强行拉偏。

将第一章的 EMA 均值与归一化 Oja 串联，即得到面向非平稳流的一维在线主成分追踪器：

$$
\delta_t = x_t - \mu_{t-1}, \qquad \mu_t = \mu_{t-1} + a \delta_t
$$

$$
r_t = \sqrt{\gamma}\,\delta_t \quad (\text{匹配精确 EMA 协方差新增项尺度})
$$

$$
y_t = w_{t-1}^T r_t, \qquad w_t = \frac{w_{t-1} + \eta_t y_t r_t}{\|w_{t-1} + \eta_t y_t r_t\|_2}
$$

**背后的双时间尺度耦合规律**
这套组合在随机逼近理论上属于**双时间尺度系统（Two-Time-Scale Stochastic Approximation）**：快变量追踪均值 $\mu_t$，慢变量追踪第一主方向 $w_t$。如果均值更新太慢（$a$ 过小），滞后误差 $e_t = \mu_{\text{true}, t} - \mu_t$ 会向有效协方差注入虚假的秩一能量 $e_t e_t^T$，把主方向拐向均值漂移的轨迹。

**工程建议**：

1. 均值适应速度应不慢于主方向追踪速度，避免均值滞后污染协方差方向。

2. 切忌用全零初始化 $\mu_0$ 后直接开跑 Oja——冷启动阶段巨大的原点偏差会瞬间打偏 $w_t$。应以首个样本初始化 $\mu_1 = x_1$，并在前若干步跳过或压低 $\eta_t$。

3. 使用 $\delta_t = x_t - \mu_{t-1}$ 而不是 $x_t - \mu_t$ 来构造输入方向，可避免当前样本把自己“减掉”一部分，统计无偏性更好。

## 第三章：从单向量到多主成分与流形子空间

单向量 Oja 把复杂度压到了 $O(D)$，但实际应用几乎都需要前 $k$ 个主成分（$k > 1$）。如果我们天真地并行跑 $k$ 个独立的 Oja 向量，它们全部都会收敛到同一个第一主方向 $\pm u_1$（模式坍缩）。本章解决“如何把多个向量撑开并稳定维持”这一核心问题。

### 3.1 Oja 更新 + Gram-Schmidt 正交化与 Sanger's Rule（GHA）

防止坍缩最直觉的思路是**逐级消去（Deflation）**：第 1 个向量自由寻找全局最大方差方向；第 2 个向量在垂直于第 1 个向量的超平面内找最大方差方向；以此类推。根据正交化施加的时机，衍生出两种经典形式：

1. **显式后处理正交化（Oja + Modified Gram-Schmidt）**
   先让 $W_t = [w_t^{(1)}, \dots, w_t^{(k)}]$ 各列同步迈出一步：$\tilde{W} = W_t + \eta_t r_t (r_t^T W_t)$，再按列从 $1$ 到 $k$ 执行**修正 Gram-Schmidt（MGS）**：

   $$
   \text{对 } j = 1 \dots k:\quad \tilde{w}^{(j)} \leftarrow \tilde{w}^{(j)} - \sum_{i=1}^{j-1} \big((w_{t+1}^{(i)})^T \tilde{w}^{(j)}\big) w_{t+1}^{(i)}, \qquad w_{t+1}^{(j)} = \frac{\tilde{w}^{(j)}}{\|\tilde{w}^{(j)}\|_2}
   $$

   注意 MGS 每减去一次投影就立刻更新 $\tilde{w}^{(j)}$，再计算下一个内积，数值稳定性远胜经典 Gram-Schmidt（CGS）。

2. **隐式一阶正交化（Sanger's Rule / Generalized Hebbian Algorithm, GHA）**
   把 Gram-Schmidt 的减去投影操作线性化，直接写进加法更新律中（令 $y_t = W_t^T r_t \in \mathbb{R}^k$）：

   $$
   W_{t+1} = W_t + \eta_t \Big(r_t y_t^T - W_t \operatorname{LT}(y_t y_t^T)\Big)
   $$

   其中 $\operatorname{LT}(\cdot)$ 仅保留矩阵的下三角部分（含对角线）。展开看第 $j$ 列，它恰好减去了自身在前 $j$ 列上的投影分量，正是 Gram-Schmidt 的一阶无穷小近似。

**逻辑局限与工程代价**
因为 Gram-Schmidt 与 Sanger 规则具有**强顺序非对称性**，它们能够恢复按特征值严格排序的单个特征向量 $u_1, u_2, \dots, u_k$。但也正是这种顺序依赖带来了两个结构性短板：

* **串行瓶颈**：第 $j$ 列必须等待前 $j-1$ 列正交化完毕，当 $k$ 较大（如 $k = 32$ 或 $64$）时难以充分发挥 GPU 的 BLAS-3 并行度；

* **内部谱隙敏感**：一旦某两个相邻特征值接近（$\lambda_j \approx \lambda_{j+1}$），强行把它们拆成有序单向量会导致这两列在噪声下剧烈互换抖动。

**工程建议**：在 `float32` 精度下**禁止使用经典 CGS**（正交误差随条件数迅速放大）；若因 $k$ 极小（$k \le 4$）而手写 Gram-Schmidt，至少用 MGS 并在高精度需求下执行二次正交化（MGS2）。

### 3.2 视角升维：在线多主成分分析 vs. 在线子空间追踪

为了突破顺序依赖与内部谱隙敏感，我们需要把问题视角从“求 $k$ 个独立向量”升维到**流形上的子空间优化**。

对比两种问题设定：

* **Online k-PCA（有序特征向量视角）**：要求精确还原每个独立的特征向量 $u_1, \dots, u_k$。收敛性受限于所有内部谱隙 $\min_{1 \le i \le k}(\lambda_i - \lambda_{i+1})$。

* **Online Subspace Tracking（在线子空间追踪视角）**：只要求找到 $W_t \in \operatorname{St}(D, k)$，使其张成的 $k$ 维子空间 $\operatorname{span}(W_t)$ 逼近真实主子空间 $\operatorname{span}(U_k)$。对任意 $k \times k$ 正交旋转矩阵 $R \in O(k)$，$W_t R$ 都是完全等价的最优解。

几何上，子空间追踪是在 **Grassmann 流形** $\operatorname{Gr}(D, k) = \operatorname{St}(D, k) / O(k)$ 上追踪一个点。它的误差度量通常采用主角度正弦平方和：

$$
\operatorname{dist}^2(W_t, U_k) = \|U_\perp^T W_t\|_F^2 = \sum_{j=1}^k \sin^2 \vartheta_j = k - \|U_k^T W_t\|_F^2
$$

**为什么子空间视角在工程上更强健？**
只要目标的下游任务依赖的是子空间内的欧氏距离、重构或投影能量（例如后续接 t-SNE / UMAP / PaCMAP），基向量在子空间内部如何旋转完全不改变两两距离。此时，子空间追踪的收敛速度与稳定性**只取决于边界谱隙** $\lambda_k - \lambda_{k+1}$，彻底免疫子空间内部的特征值重根或接近问题。如果确实需要在某个检查点提取有序主成分，只需在固定 $W_t$ 下对极小的 $k \times k$ 投影协方差矩阵 $S = W_t^T C W_t$ 做一次 Rayleigh-Ritz 特征分解即可，几乎零成本。

## 第四章：矩阵化并行、流形收缩与自适应步长

确立子空间视角后，我们可以把 Oja 写成干净的矩阵并行形式，并逐一解决高方差、正交性漂移和步长脆弱三大工业级难题。

### 4.1 多维 / k-top Oja：不含与含 EMA 协方差的权衡

把 Sanger 规则里的下三角截断 $\operatorname{LT}(y_t y_t^T)$ 替换为完整的对称矩阵 $y_t y_t^T$，便得到对称的多维 Oja（Subspace Oja / k-top Oja）。给定任意协方差估计 $\hat{C}_t$，其切空间梯度上升形式统一写为：

$$
W_{t+1} = W_t + \eta_t (I - W_t W_t^T) \hat{C}_t W_t
$$

其中 $(I - W_t W_t^T) \hat{C}_t W_t$ 正是目标函数 $\frac{1}{2}\operatorname{tr}(W^T \hat{C}_t W)$ 在 Grassmann 流形上的黎曼梯度。围绕 $\hat{C}_t$ 的取法，演化出三种截然不同的工程形态：

1. **不含 EMA 协方差（瞬时秩一估计** $\hat{C}_t = r_t r_t^T$**）**
   令投影 $y_t = W_t^T r_t \in \mathbb{R}^k$，切空间残差 $e_t = r_t - W_t y_t \in \mathbb{R}^D$，公式化简为极简的外积更新：

   $$
   W_{t+1} = W_t + \eta_t e_t y_t^T
   $$

   * **特点**：不构造 $D \times D$ 矩阵，时间和空间复杂度严格为 $O(Dk)$。但单样本秩一噪声极大，步长被迫压得很小，收敛慢。

2. **含 EMA 协方差（显式维护** $C_t = \gamma C_{t-1} + a \gamma \delta_t \delta_t^T$**）**

   $$
   W_{t+1} = W_t + \eta_t \big(C_t W_t - W_t (W_t^T C_t W_t)\big)
   $$

   * **特点**：指数平滑大幅压低了梯度方差，且能稳定追踪漂移协方差。但显式存储 $C_t \in \mathbb{R}^{D \times D}$ 会瞬间撞上 $O(D^2)$ 显存墙和 $O(D^2 k)$ 算力墙——当 $D = 5000$ 时，单是 `float32` 的 $C_t$ 就占 100 MB。

3. **高维工程甜点：Mini-batch k-top Oja（隐式协方差）**
   将连续到达的 $B$ 个残差攒成批次矩阵 $R_t \in \mathbb{R}^{B \times D}$，隐式构造 $\hat{C}_t = \frac{1}{B} R_t^T R_t$，但**严格按右结合顺序计算**：

   $$
   Y_t = R_t W_t \in \mathbb{R}^{B \times k}, \qquad G_t = \frac{1}{B} R_t^T Y_t \in \mathbb{R}^{D \times k}
   $$

   * **特点**：完全绕过 $D \times D$ 矩阵，显存停留在 $O((B+k)D)$，计算量仅为 $O(BDk)$，却将梯度方差降低了 $B$ 倍，并把算子全部转化成 GPU 吞吐率最高的 BLAS-3 GEMM。若需进一步降噪，可对 $D \times k$ 的梯度矩阵 $G_t$ 做动量 EMA，仍保持 $O(Dk)$ 内存。

### 4.2 流形收缩（Retraction）：QR Retraction vs. Polar Retraction

纯加法矩阵 Oja 有一个致命隐患：切空间步只在一阶上保持正交性，即 $W_{t+1}^T W_{t+1} = I_k + O(\eta_t^2)$。在 `float32` 精度下连续跑几千步后，$W_t$ 会逐渐偏离 Stiefel 流形，引发数值漂移甚至发散。

流形优化的标准解法是**先迈出切空间步（或无约束幂迭代步），再用 Retraction 算子严格拉回流形** $\operatorname{St}(D, k)$。主流收缩算子有两种，工程特性截然不同：

```mermaid
flowchart TD
    Wt["当前正交基 W_t ∈ St(D, k)"] --> Step["随机子空间步: W̃ = W_t + η_t G_t (或切空间步)"]
    Step --> BranchQR["QR Retraction: W̃ = Q R"]
    Step --> BranchPolar["Polar Retraction: W̃ (W̃^T W̃)^{-1/2}"]

    BranchQR --> QRProp["特性: 等价于随机正交迭代<br>打破旋转对称, 各列趋向有序特征向量<br>需固定 diag(R) > 0 防止符号闪烁"]
    BranchPolar --> PolarProp["特性: Frobenius 距离最近正交投影<br>保持旋转对称, 帧间基旋转绝对最小<br>天然零符号闪烁, 极适合动态可视化"]


```

#### 1. QR Retraction（随机正交迭代形态）

$$
\tilde{W}_{t+1} = W_t + \eta_t G_t \quad (\text{或 } W_t + \eta_t (I - W_t W_t^T) G_t)
$$

$$
Q, R = \operatorname{QR}_{\text{thin}}(\tilde{W}_{t+1}), \qquad W_{t+1} = Q \cdot \operatorname{diag}(\operatorname{sign}(\operatorname{diag}(R)))
$$

* **数学红利**：因为 $R$ 是上三角矩阵，QR Retraction 在结构上隐含了列序约束，等价于**随机正交迭代（Stochastic Orthogonal Iteration）**。它不仅把正交误差锁死在机器精度，还会自动打破旋转对称，让列向量趋向按特征值降序排列的 $u_1, \dots, u_k$。

* **GPU 高速实现（CholeskyQR2）**：对于高瘦矩阵（$D \gg k$）且条件数接近 $1$ 的微调矩阵 $\tilde{W}$，计算 $k \times k$ Gram 矩阵 $M = \tilde{W}^T \tilde{W}$，做 Cholesky 分解 $M = R^T R$，再解三角方程 $Q = \tilde{W} R^{-1}$，重复一遍（共两次）即可在 `float32` 下达到机器正交精度。全流程几乎纯 BLAS-3 GEMM，在 CUDA 上比标准 Householder QR（`geqrf`+`orgqr`）快数倍。

* **注意**：必须显式固定 $\operatorname{diag}(R) > 0$，否则相邻两步可能出现某列整体乘以 $-1$ 的符号闪烁。

#### 2. Polar Retraction（极分解回拉形态）

对更新后的 $\tilde{W}_{t+1}$，先算 $k \times k$ 对称正定 Gram 矩阵 $M = \tilde{W}_{t+1}^T \tilde{W}_{t+1}$，做极小规模的特征分解 $M = V \Lambda_M V^T$，再求逆平方根回拉：

$$
\boxed{W_{t+1} = \tilde{W}_{t+1} (\tilde{W}_{t+1}^T \tilde{W}_{t+1})^{-1/2} = \tilde{W}_{t+1} \, V (\Lambda_M + \epsilon I)^{-1/2} V^T}
$$

* **几何最优性**：在所有满足 $W^T W = I_k$ 的矩阵中，Polar Retraction 是使 $\Vert{}W - \tilde{W}_{t+1}\Vert{}_F$ **严格最小**的欧氏正交投影（等价于 Procrustes 最近正交矩阵）。

* **可视化场景杀手锏**：由于每步微调后 $M \approx I_k$，故 $M^{-1/2} \approx I_k$ 平滑连续变化。它**天然不存在列符号翻转**，也不存在相邻特征值接近时的列序突变，把帧间基底旋转压到数学下界。

* **实现成本**：与 CholeskyQR2 共享同一个 $k \times k$ Gram 矩阵计算，仅把 $k \times k$ Cholesky 换成 $k \times k$ 对称 EVD（$k \le 64$ 时仅微秒级），回拉步 $\tilde{W} P$ 是一次标准 GEMM。

### 4.3 自适应学习率与尺度不变性

经典随机逼近理论要求平稳分布下的步长满足 Robbins-Monro 条件（$\sum \eta_t = \infty, \sum \eta_t^2 < \infty$，如 $\eta_t = c / (t + t_0)^p, 1/2 < p \le 1$；注意 $1/\sqrt{t}$ 不满足平方可和）。但在非平稳流式系统中，学习率不能衰减到零，否则将失去追踪能力；同时，步长必须与数据平方尺度匹配——若输入样本整体放大 $c$ 倍，步长必须缩小 $c^2$ 倍，因此“写死 $\eta = 0.01$”是极危险的做法。

工程上推荐三类具备尺度自适应能力的步长机制：

1. **迹归一化步长（Trace-Normalized Step，最轻量，适合全局平滑追踪）**
   维护残差平方范数的 EMA $m_t = \gamma m_{t-1} + (1-\gamma) \|r_t\|_2^2$（本质上估计 $\operatorname{tr}(C_t)$），取无量纲步长并加上单步异常保护：

   $$
   \eta_t = \min\!\left(\frac{c}{m_t + \epsilon},\; \frac{c_{\max}}{\|r_t\|_2^2 + \epsilon}\right)
   $$

   其中 $c$ 可在 $0.005\text{–}0.05$ 范围内标定，$c_{\max}$（如 $0.1$）防止偶发离群点一脚把子空间踢飞。

2. **AdaOja（列级 AdaGrad，适合平稳流且特征值跨度极大）**
   为第 $j$ 列独立累积历史梯度模长平方和 $b_{t,j}^2 = b_{t-1,j}^2 + \|g_{t,j}\|_2^2$，令列独立步长 $\eta_{t,j} = \frac{\eta_0}{\sqrt{b_{t,j}^2 + \epsilon}}$。最大特征值与第 $k$ 特征值各自按自身尺度自适应，几乎无需手工调参。

3. **EMA-AdaOja（RMSProp 风格，适合非平稳演化流）**
   把 AdaOja 的累加和改为滑动平均 $v_{t,j} = (1-\beta_v) v_{t-1,j} + \beta_v \|g_{t,j}\|_2^2$，既保留列级尺度自适应，又保持长期追踪漂移的能力。

### 4.4 全谱系 PCA 算法横向选型矩阵

| 算法 / 组合 | 单步计算 / 存储 | 非平稳适应 | 数值稳定性 | 典型适用场景 | 
| ----- | ----- | ----- | ----- | ----- | 
| **1. 标准 PCA（离线 SVD）** | $O(\min(ND^2, N^2D))$ / $O(ND)$ | 不支持 | 极高 | 离线全量重演、精度基准标尺 | 
| **3. Rank-one EVD update** | $O(D^3)$ / $O(D^2)$ | 强 | 高（需 Deflation） | 极低维高精度精确谱追踪 | 
| **截断增量 SVD（Brand）** | $O(Dk + k^3)$ / $O(Dk)$ | 强 | 高 | 中低维、不容忍随机方差的在线系统 | 
| **4–5. EMA 均值 + 归一化 Oja** | $O(D)$ / $O(D)$ | 强 | 高 | 仅需第一主成分的超高维实时流 | 
| **6. Oja + MGS / Sanger** | $O(Dk^2)$ / $O(Dk)$ | 中–强 | 中（MGS2 较佳） | $k$ 极小且强制要求单向量排序的 CPU 场景 | 
| **8. 无 Retraction 多维 Oja** | $O(Dk)$ 或 $O(D^2k)$ | 强 | 较低（正交漂移） | 仅作理论内核，生产环境须配 Retraction | 
| **9a. Mini-batch Oja + QR（CholeskyQR2）** | $O(BDk + Dk^2)$ / $O((B+k)D)$ | 极强 | 极高 | 需有序主成分的高维流式系统 | 
| **9b. Mini-batch Oja + Polar + 迹归一化** | $O(BDk + Dk^2)$ / $O((B+k)D)$ | 极强 | 极高（零符号闪烁） | **高维动态可视化与实时子空间追踪首选** | 

## 第五章：动态基底漂移、对齐与版本管理

把算法放进真实系统后，一个隐蔽问题立刻浮出水面：即便子空间本身几乎没变，在线基底 $W_t$ 的微小旋转也会让画面里的点集体移动。如果不能把“数据的真实变化”与“坐标系的漂移”剥离开，可视化就失去了科学解释力。

### 5.1 坐标变化的四项精确分解

设投影坐标为 $u = W^T (\theta - \mu)$。当样本权重发生 $\Delta \theta$ 变化，同时在线模型发生 $\Delta W, \Delta \mu$ 更新时，投影坐标的总变化可以精确拆为四项：

$$
\Delta u = \underbrace{W^T \Delta \theta}_{\text{真实学习变化}} + \underbrace{\Delta W^T (\theta - \mu)}_{\text{基底旋转漂移}} - \underbrace{W^T \Delta \mu}_{\text{均值平移漂移}} + \underbrace{\Delta W^T (\Delta \theta - \Delta \mu)}_{\text{二阶耦合项}}
$$

只有第一项是固定旧坐标系下个体的真实演化。后三项都是坐标系运动制造的“视觉幻觉”。基底漂移又可细分为三类：**符号翻转**、**子空间内部旋转**与**主子空间本身的几何改变**。前两者是纯坐标冗余，可通过正交对齐完全消除；第三种涉及真实的信息进出，需要定量监测。

### 5.2 Orthogonal Procrustes 对齐与子空间漂移监测

当学习模块产出新基底 $W_L$，准备发布给旧显示基底 $W_D$ 时，寻找一个 $k \times k$ 正交旋转矩阵 $R^*$，使旋转后的新基底与旧基底最为贴合：

$$
R^* = \arg\min_{R^T R = I_k} \|W_L R - W_D\|_F^2
$$

该问题拥有精确闭式解：对小矩阵 $W_L^T W_D \in \mathbb{R}^{k \times k}$ 做 SVD 分解 $W_L^T W_D = U S V^T$，则：

$$
\boxed{R^* = U V^T, \qquad W_A = W_L R^*}
$$

整个对齐仅需 $O(Dk^2 + k^3)$。更妙的是，中间算出的奇异值 $S_{jj} = \cos \vartheta_j$ 直接给出了新旧子空间之间的主角度余弦，从而零成本监控真实的**子空间漂移量**：

$$
\|W_A W_A^T - W_D W_D^T\|_F^2 = 2k - 2\|W_L^T W_D\|_F^2
$$

注意：经过 Procrustes 对齐的显示基底 $W_A$ 严格保持了新子空间与正交性，但不再保证各列对应严格按特征值排序的单个 PC。

### 5.3 学习/显示双状态解耦与历史坐标转换误差界

为了兼顾“后台灵敏追踪”与“前台平滑渲染”，系统必须严格分离两套状态：

* **学习状态** $(\mu_L, W_L)$：由流式训练事件持续驱动更新，与渲染线程解耦。

* **显示状态** $(\mu_D, W_D)$：低频发布不可变快照。发布时先将 $W_L$ 通过 Procrustes 对齐得到 $W_A$，再按 $\tilde{W} = (1-\alpha_{\text{vis}}) W_D + \alpha_{\text{vis}} W_A$ 做指数平滑，最后经一次 Polar Retraction 恢复严格正交。同一渲染帧内所有个体必须强制使用同一个版本号的 $(\mu_D, W_D)$，绝不混用。

如果历史档案仅保存了旧版本 $v$ 的低维坐标 $u_i^{(v)} = W_v^T(\theta_i - \mu_v)$ 而未存原始权重，想要映射到最终版本 $T$ 时，只能通过近似重构 $\hat{\theta}_i = W_v u_i^{(v)} + \mu_v$ 做线性转换：

$$
\hat{u}_i^{(T)} = A_{T, v} u_i^{(v)} + b_{T, v}, \qquad A_{T, v} = W_T^T W_v,\quad b_{T, v} = W_T^T (\mu_v - \mu_T)
$$

其真实误差由旧版本丢弃的正交残差 $e_i = (I - W_v W_v^T)(\theta_i - \mu_v)$ 决定，严格受限于：

$$
\big\|u_i^{(T)} - \hat{u}_i^{(T)}\big\|_2 = \|W_T^T e_i\|_2 \le \sin \vartheta_{\max} \cdot \|e_i\|_2
$$

因此，**绝不能把不同 PCA 版本的历史坐标直接拼接送入非线性降维，也不要做跨多版本的链式近似转换**。面向长期演化重建，最可靠的工程方案是直接保留代表性个体的原始权重，仿真结束后用同一套最终基底统一重投影。

## 第六章：工程实践——生态模拟下的实时降维与离线 PaCMAP 可视化

本章将前五章的原理完整落地到一个真实的高性能计算场景（ecoSim）：在线运行超过 10,000 个神经网络智能体，每个网络参数量 $D \approx 5000$，每步执行梯度更新；智能体死亡时驱动在线 PCA 更新，实时端降维至 $k \in [1, 32]$ 做零抖动监控，仿真结束后基于代表性个体的完整权重执行全量 PCA + PaCMAP，重建整个物种演化史。

### 6.1 领域语义边界：在写第一行 CUDA 前必须定死的四条规约

1. **输入向量定义（权重而非末步梯度）**：观察物种在参数空间中的谱系分化与演化分布，送入 PCA 的向量必须是智能体死亡时的**终末网络权重** $\theta_{\text{death}}$（或一生中的权重净变化 $\theta_{\text{death}} - \theta_{\text{birth}}$），而不是死亡瞬间的单步梯度（噪声极大且仅反映局部损失斜率）。

2. **固定展平顺序与层间尺度**：严格按固定层序与张量内存布局拼接权重和偏置，并记录网络结构版本号。若不同层权重方差相差超过一个数量级，可用分层加权距离 $d^2(\theta_i, \theta_j) = \sum_l \frac{a_l}{D_l}\|\theta_i^{(l)} - \theta_j^{(l)}\|_2^2$（等价于各层预乘 $\sqrt{a_l / D_l}$），防止大参数层垄断主成分；不要默认开启逐样本单位范数化（会抹掉权重幅值演化）。

3. **基因型与表型区分**：神经网络存在隐藏层神经元置换对称性（$W'_1 = P W_1, W'_2 = W_2 P^T$）与 ReLU 缩放对称性，权重距离远不代表行为不同。但在固定拓扑、克隆复制加小幅突变的演化模拟中，参数距离具有明确的遗传谱系意义；若要观察策略趋同，应另建固定探针观测集的输出向量作为表型空间，不与权重空间混为一谈。

4. **死亡分布** $\ne$ **存活分布**：死亡事件观测到的分布近似满足 $p_{\text{death}}(\theta, t) \propto p_{\text{alive}}(\theta, t) h(\theta, t)$（$h$ 为死亡风险率）。短寿高周转种群在死亡流中的权重天然偏高。因此必须坚持**死亡事件驱动学习、存活个体只做推理（`transform`）**，并在分析时清晰区分“死亡统计口径”与“存活快照口径”。

### 6.2 双轨一体化系统架构

```mermaid
flowchart TD
    Sim["万级智能体 CUDA 主仿真循环 (D ≈ 5000)"] --> Alive["存活个体当前权重 X_live"]
    Sim --> Death["死亡事件流: 终末权重 θ_death"]

    Death --> RingBuf["GPU 死亡攒批缓冲 (B = 128 ~ 256)"]
    RingBuf --> OnlinePCA["在线 PCA 学习器 (EMA 均值 + Mini-batch Oja + Polar/QR)"]
    OnlinePCA -->|"低频发布 + Procrustes 对齐"| Snap["不可变显示快照 (μ_D, W_D)"]

    Alive -->|"只投影 O(ADk)"| Proj["实时 1 ~ 32 维投影 u_i 与平面外残差 r_i"]
    Snap --> Proj
    Proj --> RTView["第一轨: 实时监控视图 (1D/2D 散点 + 残差着色 + 解释方差曲线)"]

    Death --> Sampler["三层混合代表性采样器 (复用实时 u_i, r_i)"]
    Sampler --> AsyncIO["GPU -> Pinned Memory 异步落盘 (fp16 权重 + 谱系元数据)"]
    AsyncIO --> Archive["历史代表性权重档案 (10 万个体 ≈ 1 GB)"]

    Archive --> BatchPCA["离线全量预处理 + Randomized PCA (5000 -> 32 ~ 64)"]
    BatchPCA --> PaCMAP["第二轨: 离线 PaCMAP (UMAP/t-SNE 对照)"]
    PaCMAP --> HistoryView["全局统一 2D 演化图 / 零抖动时间回放 / 谱系树叠加"]


```

### 6.3 第一轨：CUDA 实时在线降维（$k \in [1, 32]$）工程设计

针对 $D = 5000$，无论 $k = 1, 2$ 还是 $k = 32$，**一律不构建** $5000 \times 5000$ **协方差矩阵**，全部采用**死亡攒批（**$B = 128\text{–}256$**）+ 慢速 EMA 均值 + Mini-batch k-top Oja + 混合精度 Polar Retraction + 迹归一化步长**。

#### 显存与算力预算（以 $D=5000, k=32, B=128$ 计）

* **核心状态显存**：$W_L, W_D \in \mathbb{R}^{5000 \times 32}$ 各占 640 KB；$\mu_L, \mu_D$ 各占 20 KB；双缓冲 `X_buf`（$2 \times 128 \times 5000$）占 4.88 MB；`float64` 的 $32 \times 32$ Gram 矩阵仅占 8 KB。总占用约 **6.5 MB**，可完整驻留现代 GPU 的 L2 Cache。

* **单批更新计算量**：$Y = \tilde{X} W$ 与 $G = \frac{1}{B}\tilde{X}^T Y$ 共约 41M MACs，$M = \tilde{W}^T \tilde{W}$ 与 $\tilde{W} P$ 共约 10M MACs，合计约 100M FLOPs，在主流 CUDA 显卡上单次更新耗时 **< 0.15 毫秒**，在独立 `cudaStream_t` 上与主仿真异步并发。

* **活体种群一键投影**：10,000 个活体个体投影至 $k=32$ 仅需一次 `cublasSgemm`（$10000 \times 5000 \times 32$），耗时 **< 0.3 毫秒**；若实时画面仅需 2D 坐标，只乘前 2 列更是微秒级。

#### 按维度分档的 CUDA 算子实现策略

| 实时维度档位 | 推荐正交化与对齐实现 | 关键工程技巧 | 
| ----- | ----- | ----- | 
| $k = 1\text{–}2$**（极简实时 1D/2D 视图）** | **零库依赖闭式** $2 \times 2$ **Polar / MGS** | $2 \times 2$ Gram 矩阵只有 3 个 `double` 标量（$a, b, c$），特征值与 $M^{-1/2}$ 用十几行设备端标量代码闭式求解，彻底省掉 `cuSOLVER`。更新后检查 $w_j^{\text{new}} \cdot w_j^{\text{old}} < 0$ 则取反，实现绝对符号锁定。 | 
| $k = 3\text{–}32$**（高维实时特征流）** | **混合精度 Polar Retraction**（或 CholeskyQR2） | 令 $k$ 对齐到 32（单个 Warp 宽度）。$M = \tilde{W}^T \tilde{W}$ 务必用 `double` 累加；$32 \times 32$ 对称特征分解可在单 ThreadBlock 内用 Shared Memory Jacobi 迭代或调用 `cusolverDnDsyevd` 完成，耗时数微秒；低频发布给显示端时同步执行 $32 \times 32$ Procrustes 对齐。 | 

#### 实时端四条落地要点

1. **无锁攒批收集**：在智能体死亡判定 Kernel 中使用 `int slot = atomicAdd(&death_count, 1)` 抢占 `X_buf` 槽位，用 Warp 合并访存写入 5000 维权重；满 $B$ 即交换双缓冲并触发异步 PCA Stream，零 Host-Device 同步阻塞。

2. **两阶段遗忘策略（Burn-in** $\to$ **慢遗忘）**：演化初期种群高度同质或纯随机，切忌一开始就用极小遗忘率（如 $a_B = 10^{-3}$）。正确做法是收集首批 $B_0 = 512$ 个样本，做一次精确经济型 SVD 作为热启动 $(\mu_0, W_0)$，随后切入小学习率、慢遗忘稳态模式。

3. **弥补低维“重影”的零成本监控**：在投影活体个体 $u_i = W_D^T (\theta_i - \mu_D)$ 的同一 Kernel 中，顺手计算**平面外正交残差模长**：

   $$
   r_i = \sqrt{\max\!\big(0,\; \|\theta_i - \mu_D\|_2^2 - \|u_i\|_2^2\big)}
   $$

   以及种群整体**实时解释方差比** $\rho_k = \frac{\sum_i \|u_i\|_2^2}{\sum_i \|\theta_i - \mu_D\|_2^2}$。在实时 2D 散点图中把 $r_i$ 映射为点颜色深浅——一旦重合的一团点出现明显色差，说明物种已在第 $k+1$ 维及更高维发生分化；当 $\rho_k$ 持续大幅跌落时，可平滑放大步长加速子空间追踪。

4. **若需在实时端叠加非线性 2D 映射**：先以直接显示对齐后的前两维为基线；确有必要引入非线性时，不要每帧跑近邻图优化，而应使用轻量级**参数化 MLP 编码器**（如 $32 \to 16 \to 8 \to 2$，仅 682 个参数、656 次 MAC）配合锚点一致性损失 $L = L_{\text{DR}} + \beta \frac{1}{M}\sum \|f_\phi(u_i) - z_i^{\text{ref}}\|_2^2$ 做低频续训，并与 $(\mu_D, W_D)$ 绑定版本原子切换。

### 6.4 第二轨：代表性归档与离线全量 PCA + PaCMAP 重建

离线轨的核心价值是**以同一套静态全局坐标系重演整个演化史**。

#### 1. 三层混合代表性采样（决定后期可视化上限）

按固定仿真步数或死亡计数周期触发采样，整个仿真累计留存 $5 \text{ 万} \sim 20 \text{ 万}$ 个代表性个体即可。单次采样按以下比例分层抽取，避免纯随机漏掉新物种、纯精英扭曲密度：

* **随机基础层（50%）**：Reservoir 或均匀随机采样，忠实保留主流种群密度比例。

* **适应度与寿命前沿层（20%）**：抽取高繁殖、长寿命精英及少量早夭边缘样本，刻画自然选择压力前沿。

* **在线空间覆盖与新颖性层（30%）**：直接复用第一轨算出的 $(u_i, r_i)$！按低维网格覆盖抽样，并优先捕获高残差 $r_i$ 离群点与灭绝分支末代个体，确保刚冒头的稀有变异体必被归档。

#### 2. 存储格式与零阻塞异步落盘

* **权重存储**：将 5000 维完整权重转为 `float16`（或 `bfloat16`）连续二进制块存储。10 万个个体仅占 **1.0 GB**（`float32` 为 2.0 GB），对后续 PCA + PaCMAP 的几何距离几乎无损。

* **必备元数据表（Parquet / CSV）**：与权重块按行号一一对应，记录 `agent_id`、`parent_id`、`lineage_id`、`birth_tick`、`death_tick`、`lifetime`、`offspring_count`、`sample_reason`、`network_schema_version`、`projection_residual_norm`。其中 **`parent_id` 是后期在 2D 地形图上叠加物种分化树的关键**。

* **异步写盘**：GPU 攒满 1024 个采样个体（约 10 MB）后，`cudaMemcpyAsync` 到 Pinned Host Memory，由后台独立 I/O 线程追加写盘，主仿真帧率零波动。

#### 3. 离线全量 PCA $\to$ PaCMAP 分析流水线

1. **全局统一重投影（**$5000 \to 32\text{–}64$**）**：
   仿真结束后，加载全部归档权重 $X_{\text{hist}} \in \mathbb{R}^{N_{\text{arch}} \times 5000}$。对全历史数据执行离线 **Randomized SVD / 全量 PCA**（保留 $k = 50$ 或累计解释方差 $\ge 85\%$），滤除高频随机梯度噪声并把后续距离计算提速百倍。若需严格对照在线轨，也可用最终在线快照 $(W_T, \mu_T)$ 做统一重投影 $U = (X_{\text{hist}} - \mu_T) W_T$，但需检验在线慢遗忘基底对早期灭绝种群的重构误差是否过高。

2. **为何首选 PaCMAP（与 UMAP / t-SNE 对照）**：
   演化可视化同时要求**局部物种聚类清晰**与**跨代全局相对位置保真**。PaCMAP 为每个点构造三类点对——局部近邻（NB）、中程锚点对（MN，从 6 个随机候选中取第 2 近）与远距排斥对（FP）——并通过三阶段权重调度（早期 MN 权重从 1000 降至 3 搭建全局骨架，后期降至 0 精修局部细节）优化有理函数损失：

   $$
   L = w_{\text{NB}} \sum_{\text{NB}} \frac{s}{10 + s} + w_{\text{MN}} \sum_{\text{MN}} \frac{s}{10000 + s} + w_{\text{FP}} \sum_{\text{FP}} \frac{1}{1 + s}, \qquad s_{ij} = 1 + \|z_i - z_j\|_2^2
   $$

   推荐初始配置：`n_neighbors = 15`、`MN_ratio = 0.5`、`FP_ratio = 2.0`、`init = 'pca'`，并固定种子做多种子敏感性核验。同时以 **UMAP**（调大 `n_neighbors = 30\text{–}50` 增强全局结构，30 万点以上可用 `cuML` GPU 加速）与 **t-SNE**（`perplexity = 30, init = 'pca'`）作为对照，不要对白化后的 PCA 特征声称保留原始欧氏距离。

3. **三种高价值历史视图**：

   * **演化流向图**：全历史点云按 `death_tick` 连续着色，直观呈现物种从祖先到后代的宏观漂移方向。

   * **零抖动时间回放视频**：底层浅灰渲染全历史点云作为静态地形，前景按时间窗口滑动高亮当前世代的种群分布——全周期共用同一套 2D 坐标，画面 100% 稳定。

   * **谱系树叠加图**：按真实 `parent_id -> agent_id` 抽样绘制有向边（跨代采样时标注为压缩祖先边），直接把物种分化节点钉在权重空间的二维地形上。

### 6.5 定量评估体系与分阶段实施清单

验证系统时，必须**先检验 PCA 中间空间，再检验二维非线性嵌入**，防止把 PCA 维度截断误差误判为 PaCMAP 失真：

| 评估层 | 核心定量指标 | 验收关注点 | 
| ----- | ----- | ----- | 
| **在线 PCA 健康度** | 正交误差 $\Vert{}W^T W - I_k\Vert{}_F$、阶段重构误差、解释方差比 $\rho_k$ | `float32` 长期运行下正交误差应 $< 10^{-5}$；早期与晚期重构误差无异常断崖 | 
| **动态视图稳定性** | 固定锚点跨版本漂移 RMS、子空间主角度余弦 $S_{jj}$、模拟吞吐损失 $1 - \text{TPS}_{\text{with}}/\text{TPS}_{\text{without}}$ | 静止权重个体在画面中无虚假漂移；在线模块导致的 TPS 损失应控制在 2%–5% 以内 | 
| **离线二维保真度** | KNN Recall@q、Trustworthiness、Continuity、随机样本对 Spearman 距离相关系数 | 对比 2D PCA、PaCMAP、UMAP、t-SNE 的局部与全局保真平衡，且用多种子验证结论稳定 | 

**推荐分步实施顺序**：

* \[ \] **阶段 1（打通离线归档闭环）**：确立固定权重展平规范，接入 `float16` 异步落盘与随机+精英采样，跑通短周期仿真并验证离线 `Randomized PCA -> PaCMAP` 出图效果及各层权重尺度是否需要加权。

* \[ \] **阶段 2（落地 CUDA 实时在线 PCA）**：实现死亡无锁双缓冲、Burn-in SVD 热启动、慢速 EMA 均值、Mini-batch Oja、闭式 $2 \times 2$（或混合精度 $32 \times 32$）Polar Retraction 与 Procrustes 显示快照发布，输出 $(u_i, r_i, \rho_k)$ 至实时渲染器。

* \[ \] **阶段 3（双轨联动增强）**：把实时线产出的 $(u_i, r_i)$ 接回采样器的“空间覆盖与高残差新颖性层”，显著提升稀有变异体与灭绝分支的捕获率。

* \[ \] **阶段 4（按需扩展与压测）**：用合成漂移流（已知旋转子空间、特征值交叉、离群点与 `NaN` 注入）完成边界回归测试；若 2D 线性实时视角不足，再基于稳定的 $k=32$ 特征流增量接入带锚点约束的轻量参数化 MLP 映射。

## 附录：全文符号与算子对照表

为方便跨章节查阅，下表按功能模块汇总了正文出现的所有数学符号、矩阵维度与算子定义，并在末尾列出跨章复用符号的消歧说明。

### 1. 维度、样本与在线统计符号

| 符号 | 维度 / 类型 | 含义 | 首次出现 | 
| ----- | ----- | ----- | ----- | 
| $D$ | 正整数 | 原始输入特征维度（如神经网络参数量 $D = 5000$） | 导论 | 
| $k$ | 正整数 | 保留的主成分或子空间维度（$1 \le k \ll D$） | 导论 | 
| $N, N_{\text{arch}}$ | 正整数 | 离线样本总数；历史代表性归档样本总数 | 1.1 / 6.4 | 
| $B, B_0$ | 正整数 | 在线攒批大小（Mini-batch size）；冷启动热身批大小 | 4.1 / 6.3 | 
| $A$ | 正整数 | 当前存活并参与实时投影的智能体数量 | 6.2 | 
| $x_t, \tilde{X}$ | $\mathbb{R}^D,\; \mathbb{R}^{N \times D}$ | 第 $t$ 步到达的样本向量；中心化后的批量数据矩阵 | 导论 / 1.1 | 
| $\theta_i, \theta_{\text{birth}}, \theta_{\text{death}}$ | $\mathbb{R}^D$ | 第 $i$ 个智能体的网络权重向量、出生权重与死亡终末权重 | 5.1 / 6.1 | 
| $\mu_t, \mu_L, \mu_D$ | $\mathbb{R}^D$ | 第 $t$ 步在线均值；学习状态均值；显示状态均值 | 导论 / 5.3 | 
| $\delta_t$ | $\mathbb{R}^D$ | 新样本相对旧均值的偏差，$\delta_t = x_t - \mu_{t-1}$ | 导论 / 1.2 | 
| $r_t$ | $\mathbb{R}^D$ | 去中心化残差向量（1.2 节为 $x_t - \mu_t$，2.2 节缩放为 $\sqrt{\gamma}\delta_t$） | 导论 / 2.2 | 
| $e_t, e_i$ | $\mathbb{R}^D$ | 样本在当前主子空间外的正交残差向量，$(I - W W^T) r_t$ | 1.3 / 4.1 / 5.3 | 
| $\Sigma, C_t, \hat{C}_t$ | $\mathbb{R}^{D \times D}$ | 总体协方差矩阵；第 $t$ 步经验/EMA 协方差；任意协方差估计 | 导论 / 4.1 | 
| $m$ | $\mathbb{R}^D$ | 新到达批次的样本均值（批次协方差合并公式中） | 1.2 | 
| $\gamma, a, a_B$ | $(0, 1)$ | EMA 遗忘因子（旧权重 $\gamma$）；单步新样本权重 $a = 1 - \gamma$；批次等效权重 | 导论 / 1.2 / 6.3 | 
| $h, \tau, N_{\text{eff}}$ | 标量 | EMA 权重半衰期 $\frac{\ln 0.5}{\ln \gamma}$；时间常数 $\approx 1/(1-\gamma)$；稳态有效样本量 | 1.2 | 

### 2. 特征分解、流形子空间与正交化算子

| 符号 | 维度 / 类型 | 含义 | 首次出现 | 
| ----- | ----- | ----- | ----- | 
| $\lambda_1 \ge \dots \ge \lambda_D$ | 非负标量 | 协方差矩阵按降序排列的特征值；$\Lambda = \operatorname{diag}(\lambda_1, \dots, \lambda_D)$ | 导论 / 1.1 | 
| $\lambda_k - \lambda_{k+1}$ | 非负标量 | 第 $k$ 维与第 $k+1$ 维之间的边界谱隙（Eigengap） | 3.2 | 
| $U, U_k, U_\perp$ | 矩阵 | 全特征向量矩阵；前 $k$ 维真实主特征向量；其正交补空间基 | 1.1 / 3.2 | 
| $Q, V, S$ | 矩阵 | 特征分解/QR 正交因子；SVD 右奇异向量矩阵；奇异值或投影协方差小矩阵 | 1.1 / 1.3 / 3.2 | 
| $w_t, w_t^{(j)}$ | $\mathbb{R}^D$ | 第一主方向估计向量；基矩阵 $W_t$ 的第 $j$ 列 | 导论 / 3.1 | 
| $W_t, \tilde{W}_{t+1}$ | $\mathbb{R}^{D \times k}$ | 第 $t$ 步正交基矩阵；收缩（Retraction）前的临时更新矩阵 | 导论 / 4.2 | 
| $W_L, W_D, W_A$ | $\mathbb{R}^{D \times k}$ | 学习状态基底；显示状态基底；经 Procrustes 对齐后的基底 | 5.2 / 5.3 | 
| $W_v, W_T$ | $\mathbb{R}^{D \times k}$ | 历史版本号 $v$ 对应的基底；仿真结束时的最终公共基底 | 5.3 / 6.4 | 
| $\operatorname{St}(D, k), \operatorname{Gr}(D, k)$ | 流形 | Stiefel 流形 $\{W \in \mathbb{R}^{D \times k} : W^T W = I_k\}$；Grassmann 流形 $\operatorname{St}(D,k)/O(k)$ | 导论 / 3.2 | 
| $O(k)$ | 群 | $k \times k$ 正交矩阵群 $\{R \in \mathbb{R}^{k \times k} : R^T R = I_k\}$ | 3.2 | 
| $M, \Lambda_M$ | $\mathbb{R}^{k \times k}$ | 更新后基底的 Gram 矩阵 $M = \tilde{W}^T \tilde{W}$ 及其特征值对角阵 | 4.2 | 
| $\vartheta_j, \vartheta_{\max}$ | $[0, \pi/2]$ | 两个 $k$ 维子空间之间的第 $j$ 个主角度及最大主角度；$S_{jj} = \cos\vartheta_j$ | 3.2 / 5.2 / 5.3 | 
| $R^*$ | $\mathbb{R}^{k \times k}$ | Orthogonal Procrustes 最优正交对齐矩阵，$R^* = U V^T$ | 5.2 | 
| $\operatorname{tr}(\cdot), \operatorname{LT}(\cdot)$ | 算子 | 矩阵迹算子；取矩阵下三角部分（含主对角线）算子 | 1.1 / 3.1 | 
| $\operatorname{QR}_{\text{thin}}(\cdot)$ | 算子 | 经济型（薄）QR 分解，输出 $Q \in \mathbb{R}^{D \times k}$ 与上三角 $R \in \mathbb{R}^{k \times k}$ | 4.2 | 
| $\operatorname{diag}(\cdot), \operatorname{sign}(\cdot)$ | 算子 | 构造对角阵或提取对角元素；逐元素符号函数 | 4.2 | 
| $\Vert{}\cdot\Vert{}_2, \Vert{}\cdot\Vert{}_F$ | 范数 | 向量欧氏范数（$L_2$ 范数）；矩阵 Frobenius 范数 | 导论 / 3.2 | 

### 3. 随机近似、步长调度与版本转换符号

| 符号 | 维度 / 类型 | 含义 | 首次出现 | 
| ----- | ----- | ----- | ----- | 
| $f(s), s_j, h_j, z$ | 标量 / 向量 | Rank-one EVD 久期方程、第 $j$ 个新特征值、未归一化新特征向量及投影 $z = Q^T v_t$ | 1.3 | 
| $R(w)$ | 标量函数 | 瑞利商（Rayleigh Quotient），$R(w) = \frac{w^T \Sigma w}{w^T w}$ | 2.1 | 
| $y_t, Y_t$ | $\mathbb{R}$ 或 $\mathbb{R}^k,\; \mathbb{R}^{B \times k}$ | 单样本在当前基底上的投影标量/向量；批次投影矩阵 $Y_t = R_t W_t$ | 2.1 / 3.1 / 4.1 | 
| $G_t, g_{t,j}$ | $\mathbb{R}^{D \times k},\; \mathbb{R}^D$ | 批次随机梯度/协方差作用矩阵 $G_t = \frac{1}{B} R_t^T Y_t$ 及其第 $j$ 列 | 4.1 / 4.3 | 
| $\eta_t, \eta_0, \eta_{t,j}$ | 正标量 | 第 $t$ 步学习率；基础学习率超参；第 $j$ 列独立自适应学习率 | 导论 / 4.3 | 
| $m_t, c, c_{\max}$ | 正标量 | 残差平方范数的 EMA 估计（追踪 $\operatorname{tr}(C_t)$）；迹归一化基准系数与单步上限 | 4.3 | 
| $b_{t,j}^2, v_{t,j}, \beta_v$ | 正标量 | AdaOja 累积梯度平方和；EMA-AdaOja 滑动平方均值及其平滑系数 | 4.3 | 
| $\epsilon$ | 极小正数 | 数值防除零稳定项（如 $10^{-12}$ 或 $10^{-8}$） | 2.1 / 4.2 / 4.3 | 
| $u_t, u_i, u_i^{(v)}, \hat{u}_i^{(T)}$ | $\mathbb{R}^k$ | $k$ 维投影坐标；历史版本 $v$ 的坐标；近似转换到最终版本 $T$ 的坐标 | 导论 / 5.3 | 
| $A_{T, v}, b_{T, v}$ | $\mathbb{R}^{k \times k},\; \mathbb{R}^k$ | 跨版本历史坐标线性近似转换矩阵 $W_T^T W_v$ 与偏置 $W_T^T(\mu_v - \mu_T)$ | 5.3 | 
| $\alpha_{\text{vis}}$ | $(0, 1)$ | 显示基底向对齐后学习基底平滑插值的速率系数 | 5.3 | 

### 4. 生态模拟、离线降维与评估指标符号

| 符号 | 维度 / 类型 | 含义 | 首次出现 | 
| ----- | ----- | ----- | ----- | 
| $d^2(\theta_i, \theta_j), a_l, D_l, \theta_i^{(l)}$ | 标量 / 向量 | 分层加权平方距离；第 $l$ 层权重系数、参数量与层参数子向量 | 6.1 | 
| $p_{\text{death}}(\theta, t), p_{\text{alive}}(\theta, t)$ | 概率密度 | 时刻 $t$ 死亡事件观测权重分布与当前存活种群权重分布 | 6.1 | 
| $X_{\text{live}}, X_{\text{hist}}$ | 矩阵 | 存活种群权重矩阵（$A \times D$）；离线历史归档权重矩阵（$N_{\text{arch}} \times D$） | 6.2 / 6.4 | 
| $r_i$ | 非负标量 | 活体个体 $i$ 的平面外正交残差模长，$\sqrt{\max(0, |\theta_i - \mu_D|_2^2 - |u_i|_2^2)}$ | 6.3 | 
| $\rho_k$ | $[0, 1]$ | 种群整体实时解释方差比，$\frac{\sum_i |u_i|_2^2}{\sum_i |\theta_i - \mu_D|_2^2}$ | 6.3 | 
| $z_i, z_i^{\text{ref}}, f_\phi(\cdot)$ | $\mathbb{R}^2$ / 函数 | 二维可视化嵌入坐标；锚点参考坐标；参数化 MLP 映射网络 | 6.3 / 6.4 | 
| $\text{NB}, \text{MN}, \text{FP}$ | 样本对集合 | PaCMAP 的近邻对（Neighbors）、中程锚点对（Mid-near）与远距排斥对（Further） | 6.4 | 
| $w_{\text{NB}}, w_{\text{MN}}, w_{\text{FP}}, s_{ij}$ | 标量 | PaCMAP 三类点对的阶段权重及平方距离项 $s_{ij} = 1 + |z_i - z_j|_2^2$ | 6.4 | 
| $L, L_{\text{DR}}, \beta$ | 标量 | 总优化损失函数；降维主损失；锚点一致性正则权重 | 6.3 / 6.4 | 
| $\text{TPS}_{\text{with}}, \text{TPS}_{\text{without}}$ | 标量 | 开启与关闭在线降维模块时的仿真每秒步数（Ticks Per Second） | 6.5 | 

### 5. 跨章节复用符号消歧说明

遵循各细分领域的惯例记号，少量字母在不同章节承担了不同含义，阅读时可按上下文区分：

| 复用符号 | 章节与具体含义对照 | 
| ----- | ----- | 
| $R, R_t, R^*, R(w)$ | **2.1 节**：$R(w)$ 为瑞利商；**3.2 / 5.2 节**：$R, R^* \in O(k)$ 为 $k \times k$ 正交旋转矩阵；**4.1 节**：$R_t \in \mathbb{R}^{B \times D}$ 为批次残差矩阵；**4.2 节**：$R \in \mathbb{R}^{k \times k}$ 为 QR/Cholesky 分解的上三角因子。 | 
| $r_t$ 与 $r_i$ | **1–4 章**：$r_t \in \mathbb{R}^D$ 表示第 $t$ 步的去中心化残差向量；**6.3 节**：$r_i \in \mathbb{R}_{\ge 0}$ 表示第 $i$ 个活体个体的平面外残差标量模长。 | 
| $B$ | **1.2 节**：批次协方差合并公式中的批内中心协方差矩阵；**4.1 / 6.3 节**：Mini-batch 攒批样本数量。 | 
| $h, h_j$ | **1.2 节**：EMA 权重半衰期；**1.3 节**：久期方程求得的未归一化特征向量 $h_j$；**6.1 节**：$h(\theta, t)$ 为智能体死亡风险率（Hazard rate）。 | 
| $\rho, \rho_k$ | **1.3 节**：$\rho = a\gamma$ 为对称秩一扰动系数；**6.3 / 6.5 节**：$\rho_k$ 为种群实时解释方差比。 | 
| $P$ | **4.2 / 6.3 节**：$P = M^{-1/2} \in \mathbb{R}^{k \times k}$ 为 Polar Retraction 的 `float32` 回拉矩阵；**6.1 节**：$P$ 为神经网络隐藏层神经元置换矩阵。 | 

## 参考资料

 1. Oja, E. *Simplified neuron model as a principal component analyzer*. Journal of Mathematical Biology, 1982.

 2. Gu, M., & Eisenstat, S. C. *A Stable and Efficient Algorithm for the Rank-One Modification of the Symmetric Eigenproblem*. SIAM Journal on Matrix Analysis and Applications, 1994.

 3. Brand, M. *Incremental Singular Value Decomposition of Uncertain Data with Missing Values*. ECCV, 2002.

 4. Allen-Zhu, Z., & Li, Y. *First Efficient Convergence for Streaming k-PCA: a Global, Gap-Free, and Near-Optimal Rate*. 2017.

 5. Henriksen, A., & Ward, R. *AdaOja: Adaptive Learning Rates for Streaming PCA*. 2019.

 6. Huang, D., Niles-Weed, J., & Ward, R. *Streaming k-PCA: Efficient guarantees for Oja’s algorithm, beyond rank-one updates*. COLT, 2021.

 7. Wang, Y., Huang, H., Rudin, C., & Shaposhnik, Y. *Understanding How Dimension Reduction Tools Work: An Empirical Approach to Deciphering t-SNE, UMAP, TriMap, and PaCMAP for Data Visualization*. JMLR, 2021.

 8. McInnes, L., Healy, J., & Melville, J. *UMAP: Uniform Manifold Approximation and Projection for Dimension Reduction*. 2018.

 9. Sainburg, T., McInnes, L., & Gentner, T. Q. *Parametric UMAP Embeddings for Representation and Semisupervised Learning*. Neural Computation, 2021.

10. Ainsworth, S. K., Hayase, J., & Srinivasa, S. *Git Re-Basin: Merging Models modulo Permutation Symmetries*. ICLR, 2023.