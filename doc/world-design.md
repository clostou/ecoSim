# ecoSim 世界与智能体协同架构设计原理

> **文档定位：** 本文属于架构与原理解释文档（Explanation），面向参与 `ecoSim` 开发的 C++/CUDA 工程师。全文遵循“顶层需求 → 技术选型 → 单轮更新流程 → 每步执行细节”的顺序，说明模块职责边界、数据结构与内存所有权取舍、CPU 多线程无锁切分以及 CPU/GPU 跨帧流水线机理。动物感知、运动与交互公式见 [animal-design.md](animal-design.md)，植物与食物演化方程见 [plant-food-design.md](plant-food-design.md)，CUDA 句柄协议见 [attnlstm-host-api.md](attnlstm-host-api.md)。

---

## 1. 顶层需求与模块职责边界

### 1.1 仿真规模与系统级约束

`ecoSim` 模拟一个 $4096 \times 4096$ 的连续二维生态系统，全图同时承载约 20,000 个生物实体。这些实体按空间运动属性分为动、静两类：

- **静态具能实体（植物与食物/尸体）：** 约 10,000 至 15,000 株植物及若干动物死亡留下的尸体。它们坐标固定，在生长分株、风媒成苗、被啃食、接触地理障碍凋亡或自然腐败时发生增删。
- **动态具能实体（动物）：** 约 2,000 至 4,000 只猎物与捕食者。它们每帧持续移动、扫描邻域并独立决策。

仿真规模与在线强化学习对底层架构提出了三项硬约束：

1. **永久固定槽位下标：** 每只动物在 GPU 显存中拥有独立的网络权重与 LSTM 隐藏状态（`d_weights[slot]`、`d_lstmState[slot]`）。动物在 CPU 内存池中的下标 `slot` 从出生到死亡必须恒定不变，才能维持 CPU 状态与 GPU 显存 1:1 映射，免除每帧维护映射表与跨 PCIe 搬运权重的开销。
2. **智能体实现可热替换：** 同一套生态引擎需支持无缝切换或混跑多种决策子模块，包括 GPU 上的 `attnlstm`、轻量级前馈网络 `fcn` 以及确定性预设规则集 `ruleset`。
3. **CPU 全核无锁并行与异构流水重叠：** CPU 侧的邻域查询、观测编码、碰撞解算、全体实体状态演化与渲染顶点组装必须多线程并行；同时 CPU 多核计算需与 GPU 的 CUDA 推理流及 OpenGL 渲染管线重叠运行，将单帧总耗时控制在毫秒级。

### 1.2 单向解耦的三层模块拓扑与纯数据事件契约

系统按单向依赖 **`world` $\to$ `agent` $\to$ `{ attnlstm, fcn, ruleset }`** 划分为三层，模块间不传递回调句柄，统一通过紧凑的纯数据事件（`ObservationEvent`、`ContactEvent`）交互：

```mermaid
flowchart TB
    subgraph WORLD["world 模块（非生物环境、全部空间网格与链表索引、平滑密度场与物理碰撞）"]
        W_ENV["环境与密度标量场 ScalarGridView<br/>climate / animal·plant·food_density / sdf"]
        W_CSR["动态网格: DynamicCSRGrid + 16B EntityProxy"]
        W_STATIC["静态增量网格: StaticEntityGrid<br/>cell_heads[] + cell_counts[] + cell_id/prev/next[slot]"]
        W_PHYS["表面净距搜索产出 ObservationEvent[]<br/>动物+树干碰撞 + SDF 投影产出 ContactEvent[]"]
    end

    subgraph AGENT["agent 模块（OrganicEntityPoolBase 纯原始数据存储、MetabolismStage 演化与大脑桥接）"]
        POOLS["纯 SoA 原始属性池（三池直接继承无虚函数基类 OrganicEntityPoolBase）<br/>AnimalPool · PlantPool · FoodPool"]
        STAGE["统一演化算子 MetabolismStage<br/>update_animals / plants / foods_range"]
        MGR["EcosystemAgentManager<br/>观测编码 · 速度滤波 · 接触演化 · 内部生死与槽位变更流水"]
        ARENA["固定连续内存 AgentIoArena<br/>（仅挂载 CPU 智能体时分配）"]
    end

    subgraph SUBS["独立智能体子项目（统一输入 8×16 + 8，统一输出 vx, vy ∈ [-1, 1]²）"]
        GPU["attnlstm（GPU 子模块）<br/>子模块自持锁页通道内存"]
        FCN["fcn（前馈网络子模块）<br/>接收外部固定内存指针"]
        RULE["ruleset（预设规则集子模块）<br/>接收外部固定内存指针"]
    end

    POOLS -->|"只读访问连续 SoA 坐标/半径列"| W_CSR
    POOLS -->|"消费 SlotLifecycleEvent[] 增量同步链表与格计数"| W_STATIC
    W_PHYS -->|"传入 ObservationEvent[] / ContactEvent[]"| MGR
    W_ENV -->|"EntityStepEnv 只读标量场视图"| MGR
    MGR --> STAGE
    STAGE <--> POOLS
    MGR -->|"GPU 模式: 借出子模块锁页指针直写"| GPU
    MGR -->|"CPU 模式: 写入 AgentIoArena 并传裸指针"| ARENA
    ARENA --> FCN
    ARENA --> RULE
```

三层职责与类型可见性边界如下：

- **`agent` 模块**统管生态系统中**全部具能实体**（动物、植物、尸体）的原始状态与生理生命周期，**不持有也不感知任何空间网格或静态链表结构**：`entity_pools.hpp` 中三大实体池对称地直接继承无虚函数基类 `OrganicEntityPoolBase`，专注连续 SoA 列存储、槽位分配回收与有序槽位变更流水（`SlotLifecycleEvent`）；`metabolism.hpp` 中的 `IMetabolismStage` / `MetabolismStage` 统一承载三类实体的范围并行状态演化算子；门面 `EcosystemAgentManager` 统筹出生克隆、限密分株、风媒成苗、死亡转尸，对外提供 `EntityKind` 参数化的统一池查询（`pool_of`、`entity_count`、`extract_proxies`、`lifecycle_events`）、分类能量账本 `EnergyAuditLedger` 与统一检视结构 `EntityStats`。纯内部使用的列组、CSR 索引及局部缓冲统一隔离在 `ecosim::agent::detail` 中。
- **`world` 模块**独占非生物环境场、**全部空间加速结构**（动物动态网格 `DynamicCSRGrid` 以及植物/食物静态双向链表网格 `StaticEntityGrid`）、$3 \times 3$ 平滑局部种群密度表与地形 SDF，负责驱动单帧六步循环：在感知阶段按表面净距搜索邻域产出 `ObservationEvent[]`；在物理阶段解算动物及植物树干碰撞、检测几何重叠（含动物交互、地形碰撞与两株植物树干根茎重叠）产出双向 `ContactEvent[]`；在实体更新阶段传入纯只读的 `EntityStepEnv` 视图，并在 `step_entities` 返回后消费 `SlotLifecycleEvent[]` 以 $O(\Delta N)$ 增量同步 `StaticEntityGrid` 与格计数。
- **智能体子项目（`attnlstm`、`fcn`、`ruleset`）**独立构建，对外遵循相同的输入输出契约：输入为 `16 × 8` 外部观测与 `8` 维内部状态，输出为归一化期望速度 `(vx, vy) ∈ [-1, 1]²`，并可通过 `AgentDiagnostics` 向 `EntityStats` 提供训练步数、A2C 调试量与权重规约统计。

---

## 2. 核心技术选型与方案取舍

### 2.1 实体存储：共享 `OrganicEntityPoolBase` 的纯原始属性 SoA 与空间索引剥离

组织多类生态实体时，两类常见备选方案均难以兼顾硬件吞吐与固定槽位约束：

- **基于多态继承的 AoS（Array of Structures）：** 将实体全部字段封入带虚表的派生类对象。植物光合或顶点提取只需读取 1–2 个字段，却被迫把整条对象的冷字段拉入缓存行，阻碍 AVX2 向量化并引入虚表跳转。
- **紧凑压缩容器（Swap-and-Pop 双向映射池）：** 删除时搬移尾部元素填补空位。物理搬移违背了动物槽位永久固定的硬约束，且按稳定 ID 读取需经 `data[indexes[id]]` 两跳随机访存（15,000 株植物实测随机读慢约 2.1 倍）。

**当前方案：共享无虚函数基类 `OrganicEntityPoolBase` 的纯原始数据 SoA + 空间索引与演化算子正交分离**

系统摒弃虚表多态层次，同时将空间网格链表彻底剥离出 `agent` 数据层，在 `detail` 命名空间下将正交属性拆分为 32 字节对齐的连续数组列组，由三池对称继承无虚函数公共基类 **`OrganicEntityPoolBase`**：

- **`OrganicEntityPoolBase`（三池统一底座）：** 统一封装槽位管理列 `SlotColumns`（单字节 `alive[]`、64 位位图 `alive_bits[]`、代数版本号 `generation[]`、扫描上界 `high_water_mark` 与倒序 LIFO `free_slots`）、空间几何列 `SpatialColumns`（`pos_x[]`、`pos_y[]`、外半径 `radius[]`）、唯一能量标尺列 `reserve[]` 以及**按发生顺序追加的槽位生命周期流水 `SlotLifecycleEvent[]`**，并提供共用的能量求和与紧凑代理提取能力（`extract_proxies_range`）。
- **三池专属正交原始属性列（零网格链表字段）：**
  - `AnimalPool` 组合运动学列 `KinematicsColumns`（只读快照 `vel_x/y`、试探速度 `next_vel_x/y`、驱动强度 `drive_effort_sq`）、生理列 `VitalityColumns`（`health`、`stamina`、`breed`、`age`）、`species[]` 与智能体控制面列；
  - `PlantPool` 维护中心树干刚体碰撞半径 `collision_radius`（$r_{p,\min}$，与疏冠观测/进食外径 `radius` $r_p$ 构成双半径）、冠层密度 `density[]` 与扩张进度 `spread_accum[]`；
  - `FoodPool` 维护基础腐败率 `decay_rate[]`、存续倒计时 `ticks_left[]` 与 `origin_species[]`。
- **存储容器、空间索引与演化算子三向解耦：** `entity_pools.hpp` 只负责纯原始数据列存储与槽位增删记账；静态空间链表归属 `world` 模块的 `StaticEntityGrid`；动物、植物、尸体的单步状态更新公式全部统一收敛在 `metabolism.hpp` 的 `MetabolismStage`（`update_animals_range`、`update_plants_range`、`update_foods_range`）中。

该布局同时保障了三项工程特性：

1. **64 槽对齐消除伪共享：** 1 个 `uint64_t alive_bits` 字恰好覆盖 64 个槽位，对应 `float` 列中的 256 字节（整整 4 条 64B 缓存行）。多线程按 64 槽整数倍切分 `SlotRange` 时，不同线程绝不会写同一条缓存行或同一个位图字。
2. **按占空率分化扫描：** 高占空比的 `PlantPool`（上限 32,768）采用无分支掩码 `float(alive[i])` 流式推进，单核全量 AVX2 更新仅约 8–14 µs；低占空比的 `FoodPool`（上限 4,096）借助 `alive_bits` 硬件位扫描跳过空段，腐败结算仅约 1 µs。
3. **热路径下标与 UI 句柄分离：** 内部感知与碰撞热路径只传 4 字节 `uint32_t slot` 一跳寻址；外部跨帧引用（如 UI 点选个体调用 `inspect_entity`）使用 8 字节 `EntityHandle { slot, generation }` 防悬垂。

### 2.2 空间索引与中观密度表：`World` 独占动静双网格、有序槽位流水同步及 `ScalarGridView`

遵循**“数据不动，索引动”**与**“零运行期堆分配”**原则，系统将全部空间索引封装在 `world` 模块内部，采用动静分离双网格：

| 网格实例（均归属 `World`） | 索引对象 | 更新方式与耗时 | 核心结构 | 并发与缓存优势 |
|---|---|---|---|---|
| **`DynamicCSRGrid`** | `AnimalPool` | **协调线程串行重建**：并行提取代理后，单线程串行执行 3 趟线性扫描（计数 → 前缀和 → 散射，3,000 个体约 30 µs）；查询期只读 | `cellStart[16385]` + 16B `EntityProxy[]` + 2KB `occMask[256]` | 串行顺序写免除多线程原子争用；连续代理常驻 L2/L3，支持全核无锁只读与 AVX2 距离筛选 |
| **`StaticEntityGrid`** | `PlantPool` / `FoodPool` | **协调线程串行增量改写**：`step_entities` 后单线程按序回放 `SlotLifecycleEvent[]` $O(\Delta N)$ 改写链表（1% 增删约 2–4 µs）；查询期只读 | `cell_heads[16384]` + `cell_counts[16384]` + 以 `slot` 为下标的平行数组 `cell_id/prev/next[max_slots]` | 串行缝合双向链表指针消除锁/CAS 开销，零堆分配（12 B/槽）；感知与碰撞期指针表完全静止，全核无锁只读 |

由于 `PlantPool` 与 `FoodPool` 的槽位下标 `slot ∈ [0, capacity)` 固定，`World::StaticEntityGrid` 用平行连续数组 `cell_id[slot]`、`prev[slot]`、`next[slot]` 表达双向链表，无需动态分配节点，且通过按序回放 `OrganicEntityPoolBase::lifecycle_events()` 严密闭合**同帧槽位释放即复用**的边界问题：

- 在单步 `step_entities` 末尾的生命周期提交中，旧植株可能在坐标 $(x_{\text{old}}, y_{\text{old}})$ 枯萎释放槽位 $s$，紧接着分株或风媒新苗立刻从空闲栈弹出同一个 $s$ 并覆写为新坐标 $(x_{\text{new}}, y_{\text{new}})$（此时 `alive_bits` 前后均为 `1`，单纯做位图异或会漏掉网格迁移）；
- `OrganicEntityPoolBase` 按真实发生顺序追加 `{ slot = s, Released }` 与 `{ slot = s, Spawned }`：`World` 回放时，先处理 `Released(s)`——直接依据 `StaticEntityGrid` 自身保存的旧 `cell_id[s]` $O(1)$ 摘除链表并递减旧格 `cell_counts`（无需读取已被覆写的坐标列）；再处理 `Spawned(s)`——读取当前新坐标 $(x_{\text{new}}, y_{\text{new}})$ $O(1)$ 头插新格并递增新格 `cell_counts`，随后调用 `clear_lifecycle_events()` 清空流水。

引入边长 32 的 $128 \times 128$ 网格后，邻域搜索从 $O(N^2)$ 降至 **$O(N \cdot k)$**。在 $4096 \times 4096$ 地图、20,000 实体与感知半径 $R = 128$ 下，单只动物平均检查候选数 $k \approx 176$，单帧距离判定从 $4.0 \times 10^8$ 次降至约 $5.3 \times 10^5$ 次。

与此同时，为支撑植物逻辑斯蒂限密分株、动物同类过密代谢/限育与尸体聚集加速分解三项中观 Lotka-Volterra 阻尼机制，系统无需额外执行第三趟实体间紧邻搜索，而是**直接复用上述 $128 \times 128$ 网格顺手构建平滑密度表（方案 A）**：

1. **零额外遍历的单格计数采集：** `StaticEntityGrid` 在按序回放植物与食物的 `SlotLifecycleEvent` 时已在内部同步维护好 `cell_counts[16384]`；`DynamicCSRGrid` 在步骤 ①a 线性散射 `EntityProxy` 时顺手按 `SpeciesId` 统计每格各物种个体数。
2. **微秒级 $3 \times 3$ 可分离盒式平滑：** 对 $128 \times 128$ 原始计数执行横纵分离的 $3 \times 3$ 盒式滤波，消除跨格边界的密度阶跃。单层浮点表仅占 64 KB（全套密度表合计百余 KB，常驻 L2 缓存），全图平滑仅耗时数微秒。
3. **统一二维标量网格视图 `ScalarGridView`：** 气候宜居度场（`climate_grid`）、多物种分层同类密度场（`animal_density`）、植物局部密度场（`plant_density`）、食物局部密度场（`food_density`）及地形距离场（`sdf_grid`）统一封装为纯只读视图 `ScalarGridView`，装入 `EntityStepEnv` 供 `Agent` 在步骤 ④ 中按坐标 $O(1)$ 查表读取。

### 2.3 静态障碍表达：预计算 2D 有向距离场（SDF）与距离早停八方向球追踪

相比边界线段网格（查询随线段密度变慢且穿墙后难以恢复），系统在地图加载时通过精确欧氏距离变换在约 10 ms 内预计算 $1024 \times 1024$ 浮点表 `sdf[H][W]`（每像素 4 世界单位，整表 4 MB 常驻 L3，只读共享）：可行走区为正距离，障碍内为负嵌入深度。每次动物贴墙投影或植物侵入障碍判定均只需常数次采样（严格 $O(1)$），负距离与梯度可将挤入墙内的动物沿外法线平滑弹出。在动物地形感知中，先做 1 次 SDF 读取判断全局最近障碍是否在观测半径内：开阔地一次读取即早停跳过；靠近地形障碍时（可选开关 `enable_multi_dir_obstacle_obs`）直接从安全半径 $d_0 = \text{SDF}(x, y)$ 起步沿上下左右与对角线 8 个固定方向做球追踪，每个方向仅需 2–4 次采样即可捕获走廊双壁与凹角边界并送入 Top-16 排序。

### 2.4 智能体通信内存：双模式固定内存所有权

`agent` 与策略子模块通过平凡标准布局记录（`AgentInput` 544 B、`AgentCtrl` 24 B、`AgentOutput` 8 B）交换数据，按计算位置划分固定内存所有权（`MemoryOwner`）：

- **GPU 智能体（`MemoryOwner::Submodule`，如 `attnlstm`）：** 锁页多通道缓冲归子模块所有；`agent` 侧 `AgentIoArena` 保持 0 字节，按块借出 `BlockInputLease` 多线程直写编码后的观测，异步提交后借出 `BlockOutputLease` 多线程直读动作。
- **CPU 智能体（`MemoryOwner::AgentModule`，如 `fcn`、`ruleset`）：** 固定连续缓冲 `AgentIoArena` 归 `agent` 模块所有；子模块内部不设通信缓冲，`agent` 填充后直接把 `(inputs*, ctrls*, outputs*)` 裸指针与子区间传给子模块就地并行计算。

---

## 3. 单轮仿真更新主流程与异构流水线

### 3.1 六步闭环顺序与 CPU 多线程并行策略

单帧严格按**“① 网格重建与观测计算 → ② 智能体决策 → ③ 物理计算 → ④ 全体实体状态更新 → ⑤ 非生物环境更新 → ⑥ UI 渲染与事件处理”**闭环推进：

```mermaid
flowchart LR
    S1["① 网格重建与观测计算<br/>重建 DynamicCSRGrid<br/>按块产出 ObservationEvent[]<br/>Agent 并行组装 8×16+8"] -->
    S2["② 智能体决策<br/>CPU 分片就地推理<br/>或 GPU 异步流推理学习"] -->
    S3["③ 物理计算<br/>③a 按块滤波写 next_vel<br/>③b 全局碰撞投影并产出双向 ContactEvent[]"] -->
    S4["④ 实体状态更新<br/>ContactEvent 直驱三池并行演化<br/>Agent 提交生死 · World 增量同步静态网格"] -->
    S5["⑤ 环境更新<br/>天气扩散与昼夜步进<br/>原位覆盖 EnvGrid"] -->
    S6["⑥ UI 渲染与事件处理<br/>GPU OpenGL 异步渲染<br/>CPU 处理事件并预取下帧首块"]
```

这一顺序保证：新投放或刚繁殖的个体进入新帧后先经步骤 ① 纳入网格与感知；步骤 ③、④ 结算出的奖励 $r_t$ 与死亡控制命令自然随下一帧新状态 $s_{t+1}$ 送入网络完成在线 A2C 更新；步骤 ④、⑤ 收口后整个世界处于完全自洽的 $W_{t+1}$ 快照供步骤 ⑥ 无撕裂渲染。

CPU 侧的大数据量计算全部交由 `ThreadPool::parallel_for` 无锁并行，仅将数微秒级的索引散射或槽位变更同步留在协调线程串行完成：

| 步序与子阶段 | CPU 多线程并行切分方式 | 无锁隔离机制 |
|---|---|---|
| **①a 动态网格重建** | `extract_proxies_range` 按 64 槽并行提取代理；CSR 三趟散射单线程执行 | 3,000 个代理散射仅约 30 µs，顺序写缓存行远快于多线程原子争用 |
| **①b 分块邻域搜索与编码** | 块内桶排后，`World` 多线程搜邻域产出 `ObservationEvent[]`；`Agent` 按 **64 槽粒度**并行编码 `AgentInput/Ctrl` | 双网格、SDF 与三池快照全只读；各线程写独立切片的通信缓冲 |
| **② 智能体决策** | CPU 后端：克隆初始化后按 **64 槽粒度**并行调用 `evaluate_external_range`；GPU 后端：CUDA 多流异步执行 | 每槽拥有独立网络权重与前向缓存，线程间零共享写 |
| **③a 试探速度滤波** | 随块回收输出后，按 **64 槽粒度**并行调用 `apply_actions_range` | 只读 $t$ 时刻 `vel_x/y`，写各自切片的 `next_vel_x/y` 与 `drive_effort_sq` |
| **③b 全局碰撞与接触检测** | 按 `[0, high_water_mark)` **64 槽对齐**全核并行解算并调用 `commit_physics` | Gather 模式只读邻格试探位置，写自身 `pos/vel`；双向 `ContactEvent` 推入**线程私有缓冲** |
| **④ 全体实体状态更新** | `step_entities` 内动、植、尸三池各自按 **64 槽整数倍**全核并行演化；末尾串行提交生死，`World` 消费变更流水更新 `StaticEntityGrid` | 64 槽对齐独占 `alive_bits` 字与 256B 缓存行段；局部生死记入分片私有缓冲，静态网格增量同步仅 2–4 µs |
| **⑤ 非生物环境更新** | 按 `EnvGrid` **二维网格行块（Row-Tile）**多线程并行原位更新 | 各线程写互不重叠的网格行；GPU 模式下直接填入尾块等待窗口执行 |
| **⑥ UI 渲染与事件** | **前缀和分片并行**填充顶点暂存区；主线程提交 OpenGL 后处理事件 | 各线程按前缀和偏移写独立顶点段；GPU 光栅化与 CPU 事件/下帧预取跨设备并行 |

### 3.2 跨块异步流水线、SFML GPU 渲染重叠与甘特图

由于步骤 ①b 与 ② 占据单帧计算量的 80%–85% 以上，系统采用**两段式异构流水线**：前端通过 `next_vel_x/y` 速度快照隔离（64 KB）实现 `[块 b+1 观测生成与编码] || [块 b GPU 推理训练] || [块 b-1 试探速度滤波]` 三级跨块重叠，并在尾块 GPU 等待窗口内原位覆盖更新 `EnvGrid`；后端在全员 `next_vel` 就绪后全核同步执行 `③b` 碰撞接触检测、`④` `step_entities` 全体实体更新及 `World` 静态网格增量同步。

在帧尾第 ⑥ 步中，**SFML 3.0（`SFML::Graphics`）底层基于 OpenGL GPU 硬件加速管线**。采用显存驻留的 `sf::VertexBuffer`（`Usage::Stream`）并关闭垂直同步阻塞后，CPU 并行打包完顶点，主线程调用 `vertexBuffer.update()`、`window.draw()` 与 `window.display()` 仅需数十微秒便把绘制指令压入驱动队列，**实际光栅化交由 GPU 异步执行**。CPU 提交绘制后立即并行轮询窗口事件，事件落池（并同步静态网格）后无需等待 GPU 画完当帧，直接**跨帧提前完成下一周期（$t+1$）的 `①a` 网格重建与 `①b Block 0` 观测生成及编码**，消除帧间气泡。

```mermaid
sequenceDiagram
    participant Main as CPU 协调/窗口线程
    participant Pool as CPU 线程池 (ThreadPool)
    participant GPU as GPU (CUDA 流 + OpenGL 队列)

    Main->>Main: ①a 重建 DynamicCSRGrid 与平滑密度表 (~30 µs)
    Main->>Pool: ①b Block 0 桶排搜邻域 -> submit_decision_block(0, obs_0) 并行编码
    Main->>GPU: ② 异步提交 Block 0 (CUDA H2D + 推理/A2C + D2H)
    par 跨块二级重叠
        Main->>Pool: ①b Block 1 搜邻域 -> submit_decision_block(1, obs_1) (只读 t 时刻 vel_x/y)
    and
        GPU->>GPU: ② Block 0 CUDA 执行中
    end
    Main->>GPU: ② 异步提交 Block 1
    par 跨块三级重叠
        GPU-->>Main: 回收 Block 0 输出
        Main->>Pool: ③a Block 0 64槽并行滤波 -> 写 next_vel_x/y
        Main->>Pool: ①b Block 2 搜邻域 -> submit_decision_block(2, obs_2)
    and
        GPU->>GPU: ② Block 1 CUDA 执行中
    end
    Main->>GPU: ② 异步提交尾块 Block 2
    par 尾块等待窗口原位隐藏环境更新
        Main->>Pool: ⑤ 按行块并行原位更新 EnvGrid 与 day_tick (零双缓冲)
    and
        GPU->>GPU: ② Block 2 CUDA 执行中
    end
    GPU-->>Main: finish_decision_step 回收尾块并并行写完 next_vel_x/y
    Main->>Pool: ③b 全核 Gather 碰撞 + SDF 投影 -> commit_physics + 收集双向 ContactEvent[]
    Main->>Pool: ④a step_entities(contacts, env) 动/植/尸三池 64槽并行演化
    Main->>Main: ④b 内部提交生死/分株/风媒 -> World 消费 lifecycle_events 增量更新 StaticEntityGrid
    Main->>Pool: ⑥a 并行打包 sf::Vertex
    Main->>GPU: ⑥a 提交 sf::VertexBuffer::update + draw + display
    par 帧尾与跨帧重叠：GPU 渲染 || CPU 事件与下帧首块预计算
        GPU->>GPU: ⑥c OpenGL 硬件光栅化渲染画面
    and
        Main->>Main: ⑥b 处理窗口与交互事件 -> (t+1) ①a 预重建 CSR
        Main->>Pool: (t+1) ①b 预生成并编码下一帧 Block 0 观测
    end
```

```mermaid
---
displayMode: compact
---
gantt
    title 单帧及跨帧异构并行流水线甘特图（3 个逻辑块，横轴为归一化相对时间刻度）
    dateFormat YYYY-MM-DD HH:mm:ss
    axisFormat %S

    section 协调 ①a 动态网格
    ①a 重建动态 CSR 与密度表       :a0, 2026-01-01 00:00:00, 1s
    下帧 ①a 预重建 CSR             :n_a0, 2026-01-01 00:00:24, 1s

    section 协调 ④b 生死同步
    ④b 生死提交与静态网格同步     :c_com, 2026-01-01 00:00:20, 1s

    section 协调 ⑥a 绘制提交
    ⑥a 提交 OpenGL 绘制队列       :gl_sub, 2026-01-01 00:00:22, 1s

    section 协调 ⑥b 窗口事件
    ⑥b 处理窗口与交互事件         :evt, 2026-01-01 00:00:23, 1s

    section 线程池 ①b 观测
    ①b B0 观测                     :b0_o, 2026-01-01 00:00:01, 3s
    ①b B1 观测                     :b1_o, 2026-01-01 00:00:04, 3s
    ①b B2 观测                     :b2_o, 2026-01-01 00:00:08, 3s
    下帧 ①b B0 预编码              :n_b0, 2026-01-01 00:00:25, 3s

    section 线程池 ③a 滤波
    ③a B0 滤波                     :b0_v, 2026-01-01 00:00:07, 1s
    ③a B1 滤波                     :b1_v, 2026-01-01 00:00:11, 1s
    ③a B2 滤波                     :b2_v, 2026-01-01 00:00:15, 1s

    section 线程池 ⑤ 环境
    ⑤ 行块并行原位更新 EnvGrid    :env, 2026-01-01 00:00:12, 3s

    section 线程池 ③b 物理
    ③b 全核碰撞投影与接触收集     :phys, 2026-01-01 00:00:16, 2s

    section 线程池 ④a 演化
    ④a step_entities 三池并行     :bio, 2026-01-01 00:00:18, 2s

    section 线程池 ⑥a 顶点
    ⑥a 分片并行打包渲染顶点       :vpack, 2026-01-01 00:00:21, 1s

    section GPU ② CUDA 决策
    ② B0 CUDA                      :g0, 2026-01-01 00:00:04, 3s
    ② B1 CUDA                      :g1, 2026-01-01 00:00:07, 4s
    ② B2 CUDA                      :g2, 2026-01-01 00:00:11, 4s
    下帧 ② B0 CUDA                 :n_g0, 2026-01-01 00:00:28, 3s

    section GPU ⑥c 硬件渲染
    ⑥c SFML OpenGL 异步光栅化     :gl_hw, 2026-01-01 00:00:23, 4s
```

### 3.3 跨模块接口执行流图（`World` ↔ `Agent` 与 `UI` 边界）

下图仅保留 `World`、`Agent` 与 `UI` 模块之间实际交互的对外接口函数、公开列访问器与跨模块数据类型（以及规划中的 `UI` 渲染与事件接口 `ui.submit_render` / `ui.poll_and_apply_events`）：

```mermaid
flowchart TD
    P1A["①a 提取动态代理重建网格与平滑密度场<br/>mgr.extract_proxies(EntityKind::Animal, range, proxies) -> EntityProxy[]<br/>3×3 平滑生成 animal_density / plant_density / food_density"] --> P1B

    P1B["①b & ② 前半：按块传入表面净距观测事件并提交决策<br/>mgr.begin_decision_step(day_tick)<br/>sort_block_slots_by_cell(...) -> World 生成 ObservationEvent[]<br/>mgr.submit_decision_block(block_id, block_obs, block_env)<br/>(或整步调用 mgr.submit_decision_step(...) -> AsyncPipelineTicket)"]

    P1B -->|"等待 GPU 尾块窗口期"| P5["⑤ 非生物环境原位更新 (World 内部)<br/>并行覆盖更新 climate_grid 与 day_tick"]
    P1B --> P3A
    P5 --> P3A

    P3A["② 后半 & ③a：回收决策动作并写入试探速度<br/>mgr.finish_decision_step()<br/>产出列: animals.next_vel_x(), animals.next_vel_y()"] --> P3B

    P3B["③b 动物与植物树干碰撞、真实状态提交与双向接触收集<br/>只读列: animals, plants.collision_radius() / radius(), foods<br/>mgr.commit_physics(resolved_pos_x, resolved_pos_y, resolved_vel_x, resolved_vel_y)<br/>ContactEvent::push_pair(...) -> ContactEvent[] (含两植物树干重叠 < 2*r_{p,min})"] --> P4

    P4["④ 全体具能实体演化 + World 增量同步静态网格<br/>mgr.step_entities(contacts, EntityStepEnv [纯只读 ScalarGridView 气候/三类密度/SDF])<br/>World 消费 mgr.lifecycle_events(Plant/Food) -> 更新 StaticEntityGrid -> clear_lifecycle_events"] --> P6

    P6["⑥ 渲染提交、实体检视与事件更新 (规划接口)<br/>ui.submit_render(world, mgr)  [只读 alive_bits(), pos_x()/pos_y(), climate_grid 提交 GPU]<br/>mgr.inspect_entity(kind, EntityHandle) -> EntityStats  [点选查看任意实体与智能体统计]<br/>ui.poll_and_apply_events(world, mgr)  [GPU 渲染同时 CPU 处理交互并预取下帧首块]"] --> P1A
```

---

## 4. 单帧关键步骤的执行细节

### 4.1 步骤 ①：动态网格重建、平滑密度采样与观测事件（`ObservationEvent`）传递

1. **动态网格与动物密度表构建（①a）：** `World` 调用 `animals.extract_proxies_range` 按 64 槽并行提取存活个体的 16 字节 `EntityProxy`，经“格子计数 → 前缀和 → 散射”三趟线性写构建 `DynamicCSRGrid` 与 2 KB `occMask`，并在散射阶段顺手按物种统计 $128 \times 128$ 单格数量，经一次微秒级 $3 \times 3$ 可分离盒式平滑生成 `animal_density` 视图（静态植物与食物网格则对增量维护的单格计数做同样的 $3 \times 3$ 平滑得到 `plant_density` 与 `food_density`）。
2. **块内空间桶排与表面净距螺旋搜索（①b 前半）：** 宏观上按连续 `slot` 块推进以对齐 GPU 权重槽位；每个块内部先调 `sort_block_slots_by_cell` 按 14-bit 网格号做计数桶排，使 `World` 多线程沿网格与 4 MB SDF（先做 1 次 SDF 距离早停读取，落入视野内时可选触发上下左右及对角线 8 方向球追踪采样障碍表面，配合栈上 `TopKNeighborCollector<16>` 按表面边缘净距平方早停剪枝）扫描时保持高 L1/L2 缓存命中率。
3. **纯数据观测事件组装与灌木藏匿涌现（①b 后半）：** `World` 直接输出 24 字节观测事件 `ObservationEvent { observer_slot, target_kind, target_slot, dx, dy, sort_dist_sq }`，其中 `(dx, dy)` 保存圆心位移以维持径向压缩方位角精确不变，`sort_dist_sq` 保存表面边缘净距平方 $\max(0,\; d_{\text{center}} - r_{\text{obs}})^2$（植物取疏冠外径 $r_p$）。猎物与捕食者均开启植物感知（`perceive_plants = true`），成片大冠幅灌木自动占满捕食者 Top-16 槽位而将深处猎物挤出视野，无需逐对执行射线–圆求交。调用 `mgr.submit_decision_block`（或 `submit_decision_step`）后，`Agent` 线性构建块级 CSR 索引，按 64 槽分片无锁完成物种过滤、Top-16 排序、语义编码（静态地理障碍固定 `type = 000, flag = 1.0`；捕食者看植物按树干碰撞截面积编码 `type = 000`）与内部状态组装。

### 4.2 步骤 ② 与 ③a：异构智能体决策与速度快照隔离

- **CPU 与 GPU 双路径调度：** CPU 后端（`fcn`、`ruleset`）先完成新生克隆权重初始化，再由 `ThreadPool` 按 64 槽并行就地推理并紧接在同一线程热缓存上执行速度滤波；GPU 后端（`attnlstm`）通过 `has_block_work` 跳过空块，借出锁页输入块并行填充后异步提交，遇通道背压时自动回收就绪块并行滤波。
- **1 帧死槽隔离与速度快照分离：** 死亡动物通过 `mark_dead` 先失活并挂起 `Discard` 命令，等 `finish_decision_step` 确认控制面送达后再由内部 `reclaim_discarded_slots` 归还空闲栈，杜绝同帧父代死槽被抢占。滤波阶段只读 $t$ 时刻 `vel_x/y` 并将试探速度写入 `next_vel_x/y`，确保跨块并发观测零数据竞争。

### 4.3 步骤 ③b：动物与植物树干碰撞投影及双向 `ContactEvent` 收集

全员 `next_vel_x/y` 就绪后，`World` 按 64 槽分片在全核上无锁执行试探积分、周围 $3 \times 3$ 格 Gather 雅可比刚体排斥（同时覆盖邻近动物躯体半径与静态植物的**中心树干刚体碰撞半径** `PlantPool::collision_radius()` $r_{p,\min}$，允许动物自由进入 $[r_{p,\min},\; r_p]$ 的外圈疏冠区驻留藏匿）、SDF 硬投影与边界夹紧，随后调用 `mgr.commit_physics` 并行写回最终 `pos_x/y` 与真实 `vel_x/y`。

在几何重叠检测中，物理线程不预设任何伤害或进食数值，仅通过 `ContactEvent::push_pair` 向线程私有队列记录 12 字节接触事件 `ContactEvent { self_kind, other_kind, self_slot, other_slot }`：

- **生物实体间接触（猎物触碰植物外圈疏冠 $r_p$、捕食者触碰猎物或尸体、两株植物的中心树干根茎距离 $< 2 r_{p,\min}$ 发生重叠）：** 同时为接触双方生成对称事件，供双方各自更新内部状态；
- **生物实体接触静态地理障碍（动物撞墙、岸边植物外圈 $r_p$ 侵入岩壁或水体）：** 仅向该生物实体生成 `other_kind == EntityKind::Obstacle` 的单向事件，静态障碍自身不接收事件。

### 4.4 步骤 ④：`step_entities` 统一 `MetabolismStage` 演化、静态网格增量同步与能量账本

`World` 将收集的 `ContactEvent[]` 与携带五类纯只读 `ScalarGridView`（`climate_grid`、`animal_density`、`plant_density`、`food_density`、`sdf_grid`）的 `EntityStepEnv` 传入 `mgr.step_entities(contacts, env)`，由 `Agent` 在内部闭环全部实体的演化与槽位生死，随后 `World` 增量同步静态空间网格：

1. **接触快照解析与 `MetabolismStage` 三池 64 槽并行演化：** `Agent` 基于 $t$ 时刻只读状态快照构建 `ContactEvalContext` 完成多方按需比例分配与根茎重叠标记（详见 [animal-design.md](animal-design.md) 与 [plant-food-design.md](plant-food-design.md)），随后通过 `MetabolismStage` 对三池分别执行 64 槽对齐并行更新：
   - **`update_animals_range`（动物池）：** 按坐标 $O(1)$ 采样气候与同类密度 `animal_density`，结算进食吸收、耐力消耗、受同类拥挤上调的基础与运动代谢、受击与饥饿掉血、耗能自愈、撞墙冲量惩罚以及受过密门槛抑制的克隆繁殖；
   - **`update_plants_range`（植物池）：** 按坐标 $O(1)$ 采样气候与局部植物密度 `plant_density`；收到 `ContactEvent{Plant, Plant}` 的根茎重叠植株与接触静态地理障碍的植株共享瞬时受迫掩码 `m_obs = 1`（重叠存续期内双双阻断光合、扣除受迫损失并回退分株，弱苗枯死解除重叠后余株自然恢复），其余植株以无分支掩码流式结算被啃食扣减、全天候维持呼吸耗能、超过光照阈值 $\theta_{\text{light}}$ 启动的光合固碳、双半径冠层松弛，以及受逻辑斯蒂密度余量 $(1 - \hat{\rho}_p)$ 调制的无性分株进度；
   - **`update_foods_range`（食物池）：** 按 `alive_bits` 跳空采样气候与局部尸体密度 `food_density`，结算被进食扣减、受气候与局部聚集度双重加速的混合腐败、存续倒计时及动态坍缩半径。
2. **模块内部生命周期提交与 `World` 静态网格 $O(\Delta N)$ 增量同步：** 并行区汇合后，`step_entities` 在 `Agent` 内部释放枯萎植物与腐尽尸体槽位，直接生成死亡动物遗骸、克隆动物子代、环形分株子株（无需查询外部空间链表）与全图 $O(1)$ 风媒幼苗，并按发生顺序向各池追加 `SlotLifecycleEvent`；`step_entities` 返回后，`World` 按序消费植物与食物的 `lifecycle_events()`，以 $O(1)$/条更新自身的 `StaticEntityGrid` 双向链表与单格计数，再调用 `clear_lifecycle_events()` 收口。
3. **多路径分类能量账本（`EnergyAuditLedger`）：** 账本用双精度分项记录两类外部流入（`photosynthesis_in`、`external_spawn_in`）、六类内部池间与代际流转通量（`plant_eaten_raw`、`food_eaten_raw`、`animal_eat_net`、`plant_spread_child`、`animal_breed_child`、`death_to_corpse`）以及十条细分损失与热耗散路径（植物三项：`plant_overflow_loss`、`plant_env_limit_loss`、`plant_thermal_loss`；尸体一项：`corpse_decay_loss`；动物六项：`eat_digest_loss`、`animal_basal_loss`、`animal_move_loss`、`animal_heal_loss`、`animal_breed_loss`、`death_corpse_loss`），支持全期零漂移守恒审计与能量桑基图可视化。
4. **面向 UI 的全实体统一检视（`EntityStats`）：** `mgr.inspect_entity(kind, handle)` 返回覆盖 `Animal`、`Plant`、`Food` 的统一 `EntityStats` 结构（暴露外圈观测/接触 `radius`、刚体 `collision_radius` 及动物策略后端的 `AgentDiagnostics` 扩展训练与权重统计指标）。

### 4.5 步骤 ⑤ 与 ⑥：原位环境更新、SFML GPU 渲染与跨帧预取

1. **行块并行原位环境更新（步骤 ⑤）：** `World` 将 `EnvGrid` 按二维行块交由多线程并行推进天气扩散与昼夜 `day_tick`；GPU 异步模式下直接放入尾块等待窗口原位覆盖更新，无需环境双缓冲。
2. **并行顶点组装、OpenGL 渲染与跨帧预取（步骤 ⑥）：** CPU 线程池按 64 槽 `alive_bits` 统计 `popcnt` 前缀和后无锁并行填充顶点数组，主线程调用 `sf::VertexBuffer::update()`、`window.draw()` 与 `window.display()` 移交 GPU 异步光栅化；同时 CPU 主线程处理窗口与用户交互事件，并立即提前启动下一帧的 `①a` 动态网格重建与 `①b Block 0` 观测生成及编码。
