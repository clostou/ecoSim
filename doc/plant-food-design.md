# ecoSim 植物与食物实体状态演化设计原理

> **文档定位：** 本文属于架构与原理解释文档（Explanation），面向参与 `ecoSim` 开发的 C++/CUDA 工程师。全文解释生态系统中两类非动物有机实体——植物（`Plant`）与食物/尸体（`Food`）——的状态表征、演化方程、双半径几何交互、中观密度阻尼与参数安全边界，重点阐明“如何设计”与“为什么这样设计”。动物感知、运动与生理动力学见 [animal-design.md](animal-design.md)，空间网格与多线程流水线见 [world-design.md](world-design.md)。

---

## 1. 设计总览：初级生产、腐食中转与 `reserve` 守恒闭环

在 `ecoSim` 的热力学耗散生态模型中，植物与食物（动物尸体）分别承担食物链的首尾枢纽功能：

- **植物（`Plant`，初级生产者）：** 植物驻留在固定坐标，在持续支付全天候维持呼吸能耗的同时，将昼夜有效光照与局部气候资源转化为生物化学能。它既是食草猎物的唯一能量来源，也通过“内圈刚体树干排斥 + 外圈疏冠距离排序”的双半径几何机制，让成片灌木斑块将深处猎物自然挤出捕食者的 Top-16 注意力视野，塑造零射线求交开销的空间隐蔽博弈。
- **食物/尸体（`Food`，营养级中转与分解池）：** 动物因受击、饥饿或寿命终结死亡时，体内残留的有机能量按比例原地凝结为静态食物实体。尸体将瞬时的猎杀事件缓冲为可持续数十至数百帧的共享进食过程，为捕食者演化出群体围猎与战利品分享策略提供物质基础；受气候与局部聚集度双重调制的自然腐败机制则防止能量在无人问津的角落永久淤积。

与动物生理模型完全一致，**`reserve` 是衡量单个植物或食物实体所蕴含生物能量的唯一标尺**。两类实体不引入任何游离于 `reserve` 之外的隐藏生命值或体积能量池。全系统的能量流入、营养级传递与分类热耗散围绕 `reserve` 构成严格闭合的有向网络：

```mermaid
flowchart LR
    SOLAR["太阳辐射与气候 (photosynthesis_in)"] --> PLANT["植物池 PlantPool (reserve)"]
    WIND["风媒种子播撒 (external_spawn_in)"] --> PLANT

    PLANT -->|"食草啃食 ΔE_eaten(p)"| PREY["食草动物 Prey (净吸收 η_eat · ΔE)"]
    PLANT -->|"母株分株 η_spread · ΔE_spread"| PLANT
    PLANT -->|"满储溢出 / 环境受限 / 呼吸与生理损耗"| LOSS_P["植物损失账本 (overflow / env_limit / thermal)"]

    PREY -->|"死亡留尸 η_corpse · reserve_dead"| FOOD["食物池 FoodPool (reserve)"]
    PRED["食肉动物 Predator (净吸收 η_eat · ΔE)"] -->|"死亡留尸 η_corpse · reserve_dead"| FOOD
    FOOD -->|"食肉进食 ΔE_eaten(f)"| PRED
    FOOD -->|"微生物分解与到期风化"| LOSS_F["尸体腐败耗散 (corpse_decay_loss)"]
```

这一单标尺与统一架构在物理建模及高性能计算两端带来两项核心收益：

1. **全链路可审计的能量守恒：** 从光合固碳与风媒成苗注入，经植物呼吸与分株、动物啃食、死亡转尸到最终腐败归零，每一单位能量要么留存于三大有机实体池（`PlantPool`、`AnimalPool`、`FoodPool`）共享 `OrganicEntityPoolBase` 的 `reserve` 列中，要么精确归入分项损失与热耗散账本。单步收支残差在双精度归约下恒为零。
2. **存储与并行演化算子正交解耦：** `PlantPool` 与 `FoodPool` 专注纯原始属性 SoA 连续内存存储与有序槽位生命周期流水（`SlotLifecycleEvent`）输出，空间网格与静态双向链表完全归属 `World` 模块独立维护；单步演化逻辑统一收敛于 `MetabolismStage`（`update_plants_range`、`update_foods_range`）。纯标量截断与掩码乘加公式使上万株植物可在 CPU 多核上按 64 槽对齐切片执行 AVX2 无分支流式推进；稀疏分布的尸体则通过 64 位占空位图（`alive_bits`）跳过空槽，将单帧非动物实体的总计算耗时控制在十余微秒以内。

---

## 2. 植物（`Plant`）：从昼夜呼吸、光合生产、双半径藏匿到限密扩张

### 2.1 状态变量表征与双半径几何约定

每株存活植物在 `PlantPool` 的连续 SoA 列中由六组核心物理与几何量表征：

| 状态量 | 数学符号 | 取值范围 | 物理与几何语义 |
|---|---|---|---|
| **能量储备** | $E_p$（`reserve`） | $[0,\; E_{p,\max}]$ | 株内储存的唯一生物能量，决定可啃食总量与发育阶段 |
| **归一化冠层密度** | $\rho_p$（`density`） | $[0,\; 1]$ | 枝叶繁茂程度，平滑追踪归一化储备，驱动外圈疏冠半径伸缩 |
| **无性扩张进度** | $s_p$（`spread_accum`） | $[0,\; 1]$ | 根茎向外分株的发育累积量，达 $1$ 时触发邻近繁殖 |
| **世界坐标** | $(x_p,\; y_p)$ | $[0, W) \times [0, H)$ | 植株扎根的静态平面位置，生命周期内恒定不变 |
| **刚体碰撞半径** | $r_{p,\min}$（`collision_radius`） | 固定正值 | 中心树干或致密根茎的真实物理排斥半径，阻止动物穿模踩过圆心并界定植株间根茎重叠范围 |
| **疏冠观测与进食半径** | $r_p$（`radius`） | $[r_{p,\min},\; r_{p,\max}]$ | 外圈树冠覆盖半径，同时作为食草进食接触半径与 Top-16 表面净距排序半径 |

为统一无量纲演化方程，系统将植株当前的归一化能量储备定义为：

$$
\hat{E}_p = \text{clamp}\!\left(\frac{E_p}{E_{p,\max}},\; 0,\; 1\right)
$$

### 2.2 全天候维持呼吸、光合启动阈值与满储溢出

活体植物的能量收支由**全天候细胞维持呼吸支出**与**受光照及气候门控的光合固碳收入**两部分叠加构成：

1. **全天候维持呼吸耗能（含黑夜净消耗）：** 无论白昼或黑夜，植株每步均需消耗能量维持根系与叶片的生理活性。设基础维持呼吸率为 $c_{p,\text{resp},0} \ge 0$（`PlantParams::respire_basal_rate`），随生物量递增的比例呼吸系数为 $c_{p,\text{resp},1} \ge 0$（`PlantParams::respire_mass_rate`），单步维持呼吸扣能为：

   $$
   \Delta E_{\text{resp}}(p) = \min\!\left(E_p,\; c_{p,\text{resp},0} + c_{p,\text{resp},1}\,\hat{E}_p\right), \qquad E_p \leftarrow E_p - \Delta E_{\text{resp}}(p)
   $$

   扣除的 $\Delta E_{\text{resp}}(p)$ 全额计入植物生理热耗散账本 `plant_thermal_loss`。显式呼吸项赋予植被两项关键生态特性：其一，黑夜无光期间全图植物储备随呼吸缓慢回落，呈现自然的昼夜生物量脉动；其二，散落在极度干旱或严寒贫瘠区（$\text{env}_p \to 0$）的弱苗因日间光合总收益低于昼夜呼吸总支出，会因长期入不敷出而自然枯萎淘汰，无需设置硬性的荒漠禁生边界。

2. **光合启动光照阈值与有效光照因子：** 全局昼夜标量 $\text{tick} \in [0, 1]$ 在午夜取 $0$、正午取 $1$（定义见 [animal-design.md](animal-design.md) 第 3.3 节）。由于维持呼吸已独立结算，参数 $\theta_{\text{light}} \in [0, 1)$（`PlantParams::light_threshold`）的物理含义明确定义为**光合作用开始生产的光照启动阈值**，有效光照因子为：

   $$
   \phi_{\text{light}}(\text{tick}) = \text{clamp}\!\left(\frac{\text{tick} - \theta_{\text{light}}}{1 - \theta_{\text{light}}},\; 0,\; 1\right)
   $$

   当深宵至微明时段 $\text{tick} \le \theta_{\text{light}}$ 时，$\phi_{\text{light}} = 0$，叶绿体不产生光合输入，植株仅发生维持呼吸消耗；当 $\text{tick} > \theta_{\text{light}}$ 时光合作用启动，并在正午 $\text{tick} = 1$ 时达到满效率 $\phi_{\text{light}} = 1$。

3. **气候宜居度耦合与冠层自限饱和：** 植物所在网格的局部气候宜居度记为 $\text{env}_p \in [0, 1]$（由 `EntityStepEnv::climate_grid` 提供），局部光热综合乘子定义为 $\Phi_p = \phi_{\text{light}}(\text{tick}) \cdot \text{env}_p \in [0, 1]$。设正午满宜居度下的最大光合固碳速率为 $g_{\text{photo}} \ge 0$，冠层自遮蔽饱和系数为 $\kappa_{\text{sat}} \in [0, 1)$，本帧地理障碍接触掩码为 $m_{\text{obs}} \in \{0, 1\}$（详见 2.4 节），植株单步固定的光合总能量为：

   $$
   \Delta E_{\text{photo}} = (1 - m_{\text{obs}}) \cdot g_{\text{photo}} \cdot \Phi_p \cdot \left(1 - \kappa_{\text{sat}}\,\hat{E}_p\right)
   $$

   其中 $(1 - \kappa_{\text{sat}}\,\hat{E}_p)$ 刻画成熟植株上层叶片遮阴导致的边际固碳增速放缓。模型要求 $\kappa_{\text{sat}}$ 严格小于 $1$（推荐 $0.3 \sim 0.6$），且适宜生境下的峰值净固碳需大于满储呼吸消耗（$g_{\text{photo}}(1 - \kappa_{\text{sat}}) > c_{p,\text{resp},0} + c_{p,\text{resp},1}$），确保健康植株能在有限步数内跨越繁殖门槛并抵达满储上限。

4. **满储截断与溢出记账：** 光合固定的总能量 $\Delta E_{\text{photo}}$ 全额计入账本外部输入项 `photosynthesis_in`。写入植株储备时受容量上限 $E_{p,\max}$ 截断，超出部分计入满储溢出损失账本 `plant_overflow_loss`：

   $$
   E_p' = \min\!\left(E_{p,\max},\; E_p + \Delta E_{\text{photo}}\right), \qquad \Delta E_{\text{overflow}} = \max\!\left(0,\; E_p + \Delta E_{\text{photo}} - E_{p,\max}\right)
   $$

   对任意非负初值 $E_p$，上述两式无需条件分支即恒满足 $(E_p' - E_p) + \Delta E_{\text{overflow}} = \Delta E_{\text{photo}}$。

### 2.3 双半径动态映射与“挤出 Top-16”涌现藏匿机制

若物理冠幅直接绑定瞬时储备 $\hat{E}_p$，多只猎物同帧啃食或母株分株（单步扣除约 $40\%$ 储备）会让灌木冠幅在单帧内剧烈跳变，破坏感知特征的时序平滑性。系统因此采用**异速生长幂次映射 + 一阶指数松弛滤波**演化归一化冠层密度 $\rho_p$ 与疏冠外半径 $r_p$：

$$
\rho_{\text{target}}(\hat{E}_p) = \hat{E}_p^{\gamma_{\text{canopy}}}, \qquad \rho_{p,t+1} = (1 - \alpha_{\text{canopy}})\,\rho_{p,t} + \alpha_{\text{canopy}}\,\rho_{\text{target}}(\hat{E}_{p,t+1})
$$

$$
r_{\text{coll}} \equiv r_{p,\min}, \qquad r_{p,t+1} = r_{p,\min} + \left(r_{p,\max} - r_{p,\min}\right) \cdot \rho_{p,t+1}
$$

其中 $\gamma_{\text{canopy}} \in [0.5, 1.0]$ 为冠层异速生长幂指数，$\alpha_{\text{canopy}} \in (0, 1]$ 为冠层形态松弛率（取 $0.1 \sim 0.2$ 对应 $5 \sim 10$ 帧的枝叶舒展或萎缩惯性）。

在塑造“茂密草丛遮蔽猎物”这一生态机制时，相比对每对捕食者与猎物逐株执行高开销的射线–圆求交检测，系统利用**内外双半径分工 + 表面边缘净距 Top-16 排序**，以零额外几何求交成本自然涌现灌木藏匿效应：

1. **内圈树干刚体排斥与外圈疏冠驻留：** 植物的中心树干具有固定刚体碰撞半径 $r_{p,\min}$（`PlantPool::collision_radius()`），参与步骤 ③b 的动力学碰撞解算，防止动物穿模踩过植株圆心；而外圈 $[r_{p,\min},\; r_p]$ 属于柔韧枝叶构成的疏冠环形区，不施加刚体排斥力，允许猎物自由钻入驻留并在 $r_p$ 范围内触发进食接触。
2. **表面净距排序与跨物种语义分化：** 猎物与捕食者均开启对植物的观测感知（`SensorParams::perceive_plants = true`），食谱权限由独立的 `InteractionParams::can_eat_plants` 区分。`World` 生成 `ObservationEvent` 时，圆心位移 $(dx, dy)$ 保持不变以保证径向压缩方位角严格保真，而参与 Top-16 竞争的排序键采用观测者到目标外缘的**表面净距** $d_{\text{edge}} = \max(0,\; d_{\text{center}} - r_p)$：
   - **猎物视角（`can_eat_plants == true`）：** 植物编码为可食用目标 `type = 001`，标志位 $\text{flag} = \text{clamp}(E_p / E_{\text{ref}},\; 0,\; 1)$ 表征食物丰度；
   - **捕食者视角（`can_eat_plants == false`）：** 植物编码为非食用静态环境物 `type = 000`，其 `flag` 按**树干真实物理碰撞截面积**而非疏冠外径计算，即 $\text{flag} = \text{clamp}\bigl((r_{p,\min} / r_{\text{ref}})^2,\; 0,\; 1\bigr)$，从而与不可逾越的静态地理障碍（固定为 `type = 000, flag = 1.0`）形成清晰语义区分。
3. **注意力挤出藏匿与轮牧权衡：** 当猎物深入一片尚未被啃秃的茂密灌木斑块时，斑块外围十余株成熟灌木拥有较大的疏冠半径 $r_p$，它们距外部捕食者的表面净距 $d_{\text{edge}}$ 显著小于斑块深处猎物的距离，从而优先占满捕食者的 Top-16 观测槽位，将深处猎物自然挤出捕食者视野！反之，若灌木稀疏不成片，或猎物长期原地啃食导致周围植被储备耗竭（$E_p \downarrow \implies \rho_p \downarrow \implies r_p \to r_{p,\min}$），外围植物的表面距离优势消失，猎物便重新暴露在捕食者的 Top-16 视野中，自发驱动猎物在“就地取食”与“保留成片掩体”之间演化出轮牧迁徙策略。

### 2.4 基于 `ContactEvent` 的双向接触结算

植物在物理检测阶段会收到三类 `ContactEvent`：**与食草动物的进食接触**（按外圈疏冠半径 $r_p$ 触发）、**与静态地理障碍的侵入接触**（按外半径 $r_p$ 触发）以及**植株间根茎重叠接触**（按内圈树干刚体半径 $r_{p,\min}$ 触发）。

#### 1. 与食草动物接触（多方争抢下的按需比例截断）

当单帧内有 1 只或多只具备食草权限（`can_eat_plants == true`）的存活猎物集合 $\mathcal{A}(p)$ 同时接触植物 $p$ 时，结算器基于 $t$ 时刻只读状态快照按需比例分配，防止并发扣减把植物 `reserve` 扣成负数并消除槽位下标偏置。

设食草动物 $a \in \mathcal{A}(p)$ 当前储备为 $\text{reserve}_a$，满储上限为 $E_{a,\max}$，营养级吸收效率为 $\eta_{\text{eat}}(a) \in (0, 1)$，单次最大原始啃食上限为 $c_{\text{bite}}(a) > 0$，本帧共接触 $n_a \ge 1$ 株可食植物，则动物 $a$ 对植物 $p$ 的单次有效原始需求为：

$$
E_{\text{need}}(a) = \frac{\max\!\left(0,\; E_{a,\max} - \text{reserve}_a\right)}{\eta_{\text{eat}}(a)}, \qquad d(a, p) = \min\!\left(c_{\text{bite}}(a),\; \frac{E_{\text{need}}(a)}{n_a}\right)
$$

记植物 $p$ 当前可用储备为 $E_p \ge 0$，接触总需求为 $D(p) = \sum_{a \in \mathcal{A}(p)} d(a, p)$。当 $D(p) > 0$ 时，植物总扣除量 $\Delta E_{\text{eaten}}(p)$ 与每只动物实际分得的原始食物能量 $E_{\text{taken}}(a, p)$ 为：

$$
\Delta E_{\text{eaten}}(p) = \min\!\left(E_p,\; D(p)\right), \qquad E_{\text{taken}}(a, p) = d(a, p) \cdot \min\!\left(1,\; \frac{E_p}{D(p)}\right)
$$

结算后植物储备更新为 $E_p \leftarrow \max\!\bigl(0,\; E_p - \sum_{a \in \mathcal{A}(p)} E_{\text{taken}}(a, p)\bigr)$（总啃食通量记入 `plant_eaten_raw`），动物 $a$ 在代谢阶段将其转化为 $\eta_{\text{eat}}(a) E_{\text{taken}}(a, p)$ 净储备与 $(1 - \eta_{\text{eat}}(a)) E_{\text{taken}}(a, p)$ 消化热耗散。该分配式严格满足非负下界、胃容量上界与多线程事件收集顺序置换不变性。

#### 2. 与静态地理障碍接触及植株间根茎重叠（共享瞬时 `m_obs = 1` 受迫竞争与凋亡路径）

系统将**地形空间压迫**与**植株间根茎重叠生存竞争**统一收敛到同一条无状态瞬时受迫动力学路径 $m_{\text{obs}}(p) \in \{0, 1\}$ 上，既省去分株生成时的跨模块空间链表查询与额外锁存状态列，又保持物理机制与能量账本高度自洽：

- **静态地理障碍侵入（单向 `other_kind == Obstacle`）：** 种子落入岩石与深水边界，或岸边植株随冠幅扩大侵入静态地理障碍（地形 SDF 满足 $d_{\text{sdf}}(x_p, y_p) < r_p$）时，当帧标记 $m_{\text{obs}}(p) = 1$；
- **植株间根茎重叠竞争（对称 `ContactEvent{Plant, Plant}`）：** 分株或风媒新苗落池时不做前置几何排斥；一旦 `World` 在物理接触检测中发现两株存活植物的中心刚体根茎发生重叠（圆心距离 $d < 2 r_{p,\min}$），即向**重叠双方同时投递** `ContactEvent{Plant, Plant}`，双方当帧同步置 $m_{\text{obs}}(p) = 1$（布尔掩码，多处重叠不叠加扣能）。

当 $m_{\text{obs}}(p) = 1$ 时，植株通过**光合阻断 + 受迫扣能 + 分株回退**推进生存竞争或慢性凋亡：

1. **光合阻断与环境受限扣能：** 有效固碳乘子 $(1 - m_{\text{obs}}) = 0$，植株停止光合输入，并每步按受迫凋亡速率 $c_{\text{obs,wither}} \ge 0$ 扣除储备：

   $$
   \Delta E_{\text{obs}}(p) = \min\!\left(E_p,\; m_{\text{obs}}(p) \cdot c_{\text{obs,wither}}\right), \qquad E_p \leftarrow E_p - \Delta E_{\text{obs}}(p)
   $$

   由于该损失源于外部地形边界压迫或根茎生存空间重叠冲突，$\Delta E_{\text{obs}}(p)$ 全额计入物理与环境限制损失账本 **`plant_env_limit_loss`**。

2. **分株进度冻结与回退：** 受阻植株停止无性扩张累积，并按回退速率 $c_{\text{spread,decay}} \ge 0$ 衰减已有进度：

   $$
   s_p \leftarrow \max\!\left(0,\; s_p - m_{\text{obs}}(p) \cdot c_{\text{spread,decay}}\right)
   $$

这一无锁存统一方程同时塑造出三类符合生物学直觉的自然形态：扎根于岸边良土（$r_{p,\min} < d_{\text{sdf}} < r_{p,\max}$）的植株仅在外冠触壁时短暂置 $m_{\text{obs}} = 1$，回缩脱离接触后稳定为贴合水岸轮廓的矮化灌丛带；两株能量相近的新苗若根茎重叠，在持续同步停产扣能下自然双双耗尽淘汰；而若低储备风媒或邻近幼苗偶然落在成熟老株根部，重叠期内双方共同付出停产与储备扣减代价，待脆弱幼苗先行枯萎摘除、重叠接触自动解除后，受损老株即可恢复光合固碳，避免微弱新苗把成熟林冠斑块无故拖死。

### 2.5 中观逻辑斯蒂限密分株与风媒传播

植物群落的空间演替由**受局部密度阻尼调控的邻近无性分株**与**全图稀疏风媒传播**协同驱动：前者顺应微气候形成有承载上限的植被斑块，后者打破局部灭绝后的生态死锁。

#### 1. 邻近无性分株（局部密度逻辑斯蒂阻尼）

为抑制局部植被在丰饶期无节制指数暴涨并耗尽池槽，`Agent` 通过 `EntityStepEnv::plant_density`（由 `World` 基于 $128 \times 128$ 网格计数并经 $3 \times 3$ 盒式平滑生成的 `ScalarGridView`）按坐标 $O(1)$ 读取局部植物密度 $\rho_{\text{loc},p}$。设局部承载密度上限为 $\rho_{p,\max} > 0$（`PlantParams::max_local_density`），归一化局部拥挤度定义为：

$$
\hat{\rho}_p = \text{clamp}\!\left(\frac{\rho_{\text{loc},p}}{\rho_{p,\max}},\; 0,\; 1\right)
$$

当植株未处于受迫凋亡状态（$m_{\text{obs}} = 0$）且归一化储备达到繁殖门槛（$\hat{E}_p \ge \theta_{\text{spread}}$）时，扩张进度受局部气候宜居度 $\text{env}_p$ 与逻辑斯蒂余量 $(1 - \hat{\rho}_p)$ 共同调制，单步完整无分支更新式为：

$$
s_{p,t+1} = \max\!\left(0,\; s_{p,t} + (1 - m_{\text{obs}}) \cdot c_{\text{spread}} \cdot \text{env}_p \cdot \left(1 - \hat{\rho}_p\right) \cdot \mathbb{I}\!\left(\hat{E}_p \ge \theta_{\text{spread}}\right) - m_{\text{obs}} \cdot c_{\text{spread,decay}}\right)
$$

当局部密度逼近承载上限 $\rho_{p,\max}$ 时，$(1 - \hat{\rho}_p) \to 0$，斑块核心区自动停止无谓分株，仅保留斑块边缘向低密空地稳步拓殖。当 $s_{p,t+1} \ge 1.0$ 时，系统将 $s_{p,t+1}$ 重置为 $0$ 并触发分株结算：

- **母子能量分摊与生理损耗：** 母株按分裂比例 $\beta_{\text{spread}} \in (0, 1)$ 扣除繁殖能量 $\Delta E_{\text{spread}} = \beta_{\text{spread}} \cdot E_p$（$E_p \leftarrow E_p - \Delta E_{\text{spread}}$）。子株预算初始储备为 $E_{\text{child}} = \eta_{\text{spread}} \cdot \Delta E_{\text{spread}}$（传递效率 $\eta_{\text{spread}} \in (0, 1)$），分株繁殖过程固有的生理热损耗 $(1 - \eta_{\text{spread}}) \cdot \Delta E_{\text{spread}}$ 计入 **`plant_thermal_loss`**。
- **环形带等面积落点直接生成：** 抽取独立均匀随机数 $u_1, u_2 \sim \mathcal{U}(0, 1)$，在母株周围环形带 $[d_{\text{spread},\min},\; d_{\text{spread},\max}]$ 内按极坐标面积微元采样候选落点：

  $$
  \varphi = 2\pi u_1, \qquad d_{\text{spawn}} = \sqrt{d_{\text{spread},\min}^2 + u_2 \left(d_{\text{spread},\max}^2 - d_{\text{spread},\min}^2\right)}
  $$

  $$
  (x_{\text{child}},\; y_{\text{child}}) = \left(x_p + d_{\text{spawn}}\cos\varphi,\; y_p + d_{\text{spawn}}\sin\varphi\right)
  $$

  生成阶段无需查询外部空间网格链表：只要落点位于世界边界 $[0, W) \times [0, H)$ 内且 `PlantPool` 未满，子株即直接落池（记入 `plant_spread_child`，初始冠层密度设为 $\rho_{\text{child}} = (E_{\text{child}} / E_{p,\max})^{\gamma_{\text{canopy}}}$）；若子株碰巧与邻近植株根茎距离小于 $2 r_{p,\min}$，下一帧由 `World` 接触检测发出对称 `ContactEvent{Plant, Plant}` 驱动双方受迫凋亡。若因越界或池满导致子株未能落池，已从母株扣除的 $E_{\text{child}}$ 全额记入物理与环境限制损失账本 **`plant_env_limit_loss`**。

#### 2. 风媒种子传播（全局防死锁外部注入）

在封闭捕食博弈中，局部高密度猎物群可能将隔离谷地的植物彻底啃光；若仅依赖邻近分株，无母株残存的区域将永久荒芜。系统采用复杂度为 $O(1)$ 的全局期望采样模拟远距离风媒成苗：设每步风媒试验速率为 $\lambda_{\text{wind}} \ge 0$（`PlantParams::wind_seed_rate`），抽取 $u_0 \sim \mathcal{U}(0, 1)$ 确定本帧试验次数：

$$
K_{\text{wind}} = \lfloor \lambda_{\text{wind}} \rfloor + \mathbb{I}\!\left(u_0 < \lambda_{\text{wind}} - \lfloor \lambda_{\text{wind}} \rfloor\right)
$$

对每次试验均匀采样全图候选坐标 $(x_s, y_s) \sim \mathcal{U}([0, W) \times [0, H))$，依次通过 `ScalarGridView` $O(1)$ 校验地形可行性（`sdf_grid` 采样值 $> r_{p,\min}$）、局部空间余量 $1 - \hat{\rho}_p > 0$（由 `plant_density` 给出，空地余量为 $1$，满密度斑块余量为 $0$）以及气候萌发门控（$\text{env}(x_s, y_s) \ge \theta_{\text{wind,env}}$ 且以概率 $\text{env}(x_s, y_s)\cdot(1 - \hat{\rho}_p)$ 萌发）。全部通过且池未满时，原地生成初始储备为 $E_{\text{seed}}$ 的幼苗，并将 $E_{\text{seed}}$ 记入外部能量输入账本 `external_spawn_in`。

### 2.6 枯萎死亡判定与残余能量归档

在完成啃食扣减、维持呼吸、受迫扣能、光合输入与分株结算后，算子检查植株剩余储备是否跌破死亡清零阈值 $\epsilon_{\text{dead}} > 0$（`PlantParams::wither_eps`）：

$$
\text{if } E_p \le \epsilon_{\text{dead}}: \quad \Delta E_{\text{rem}} = \max(0,\; E_p), \quad E_p \leftarrow 0
$$

剥离的微量残余能量 $\Delta E_{\text{rem}}$ 归入植物生理热耗散账本 **`plant_thermal_loss`**，槽位同步加入局部枯萎队列 `withered_slots`，在生命周期提交阶段回收槽位并追加 `LifecycleOp::Released` 变更记录供 `World` 增量摘除空间索引。

---

## 3. 食物/尸体（`Food`）：死亡能量承接、共享进食与受控腐败

### 3.1 死亡转化生成、状态变量与坍缩半径

当动物因生命值归零或年龄达到寿命上限死亡时，其死亡瞬间剩余储备 $\text{reserve}_{\text{dead}} \ge 0$ 按尸体转化效率 $\eta_{\text{corpse}} \in [0, 1)$ 原地转化为食物实体初始能量：

$$
E_{\text{corpse}} = \eta_{\text{corpse}} \cdot \text{reserve}_{\text{dead}}
$$

转化瞬间损耗的 $(1 - \eta_{\text{corpse}}) \cdot \text{reserve}_{\text{dead}}$ 计入 `death_corpse_loss`。若动物因饥饿死亡导致 $E_{\text{corpse}} \le \epsilon_{\text{dead}}$ 或 `FoodPool` 已满，该能量直接并入 `death_corpse_loss` 而**不分配 `FoodPool` 槽位**，杜绝零能量空尸体干扰捕食者感知。

每具存活食物实体在 `FoodPool` 中包含以下核心状态列：

| 状态量 | 数学符号 | 取值范围 | 物理与几何语义 |
|---|---|---|---|
| **能量储备** | $E_f$（`reserve`） | $[0,\; E_{\text{corpse}}]$ | 尸体当前剩余的可食用生物能量 |
| **基础线性腐败率** | $c_{\text{decay}}$（`decay_rate`） | $[0,\; +\infty)$ | 每步微生物分解扣除的基础常数能量 |
| **剩余存续步数** | $\tau_f$（`ticks_left`） | $[0,\; T_{\text{corpse},\max}]$ | 自然风化倒计时步数，归零时强制消散（$0$ 初值代表不限步数） |
| **来源物种与坐标** | `origin_species`, $(x_f, y_f)$ | 固定值 | 记录死者物种标签与静态世界坐标 |
| **动态坍缩半径** | $r_f$（`radius`） | $[r_{f,\min},\; r_{f,\max}]$ | 随剩余能量减少而持续收缩的接触与观测表面半径 |

由于二维圆盘面积与剩余生物质量成正比，尸体物理半径按归一化剩余能量的平方根实时坍缩：

$$
\hat{E}_f = \text{clamp}\!\left(\frac{E_f}{E_{f,\text{ref}}},\; 0,\; 1\right), \qquad r_f = r_{f,\min} + \left(r_{f,\max} - r_{f,\min}\right) \cdot \sqrt{\hat{E}_f}
$$

其中 $E_{f,\text{ref}} > 0$ 为尸体参考能量基准。饱满猎物尸体较大的初始半径允许多只参与围猎的捕食者同时贴近分食；随着肉量减少，半径平滑坍缩直至消亡。

### 3.2 与食肉/食腐动物接触（共享进食结算）

尸体被进食的接触结算与植物被啃食保持严格数学对称。设同帧接触食物 $f$ 且具备食腐权限（`InteractionParams::can_eat_corpses == true`）的存活捕食者集合为 $\mathcal{A}(f)$，每只捕食者 $a \in \mathcal{A}(f)$ 的单次有效原始需求为 $d(a, f) = \min\!\left(c_{\text{bite}}(a),\; E_{\text{need}}(a) / n_a\right)$，总需求为 $D(f) = \sum_{a \in \mathcal{A}(f)} d(a, f)$。当 $D(f) > 0$ 时：

$$
\Delta E_{\text{eaten}}(f) = \min\!\left(E_f,\; D(f)\right), \qquad E_{\text{taken}}(a, f) = d(a, f) \cdot \min\!\left(1,\; \frac{E_f}{D(f)}\right)
$$

结算后尸体储备更新为 $E_f \leftarrow \max\!\bigl(0,\; E_f - \sum_{a \in \mathcal{A}(f)} E_{\text{taken}}(a, f)\bigr)$（总进食通量记入 `food_eaten_raw`），为群体协作狩猎提供公平确定的战利品分配。

### 3.3 受气候与局部聚集度双重调制的混合腐败及到期消亡

进食结算完成后，`MetabolismStage::update_foods_range` 推进自然腐败演化。系统结合**线性分解 + 比例衰减**消除指数衰减长尾，同时从 `EntityStepEnv::climate_grid` 与 `food_density` 读取局部气候宜居度 $\text{env}_f \in [0, 1]$ 及局部尸体密度 $\rho_{\text{loc},f} \ge 0$。设尸体参考聚集密度为 $\rho_{f,\text{ref}} > 0$（`CorpseParams::crowd_ref_density`），定义超标聚集度与综合分解加速乘子：

$$
\tilde{\rho}_f = \max\!\left(0,\; \frac{\rho_{\text{loc},f}}{\rho_{f,\text{ref}}} - 1\right), \qquad \psi_{\text{decay}}\!\left(\text{env}_f, \tilde{\rho}_f\right) = \left(1 + \kappa_{\text{decay,env}} \cdot \text{env}_f\right)\left(1 + \kappa_{\text{decay,crowd}} \cdot \tilde{\rho}_f\right)
$$

$$
\Delta E_{\text{decay}} = \min\!\left(E_f,\; \psi_{\text{decay}}\!\left(\text{env}_f, \tilde{\rho}_f\right) \cdot \left(c_{\text{decay}} + \lambda_{\text{decay}} \cdot E_f\right)\right)
$$

其中 $\lambda_{\text{decay}} \in [0, 1)$ 为单步比例腐败系数，$\kappa_{\text{decay,env}} \ge 0$ 为气候腐败加速增益，$\kappa_{\text{decay,crowd}} \ge 0$（`CorpseParams::crowd_decay_gain`）为过密腐败加速增益。两项乘子各司其职：气候项使温暖湿润季节加速物质周转、严寒冬季冰封保存尸体以缓冲捕食者断粮风险；聚集阻尼项则模拟局部大量死亡事件后腐生微生物的富集效应，加速清理高密度尸堆并防止 `FoodPool` 槽位拥塞。

算子扣除自然腐败得到 $E_f' = E_f - \Delta E_{\text{decay}}$ 后，继续推进存续步数倒计时并执行清零判定：

1. **寿命步数递减（配置 $T_{\text{corpse},\max} > 0$ 时）：** 算子每步令 $\tau_f \leftarrow \tau_f - 1$；当 $\tau_f == 0$ 时触发到期风化消散。
2. **到期或残值清零耗散：** 若 $\tau_f == 0$（限寿模式下）或 $E_f' \le \epsilon_{\text{dead}}$（`CorpseParams::expire_eps`），剩余能量 $\Delta E_{\text{expire}} = E_f'$ 一次性清零（否则 $\Delta E_{\text{expire}} = 0$）：

   $$
   E_f^{\text{next}} = E_f' - \Delta E_{\text{expire}}, \qquad \Delta Q_{\text{corpse}}(f) = \Delta E_{\text{decay}} + \Delta E_{\text{expire}}
   $$

   单步全部腐败与清零能量 $\Delta Q_{\text{corpse}}(f)$ 统一记入账本 `corpse_decay_loss`。若 $E_f^{\text{next}} == 0$，算子将该槽位推入 `expired_slots` 回收；否则按 $E_f^{\text{next}}$ 刷新坍缩半径 $r_f$。

---

## 4. 关键参数安全边界与能量路径闭环总表

### 4.1 植物与食物超参数安全边界总表

下表汇总了植物（`PlantParams`）与食物/尸体（`CorpseParams` 及关联转化项）的全部核心参数、对应 C++ 字段名、推荐安全区间及越界时的典型失效模式：

| 数学符号 | C++ 字段名 | 物理/生态含义 | 推荐安全区间 | 超出边界时的典型失效模式 |
|---|---|---|---|---|
| **$E_{p,\max}$** | `PlantParams::e_max` | 单株植物最大能量储备上限 | $30.0 \sim 100.0$（严格 $> 0$） | 过小导致单株几口即秃、无法蓄积疏冠掩体；过大导致猎物无需迁徙觅食 |
| **$g_{\text{photo}}$** | `PlantParams::growth_energy_rate` | 正午满宜居度下每步最大光合固碳速率 | $0.08 \sim 0.50$（$\ge 0$） | 低于昼夜平均呼吸支出时全图植被慢性灭绝；过高导致遍地满储丧失竞争压力 |
| **$\theta_{\text{light}}$** | `PlantParams::light_threshold` | 光合作用开始生产的昼夜光照启动阈值 | $0.0 \sim 0.35$（严格 $< 1$） | $\ge 0.8$ 时全天仅正午极短窗口固碳，初级生产力崩溃 |
| **$\kappa_{\text{sat}}$** | `PlantParams::growth_saturation` | 接近满储时的自遮蔽饱和系数 | $0.0 \sim 0.75$（严格 $< 1$） | $\ge 1.0$ 时满储前净固碳跌破呼吸消耗，植株可能无法跨越 $\theta_{\text{spread}}$ |
| **$c_{p,\text{resp},0},\; c_{p,\text{resp},1}$** | `PlantParams::respire_basal_rate` / `respire_mass_rate` | 全天候基础呼吸率与生物量比例呼吸系数 | $c_{p,\text{resp},0} \in [0.002, 0.03]$，$c_{p,\text{resp},1} \in [0.005, 0.05]$ | $= 0$ 时黑夜与极恶劣荒漠无自然淘汰；过大导致单夜呼吸耗空幼苗储备 |
| **$r_{p,\min},\; r_{p,\max}$** | `PlantParams::min_radius` / `max_radius` | 树干刚体碰撞半径与成熟疏冠观测/进食半径 | $r_{p,\min} \in [1.5, 2.5]$，$r_{p,\max} \in [5.0, 10.0]$ | $r_{p,\min}$ 过大阻碍动物通行；$r_{p,\max} \le r_{p,\min}$ 时丧失外圈疏冠藏匿环形区 |
| **$\gamma_{\text{canopy}}$** | `PlantParams::canopy_exponent` | 冠层密度对储备的异速生长幂指数 | $0.50 \sim 1.0$（$> 0$） | $\ll 0.3$ 时微弱残株仍虚占大疏冠半径，削弱啃食对掩体的破坏反馈 |
| **$\alpha_{\text{canopy}}$** | `PlantParams::canopy_relax_rate` | 冠层密度一阶指数松弛滤波系数 | $0.05 \sim 0.30$（$\in (0, 1]$） | $\to 1.0$ 时分株或被啃瞬间疏冠半径剧烈跳变；$< 0.01$ 时冠幅响应过度滞后 |
| **$\theta_{\text{occlude}}$** | `PlantParams::occlude_density_threshold` | 茂密冠层参考密度阈值 | $0.40 \sim 0.75$（$\in (0, 1]$） | 供渲染分层或掩体成熟度诊断参考，越界影响可视化区分度 |
| **$c_{\text{obs,wither}}$** | `PlantParams::obstacle_wither_rate` | 接触地理障碍或根茎重叠时每步受迫受损扣能量 | $0.05 \sim 1.0$（$\ge 0$） | $= 0$ 时落入岩壁或重叠的植株仅靠微弱呼吸缓慢消退；过大导致岸边灌丛单帧闪烁 |
| **$c_{\text{spread,decay}}$** | `PlantParams::obstacle_spread_decay` | 接触地理障碍或根茎重叠时分株进度回退率 | $0.0 \sim 0.10$（$\ge 0$） | $< 0$ 会错误加速受阻植株分株，产生大量环境受限废苗损失 |
| **$\rho_{p,\max}$** | `PlantParams::max_local_density` | 局部网格植物逻辑斯蒂承载密度上限 | $4.0 \sim 16.0$（严格 $> 0$） | 过小导致灌木稀疏不成片、不足以占满捕食者 Top-16 形成藏匿区；过大失去限密阻尼作用 |
| **$\theta_{\text{spread}}$** | `PlantParams::spread_threshold` | 触发无性扩张累积的归一化储备门槛 | $0.65 \sim 0.90$（$\in [0, 1]$） | 过低导致幼苗未成熟即频繁分裂脆弱微株 |
| **$c_{\text{spread}}$** | `PlantParams::spread_rate` | 满宜居度零拥挤下每步扩张进度增量 | $0.002 \sim 0.025$（$\ge 0$） | 过高导致稀疏区植被爆发过快，加剧与猎物种群的相位震荡 |
| **$\beta_{\text{spread}}$** | `PlantParams::spread_split_beta` | 分株时从母株扣除的储备比例 | $0.25 \sim 0.55$（严格 $\in (0, 1)$） | $\ge 1$ 使母株分株即死；过小使子株初始能量难以熬过首个黑夜呼吸消耗 |
| **$\eta_{\text{spread}}$** | `PlantParams::spread_transfer_eta` | 母株分株能量传递至子株的效率 | $0.35 \sim 0.75$（严格 $\in (0, 1)$） | $\ge 1$ 违背热力学耗散原则；过小导致繁殖损耗过高、斑块难以扩张 |
| **$d_{\text{spread},\min/\max}$** | `PlantParams::spread_dist_min` / `max` | 子株相对母株的环形播撒距离区间 | $d_{\min} \ge 2.5 r_{p,\min}$，$d_{\max} \in [2 r_{p,\max},\; 4 r_{p,\max}]$ | $d_{\min} < 2 r_{p,\min}$ 会使子株直接落在母株根茎内，引发持续受迫扣能浪费母子能量 |
| **$\lambda_{\text{wind}}$** | `PlantParams::wind_seed_rate` | 全图每步风媒播撒期望试验次数 | $0.005 \sim 0.10$（$\ge 0$） | $= 0$ 时隔离谷地一旦啃光便永久灭绝；过大淹没局部气候斑块演替规律 |
| **$\theta_{\text{wind,env}}$** | `PlantParams::wind_min_env` | 风媒种子萌发的最低环境宜居度 | $0.15 \sim 0.50$（$\in [0, 1]$） | 过高导致灾后难以补苗；$= 0$ 导致严酷荒漠频繁注入短命幼苗 |
| **$E_{\text{seed}}$** | `PlantParams::wind_seed_energy` | 风媒幼苗初始能量储备 | $1.0 \sim 5.0$（$> \epsilon_{\text{dead}}$ 且 $\ll E_{p,\max}$） | 过小无法撑过夜间维持呼吸；过大向系统凭空注入过多免费能量 |
| **$\eta_{\text{corpse}}$** | `MetabolismParams::corpse_transfer_eta` | 动物死亡剩余储备转尸体的传递效率 | $0.30 \sim 0.65$（严格 $\in [0, 1)$） | $\ge 1$ 破坏热耗散边界；过小导致捕食者狩猎回报不足 |
| **$c_{\text{decay}}$** | `CorpseParams::decay_energy_rate` | 尸体每步基础线性腐败能量 | $0.02 \sim 0.30$（$\ge 0$） | 与 $\lambda_{\text{decay}}$ 同为 $0$ 且不限步数时，残骸永久滞留占槽 |
| **$\lambda_{\text{decay}}$** | `CorpseParams::decay_prop_rate` | 尸体每步比例衰减系数 | $0.001 \sim 0.01$（严格 $\in [0, 1)$） | 过大导致猎物刚倒下数帧内能量大幅流失，削弱协作围猎收益 |
| **$\kappa_{\text{decay,env}}$** | `CorpseParams::env_decay_gain` | 气候宜居度对尸体腐败的加速增益 | $0.0 \sim 2.0$（$\ge 0$） | 过大导致盛夏尸体瞬腐，捕食者来不及进食 |
| **$\rho_{f,\text{ref}},\; \kappa_{\text{decay,crowd}}$** | `CorpseParams::crowd_ref_density` / `crowd_decay_gain` | 尸体聚集参考密度与过密分解加速增益 | $\rho_{f,\text{ref}} \in [2.0, 8.0]$，$\kappa_{\text{decay,crowd}} \in [0.1, 1.0]$ | $\rho_{f,\text{ref}}$ 过小导致正常零星猎杀也被加速腐败；增益为 $0$ 则大面积死亡后尸堆清理缓慢 |
| **$T_{\text{corpse},\max}$** | `CorpseParams::max_ticks` | 尸体最大存续步数上限（`0` 为不限） | $300 \sim 1500$ 步 | 过短（如 $< 50$ 步）使捕食者尚未分食完毕即强制风化 |
| **$r_{f,\min},\; r_{f,\max}$** | `CorpseParams::min_radius` / `max_radius` | 尸体坍缩最小半径与饱满最大半径 | $r_{f,\min} \in [1.0, 2.0]$，$r_{f,\max} \in [4.0, 6.0]$ | $r_{f,\max}$ 过小使多只捕食者受刚体碰撞阻挡难以同时贴近共享战利品 |
| **$E_{f,\text{ref}}$** | `CorpseParams::ref_energy` | 尸体半径坍缩与观测归一化参考能量 | $30.0 \sim 100.0$（严格 $> 0$） | 远大于实际尸体能量时所有尸体半径均挤压在 $r_{f,\min}$ 附近 |
| **$\epsilon_{\text{dead}}$** | `PlantParams::wither_eps` / `CorpseParams::expire_eps` | 残余微量能量清零回收阈值 | $10^{-6} \sim 10^{-3}$（严格 $> 0$） | $= 0$ 可能因浮点下溢产生僵尸残槽；过大导致正常幼苗刚萌发即被误判清零 |

### 4.2 分项能量审计账本与单步守恒恒等式

`EnergyAuditLedger` 用双精度浮点数（`double`）按物理成因分项记录外部能量输入、内部池间流转通量与分类损失通道。其中植物损失明确划分为**满储溢出**、**物理/环境限制损失**与**生理热耗散**三类：

| 账本分类 | C++ 账本字段 | 记账来源与物理归属 |
|---|---|---|
| **外部能量流入** | `photosynthesis_in` | 全图存活植物单步光合固碳总量 $\sum_p \Delta E_{\text{photo}}(p)$ |
| **外部能量流入** | `external_spawn_in` | 风媒种子成苗及外部显式投放注入系统的初始储备 $\sum E_{\text{seed}}$ |
| **植物分类损失** | `plant_overflow_loss` | 植物抵达满储上限 $E_{p,\max}$ 时的光合溢出损耗 $\sum_p \Delta E_{\text{overflow}}(p)$ |
| **植物分类损失** | `plant_env_limit_loss` | 物理与环境限制损失：地理障碍接触及根茎重叠受迫受损扣能 $\Delta E_{\text{obs}}$ + 分株因越界或池满未能落池的子株能量 |
| **植物分类损失** | `plant_thermal_loss` | 植物生理热耗散损失：昼夜维持呼吸耗能 $\Delta E_{\text{resp}}$ + 无性分株传递损耗 $(1 - \eta_{\text{spread}})\Delta E_{\text{spread}}$ + 残株枯萎清零能量 $\Delta E_{\text{rem}}$ |
| **食物腐败损失** | `corpse_decay_loss` | 尸体自然微生物分解损耗 $\Delta E_{\text{decay}}$（含气候与聚集加速）与寿命到期/残值清零损耗 $\Delta E_{\text{expire}}$ |
| **动物生理热耗散** | `animal_thermal_loss()` | 汇总 `eat_digest_loss`、`animal_basal_loss`、`animal_move_loss`、`animal_heal_loss`、`animal_breed_loss` 与 `death_corpse_loss` |

记时刻 $t$ 全系统三大实体池的存活总生物储能为：

$$
E_{\text{sys}}(t) = \sum_{p \in \mathcal{P}_t} E_p(t) + \sum_{a \in \mathcal{A}_t} E_a(t) + \sum_{f \in \mathcal{F}_t} E_f(t)
$$

在任意单步演化 $t \to t + 1$ 中，内部营养级与代际转移通量（`plant_eaten_raw`、`food_eaten_raw`、`animal_eat_net`、`plant_spread_child`、`animal_breed_child`、`death_to_corpse`）在源池与目标池及对应传递损耗间正负严格抵消。全系统总储能增量恒等于外部总流入减去全通道损失之和：

$$
\begin{aligned}
E_{\text{sys}}(t + 1) - E_{\text{sys}}(t) &= \bigl(\texttt{photosynthesis\_in} + \texttt{external\_spawn\_in}\bigr) \\
&\quad - \bigl(\texttt{plant\_overflow\_loss} + \texttt{plant\_env\_limit\_loss} + \texttt{plant\_thermal\_loss} + \texttt{corpse\_decay\_loss} + \texttt{animal\_thermal\_loss()}\bigr)
\end{aligned}
$$

将上述规则嵌入单帧步骤 ④（`EcosystemAgentManager::step_entities`）的执行时序，植物与食物均在 `agent` 模块内部形成自闭环演化：

1. **接触快照解析与 `MetabolismStage` 64 槽对齐并行演化（④a）：** `agent` 基于 $t$ 时刻只读状态快照构建双向接触上下文 `ContactEvalContext`（含地理障碍与根茎重叠受迫掩码），随后调用 `MetabolismStage` 的 `update_animals_range`、`update_plants_range` 与 `update_foods_range` 并行更新三池状态。其中植物流式采样 `EntityStepEnv` 中的 `climate_grid` 与 `plant_density`，以无分支掩码一次性完成被啃食扣减、全天候维持呼吸、障碍与根茎重叠受迫扣能、光合固碳、逻辑斯蒂限密分株累积与双半径松弛；食物池通过 `alive_bits` 跳空采样 `climate_grid` 与 `food_density`，更新进食扣减、混合腐败与坍缩半径。
2. **内部生命周期提交与槽位变更流水输出（④b）：** 并行区汇合后，协调线程归约各分片 `EnergyAuditLedger`，回收枯萎植物与腐尽尸体槽位，落池动物遗骸、植物分株与全图 $O(1)$ 风媒幼苗，并将所有释放与新生的槽位按发生顺序记入 `SlotLifecycleEvent` 流水，供 `World` 在步骤 ④ 结束后以 $O(\Delta N)$ 增量同步静态空间网格与单格计数。
