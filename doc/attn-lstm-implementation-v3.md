# AttnLSTM CUDA 实现

**实现版本：0.3.0**（`ATTNLSTM_IMPLEMENTATION_VERSION = 0x000300`）。版本号共三段，每段占一个字节，依次表示**算法改动、程序实现改动、bug 修复／代码优化／配置调整**。DLL 的 ABI 版本单独编号。

## 概述

AttnLSTM 是 ecoSim 强化学习智能体的决策与价值网络，由 **Actor（GQA + LSTM）** 和 **Critic（FCN）** 两部分组成。前向推理与反向传播均基于纯 CUDA 实现：单个 Grid 覆盖多个 Slot，每个 Block 负责一个 Slot，Block 内线程协作并串行处理该 Slot 中的各个网络实例（`net`）。

## 网络结构

### 全局数据流

```mermaid
---
config:
  flowchart:
    curve: basis
---
flowchart TD
    %% ── 配色约定 ────────────────────────────────────────────────
    %%  蓝 = 输入 / 输出变量（无运算）
    %%  绿 = 中间变量
    %%  橙 = 数学运算
    %% ────────────────────────────────────────────────────────────

    subgraph INPUTS["输入"]
        OBS["observe<br/>8×16"]
        INN["inner<br/>8"]
        HP["h_prev<br/>16"]
        CP["c_prev<br/>16"]
    end

    subgraph ACTOR["Actor: GQA 注意力 + LSTM"]
        subgraph ATTENTION[" GQA 注意力 (h_kv=2, h_q=4, embed=8) "]
            KV["K/V 投影<br/>Wkv [(2+2)×8×8]"]
            K["K [2×8×16]"]
            V["V [2×8×16]"]
            QP["Q 投影<br/>Wq [4×8×12]"]
            Q["Q [4×8]"]
            SDPA["SDPA 每头 ×4<br/>S = Kᵀ · Q / √D_E<br/>P = masked_softmax(S)<br/>O = V · P"]
            BCAT["concat [O×4] + bcat [32]<br/>σ"]
            OBSV["o_cat [32]"]
        end

        subgraph LSTM[" LSTM (耦合门) "]
            XCAT["concat [h_prev|inner|o_cat]"]
            X["x [56]"]
            WICO["三门GEMM<br/>Wico [(16+16+16)×56]<br/>bico [16+16+16]"]
            GI[("σ(z_i)<br/>→ gate_i [16]")]
            GC[("tanh(z_c)<br/>→ c_alt [16]")]
            GO[("σ(z_o)<br/>→ gate_o [16]")]
            CELL["c_new = (1 - i) · c_prev + i · c_alt<br/>h_new = o · tanh(c_new)"]
            CNEW["c_new [16]"]
            HNEW["h_new [16]"]
        end

        subgraph OUTPUT[" 输出层 "]
            SLICE["lstm_o [8]"]
            WF["Wf [2×8] + bf [2]<br/>tanh"]
            ACT["动作均值 μ = act [2]"]
        end
    end

    subgraph CRITIC["Critic: FCN (4层)"]
        L1["L1: Wc1[16×8]+bc1[16]<br/>masked_max_pool(OBS_N=16)<br/>σ"]
        CH1["c_h1 [16]"]
        L2CAT["concat [c_h1|inner]"]
        L2["L2: Wc2 [16×24] + bc2 [16]<br/>σ"]
        CH2["c_h2 [16]"]
        L3["L3: Wc3 [16×16] + bc3 [16]<br/>σ"]
        CH3["c_h3 [16]"]
        L4["L4: Wc4 [1×16] + bc4 [1]"]
        VAL["value [1]"]
    end

    OBS --> KV
    KV --> K
    KV --> V
    HP -->|"h_prev[0:12]"| QP --> Q
    Q --> SDPA
    K --> SDPA
    V --> SDPA
    SDPA --> BCAT --> OBSV

    HP --> XCAT
    INN --> XCAT
    OBSV --> XCAT
    XCAT --> X --> WICO
    WICO --> GI
    WICO --> GC
    WICO --> GO
    GI --> CELL
    GC --> CELL
    GO --> CELL
    CP --> CELL
    CELL --> CNEW
    CELL --> HNEW

    HNEW -->|"h_new[8:16]"| SLICE --> WF --> ACT

    OBS --> L1 --> CH1
    CH1 --> L2CAT
    INN --> L2CAT
    L2CAT --> L2 --> CH2 --> L3 --> CH3 --> L4 --> VAL

    %% ── 配色 ────────────────────────────────────────────────────
    classDef inputVar fill:#EAF3FF,stroke:#4A90E2,stroke-width:1.4,color:#1F3A5F;
    classDef midVar   fill:#EAF8EA,stroke:#4CAF50,stroke-width:1.4,color:#215B24;
    classDef op       fill:#FFF3E6,stroke:#F5A623,stroke-width:1.4,color:#6E4A00;

    class OBS,INN,HP,CP,CNEW,HNEW,ACT,VAL inputVar;
    class K,V,Q,OBSV,X,GI,GC,GO,SLICE,CH1,CH2,CH3 midVar;
    class KV,QP,SDPA,BCAT,XCAT,WICO,CELL,WF,L2CAT,L1,L2,L3,L4 op;
```

### 权重总表

| **权重名** | **逻辑形状**                       | **2D Packed** | **参数量** | **列优先存储 (m, k)** | **所属模块**           |
| ---------- | ---------------------------------- | ------------- | ---------- | --------------------- | ---------------------- |
| **Wkv**    | [2*H_KV, D_E, OBS_DIM] = [4, 8, 8] | 4*[8, 8]      | 256        | W[b*64 + k*8 + m]     | Actor / K+V投影        |
| **Wq**     | [H_Q, D_E, D_H1] = [4, 8, 12]      | 4*[8, 12]     | 384        | W[h*96 + k*8 + m]     | Actor / Q投影          |
| **bcat**   | [H_Q*D_E] = [32]                   | [32]          | 32         | —                     | Actor / 注意力输出偏置 |
| **Wico**   | [3*D_H, D_IN] = [48, 56]           | [48, 56]      | 2688       | W[k*48 + m]           | Actor / LSTM三门       |
| **bico**   | [3*D_H] = [48]                     | [48]          | 48         | —                     | Actor / LSTM三门偏置   |
| **Wf**     | [ACT_DIM, D_H2] = [2, 8]           | [2, 8]        | 16         | W[k*2 + m]            | Actor / 输出层         |
| **bf**     | [ACT_DIM] = [2]                    | [2]           | 2          | —                     | Actor / 输出偏置       |
| **Wc1**    | [D_C, OBS_DIM] = [16, 8]           | [16, 8]       | 128        | W[k*16 + m]           | Critic / L1            |
| **bc1**    | [D_C] = [16]                       | [16]          | 16         | —                     | Critic / L1偏置        |
| **Wc2**    | [D_C, D_C+INNER_DIM] = [16, 24]    | [16, 24]      | 384        | W[k*16 + m]           | Critic / L2            |
| **bc2**    | [D_C] = [16]                       | [16]          | 16         | —                     | Critic / L2偏置        |
| **Wc3**    | [D_C, D_C] = [16, 16]              | [16, 16]      | 256        | W[k*16 + m]           | Critic / L3            |
| **bc3**    | [D_C] = [16]                       | [16]          | 16         | —                     | Critic / L3偏置        |
| **Wc4**    | [1, D_C] = [1, 16]                 | [1, 16]       | 16         | W[k*1 + m]            | Critic / L4            |
| **bc4**    | [1]                                | [1]           | 1          | —                     | Critic / L4偏置        |
| **合计**   |                                    |               | **4259**   |                       |                        |

> 1. 除 K、V、Q 投影矩阵的最外层头维度（`2*H_KV` 或 `H_Q`）外，其余二维权重矩阵均按列主序（Column-Major）存储。
> 2. Actor 参数小计 3,426，Critic 参数小计 833；全局内存同时保存权重与同形状的 SGD 动量。
> 3. 参数梯度在反向传播期间分片保存在线程寄存器中，全局内存不设梯度数组。

### 激活函数与数学运算

本节列出单步前向与反向运算，维度与存储布局见[权重总表](#权重总表)和 [GEMM 约定](#gemm-约定)。反向传播直接沿**目标上升方向（负损失梯度）**反传，累计得到的 `grad_*` 可直接以正号更新参数（见[第 11 节](#11-gae采样与参数更新)）。

> **算子与符号约定**：
>
> 1. `@` 为矩阵乘法，`⊗` 为向量外积（`u ⊗ v = u @ vᵀ`），`⊙` 为逐元素乘法，`‖` 为向量拼接，`⟨u, v⟩` 为向量内积；
> 2. 记 Sigmoid 输出 `a = σ(z)`，导数 `σ'(z) = a ⊙ (1 − a)`；记 Tanh 输出 `a = tanh(z)`，导数 `tanh'(z) = 1 − a ⊙ a`。实现直接由缓存的激活值 `a` 求导，不缓存预激活值 `z`；
> 3. 键值头下标 `0 ≤ g < H_KV`，查询头下标 `0 ≤ h < H_Q`，映射关系为 `g = h // Q_N`（整数除法，`Q_N = H_Q / H_KV = 2`）。

#### Actor 前向

流程：键／值投影 → 查询投影 → 缩放点积注意力（得分 → 归一化 → 加权求和）→ 拼接、加偏置并激活 → 输入拼接 → 三门预激活与激活 → 耦合门单元 → 细胞态双曲正切与门控 → 输出解耦切片 → 动作输出层

| **编号** | **运算**                                   | **公式**                                                     | **MAC**  |
| -------- | ------------------------------------------ | ------------------------------------------------------------ | -------- |
| **AF1**  | 键投影（按 KV 头矩阵乘）                   | `K[g] = Wkv[g] @ observe`                                    | 2048     |
| **AF2**  | 值投影（按 KV 头矩阵乘）                   | `V[g] = Wkv[H_KV + g] @ observe`                             | 2048     |
| **AF3**  | 查询投影（按 Q 头矩阵乘）                  | `Q[h] = Wq[h] @ h_prev[0:D_H1]`                              | 384      |
| **AF4**  | 查询‐键点积并缩放（矩阵乘 + 标量除）       | `S_raw[h] = K[g]ᵀ @ Q[h]`（其中 `g = h // Q_N`）             | 512      |
|          |                                            | `S[h] = S_raw[h] / √D_E`                                     |          |
| **AF5**  | 注意力权重归一化（指数 + 求和 + 除法）     | `P[h, valid] = softmax(S[h, valid])`；无效位置为零，全无效时整行为零 | —        |
| **AF6**  | 概率‐值点积（矩阵乘）                      | `O[h] = V[g] @ P[h]`（其中 `g = h // Q_N`）                  | 512      |
| **AF7**  | 输出拼接并加偏置（拼接 + 逐元素加）        | `z_cat = (O[0] ‖ O[1] ‖ O[2] ‖ O[3]) + bcat`                 | —        |
| **AF8**  | 观测编码激活（Sigmoid）                    | `o_cat = σ(z_cat)`                                           | —        |
| **AF9**  | 输入拼接（拼接）                           | `x = h_prev ‖ inner ‖ o_cat`                                 | —        |
| **AF10** | 三门预激活（一次矩阵乘 + 逐元素加 + 切片） | `z_ico = Wico @ x + bico`                                    | 2688     |
|          |                                            | `z_i, z_c, z_o = z_ico[0:D_H], z_ico[D_H:2*D_H], z_ico[2*D_H:3*D_H]` |          |
| **AF11** | 输入门激活（Sigmoid）                      | `gate_i = σ(z_i)`                                            | —        |
| **AF12** | 候选细胞激活（双曲正切）                   | `c_alt = tanh(z_c)`                                          | —        |
| **AF13** | 输出门激活（Sigmoid）                      | `gate_o = σ(z_o)`                                            | —        |
| **AF14** | 耦合输入‐遗忘门单元（逐元素乘加）          | `c_new = (1 − gate_i) ⊙ c_prev + gate_i ⊙ c_alt`             | —        |
| **AF15** | 细胞态双曲正切与输出门门控（逐元素乘）     | `tanh_c = tanh(c_new)`                                       | —        |
|          |                                            | `h_new = gate_o ⊙ tanh_c`                                    |          |
| **AF16** | 输出解耦切片（切片）                       | `lstm_o = h_new[D_H − D_H2 : D_H]`                           | —        |
| **AF17** | 动作均值层（矩阵乘 + 逐元素加 + Tanh）     | `z_f = Wf @ lstm_o + bf`                                     | 16       |
|          |                                            | `μ = act = tanh(z_f)`                                        |          |
|          | **合计**                                   |                                                              | **8208** |

#### Critic 前向

流程：观测编码层（矩阵乘 → 最大池化 → 激活）→ 拼接内部状态 → 第二隐藏层 → 第三隐藏层 → 价值输出层

| **编号** | **运算**                                    | **公式**                                 | **MAC**  |
| -------- | ------------------------------------------- | ---------------------------------------- | -------- |
| **CF1**  | 观测编码层（矩阵乘 + 按列加偏置）           | `z_c1[:, j] = Wc1 @ observe[:, j] + bc1` | 2048     |
| **CF2**  | 实体维最大池化（取最大值并记录下标）        | `p_c1[r] = max(z_c1[r, valid])`；全无效时为 `-1e9f`              | —        |
|          |                                             | `j_max[r]` 为首个获胜有效槽的下标；全无效时为 `OBS_N`          |          |
| **CF3**  | 池化结果激活（Sigmoid）                     | `c_h1 = σ(p_c1)`                         | —        |
| **CF4**  | 隐藏输入拼接（拼接）                        | `c12_in = c_h1 ‖ inner`                  | —        |
| **CF5**  | 隐藏层第二层（矩阵乘 + 逐元素加 + Sigmoid） | `z_c2 = Wc2 @ c12_in + bc2`              | 384      |
|          |                                             | `c_h2 = σ(z_c2)`                         |          |
| **CF6**  | 隐藏层第三层（矩阵乘 + 逐元素加 + Sigmoid） | `z_c3 = Wc3 @ c_h2 + bc3`                | 256      |
|          |                                             | `c_h3 = σ(z_c3)`                         |          |
| **CF7**  | 价值输出层（矩阵乘 + 逐元素加）             | `value = Wc4 @ c_h3 + bc4`               | 16       |
|          | **合计**                                    |                                          | **2704** |

#### Actor 反向

流程：输出层反向 → 隐状态梯度合成 → 耦合门导数 → 三门参数与偏置梯度 → 输入梯度合成 → 梯度拆分 → 观测编码激活反向 → 注意力反向（值 → 概率 → 归一化 → 键与查询）→ 键值权重梯度 → 查询权重梯度 → 查询对隐状态的梯度 → 时间步传递

| **编号** | **运算**                                      | **公式**                                                     | **MAC**   |
| -------- | --------------------------------------------- | ------------------------------------------------------------ | --------- |
| **AR1**  | 输出层激活反向（逐元素乘）                    | `d_z_f = d_act ⊙ (1 − μ ⊙ μ)`                                | —         |
| **AR2**  | 输出层参数梯度（外积累加 + 逐元素累加）       | `grad_Wf += d_z_f ⊗ lstm_o`                                  | 16        |
|          |                                               | `grad_bf += d_z_f`                                           |           |
| **AR3**  | 输出层输入梯度（矩阵乘）                      | `d_lstm_o = Wfᵀ @ d_z_f`                                     | 16        |
| **AR4**  | 隐状态梯度合成（赋值 + 切片散入）             | `d_h_new = d_h_next`                                         | —         |
|          |                                               | `d_h_new[D_H − D_H2 : D_H] += d_lstm_o`                      |           |
| **AR5**  | 耦合门导数（逐元素乘加）                      | `d_z_o = d_h_new ⊙ tanh_c ⊙ σ'(z_o)`                         | —         |
|          |                                               | `d_c_new = d_h_new ⊙ gate_o ⊙ tanh'(c_new) + d_c_next`       |           |
|          |                                               | `d_z_c = d_c_new ⊙ gate_i ⊙ tanh'(z_c)`                      |           |
|          |                                               | `d_z_i = d_c_new ⊙ (c_alt − c_prev) ⊙ σ'(z_i)`               |           |
|          |                                               | `d_c_prev = d_c_new ⊙ (1 − gate_i)`                          |           |
| **AR6**  | 三门参数梯度（拼接 + 外积累加）               | `d_z_ico = d_z_i ‖ d_z_c ‖ d_z_o`                            | 2688      |
|          |                                               | `grad_Wico += d_z_ico ⊗ x`                                   |           |
| **AR7**  | 三门偏置梯度（逐元素累加）                    | `grad_bico += d_z_ico`                                       | —         |
| **AR8**  | 输入梯度（矩阵乘）                            | `d_x = Wicoᵀ @ d_z_ico`                                      | 2688      |
| **AR9**  | 输入梯度拆分（切片提取）                      | `d_h_prev = d_x[0 : D_H]`                                    | —         |
|          |                                               | `d_o_cat = d_x[D_H + INNER_DIM : D_IN]`                      |           |
| **AR10** | 观测编码激活反向（逐元素乘）                  | `d_z_cat = d_o_cat ⊙ σ'(z_cat)`                              | —         |
| **AR11** | 输出偏置梯度（逐元素累加）                    | `grad_bcat += d_z_cat`                                       | —         |
| **AR12** | 形状重排（按 Q 头切片）                       | `d_O[h] = d_z_cat[h*D_E : (h + 1)*D_E]`                      | —         |
| **AR13** | 注意力输出对值的梯度（外积并累加至 KV 头）    | `d_V[g] += d_O[h] ⊗ P[h]`（其中 `g = h // Q_N`，单步初值清零） | 512       |
| **AR14** | 概率梯度（矩阵乘）                            | `d_P[h] = V[g]ᵀ @ d_O[h]`（其中 `g = h // Q_N`）             | 512       |
| **AR15** | 归一化反向（内积 + 逐元素乘除）               | `d_S_raw[h] = P[h] ⊙ (d_P[h] − ⟨d_P[h], P[h]⟩) / √D_E`       | 64        |
| **AR16** | 注意力输出对键的梯度（外积并累加至 KV 头）    | `d_K[g] += Q[h] ⊗ d_S_raw[h]`（其中 `g = h // Q_N`，单步初值清零） | 512       |
| **AR17** | 查询梯度（矩阵乘）                            | `d_Q[h] = K[g] @ d_S_raw[h]`（其中 `g = h // Q_N`）          | 512       |
| **AR18** | 键值权重梯度（矩阵乘累加）                    | `grad_Wkv[g] += d_K[g] @ observeᵀ`                           | 4096      |
|          |                                               | `grad_Wkv[H_KV + g] += d_V[g] @ observeᵀ`                    |           |
| **AR19** | 查询权重梯度（外积累加）                      | `grad_Wq[h] += d_Q[h] ⊗ h_prev[0:D_H1]`                      | 384       |
| **AR20** | 查询投影对隐状态的梯度（遍历 Q 头矩阵乘累加） | `d_h_prev[0:D_H1] += Wq[h]ᵀ @ d_Q[h]`                        | 384       |
|          | **合计**                                      |                                                              | **12384** |

> **BPTT 状态传递**：`d_h_prev` 由 `AR9`（LSTM 分支赋初值）和 `AR20`（各查询头投影梯度累加）合并而成，`d_c_prev` 由 `AR5` 产生；二者作为 `t−1` 步的 `d_h_next`、`d_c_next` 进入下一轮逆序迭代。窗口**最新步**设 `d_h_next = d_c_next = 0`。

#### Critic 反向

流程：价值层反向 → 隐藏层第三层 → 隐藏层第二层 → 隐藏输入拆分 → 观测编码层（激活反向 → 最大池化反向 → 权重与偏置梯度）

| **编号** | **运算**                                 | **公式**                          | **MAC**  |
| -------- | ---------------------------------------- | --------------------------------- | -------- |
| **CR1**  | 价值层反向（矩阵乘 + 外积 + 逐元素累加） | `d_c_h3 = Wc4ᵀ @ d_value`         | 32       |
|          |                                          | `grad_Wc4 += d_value ⊗ c_h3`      |          |
|          |                                          | `grad_bc4 += d_value`             |          |
| **CR2**  | 隐藏层第三层激活反向（逐元素乘）         | `d_z_c3 = d_c_h3 ⊙ σ'(z_c3)`      | —        |
| **CR3**  | 隐藏层第三层参数梯度（外积 + 偏置累加）  | `grad_Wc3 += d_z_c3 ⊗ c_h2`       | 256      |
|          |                                          | `grad_bc3 += d_z_c3`              |          |
| **CR4**  | 隐藏层第三层输入梯度（矩阵乘）           | `d_c_h2 = Wc3ᵀ @ d_z_c3`          | 256      |
| **CR5**  | 隐藏层第二层激活反向（逐元素乘）         | `d_z_c2 = d_c_h2 ⊙ σ'(z_c2)`      | —        |
| **CR6**  | 隐藏层第二层参数梯度（外积 + 偏置累加）  | `grad_Wc2 += d_z_c2 ⊗ c12_in`     | 384      |
|          |                                          | `grad_bc2 += d_z_c2`              |          |
| **CR7**  | 隐藏层第二层输入梯度（矩阵乘）           | `d_c12 = Wc2ᵀ @ d_z_c2`           | 384      |
| **CR8**  | 隐藏输入拆分（切片）                     | `d_c_h1 = d_c12[0 : D_C]`         | —        |
| **CR9**  | 池化结果激活反向（逐元素乘）             | `d_p_c1 = d_c_h1 ⊙ σ'(p_c1)`      | —        |
| **CR10** | 最大池化反向（清零 + 按极值下标散入）    | `d_z_c1 = 0`                      | —        |
|          |                                          | `d_z_c1[r, j_max[r]] = d_p_c1[r]`（仅有获胜槽时） |           |
| **CR11** | 观测编码权重梯度（矩阵乘累加）           | `grad_Wc1 += d_z_c1 @ observeᵀ`   | 2048     |
| **CR12** | 观测编码偏置梯度（沿实体维求和累加）     | `grad_bc1[r] += Σⱼ d_z_c1[r, j]`  | —        |
|          | **合计**                                 |                                   | **3360** |

#### 计算量汇总

> **统计口径**：`1 MAC` = 一次乘加运算，覆盖所有矩阵乘、向量内积与向量外积（含权重梯度外积及 `d_V`、`d_K` 外积）；激活函数、偏置加法、最大池化、Softmax 归一化与切片拷贝不计入。

| **阶段**                                                 | **MAC**       | **占单步** | **反向/前向** |
| -------------------------------------------------------- | ------------- | ---------- | ------------- |
| Actor 前向（AF1-AF17）                                   | 8,208         | 30.8 %     | —             |
| Critic 前向（CF1-CF7）                                   | 2,704         | 10.1 %     | —             |
| **前向单步**                                             | **10,912**    | **40.9 %** | **—**         |
| Actor 反向（AR1-AR20）                                   | 12,384        | 46.5 %     | 1.51×         |
| Critic 反向（CR1-CR12）                                  | 3,360         | 12.6 %     | 1.24×         |
| **反向单步**                                             | **15,744**    | **59.1 %** | **1.44×**     |
| **单步合计**                                             | **26,656**    | 100 %      | —             |
| **一个 Critic 更新周期** | **10912·T + 3360·A2C_STEPS；候选窗口再加 12384·A2C_STEPS** | **—** | **—** |

> 注：以上按未简化的标准公式统计。单个周期内前向执行 `T` 步，每次反向回溯 `A2C_STEPS` 步；Actor 是否更新由窗口编号 `W` 和更新间隔 `ACTOR_LAG` 决定。表中不含训练前额外的引导价值前向（阶段 2）、GAE、动作采样及 SGD 更新开销。

- **单点计算瓶颈**：`AR18`（`Wkv` 权重梯度，4,096 MAC）是单步最大算子，占 Actor 反向的 33.1%、单步总量的 15.4%。
- **前向主瓶颈**：注意力前向（`AF1–AF6`）合计 5,504 MAC，占单步前向的 50.4%，其中跨实体维 `OBS_N=16` 的 `AF1/AF2/AF4/AF6` 占 5,120 MAC。
- **前后向对称性**：首层观测投影（`AF1+AF2` 4,096 MAC、`CF1` 2,048 MAC）无需对输入 `observe` 求导，反向/前向比为 `1×`；其余线性与双线性算子的反向/前向比均严格为 **`2×`**。注意力段整体反向/前向比为 `6976 / 5504 ≈ 1.27×`（`6976 = 2 × 5504 − 4096 + 64`，多出的 64 MAC 来自 `AR15` Softmax 雅可比内积）。

#### GEMM 约定

除注意力头维度外，**所有权重与二维中间变量的 2D Pack 均采用列主序**。下表按单头粒度统计前反向公式中的乘法次数：

| 阶段 | `A@B` | `A@Bᵀ` | `A@x` | `Aᵀ@x` | `uᵀv` | `u⊗v` | 逐元素乘 | 合计 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Actor 前向 | 4 | 0 | 10 | 4 | 0 | 0 | 3 | 21 |
| Critic 前向 | 1 | 0 | 3 | 0 | 0 | 0 | 0 | 4 |
| Actor 反向 | 0 | 4 | 4 | 10 | 4 | 14 | 15 | 51 |
| Critic 反向 | 0 | 1 | 0 | 3 | 0 | 3 | 3 | 10 |
| 合计 | 5 | 5 | 17 | 17 | 4 | 17 | 21 | 86 |

据此抽象出六类基础乘法算子（逐元素运算另行实现）：

| 运算 | 主要用途 | 对应步骤 |
|---|---|---|
| 矩阵乘 `A@B` | 观测矩阵线性投影 | AF1/AF2、CF1 |
| 矩阵乘转置矩阵 `A@Bᵀ` | 沿实体维累加首层权重梯度 | AR18、CR11 |
| 矩阵乘向量 `A@x` | 全连接层前向、注意力加权求和、查询梯度 | AF3/AF6/AF10/AF17、CF5–7、AR17 |
| 转置矩阵乘向量 `Aᵀ@x` | 反向传播输入梯度、注意力点积打分 | AF4、AR3/AR8/AR14/AR20、CR1/CR4/CR7 |
| 向量内积 `uᵀv` | Softmax 反向雅可比项 | AR15 |
| 向量外积 `u⊗v` | 权重梯度累加、注意力键值梯度累加 | AR2/AR6/AR13/AR16/AR19、CR1/CR3/CR6 |

> 注：`AR18`、`CR11` 需跨 `OBS_N` 个实体累加，属于矩阵乘而非单向量外积；`d_K/d_V` 是与 `K/V` 同形的激活梯度，不是权重梯度。表中不含动作采样、GAE 与优化器更新。

所有算子均封装为 `__device__` 函数，不在设备端动态启动子 Kernel。Block 内线程编排遵循四条原则：

1. **按输出元素分工**：每个线程负责一个或多个输出元素，乘加累加留在寄存器中；输出维度极小时，由少量线程协作归约单个元素。
2. **沿连续维（列主序行维）展开**：相邻线程访问连续地址以保证合并访存；输出数超过线程数时分轮迭代，归约长度不限于单 Warp（32）。
3. **注意力按头并行**：每个 Warp 负责一个 Q 头，在共享 `K/V` 与汇总多头输出处同步。同组 Q 头对共享 `K/V` 的梯度先在共享内存中汇总，再计算 `Wkv` 梯度。
4. **参数梯度固定线程归属**：同一权重或偏置的梯度在整个 BPTT 窗口内由固定线程在寄存器中累加，窗口结束后直接由该线程更新参数。

**Critic 最大池化反向的稀疏化优化**：`CF2` 每个通道只向最大值所在的单个实体列反传梯度。前向只需缓存池化激活 `c_h1` 与最大值列下标 `j_max[r]`，反向无需展开 $16 \times 16$ 的 `d_z_c1` 矩阵。藉此，`CR11` 的实际计算量从 2,048 MAC 降至 128 MAC，Critic 单步反向总计降至 1,440 MAC（前文公式表与汇总表仍保留未简化的矩阵乘统计口径）。

### 维度速查

```
默认配置（均为编译期常量，并通过模板参数指定）：

OBS_N     = 16    观测实体槽位数 (M)；不足时，空实体列的全部特征补零
OBS_DIM   = 8     单实体观测特征维 (D_obs)
INNER_DIM = 8     内部状态维 (D_inn)
ACT_DIM   = 2     动作维 (d_o)
D_E       = 8     注意力嵌入维 (d_e)
H_KV      = 2     KV头数 (h_kv)
H_Q       = 4     Q头数 (h_q)
Q_N       = 2     每KV头的Q数 (=H_Q/H_KV)
D_H       = 16    LSTM隐/细胞状态维 (d_h)
D_H1      = 12    Q投影输入维 (d_h1, h_prev[0:12])
D_H2      = 8     LSTM输出维 (d_h2, h_new[8:16])
D_IN      = 56    LSTM输入维 (=D_H + INNER_DIM + H_Q*D_E，按 x 拼接顺序)
D_C       = 16    Critic隐藏维 (d_c)
BLOCK_DIM = 128   线程数 (4 warps)
WARPS     = 4
SMEM_ALIGN_BYTES = 128  共享内存区段起始对齐（非固定区间填充）
SLOT_LENGTH = 32  每 block 串行处理的网络数
A2C_STEPS    = 10  固定的 A2C 窗口长度
ACTOR_LAG   = 2   Actor 更新间隔（按完成的窗口数计）
IO_BUFFERS  = 2   可同时在途的通信缓冲数
SLOT_PER_BUF = 256 每个通信缓冲最多容纳的 slot 数（当前默认 8192 个 net；外部调用者应查询配置）
```

## 程序实现

本节说明代码组织、单步执行流程与内存布局。

### 符号对照表

| 符号 | 全称 | 含义 |
|------|------|------|
| `S`（`S0..S3`） | Environment state | 第 t 步的环境状态 `S_t` |
| `obs` | Observation | 特定环境状态下的观测数据（Actor / Critic 输入） |
| `inn` | Inner state | 智能体的内部状态（Actor / Critic 输入） |
| `a`（`a0..a3`） | Action | 第 t 步采样并逐分量截断后的执行动作 `a_t` |
| `V` / `v`（`V0..V3`） | Value | 第 t 步对状态的预估价值 `V(S_t)`（Critic 输出） |
| `r`（`r0..r2`） | Reward | 第 t 步环境返回的即时奖励 `r_t` |
| `δ`（`δ0..δ2`） | TD Error | 时序差分误差 `δ_t = r_t + γ·V(S_{t+1}) − V(S_t)` |
| `A` / `adv`（`A0..A2`） | Advantage | 广义优势估计（GAE）得到的优势值 `A_t` |
| `γ` | gamma（折扣因子） | 权衡未来奖励的衰减因子 |
| `λ` | lambda（GAE 衰减） | GAE 中控制偏差-方差权衡的 trace 衰减参数，`γλ` 为组合因子 |
| `env`（`env1..env3`） | Environment transition | 同一环境的连续推进；执行动作后产生下一状态与奖励 |
| `t` / `step` | time step | 环境时间步下标（0, 1, 2, 3, …） |
| `T` | 反向更新周期计数 | 自上次 Critic 更新以来累计的环境步数；本轮训练的清零推迟至下轮阶段 1 结算 |
| `a2c_steps` / `A2C_STEPS` | A2C 窗口长度 | 截断 BPTT 的固定回溯步数，即单次反向更新消费的时间窗口深度 |
| `W` | A2C 窗口编号 | 已结算的 Critic 更新次数；本轮训练的递增（`W += 1`）推迟至下轮阶段 1 结算 |
| `L` / `ACTOR_LAG` | Actor 更新间隔 | 每完成 `L` 次 Critic 窗口更新，触发一次 Actor 更新 |
| `Δ_r` | 奖励间隔 | 距最近一次非零奖励的步数，用于门控稀疏奖励下的网络更新 |
| `age` | 网络年龄 | 网络自初始化以来经历的有效环境步数 |
| `status` | 网络状态 | `WINDOW` 内的生命周期状态：`DEAD`（预留未出生或已弃用）、`ACTIVE`（正常运行）；Kernel 也识别 `NEW`，但 host 不以 `NEW` 创建池 |
| `train_v` | 本轮 Critic 训练判据 | 由 `status`、`T`、`Δ_r` 即时推导的布尔标志，不落盘存储 |
| `W_fwd` | 前向窗口编号 | 本轮前向采样所属的窗口编号（`W + (train_v ? 1 : 0)`），仅用于判定是否写入 `cache_a` |
| `h` | Hidden state | LSTM 持久状态（含隐状态 `h` 与细胞状态 `c`） |
| `w_v` / `w_a` | Critic 权重 / Actor 权重 | 价值网络 / 策略网络的权重参数 |
| `grad_v` / `grad_a` | Critic 梯度 / Actor 梯度 | 当前 BPTT 窗口内在寄存器中累计的价值 / 策略参数更新方向 |
| `cache_v` / `cache_a` | Critic 缓存 / Actor 缓存 | 前向写入、供反向 BPTT 读取的环形激活缓存 |
| `sgd_v` / `sgd_a` | SGD 优化器状态 | Critic / Actor 的同形动量缓存 |
| `net` | Network | 单个智能体的神经网络实例 |
| `slot` | Slot | `SLOT_LENGTH` 个连续 `net` 组成的执行块，GPU 每个 Block 负责一个 Slot |
| `buffer` | Buffer | `SLOT_PER_BUF` 个连续 `slot` 组成的通信缓冲区，为 CPU/GPU 批量传输粒度 |

### A2C 步骤

```mermaid
flowchart LR

%%========================
%% State Layer
%%========================
subgraph L1["State / Transition"]
direction LR

env1[env_1]
env2[env_2]
env3[env_3]

subgraph T0["t = 0"]
direction BT
S0([S0])
a0((a0))
V0((V0))
S0 --0-③--> a0
S0 --0-①--> V0
end

subgraph T1["t = 1"]
direction BT
S1([S1])
a1((a1))
V1((V1))
r0((r0))
S1 --1-③--> a1
S1 --1-①--> V1
end

subgraph T2["t = 2"]
direction BT
S2([S2])
a2((a2))
V2((V2))
r1((r1))
S2 --2-③--> a2
S2 --2-①--> V2
end

subgraph T3["t = 3"]
direction BT
S3([S3])
a3((...))
V3((V3))
r2((r2))
S3 --3-③--> a3
S3 --3-①--> V3
end

end

%%========================
%% TD Error
%%========================
subgraph L2["TD Error"]
direction LR

d0((δ0))
d1((δ1))
d2((δ2))

end

%%========================
%% Advantage
%%========================
subgraph L3["Generalized Advantage Estimation<br/>(Grad. Update)"]
direction LR

A0([A0])
A1([A1])
A2([A2])

end

%%========================
%% Env. Iteration
%%========================
a0 --0-④--> env1
S0 --0-④--> env1
env1 --> S1
env1 --> r0
a1 --1-④--> env2
S1 --1-④--> env2
env2 --> S2
env2 --> r1
a2 --2-④--> env3
S2 --2-④--> env3
env3 --> S3
env3 --> r2

%%========================
%% TD Error
%%========================
V0 --> d0
r0 --> d0
V1 --1-②--> d0

V1 --> d1
r1 --> d1
V2 --2-②--> d1

V2 --> d2
r2 --> d2
V3 --3-②--> d2

%%========================
%% GAE
%%========================
d0 -.②.-> A0
d1 -.②.-> A1
d2 -.②.-> A2

A2 -.γλ.-> A1
A1 -.γλ.-> A0


%% State（蓝）
classDef state fill:#EAF3FF,stroke:#4A90E2,stroke-width:1.2,color:#1F3A5F;

%% Action（橙）
classDef action fill:#FFF3E6,stroke:#F5A623,stroke-width:1.2,color:#6E4A00;

%% Environment（青）（stroke:#2AA198 -> none）
classDef env fill:#E8F8F5,stroke:none,stroke-width:1.2,color:#15544C;

%% Reward（红）
classDef reward fill:#FDECEC,stroke:#E74C3C,stroke-width:1.2,color:#7A1E16;

%% Value（紫）
classDef value fill:#F3EEFF,stroke:#8E6DD8,stroke-width:1.2,color:#4B2E83;

%% TD Error（黄）
classDef td fill:#FFF8DD,stroke:#D4AC0D,stroke-width:1.2,color:#6B5A00;

%% Advantage（绿）
classDef adv fill:#EAF8EA,stroke:#4CAF50,stroke-width:1.2,color:#215B24;


class S0,S1,S2,S3 state;
class a0,a1,a2,a3 action;
class env1,env2,env3 env;
class r0,r1,r2 reward;
class V0,V1,V2,V3 value;
class d0,d1,d2 td;
class A0,A1,A2 adv;
```

详见 [A2C 在线学习流程图](<./A2C 在线学习流程图.md>)。

### 单步流程

运行期由六个独立 Kernel 串联完成：窗口判定、GAE，以及 Actor 前向、Critic 前向、Actor 反向、Critic 反向四个网络 Kernel。每个 Block 负责一个 Slot，在 Slot 内逐 `net` 串行计算。

| 阶段 | 输入 | 执行细节 | 输出 |
|---|---|---|---|
| 1 窗口判定 | `CTRL`、`WINDOW`（`T, W, Δ_r, age, status`） | 结算上轮训练计数，处理生命周期控制命令，更新本轮计数；提取奖励写入环形 `r` 缓存 | 更新后的 `WINDOW`、`r` |
| 2 Critic 前向（仅待训练 net） | `obs/inn`、`w_v` | 用更新前的 Critic 计算当前状态价值（供 GAE 引导使用），仅写 `V`，不写全局 `cache_v` | `V`（窗口末格） |
| 3 GAE（仅待训练 net） | `r`、`V` | 在 `A2C_STEPS` 窗口内按时间逆序递推广义优势估计 | `A` |
| 4 Critic 反向（仅待训练 net） | `A`、`cache_v`、`w_v`、`sgd_v` | 在 `A2C_STEPS` 窗口内累计梯度并更新 Critic 权重与动量 | `w_v`、`sgd_v` |
| 5 Actor 反向（仅待训练 net） | `A`、`cache_a`、`w_a`、`sgd_a` | 在满足延迟间隔时逆序执行 BPTT，更新 Actor 权重与动量 | `w_a`、`sgd_a` |
| 6 Critic 前向 | `obs/inn`、`w_v` | 计算当前步状态价值并保存激活缓存 | `V`、`cache_v` |
| 7 Actor 前向 | `obs/inn`、`h/c`、`w_a` | 逐 `net` 前向并按需写激活缓存；Block 末尾按 Slot 批量采样动作并补写 `score` | `a`、`h/c`、`cache_a` |

- **条件跳过**：阶段 1 按 `net` 判定是否触发训练；未触发训练的 `net` 直接跳过阶段 2–5。
- **双重 Critic 前向**：对触发训练的 `net`，阶段 2 用**更新前**的 `w_v` 计算当前状态的引导价值 $V(S_t)$ 供 GAE 使用；阶段 6 再用**更新后**的 `w_v` 重新计算该状态价值并写入历史环形区，供下一窗口使用。
- **窗口相位衔接**：阶段 5 回溯已采满的旧窗口，阶段 7 开始采集新窗口的第一步（窗口号切换规则见[滑动的 BPTT 窗口](#9-滑动的-bptt-窗口)）。
- **状态与写入权限**：阶段 1 是 `WINDOW` 的唯一运行期写入点，负责将 `CTRL` 命令落实到 `status`；后续阶段只读 `WINDOW` 且不再读取 `CTRL`。`NEW` 首次调用在阶段 1 转为 `ACTIVE` 后，只执行正常前向（阶段 6–7），不计入状态转移；`DEAD` 跳过阶段 2–7，直到重新初始化。
- **跨步同步要求**：同一 `net` 的下一轮阶段 1 必须等待上一轮全部阶段执行完毕后再启动，以确保上轮训练状态正确结算。

**默认配置的编译期基线：** `net_config.cuh` 通过静态断言锁定了 `DefaultConfig` 的 Actor/Critic 参数量（3426/833）和分模块 MAC。若修改默认维度或公式导致数值变化，编译会直接报错并指向对应基线；修改时应先核对网络形状与计数口径，再同步更新断言和本文公式表。单独实例化合法的非默认配置不会影响默认基线。

### 文件组织

| 文件 | 职责 |
|------|------|
| [net_config.cuh](../agent/include/attnlstm/net_config.cuh) | 编译期配置、逻辑参数与 MAC |
| [net_memory.cuh](../agent/include/attnlstm/net_memory.cuh) | 定义原生通信记录 `AttnCtrl<C>`、`AttnInput<C>`、`AttnOutput<C>`，以及寻址和共享内存布局 |
| [net_ops.cuh](../agent/include/attnlstm/net_ops.cuh) | 列主序乘法、分组查询注意力、Critic 池化 |
| [net_utils.cuh](../agent/include/attnlstm/net_utils.cuh) | 归约与激活、搬运与更新、GPU 新生初始化、host 资源管理工具 |
| [net_kernel.cuh](../agent/include/attnlstm/net_kernel.cuh) | 窗口、GAE 与 Actor/Critic 前反向六个运行期 kernel |
| [net_host.cuh](../agent/include/attnlstm/net_host.cuh) | `AttnLstmHandle`：固定槽位池、通信、生命周期初始化与调度 |
| `python/tools/generate_golden_attnlstm.py` | NumPy 单步/多步 BPTT 参考，`--steps` 选 1、2、3 或 10 |
| `test/test-attnlstm/src/attnlstm_unit_test.cu` | 布局、算子与 kernel 单元测试集合 |
| `test/test-attnlstm/src/attnlstm_integration_test.cu` | host 外部接口、生命周期与 NumPy/CUDA 数值对照 |
| `test/test-attnlstm/src/attnlstm_bench.cu` | 标准前向、反向与 A2C 周期基准 |

### CPU 接入：槽位、身份与通信

原生 C++/CUDA 通过 `ecoSim::attnlstm` 引入 `<attnlstm/net_host.cuh>`，不依赖测试代码或 DLL ABI。DLL 仅在外部边界适配原生实现，示例 EXE 只通过 C ABI 调用 DLL。具体调用方式与部署示例见 [Host API 速查表](./attnlstm-host-api.md)。

- **槽位池与身份管理**：`max_nets` 是预留容量上限，而非当前存活数。池创建后所有槽位默认为 `DEAD`，只有业务方显式发送 `initialize` 命令才会出生。全局槽号固定在 `[0, max_nets)` 内；长期数组按 `SLOT_LENGTH` 向上对齐，末尾填充槽位不可寻址。CPU 负责维护实体与 `(槽号, generation)` 的映射、占用表及本步待提交块集合，GPU 不负责分配槽位或检测遗漏的活跃实体。
- **按块提交**：每步可只提交包含活跃、出生或弃用实体的通信块，也可提交零块。块号 `b` 对应的起始全局下标为 `b × SLOT_PER_BUF × SLOT_LENGTH`（注意通信块不同于 CUDA thread block，后者只处理单个 Slot）。未提交的块不前向、不接收奖励、不推进年龄或窗口，也**不会隐式死亡**。已提交块内包含连续 `count` 条有效记录，即使块内有空位也由 CPU 逐条填齐。`end_step` 只校验本步租约和待收结果是否归还完毕，不校验是否遍历了全部槽位。
- **租约、弃用与取消**：业务方直接向 input lease 写入 `CTRL` 和 `INPUT`，调用 `submit` 获取本步票据；收到 output lease 后按 `block_id` 认领动作，用完调用 `release` 后不可再读。`discard` 当步即丢弃奖励和未结算残窗；业务方应先回收旧结果再复用槽号，并用 `generation` 过滤迟到奖励。取消操作会排空已提交任务并使借出的视图与票据失效，但不回滚已执行的训练或生命周期状态（非数据库事务）。

### 内存初始化

阶段 1 的窗口判定 Kernel 中，每个 Block 负责一个 Slot。遇到状态为 `NEW` 或收到 `initialize` 命令的 `net`（若同时收到 `discard`，则 `discard` 优先），整个 Block 的线程协作完成初始化：

- **权重来源与突变**：`AttnCtrl<C>` 的 `net_index` 字段指定亲代全局下标（`-1` 表示指向自身）。指向自身时执行 Xavier 随机初始化，否则从指定亲代拷贝 Actor 与 Critic 权重。两条路径均支持叠加高斯突变。
- **状态清零范围**：统一清零 `h/c`、SGD 动量及窗口计数器。当步首次输入只执行正常前向（阶段 6–7），不计入状态转移。历史激活缓存与 `r/V/A` 环形区无需清零，首次触发训练前会被新数据完整覆写。
- **并发读写与原子性**：初始化逐参数从全局内存读入寄存器，生成或突变后写回，无需把整套权重载入窗口判定 Kernel 的共享内存。可能与子代继承并发访问的全局权重读写，均采用设备范围（Device-Scope）Relaxed 原子 Load/Store。这保证了单个浮点数读写的完整性，但**不要求全部参数来自亲代的同一更新时刻**，允许子代继承与亲代自身训练并发，无需维护权重快照。
- **同一步的亲代约束**：若某个 `net` 在本步为其他新生 `net` 提供权重，则它自身在本步不能执行初始化（包括自初始化）。host 借助本步标记校验当前提交块及已提交块的命令，可覆盖两种到达顺序而无需预扫全部槽位；world 负责确保所选亲代具备有效权重。

| 随机用途 | 种子与定位 | 复现语义 |
|---|---|---|
| 无父代初值 | `ctrl.seed`、逻辑参数序号 | 权重矩阵用 Xavier-normal。每个细胞独立抽取等效遗忘门偏置 `b_f ~ U[1,2]`，在耦合输入门的 `bico` 首段存 `−b_f`；其余偏置为零（含动作头 `bf`）。同配置同 seed 跨槽可复现。 |
| 高斯突变 | `ctrl.seed`、解析后的亲代下标、逻辑参数序号（独立于 Xavier 流） | 同一亲代与 `seed` 的子代共享相同的变异掩码与高斯扰动；突变概率或标准差为零时保持基值不变。 |
| 动作采样噪声 | `sampling.seed`、`tick_base + 全局下标 × ACT_DIM + 动作分量` | 每步从进程级单调计数器一次性预留 `n × ACT_DIM` 个随机数序号（死亡或重生均不回拨），通信块到达顺序不影响当步采样结果。 |

### 全局内存布局

全局内存共划分为 11 个逻辑数组（`Gmem 1~11`）：前 8 个保存网络长期状态与环形历史数据；后 3 个（`CTRL`、`INPUT`、`OUTPUT`）是同一块连续通信缓冲区内的相邻区段，合并一次性分配。

#### 网络长期数据

```text
长期数组分配的总槽位数 N_alloc = ceil(n / SLOT_LENGTH) × SLOT_LENGTH
单次通信块最多传输 SLOT_PER_BUF × SLOT_LENGTH 个 net；尾块仅向上补齐至整 Slot。
```

本小节记总分配槽位数为 `N`（即 `N_alloc`），单 Slot 网络数为 `S = SLOT_LENGTH`，A2C 窗口深度为 `M = A2C_STEPS`。

- **Gmem 1：Actor 隐藏状态、权重、优化器状态**

  ```text
  [h_1, w_a_1, sgd_a_1], [h_2, w_a_2, sgd_a_2], ..., [h_N, w_a_N, sgd_a_N]
  
  数据类型：
      隐状态 h:        AttnLstmPersistent（含 LSTM 的 h 和 c）
      权重 w_a:        AttnLstmWeights
      优化器状态 sgd_a: AttnLstmWeights（同形动量）
  数组维度：
      N = 已分配 net 总槽位数
  存取粒度：
      逐 net 连续存取（下标 1 .. N）
  ```

- **Gmem 2：Actor 激活缓存**

  ```text
  [cache_a_1_1, ..., cache_a_1_M], ..., [cache_a_N_1, ..., cache_a_N_M]
  
  数据类型：
      激活值:    AttnLstmCache
  数组维度：
      N = 已分配 net 总槽位数
      M = 窗口长度 (A2C_STEPS)        <--- Ring Buffer 时间回绕维
  存取粒度：
      逐 net 逐时间步存取（单步写入或逆序双缓冲预取）
  ```

- **Gmem 3：Critic 权重、优化器状态**

  ```text
  [w_v_1, sgd_v_1], [w_v_2, sgd_v_2], ..., [w_v_N, sgd_v_N]
  
  数据类型：
      权重 w_v:        AttnFcnWeights
      优化器状态 sgd_v: AttnFcnWeights（同形动量）
  数组维度：
      N = 已分配 net 总槽位数
  存取粒度：
      逐 net 连续存取（下标 1 .. N）
  ```

- **Gmem 4：Critic 激活缓存**

  ```text
  [cache_v_1_1, ..., cache_v_1_M], ..., [cache_v_N_1, ..., cache_v_N_M]
  
  数据类型：
      激活值:    AttnFcnCache
  数组维度：
      N = 已分配 net 总槽位数
      M = 窗口长度 (A2C_STEPS)        <--- Ring Buffer 时间回绕维
  存取粒度：
      逐 net 逐时间步存取（单步写入或逆序双缓冲预取）
  ```

- **Gmem 5：A2C 窗口控制状态**

  ```text
  win_1, win_2, ..., win_N
  
  数据类型：
      窗口状态 win:    AttnWindow
  数组维度：
      N = 已分配 net 总槽位数
  存取粒度：
      按 Slot 分块连续存取：[1 .. S], [S+1 .. 2S], ..., [N-S+1 .. N]
  ```

- **Gmem 6~8：奖励 `r`、预估价值 `V`、优势值 `A`**

  三者均以 Slot 为最外层分块，但 Slot 内部的**时间步维 `M` 与块内网络维 `S` 排列顺序不同**，以匹配各阶段的合并访存模式：

  ```text
  单个 Slot 内的布局（外层再重复 N / S 个已分配 Slot）：
  r: [r_1_1, ..., r_S_1], ..., [r_1_M, ..., r_S_M]                        --> 形状 [M][S]
  V: [V_1_1, ..., V_S_1], ..., [V_1_M, ..., V_S_M], [V_1_M+1, ..., V_S_M+1] --> 形状 [M+1][S]
  A: [A_1_1, ..., A_1_M], ..., [A_S_1, ..., A_S_M]                        --> 形状 [S][M]
  
  整体三级维度可写为：
  r: (S × M)     × 已分配 Slot 数
  V: (S × (M+1)) × 已分配 Slot 数
  A: (M × S)     × 已分配 Slot 数
  
  数据类型：
      float32
  局部维度：
      S = 单 Slot 网络数 (SLOT_LENGTH)
      M = 窗口长度 (A2C_STEPS)        <--- Ring Buffer 时间回绕维（V 为 M+1）
  ```

  > `r`、`V`、`A` 在各阶段的存取粒度对比：
  >
  > |          | 奖励 `r`                  | 预估价值 `V`                   | 优势值 `A`                         |
  > | -------- | ------------------------- | ------------------------------ | ---------------------------------- |
  > | 写入环节 | 阶段 1 窗口判定：逐 Slot 单步 | 阶段 2/6 Critic 前向：逐 Slot 单步 | 阶段 3 GAE：逐 Slot 整窗            |
  > | 读取环节 | 阶段 3 GAE：逐 Slot 整窗   | 阶段 3 GAE：逐 Slot 整窗        | 阶段 4/5 Actor & Critic 反向：逐 Slot 整窗 |

#### CPU/GPU 通信缓冲

每条通信 lane 绑定一条独立的 CUDA stream，并配有一对设备内存与 host 页锁定内存。设备端布局如下，`IoLayout<C>` 按本块 `padded` 计算各段自然对齐偏移：

```text
[AttnCtrl<C> × padded] [AttnInput<C> × padded] [AttnOutput<C> × padded]
^ CTRL_OFF = 0         ^ input_offset(padded)  ^ output_offset(padded)
```

记 `NETS = SLOT_PER_BUF × SLOT_LENGTH`。满块取 `padded = NETS`（对应常量 `INPUT_OFF`、`OUTPUT_OFF`、`TOTAL`）；尾块取 `padded = ceil(有效 net 数 / SLOT_LENGTH) × SLOT_LENGTH`，在同一分配中紧凑排列至 `total(padded)`，填充槽的控制记录设为 `discard`。H2D 仅传输 `CTRL` 与 `INPUT`，D2H 仅回传有效的 `count` 条 `OUTPUT`。

**Host 端输出偏移固定为满块偏移：** 每条 lane 的页锁定内存划分为两个互不重叠的借用区——输入区从 0 开始，输出区始终位于满块的 `OUTPUT_OFF`。即使前序是短尾块、后继是满块，输入区也不会覆写尚未消费的输出区。调用者直接读写这两个借用区，无需额外的 host 中转数组。

双在途流水线按以下三条规则同步：

1. **输入早释放**：`submit` 入队 H2D 后立即记录 **H2D 完成事件**，再清零设备输出并启动七阶段计算。下次借用该输入区只需等待 H2D 事件完成，不必等待前序输出被 CPU 消费。
2. **输出延迟回传**：若当前 lane 无未消费的前序结果，计算完成后立即入队 D2H 并记录输出事件；若已有未消费的前序结果，允许一个后继块继续在同一 stream 计算，但**暂不入队后继的 D2H**，直到前序输出 `release` 后再触发。这样可避免 CPU 释放操作阻塞 GPU 执行。
3. **背压与乱序认领**：前序与后继均未消费时，该 lane 拒绝第三块提交；直接等待被阻挡的后继票据也不会死锁，而是返回 `NeedCollect` 提示 CPU 先消费或释放前序（若手中只有未提交输入租约，则先提交或放弃）。不同 lane 的前序结果可乱序取出，按输出租约中的 `block_id` 认领。

### 共享内存布局

四个网络 Kernel **各自独立规划共享内存**，均采用“Slot 级常驻小数据 + 当前 `net` 复用工作区”结构：工作区在 Block 内逐 `net` 串行复用，跨 Kernel 数据经由全局内存交接。

#### 1. Actor 前向

默认 `slot_length=32`，各区段起始地址按 128 B 对齐。`WINDOW` 按 5 个 32 位字段计，`OUTPUT` 按两维动作输出计（若后续扩充统计字段则按实际结构体大小重算）。

```text
WINDOW × slot_length  (20 × 32 =   640 B)  窗口状态结构体：T、W、Δ_r、age、status
STATE                 (           128 B)  当前 net 的 h/c
WEIGHT                (         13728 B)  w_a，含对齐
+ ALIGN               (            96 B)
CACHE                 (          3552 B)  当前步 cache_a，含对齐
+ ALIGN               (            32 B)
ACT × slot_length     ( 8 × 32 =   256 B)  两维动作均值
OUTPUT × slot_length  ( 8 × 32 =   256 B)  网络输出结构体
BUF                   (             0 B)  原位计算下无须额外共享工作区
────────────────────────────────────────────────────────────────────
合计                             18688 B = 18.25 KiB / block
```

- **复用与常驻粒度**：`STATE`、`WEIGHT`、`CACHE` 逐 `net` 复用；前向合并载入同一 `net` 的 `STATE + WEIGHT`，不读取动量。更新后的 `h/c` 原位写回全局内存，不作为常规 CPU 输出。`WINDOW`、`ACT`、`OUTPUT` 按整个 Slot 常驻。
- **动态标准差**：探索标准差 `sigma` 根据 `WINDOW.age` 在寄存器中即时计算，不占共享内存。
- **两段式写回与采样**：每个 `net` 前向完成后将动作均值写入 `ACT`；若当前处于 Actor 候选更新窗口（`W_fwd % L == L - 1`），先把 `CACHE` 中的激活部分写回全局 `cache_a`，再让下一个 `net` 复用 `CACHE`。全 Slot 前向结束后，Block 末尾统一执行高斯采样，将最终动作写入 `OUTPUT` 并批量写回全局缓冲，同时把 `score = epsilon / sigma` 补写到各候选 `net` 当前步的全局 `cache_a`。
- **无效槽位跳过**：`DEAD` 槽位跳过前向、采样以及 `OUTPUT`、`cache_a` 写回。

**BUF 原位复用分析**

共享 `CACHE` 结构体已涵盖 `observe`、`K/V/Q/P`、`x`、三门激活、`c_prev`、`tanh_c`、`lstm_o`、动作均值与 `score`。尚未写入最终激活值的字段可直接原位暂存前驱中间结果，从而将额外 `BUF` 降至 `0 B`：

| 前向步骤 | 结果存放与复用 | 额外 BUF |
|---|---|---:|
| 输入准备 | `obs` 直接读入 `CACHE`；`h_prev`、`inn` 写入 `x` 对应切片，旧 `c` 存入 `c_prev` | 0 B |
| AF1–AF3：K/V/Q 投影 | 多个 warp 分担各头投影，直接写入 `CACHE` 的 `K/V/Q`，在注意力计算前统一同步 | 0 B |
| AF4–AF5：打分、Softmax | `P` 区原位依次存放 `S_raw → S → P`；每头最大值与求和通过 Warp 寄存器归约完成 | 0 B |
| AF6–AF9：注意力输出、拼接 | `x` 尾部 32 项原位依次存放 `O → z_cat → o_cat`（前 24 项已就位） | 0 B |
| AF10–AF13：三门计算 | 三门字段先存预激活 `z_i/z_c/z_o`，再原位激活为 `gate_i/c_alt/gate_o` | 0 B |
| AF14–AF16：更新 h/c | 旧 `h/c` 读取完毕后原位更新 `STATE`；同时将 `tanh_c`、`lstm_o` 存入 `CACHE` | 0 B |
| AF17：输出层 | `CACHE` 均值字段先存 `z_f` 再原位激活为 `act`，同时拷入 `ACT` | 0 B |
| Block 末尾采样 | 从 `ACT` 读取均值，在寄存器中计算 `sigma` 与 `epsilon`，动作写 `OUTPUT`，`score` 补写全局 `cache_a` | 0 B |

> 注：所有原位覆盖均在旧值的最后一次读取完成后发生，反向 BPTT 所需的最终激活值全部保留。

#### 2. Critic 前向

Critic 前向沿用同类布局，但不含循环状态 `STATE` 与动作均值 `ACT`；预估价值暂存于 `VALUE` 后按 Slot 写回全局数组。

```text
WINDOW × slot_length  (20 × 32 =   640 B)  T、W、Δ_r、age、status
WEIGHT                (          3360 B)  w_v，含对齐
+ ALIGN               (            96 B)
CACHE                 (           800 B)  当前步 cache_v
+ ALIGN               (            96 B)
VALUE × slot_length   ( 4 × 32 =   128 B)  当前状态价值
BUF                   (          1024 B)  L1 的 16×16 投影结果
────────────────────────────────────────────────────────────────────
合计                              6144 B = 6 KiB / block
```

| 前向步骤 | 结果存放与复用 | BUF 用量 |
|---|---|---:|
| 输入准备 | `obs`、`inn` 直接读入 `CACHE` | 0 B |
| CF1：L1 投影 | `BUF` 暂存 $16 \times 16$ 的 `z_c1` 矩阵 | 1024 B |
| CF2–CF3：池化与激活 | 沿实体维归约最大值及列下标 `j_max` 写入 `CACHE`，并原位激活为 `c_h1`，随后释放 `BUF` | 1024 B |
| CF4–CF5：拼接与 L2 | `BUF` 暂存 `c_h1 ‖ inn`（24 floats）；`z_c2` 写入 `CACHE.c_h2` 并原位激活 | 96 B |
| CF6：L3 | `z_c3` 写入 `CACHE.c_h3` 并原位激活 | 0 B |
| CF7：价值输出 | 内积在寄存器中完成，标量结果写入 `VALUE` | 0 B |

- **峰值决定项**：`CF1` 的 $16 \times 16$ 投影矩阵 `z_c1` 决定了 `BUF` 峰值（**1,024 B**），该矩阵不写入 `CACHE`。由于 6 KiB 远低于硬件上限，当前保持分步实现，未强行融合投影与池化。
- **双阶段复用**：阶段 2（训练前引导价值）与阶段 6（正常前向）共用此布局。阶段 2 仅对 `train_v` 为真的 `net` 计算并写回 `V`（窗口第 `M+1` 格），不写 `cache_v`；阶段 6 对所有 `ACTIVE` 的 `net` 计算并同时写回 `V` 与 `cache_v`（`DEAD` 均跳过）。

#### 3. Actor 反向

反向传播时，`STATE` 改存跨时间步反传的 **`h/c` 状态梯度（`d_h`、`d_c`）**；优势值 `A` 按 Slot 整窗常驻；`CACHE` 采用固定双缓冲（`CACHE_0`、`CACHE_1`），使当前步计算与前一步缓存预取重叠执行。

```text
WINDOW × slot_length  (20 × 32 =   640 B)  本轮窗口状态
STATE                 (           128 B)  d_h、d_c，各 16 floats
WEIGHT                (         12352 B)  Wq、Wico、Wf（不含无需反传输入梯度的 Wkv）
+ ALIGN               (            64 B)
CACHE_0               (          3552 B) ─┐ 当前步 cache_a
+ ALIGN               (            32 B)  │ 固定双缓冲
CACHE_1               (          3552 B) ─┘ 前一步 cache_a
+ ALIGN               (            32 B)
A × slot_length       (40 × 32 =  1280 B)  每 net 的 A2C_STEPS 个优势值
BUF                   (          2560 B)  分阶段激活梯度
────────────────────────────────────────────────────────────────────
合计                             24192 B = 23.625 KiB / block
```

| 反向步骤 | 结果存放与复用 | BUF 峰值 |
|---|---|---:|
| AR1–AR4：输出层、隐状态梯度 | `d_z_f` 暂存 `BUF`；`d_lstm_o` 算出后直接累加至 `STATE.d_h[8:16]` | 8 B |
| AR5–AR7：LSTM 门导数 | 读取 `STATE` 中的 `d_h/d_c` 生成 `d_z_ico`；`STATE.d_c` 原位更新为 `d_c_prev` | 192 B |
| AR8–AR9：输入梯度 | `d_z_ico` 与 `d_x` 同时保留；`d_x[0:16]` 写入 `STATE.d_h`（作为 `d_h_prev` 初值） | 416 B |
| AR10–AR12：注意力输出梯度 | `d_x` 尾部的 `d_o_cat` 原位乘导数变为 `d_O`（32 floats），释放其余 `d_x` 空间 | 128 B |
| AR13–AR17：注意力反向 | 同时保留 `d_O`(32)、`d_V`(256)、`d_K`(256)、`d_P/d_S_raw`(64)、`d_Q`(32) | 2560 B |
| AR18–AR20：参数与查询梯度 | 累加 `Wkv`、`Wq` 梯度，并将查询投影对隐状态的梯度累加至 `STATE.d_h[0:12]` | 不新增 |

- **峰值与生命周期**：`BUF` 分阶段复用（各阶段峰值不叠加）。注意力反向需同时保留两头 `d_K` 与 `d_V`，决定 `BUF` 下限为 **640 floats = 2,560 B**。`d_z_ico` 须待 `AR8` 完成后释放；`d_P` 在 `AR15` 内积完成后原位覆盖为 `d_S_raw`。
- **BPTT 状态传递与缓存隔离**：每个待训练 `net` 在窗口最新步启动前先将 `STATE`（`d_h/d_c`）清零，每步末尾生成的 `d_h_prev/d_c_prev` 原位留作下一逆序步的 `d_h_next/d_c_next`。正在预取的另一份 `CACHE` 严禁挪作梯度临时区；参数梯度 `grad_a` 全程驻留线程寄存器（若开启梯度范数裁剪，窗口结束后复用 `BUF` 归约）。

#### 4. Critic 反向

Critic 无跨时间步状态梯度，不设 `STATE`；层间反传只需在 `BUF` 中交替使用两个 16-float 梯度向量。

```text
WINDOW × slot_length  (20 × 32 =   640 B)  本轮窗口状态
WEIGHT                (          2624 B)  Wc2、Wc3、Wc4（不含无需反传输入梯度的 Wc1）
+ ALIGN               (            64 B)
CACHE_0               (           800 B) ─┐ 当前步 cache_v
+ ALIGN               (            96 B)  │ 固定双缓冲
CACHE_1               (           800 B) ─┘ 前一步 cache_v
+ ALIGN               (            96 B)
A × slot_length       (40 × 32 =  1280 B)  每 net 的 A2C_STEPS 个优势值
BUF                   (           128 B)  两个 16-float 梯度向量
────────────────────────────────────────────────────────────────────
合计                              6528 B = 6.375 KiB / block
```

| 反向步骤 | 结果存放与复用 | BUF 峰值 |
|---|---|---:|
| CR1–CR3：L4、L3 反向 | 向量 1 写入 `d_c_h3`，原位乘激活导数变为 `d_z_c3` | 64 B |
| CR4–CR6：L2 反向 | 向量 2 接收 `d_c_h2` 并原位变为 `d_z_c2`，随后释放向量 1（`c_h1` 与 `inn` 直接从 `CACHE` 分段读取，无需拼接缓冲） | 128 B |
| CR7–CR8：池化层输入梯度 | 向量 1 接收 `d_c_h1`（`inn` 分支无需反传，直接丢弃） | 128 B |
| CR9–CR12：池化与 L1 反向 | 向量 1 原位乘导数得 `d_p_c1`，结合 `CACHE.j_max` 按稀疏池化反向直接累加 `grad_Wc1` 与 `grad_bc1` | 64 B |

- **双向量乒乓复用**：矩阵乘向量（`CR4`、`CR7`）读取输入梯度时不能被输出原位覆盖，因此 `BUF` 固定配置两个 16-float 向量（**128 B**）交替读写；逐元素激活求导则原位完成。

**Actor 与 Critic 反向的四个共同设计原则**：

1. **激活缓存固定双缓冲**：沿时间窗口逆序交替计算与预取，不按剩余共享内存动态批加载多步缓存。
2. **首层权重免载入共享内存**：因无需对输入 `observe` 求导，反向期间不将 `Wkv` 或 `Wc1` 载入共享 `WEIGHT` 区；窗口末尾执行 SGD 更新时，各线程直接从全局内存读取对应权重旧值。
3. **参数梯度驻留寄存器**：整个窗口内参数梯度留在寄存器中累加，窗口结束后一次性更新权重与动量（可选梯度裁剪在窗口结束后复用 `BUF`）。
4. **物理隔离**：激活梯度临时区（`BUF`）与预取双缓冲（`CACHE_0/1`）严格隔离。

#### 5. 窗口判定与 GAE

两个辅助 Kernel 同样按每 Block 处理一个 Slot 组织。以下按 `slot_length=32`、`A2C_STEPS=10` 计算，各区段起始地址按 128 B 对齐。

**窗口判定**

```text
WINDOW × slot_length     (20 × 32 = 640 B)  T、W、Δ_r、age、status
CTRL × slot_length       (24 × 32 = 768 B)  reward、command、net_index、seed
R × slot_length          ( 4 × 32 = 128 B)  连续奖励，用于回写 r 环
────────────────────────────────────────────────────────
合计                            1536 B / block
```

`CTRL` 每条记录 24 B（含 64 位 `seed` 的自然对齐填充）；`WINDOW` 为 5 个紧凑排列的 32 位整数字段。

| 步骤 | 粒度 | 操作 |
|---|---|---|
| 读取 | 逐 Slot | 从 `Gmem 5` 批量读入 `WINDOW`，从通信缓冲（`Gmem 9`）批量读入 `CTRL` |
| 上轮收尾 | 逐 `net` | 由读入的旧 `WINDOW` 还原上轮 `train_v`；若上轮已触发训练，则结算 `W += 1`、`T = 0` |
| 状态与计数 | 逐 `net` | 处理初始化与弃用命令；对正常 `ACTIVE` 的 `net` 计入本次状态转移，更新 `T`、`Δ_r`、`age` 并提取奖励至 `R` |
| 写回 | 逐 Slot | 更新后的 `WINDOW` 写回 `Gmem 5`，`R` 按 `net` 对应的环形槽位写入 `Gmem 6`（`NEW` 首次调用与 `DEAD` 不写奖励） |

- **`NEW` 或重新初始化**：重置 `T = W = Δ_r = age = 0`，当步状态转为 `ACTIVE`；首次输入不对应历史转移，忽略输入奖励且不推进计数。
- **`DEAD`（或收到 `discard`）**：忽略奖励、不推进计数，状态写回 `DEAD`，跳过 `r` 环形区写入及后续全部阶段（弃用当步不额外训练残余末窗）。
- **正常 `ACTIVE` 转移**：`T` 与 `age` 各加 1；当步奖励非零时 `Δ_r` 归零，否则加 1（`T` 与 `Δ_r` 饱和递增，`age` 无符号 32 位自然回绕）。
- **训练判据派生**：更新后的 `WINDOW` 写回全局内存后，后续 Kernel 按[滑动的 BPTT 窗口](#9-滑动的-bptt-窗口)规则即时推导 `train_v`，不额外存储布尔标志。

**GAE**

```text
WINDOW × slot_length  (20 × 32      =  640 B)  判断哪些 net 需要训练
r                     (4 × 10 × 32 = 1280 B)  [时间步][net]
V                     (4 × 11 × 32 = 1408 B)  [时间步][net]，含当前 V
A                     (4 × 32 × 10 = 1280 B)  [net][时间步]
─────────────────────────────────────────────────────────────────
合计                                 4608 B = 4.5 KiB / block
```

| 数据 | 全局内存读写粒度 | 共享内存用途 |
|---|---|---|
| `WINDOW` | 读当前 Slot 的 `slot_length` 条记录 | 推导各 `net` 的 `train_v` 条件 |
| `r` | 按 Slot 整窗读入 `slot_length × A2C_STEPS` 个值 | 提供窗口内各步转移奖励 |
| `V` | 按 Slot 整窗读入 `slot_length × (A2C_STEPS+1)` 个值 | 提供窗口内相邻状态价值（含最新引导价值） |
| `A` | 按 Slot 批量写回（每 `net` 的 `A2C_STEPS` 个值连续） | 转置为 `[net][时间步]` 顺序，供反向 Kernel 按 `net` 连续读取 |

- `r` 与 `V` 在全局内存中按 `[时间步][net]` 存放；整窗读入共享内存后，待训练 `net` 按各自环形下标逆序递推 GAE，结果转置为 `[net][时间步]` 写回 `A`（未触发训练的 `net` 不写回全局 `A`）。
- GAE Kernel 只做标量递推，不加载网络权重或激活缓存，也不修改全局 `r/V`。

**Ring Buffer 时间步定位约定**：阶段 1 完成后，`age` 即为当前状态的时间步编号。正常前向时，激活缓存写入 `age % A2C_STEPS`，状态价值 `V` 写入 `age % (A2C_STEPS + 1)`；阶段 1 到达的转移奖励归属于上一动作步，写入 `(age − 1) % A2C_STEPS`。

因此，当 `age = n` 触发训练时，GAE 逆序读取步号 `n − A2C_STEPS … n − 1` 的奖励 `r`（对 `A2C_STEPS` 取模）和步号 `n − A2C_STEPS … n` 的价值 `V`（对 `A2C_STEPS + 1` 取模）。算出的优势值 `A` 按对应奖励步号对 `A2C_STEPS` 取模存放，使后续反向传播能用同一环形下标对齐读取 `A` 与 `cache_a/cache_v`。

## 关键设计决策

### 1. 列主序与乘法分类

所有二维权重与中间特征矩阵统一采用列主序存储，将核心代数运算收敛为六类基础矩阵/向量乘法和逐元素算子（见 [GEMM 约定](#gemm-约定)）。

### 2. 多头矩阵独立打包

```text
Wkv  [K头0] [K头1] [V头0] [V头1]   每头独立列主序 [D_E, OBS_DIM]
Wq   [Q头0] [Q头1] [Q头2] [Q头3]   每头独立列主序 [D_E, D_H1]
```

每个注意力头独立按二维列主序连续打包，不把头维度与行维度提前展平合并，以便单个 Warp 直接寻址各自负责的注意力头。

### 3. U 折叠的 LSTM 权重

将上一时刻隐状态 `h_prev` 与当前特征直接拼接为联合输入 `x`，从而把标准 LSTM 的递归权重矩阵（`U_i, U_c, U_o`）折叠进统一的输入权重矩阵 `Wico`：

```text
x    = [h_prev(16) | inner(8) | o_cat(32)]       (共 56 维)
Wico = [Wi(16×56)  | Wc(16×56) | Wo(16×56)]      (按行拼接为 48×56)
```

这样三门输入投影与递归投影就合并为单次 `[48, 56] @ [56]` 的矩阵乘向量运算。

### 4. 耦合输入/遗忘门

采用耦合遗忘门结构（`f = 1 - gate_i`），减少四分之一的门控参数与计算量：

```text
c_new = (1 - gate_i) · c_prev + gate_i · c_alt
```

与标准四门 LSTM 相比，反向传播的主要差异在于 `d_z_i` 同时汇聚了候选态与旧细胞态的差值项：

```text
d_z_i    = d_c_new · (c_alt - c_prev) · gate_i · (1 - gate_i)
d_z_c    = d_c_new · gate_i · (1 - c_alt * c_alt)
d_c_prev = d_c_new · (1 - gate_i)
```

### 5. 解耦的 h 切片

LSTM 隐状态共 16 维（`D_H = 16`），在查询与输出两侧采用功能解耦的非对称切片（中间 `h[8:12]` 为共享重叠区）：

- **查询投影输入**：取前 12 维 `h_prev[0:12]`（`D_H1 = 12`）生成注意力 Query；
- **动作输出层输入**：取后 8 维 `h_new[8:16]`（`D_H2 = 8`）映射为动作均值。

### 6. GQA 的头间协作

- **Warp 级分工**：4 个 Warp 一对一并行处理 4 个 Q 头。
- **KV 共享与梯度汇合**：每 2 个相邻 Q 头共享同一组 `K/V`；反向传播时，同组 Q 头先将各自的键值梯度累加至共享 `d_K/d_V`，再统一计算 `Wkv` 权重梯度。
- **块内同步**：在 `K/V` 投影写完共享内存、多头输出拼接进 LSTM，以及反向 `d_K/d_V` 汇总这三处设置 `__syncthreads()` 屏障。

### 7. 共享内存与搬运

- **独立工作区**：四个网络 Kernel 各自管理共享内存，跨 Kernel 数据经全局内存交接，单 Block 共享内存峰值控制在 24 KiB 以内（低于 32 KiB 设计上限）。
- **单份权重、双份缓存**：反向传播只加载单份权重，激活缓存采用固定双缓冲（一份计算当前步，一份预取前一步），在 Ring Buffer 回绕边界保持严格的时间逆序。
- **架构分级搬运**：`sm_80` 及以上架构启用 `cp.async` 异步搬运；旧架构（GTX 10 / RTX 20 系列）自动回退至寄存器中转的同步搬运路径。
- **对齐与静态容量**：各共享内存区段起始地址按 128 B 对齐；总容量仅由编译期维度、`SLOT_LENGTH` 与 `A2C_STEPS` 决定，不随动态周期 `T` 膨胀。
- **编译期与运行期参数划分**：网络维度、窗口长度、更新间隔及缓冲数作为 C++ 模板参数固化；学习率、衰减率等训练超参通过 Kernel 参数传入（探索噪声衰减系数也支持模板常量化）。

### 8. 多步 BPTT 与缓存跳写

```text
最近 A2C_STEPS 步 cache_a（Ring Buffer）
  最新步 (t = T-1) → 输出层反向 → LSTM 反向 → 注意力反向
                         ↓ d_h_prev / d_c_prev 传给前一步
  ...
  最旧步 (t = T-A2C_STEPS) → 到达窗口下界后截断
```

1. **截断反向传播（Truncated BPTT）**：窗口最新步的后继状态梯度 `d_h_next`、`d_c_next` 置零，在 `A2C_STEPS` 步内逆序回传，越过最旧步后直接截断。
2. **非候选窗口跳写 `cache_a`**：当步前向若不处于 Actor 候选更新窗口（见第 9 节），跳过全局 `cache_a` 写回以节省显存带宽，前向推理与 `h/c` 推进照常进行。

### 9. 滑动的 BPTT 窗口

针对生态模拟中的稀疏奖励，设计了**固定回溯窗口（`A2C_STEPS`）+ 动态更新周期（`T`）**的滑动窗口机制：

- **固定环形深度 `A2C_STEPS`**（编译期常量，默认 10）：激活缓存与 `r/V` 均为定长 Ring Buffer，新时间步覆盖最旧记录。
- **动态周期计数 `T`**：记录自上次 Critic 更新以来累计的环境步数（从 0 起计）。仅当 $T \ge \text{A2C\_STEPS}$ 且窗内存在非零奖励时才触发反向更新。

每次反向只消费最近 `A2C_STEPS` 步；若 $T > \text{A2C\_STEPS}$，更早的 $T - \text{A2C\_STEPS}$ 步已被环形缓冲区自然覆盖。这样既不训练残缺窗口，也不动态拉长 BPTT 深度。

**训练触发条件（逐 `net` 独立判定）**

| 判定条件 | Critic 更新 (`train_v`) | Actor 更新 |
|---|:---:|:---:|
| 1. 窗口已满：$T \ge \text{A2C\_STEPS}$ | ✓ | ✓ |
| 2. 窗内含非零奖励：$\Delta_r < \text{A2C\_STEPS}$ | ✓ | ✓ |
| 3. 到达延迟更新相位：$W \bmod L = L - 1$ | — | ✓ |

只有 `status == ACTIVE` 的 `net` 参与判定，同一列勾选的条件须**同时满足**（`Δ_r` 为距最近一次非零奖励的步数，正负奖励同等触发）。

- **延迟结算机制**：`W` 为阶段 1 已结算的 Critic 更新计数；`L` 为编译期常量 `ACTOR_LAG`（默认 2，要求 $L \ge 1$）。阶段 4–5 完成训练后不修改 `WINDOW`，等下一轮阶段 1 检测到上轮 `train_v` 为真时，再统一结算 `W += 1`、`T = 0`。

**窗口梯度平均**

记本周期累计步数为 $T$，对窗口内最近 `A2C_STEPS` 步的参数更新方向取算术平均：

$$
\mathbf{g} = \frac{1}{\text{A2C\_STEPS}} \sum_{t = T - \text{A2C\_STEPS}}^{T - 1} \mathbf{g}_t
$$

随后送入第 11 节的优化器。分母固定取 `A2C_STEPS` 而非动态的 `T`，保证不同触发周期下的有效学习率、动量尺度与裁剪阈值一致。

**六个边界与不变式约定**

1. **窗口内严格 On-Policy**：$L \ge 1$ 且每次 Critic 更新均重置 $T = 0$，因此参与 Actor 更新的最近 `A2C_STEPS` 步全部采集自上次 Actor 更新之后，动态延长的 $T$ 不破坏同策略假设。
2. **天然免清零**：显式初始化将槽位置为 `T = W = Δ_r = age = 0, status = ACTIVE`，当步仅前向。条件 $T \ge \text{A2C\_STEPS}$ 保证首次训练前 Critic 与 Actor 的环形区都已被当前生命周期的新数据完整覆写，初始化无需清零历史缓存。
3. **首窗零奖励抑制**：个体出生后若一直无非零奖励，$T$ 与 $\Delta_r$ 同步递增；当 $T$ 首次达到 `A2C_STEPS` 时必有 $\Delta_r = \text{A2C\_STEPS}$，条件 2 为假，阻止纯零奖励窗口触发无效训练。
4. **计数器饱和防回绕**：`T` 与 `Δ_r` 达到无符号上限后保持饱和，直到新非零奖励归零 `Δ_r` 或训练结算归零 `T`。
5. **Actor 缓存写入相位门控**：阶段 5 的 Actor 反向判据为 `train_v && (W % L == L - 1)`；阶段 7 的 Actor 前向已进入下一采集周期，采用前向窗口号 `W_fwd = W + (train_v ? 1 : 0)`，仅当 `W_fwd % L == L - 1` 时写入全局 `cache_a`。
6. **无饥饿强制更新**：个体长期未获非零奖励时，即使 `T` 饱和也继续等待，不绕过条件 2 强制更新。

> **死亡边界处理**：`CTRL` 将槽位标为 `DEAD`（`discard`）时，当步直接丢弃死亡奖励和未结算残窗，不执行任何前反向计算；该槽位后续收到 `initialize` 重新激活后，不会沿用上一生命周期的 `h/c`、动量或待训练窗口。

### 10. 参数梯度放在寄存器

全部参数梯度静态分片到 Block 内的 128 个线程。每个线程在整个 BPTT 窗口内用私有寄存器累加所负责的参数梯度，窗口结束时直接完成权重与动量更新：

| 网络 | 总参数量 | 单线程寄存器梯度分片（128 线程） |
|---|---:|---:|
| Actor | 3,426 | 约 27 个 `float` |
| Critic | 833 | 约 7 个 `float` |

这一设计省去了共享内存中的全量梯度区及其反复读写。上述估算仅含持久化梯度累加器（不含算子局部临时寄存器），实际寄存器压力与占用率（Occupancy）需以 `nvcc` 编译结果为准。

### 11. GAE、采样与参数更新

**① 广义优势估计（GAE）**

```text
TD 误差：      δ_t = r_t + γ · V(S_{t+1}) − V(S_t)
窗口最新步：    A_t = δ_t
窗口其余各步：  A_t = δ_t + (γλ) · A_{t+1}      （按时间步逆序递推）
```

Actor 与 Critic 反向都将 $A_t$ 视为固定训练信号（不对 GAE 递推求导）；窗口最新步的引导价值 $V(S_{t+1})$ 由阶段 2（更新前的 Critic）提供。

**② 高斯动作采样**

| 项目 | 设计选择 |
|---|---|
| 执行时机 | 阶段 7（Actor 前向）Block 末尾按 Slot 集中采样，写回 `OUTPUT` 并向候选 `net` 的全局 `cache_a` 补写 `score` |
| 策略均值 | `mu = act = tanh(z_f)`，每个分量的数学值域为 `(-1, 1)` |
| 探索标准差 | `sigma = max(sigma_min, sigma0 * decay^age)`（随网络年龄指数衰减的确定性函数，不参与梯度学习，其中 `sigma_min > 0`、`0 < decay ≤ 1`） |
| 随机数生成 | 无状态 Philox 生成器（种子与进程级单调计数器定位规则见[内存初始化](#内存初始化)随机表） |
| 动作截断 | 以标准正态噪声采样 `a_raw = mu + sigma * epsilon`；执行动作为逐分量截断的 `clip(a_raw, -1, 1)`，值域为 `[-1, 1]` |
| 对数似然导数缓存 | 缓存基于**未截断样本**的对数策略对均值的导数 `score = (a_raw - mu) / sigma² = epsilon / sigma` |

> 注：由于标准差 `sigma` 不受网络参数控制，高斯分布的微分熵对均值 `mu` 的偏导恒为零，因此 `d_act` 无需额外添加熵正则项。

**③ 反向传播入口与解耦权重衰减 SGD**

```text
反向入口（目标上升方向 / 负损失梯度）：
  Actor:   d_act   = A * score
  Critic:  d_value = A

窗口结束后对 Actor (a) 与 Critic (v) 分别执行参数更新：
  grad_a/v    ← 窗口累加梯度除以 A2C_STEPS → 可选全局范数裁剪（默认关闭）
  sgd_a/v_new = beta * sgd_a/v_old + grad_a/v
  w_a/v_new   = w_a/v_old * (1 - lr * weight_decay) + lr * sgd_a/v_new
```

- **正号更新约定**：Critic 将 $V(S_t) + A_t$ 视为固定回归目标，最小化半平方误差 $\frac{1}{2}(V(S_t) - \text{target})^2$ 的负梯度恰好为 $+A_t$；Actor 策略梯度的上升方向同样为 $+A_t \nabla_\mu \ln \pi = A_t \cdot \text{score}$。整个反向链路因此直接传递**目标上升方向**，最终以 `+ lr * sgd_new` 更新权重（Actor 与 Critic 可配置独立学习率）。
- **解耦权重衰减（Decoupled Weight Decay）**：衰减项 `1 - lr * weight_decay` 直接作用于全部参数（含偏置），不混入动量 `sgd`，且仅在触发训练的窗口末尾执行一次。

### 12. 分层组织函数

设备端可复用逻辑全部封装为内联 `__device__` 函数，按职责分为四层：

| 层次 | 职责范围 |
|---|---|
| 基础计算层 | 六类列主序乘法、激活函数、Warp/Block 归约与分级数据搬运 |
| 网络模块层 | GQA 注意力、耦合门 LSTM、Critic 各层的前向与反向算子 |
| 训练功能层 | GAE 递推、BPTT 循环控制、Philox 采样、梯度平均/裁剪、SGD 更新 |
| Kernel 调度层 | 窗口判定、GAE 及四个网络前反向共 6 个顶层 Kernel 的 Slot/Net 循环编排 |

分层仅用于代码模块化，不引入额外 Kernel 启动开销；相邻逐元素算子可在同一计算阶段内就地融合。

### 13. 复用外部观测的最后一维作为实体掩码

每步仍传入固定 `OBS_N` 个实体槽（默认 16）。槽 `j` 的最后一维 `observe[j * OBS_DIM + OBS_DIM - 1]` 为零表示整槽无效，非零（含负值）表示有效；有效槽的最后一维以原值参与投影，不转为布尔标志。该约定不增加输入字段、传输字节或反向缓存。由于所有槽均参与稠密投影，空槽也必须填入不会导致溢出的有限数（推荐整行填零），掩码不负责清洗 NaN 或无穷值。

- **Actor**：无效槽的注意力 logit 置为 `-1e9f`，概率置零，仅有效槽参与 Softmax 归约。全无效时，各头概率 `P` 与加权值 `V·P` 均为零（而非均匀分布）。反向直接复用缓存的 `P`，无需重读掩码。
- **Critic**：第一层投影加偏置后，无效槽的池化输入视为 `-1e9f`，仅从有效槽取通道最大值。全无效时池化输出 `-1e9f`、Sigmoid 输出零，同时记录 `j_max = OBS_N`，该步不向第一层权重与偏置回传梯度。

两条规则只屏蔽外部观测，全无效并不意味着动作或价值必须为零。

### 14. A2C\_STEPS 窗口长度选型（10 → 32 权衡）

在 `ecoSim` 的在线 A2C + Stateful TBPTT 架构中，前向 LSTM 隐状态 $(h_t, c_t)$ 跨窗口连续传递，而 GAE 与反向传播按固定窗口 `A2C_STEPS` 截断。调大窗口（如从默认 `10` 扩至 `32`）的核心依据在于区分三个独立的时间视野，避免将“短窗口”误解为“低折扣因子 $\gamma$”：

```mermaid
flowchart LR
    subgraph H1["① 价值评估视野（Critic 自举，跨窗口连续）"]
        direction LR
        V0["t"] --> V1["..."] --> V2["t + A2C_STEPS - 1"] --> V3["V(S_{t+A2C_STEPS}) 自举"] -.->|"γ ∈ [0.95, 0.99] 跨窗传递"| V4["远期未来回报"]
    end

    subgraph H2["② 有限 GAE 视野（窗内递推，窗尾退化）"]
        direction LR
        G0["窗首 t<br/>覆盖完整 A2C_STEPS 步"] --> G1["..."] --> G2["窗尾 t + A2C_STEPS - 1<br/>退化为 1 步 TD(0)，强依赖 V 自举精度"]
    end

    subgraph H3["③ 梯度回传视野（TBPTT，左边界硬截断）"]
        direction RL
        B2["窗尾 t + A2C_STEPS - 1<br/>深度 A2C_STEPS<br/>(平均深度 = (A2C_STEPS+1)/2)"] -->|"逆序回传"| B1["窗首 t<br/>深度 1"] x--x B0["窗外 t - 1<br/>✕ 梯度截断"]
    end

    classDef cont fill:#EAF3FF,stroke:#4A90E2,color:#1F3A5F;
    classDef warn fill:#FFF3E6,stroke:#F5A623,color:#6E4A00;
    classDef cut  fill:#FDECEC,stroke:#E74C3C,color:#7A1E16;

    class V0,V1,V2,V3,V4 cont;
    class G0,G1,G2 warn;
    class B0,B1,B2 cut;
```

- **三视野拆解**：
  1. **价值评估视野不被截断**：只要窗尾对非死亡状态正常自举（$\delta = r + \gamma V(S_{\text{next}}) - V(S)$），远期回报仍由 $\gamma$ 经 Bellman 递推跨窗传递。
  2. **GAE 存在窗尾退化**：越靠近窗尾可用轨迹越短，末步退化为 1 步 TD(0)，高度依赖 Critic 估值精度。
  3. **只有 TBPTT 梯度被硬截断**：窗内各步反传深度线性递减，平均有效深度为 $(\text{A2C\_STEPS} + 1) / 2$，直接限制 LSTM 能学会的跨步记忆长度。
- **为何评估 `A2C_STEPS = 32`**：
  - **算法收益**：平均 TBPTT 深度从 `5.5` 步增至 `16.5` 步，足以覆盖惯性转向与短距追逃链；32 步轨迹平均显著降低策略梯度方差，并将易受 1 步 TD 偏差影响的窗尾占比压低至不足 15%，缓解无记忆 FCN Critic 的边界估值误差。
  - **硬件表现**：独立权重架构受显存带宽限制。更新频率降为 $1/3.2$ 后，优化器读写与 Kernel 启动开销被摊薄，大批量下总步进吞吐不降反升（见[性能实测](#数值验证与性能实测a2c-窗口长度消融2026-12-01)）。
- **后续演进**：若后续将默认窗口上调至 32，可配合**上调学习率**以补偿单生命周期更新次数减少；若复杂地形导致跨窗价值估计抖动，可将截断梯度后的隐状态 `detach(h_t)` 拼入 Critic 输入端，让 Critic 获得历史记忆而不干扰 LSTM 表征。

## 潜在优化点记录

| 优化方向 | 预期收益 | 主要取舍 |
|---|---|---|
| 激活检查点（少存激活、反向重算） | 缩小全局 `cache_a/cache_v` 显存占用与带宽消耗 | 增加反向算力开销，需严格保证重算数值一致性 |
| 跨 `net` 权重双缓冲预取 | 隐藏 Slot 内串行切换下一个 `net` 时的权重读取延迟 | 需额外增加一份权重的共享内存开销（Actor 约需多占 13.4 KiB） |

当前基线保留“完整激活缓存、观测不去重、单份权重暂存”的简洁实现，上述优化留待后续基准测试定位瓶颈后按需引入。

## 已知限制

**遗传范围不含探索超参。** 新生个体只继承和变异 Actor/Critic 的权重与偏置。动作噪声参数（`sigma0`、`sigma_min`、`decay`）由句柄统一配置，不参与学习或遗传。同一句柄内同龄个体共用相同的探索标准差，策略权重只能调整动作均值，无法让某条谱系独立演化出不同的噪声衰减曲线。

1. **设计基线声明**：本文档描述 v3 架构规范，实际性能以对应版本代码与实测结果为准。
2. **单 Block 逐 Net 串行**：默认由整个 Block（128 线程）协作计算单个 `net` 并在 Slot 内串行遍历，暂不跨 `net` 拼批执行联合 GEMM。
3. **固定 Warp 与头数绑定**：注意力并行度按 4 Warps 对应 4 个 Q 头定制；修改头数或核心维度时，需同步调整线程分工与共享内存预算。
4. **旧架构同步搬运**：`sm_80` 以下显卡缺少硬件 `cp.async`，回退为同步拷贝后无法重叠全局内存读取与计算。
5. **稀疏奖励下的早期样本丢弃**：当 $T > \text{A2C\_STEPS}$ 时，周期内较早的 $T - \text{A2C\_STEPS}$ 步会被环形区覆盖丢弃；奖励越稀疏，更新频率（正比于 $1/T$）与样本利用率越低。这是换取固定显存和仅在有效奖励窗更新的工程折中。
6. **无饥饿兜底更新**：长期未获非零奖励的个体不会触发更新，早期探索能力依赖初始权重分布和年龄衰减噪声 `sigma`。
7. **长寿命个体的 32 位计数回绕**：`age` 记录单个存活个体推进的环境步数，连续推进 $2^{32} = 4,294,967,296$ 步后自然回绕（下表按**同一 net 的步/s**推算，不能代入全种群总步速）：

   | 单个体步速 | 首次 `age` 回绕所需的连续存活时间 |
   |---:|---:|
   | 60 步/s | 约 2.27 年 |
   | 1,000 步/s | 约 49.7 天 |
   | 10,000 步/s | 约 4.97 天 |

   高速离屏仿真下若单个体连续存活数天，可能触及回绕。回绕不会导致数组越界，但会令探索噪声 `sigma` 重回初始幅度；同时跨界取模可能引发同一体内部的时间步错位（例如 `A2C_STEPS=32` 时，32 行激活环可整除 $2^{32}$ 平滑跨界，而 33 行价值环不能）。此外，若 `ACTOR_LAG` 不整除 $2^{32}$，窗口计数 `W` 回绕也会偏移 Actor 更新相位。`T` 与 `Δ_r` 已采用饱和递增，`age` 与 `W` 保留自然回绕。
8. **激活缓存显存随窗口深度线性增长**：单步 `cache_a`（3,552 B）与 `cache_v`（800 B）合计约 4.25 KiB/net；默认 `A2C_STEPS=10` 时仅激活缓存就占约 42.5 KiB/net（不含权重、动量与 `r/V/A`）。
9. **采用简化版 GQA 替代门控注意力**：为控制手写 CUDA 反向传播复杂度与寄存器压力，v3 采用标准 GQA 加输出偏置与 Sigmoid 激活，暂未实现 `@ecoSim.md` 背景中提及的独立门控调制分支（Gated Attention）。

## 数值验证与性能实测：A2C 窗口长度消融（2026-12-01）

在 RTX 2060、16,384 个网络并发场景下，将 `A2C_STEPS` 从 10 增至 32 时，完整周期耗时从 **4.52 增至 13.29 µs/网**，但总环境步吞吐从 **221.2 万增至 240.8 万网步/s**（1 网步 = 1 个网络推进 1 个环境步）。评估仿真速度应看网步/s，评估更新频率则看整批周期/s。

### 集成测试：默认网络维度与 NumPy 对照

在 Release 配置下运行 `cmake --build build --config Release --target checkAttnLstmGolden`，重新生成含无效观测的 golden 并通过全部 Host 接口测试。[集成测试](../test/test-attnlstm/src/attnlstm_integration_test.cu)逐步校验策略均值 `μ`、价值 `V`、递归状态 `h/c` 及窗口内全部 4,259 个参数的平均梯度，容差为 `绝对误差 ≤ 2e-8 + 1e-5 × |参考值|`：

| `A2C_STEPS` | `ACTOR_LAG` | 前向通过数 | 平均梯度通过数 | 最大绝对误差：前向 / 平均梯度 |
|---:|---:|---:|---:|---:|
| 1 | 2 | 35/35 | 4,259/4,259 | 8.94e-8 / 2.98e-8 |
| 3 | 2 | 105/105 | 4,259/4,259 | 8.94e-8 / 4.47e-8 |
| 10 | 1 | 350/350 | 4,259/4,259 | 8.94e-8 / 3.35e-8 |

> 注：上表验证默认网络维度与权重布局；10 步用例显式设 `ACTOR_LAG=1` 以覆盖 Actor 更新。后文的 16/24/32 步仅作性能消融，未单独生成 golden 校验。

### 性能测试口径

- **环境与基线**：基于 [CUDA benchmark](../test/test-attnlstm/src/attnlstm_bench.cu)，Windows x64、MSVC、CUDA 13.1、Release、NVIDIA GeForce RTX 2060（30 SM）。网络维度与 `BLOCK_DIM=128`、`SLOT_LENGTH=32` 保持默认；为使每窗均更新 Actor 且最大批次装入单缓冲，benchmark 设 `ACTOR_LAG=1`、`SLOT_PER_BUF=512`，基线为 `A2C_STEPS=10`，每组仅改变 `A2C_STEPS` 并保持编译期断言启用。
- **采样方式**：输入与控制预先上传，全部网络激活且奖励非零，计时不含初始化、Host 租约与 H2D/D2H。扫描 `1` 至 `16,384` 共 15 个二次幂批量，预热 20 次、每段计时 100 次，各深度单轮运行（无误差条）。
- **指标定义**：
  - `Fwd` / `Bwd`：独立 1 步配置的单项耗时。
  - `Win`：完整周期内 `A2C_STEPS` 次前向与 1 次深度为 `A2C_STEPS` 的反向各自打点后求和。
  - `完整周期（Workload）`：端到端计时整个周期（含窗口推进、Critic bootstrap 与 GAE）。因与 `Win` 分轮测量，个别点 `Win` 略高于 `Workload` 属正常波动。
  - **吞吐换算**：若完整周期归一化耗时为 $t_{\text{cycle}}$ µs/网，则总网步/s $\approx 10^6 \times \text{A2C\_STEPS} / t_{\text{cycle}}$（bootstrap 不计为环境步）。默认维度下每网步有效载荷固定为 556 B，折算带宽与网步/s 成严格正比。

### 模型 MAC：窗口变长，不改变单步模型

按[配置中的 MAC 公式](../agent/include/attnlstm/net_config.cuh)，每网单步前向为 **10,912 MAC**（Actor 8,208 + Critic 2,704），单步反向为 **13,824 MAC**（Actor 12,384 + Critic 稀疏池化 1,440；稠密对照为 15,744 MAC）。因此 `Win` 合计 `24,736 × A2C_STEPS`（稀疏）/ `26,656 × A2C_STEPS`（稠密），完整周期再加 1 次 Critic bootstrap（2,704 MAC）；每步激活缓存（`cache_a + cache_v`）固定为 4,352 B：

| `A2C_STEPS` | Win MAC/网：稀疏 / 稠密 | 完整周期 MAC/网：稀疏 / 稠密 | 两份激活缓存合计（KiB/网） |
|---:|---:|---:|---:|
| 10 | 247,360 / 266,560 | 250,064 / 269,264 | 42.5 |
| 16 | 395,776 / 426,496 | 398,480 / 429,200 | 68 |
| 24 | 593,664 / 639,744 | 596,368 / 642,448 | 102 |
| 32 | 791,552 / 852,992 | 794,256 / 855,696 | 136 |

### 实测：基线与四组窗口

#### 1. 默认基线完整基准（`A2C_STEPS = 10`）

在开展窗口长度消融前，先以默认 `A2C_STEPS = 10` 测得全批量分项基线，明确单步前反向开销与 SM 饱和区间：

- **硬件与占用率**：RTX 2060 共 30 SM，每 SM 上限 16 blocks / 32 warps，每 block 共享内存 48 KB。Actor/Critic 共享内存为前向 18.2 / 6.0 KB、反向 22.5 / 5.2 KB（`A2C_STEPS=1`）与 23.6 / 6.4 KB（`A2C_STEPS=10`）。受 Actor 前向 18.2 KB 限制，每 SM 驻留 3 blocks，全卡并行上限为 90 blocks（硬件上限 480）。
- **分项与批量扩展**：32 网以内仅占单个 Slot（1 个 Block），单网耗时受固定启动延迟主导；从 64 网起多 SM 铺开，单网延迟近线性下降；至 16,384 网时，隔离 `Fwd` 收敛至 **0.21 µs/网**，单步 `Bwd` 为 **0.78 µs/网**，完整周期 `Workload` 为 **4.70 µs/网**（有效载荷折算带宽 1,182.9 MB/s）。

| 网络数 | Fwd（µs/网） | Bwd（µs/网） | Win（µs/网） | Workload（µs/网） | 吞吐（周期/s） | 有效载荷带宽（MB/s） |
|---:|---:|---:|---:|---:|---:|---:|
| 1 | 56.81 | 88.50 | 515.69 | 1081.09 | 925.0 | 5.1 |
| 2 | 41.08 | 34.40 | 343.50 | 399.15 | 1252.7 | 13.9 |
| 4 | 14.76 | 30.35 | 236.63 | 269.01 | 929.3 | 20.7 |
| 8 | 12.48 | 25.29 | 219.38 | 251.38 | 497.3 | 22.1 |
| 16 | 10.42 | 23.29 | 220.77 | 247.08 | 253.0 | 22.5 |
| 32 | 12.05 | 24.09 | 227.54 | 232.44 | 134.4 | 23.9 |
| 64 | 4.91 | 14.08 | 115.77 | 121.71 | 128.4 | 45.7 |
| 128 | 2.75 | 9.00 | 62.42 | 66.81 | 116.9 | 83.2 |
| 256 | 1.49 | 4.47 | 32.82 | 35.27 | 110.8 | 157.6 |
| 512 | 0.87 | 2.46 | 16.34 | 18.24 | 107.1 | 304.9 |
| 1,024 | 0.43 | 1.33 | 9.14 | 9.79 | 99.7 | 567.9 |
| 2,048 | 0.30 | 1.24 | 6.76 | 7.01 | 69.7 | 793.4 |
| 4,096 | 0.25 | 1.02 | 5.52 | 5.62 | 43.4 | 988.6 |
| 8,192 | 0.22 | 0.87 | 4.87 | 4.98 | 24.5 | 1116.7 |
| 16,384 | 0.21 | 0.78 | 4.60 | 4.70 | 13.0 | 1182.9 |

#### 2. 四组窗口消融对比（`A2C_STEPS = 10 / 16 / 24 / 32`）

在以上基线配置下，仅调整 `A2C_STEPS` 进行同批次消融对比（独立成组计时，16,384 网基线隔离 `Fwd` 为 **0.21 µs/网**、单步 `Bwd` 为 **0.76 µs/网**，`Workload` 与上表差值属正常轮间波动）。最大批次（16,384 网）的完整周期对比如下：

| `A2C_STEPS` | Win（µs/网） | 完整周期（µs/网） | 整批周期/s | 百万网步/s |
|---:|---:|---:|---:|---:|
| 10 | 4.54 | 4.52 | 13.5 | 2.212 |
| 16 | 7.02 | 7.50 | 8.1 | 2.133 |
| 24 | 9.94 | 10.05 | 6.1 | 2.388 |
| 32 | 13.14 | 13.29 | 4.6 | 2.408 |

全批量扩展趋势（完整周期口径，单位：千网步/s）：

```mermaid
xychart-beta
    title "完整周期吞吐量随网络批量的扩展趋势（千网步/s）"
    x-axis "网络数" ["1", "2", "4", "8", "16", "32", "64", "128", "256", "512", "1K", "2K", "4K", "8K", "16K"]
    y-axis "千网步/s" 0 --> 2500
    line [9.61, 27.27, 36.65, 42.81, 44.27, 47.08, 86.11, 159.62, 301.75, 581.06, 1071.81, 1453.49, 1834.86, 2092.05, 2212.39]
    line [10.10, 21.28, 35.23, 36.07, 40.60, 40.62, 79.17, 146.80, 260.71, 564.57, 964.44, 1424.76, 1684.21, 1997.50, 2133.33]
    line [12.90, 23.90, 33.84, 37.81, 40.62, 38.81, 90.07, 165.11, 316.04, 621.28, 1115.76, 1603.21, 1978.57, 2205.88, 2388.06]
    line [13.29, 24.31, 37.92, 42.40, 45.96, 46.03, 90.67, 169.22, 321.80, 630.54, 1169.59, 1394.94, 1824.40, 2236.20, 2407.83]
```

> 图注：四条折线由先至后依次对应 `A2C_STEPS = 10（基线）、16、24、32`。精确数值见下表：

| 网络数 | `A2C_STEPS=10`（基线） | `A2C_STEPS=16` | `A2C_STEPS=24` | `A2C_STEPS=32` |
|---:|---:|---:|---:|---:|
| 1 | 9.61 | 10.10 | 12.90 | 13.29 |
| 2 | 27.27 | 21.28 | 23.90 | 24.31 |
| 4 | 36.65 | 35.23 | 33.84 | 37.92 |
| 8 | 42.81 | 36.07 | 37.81 | 42.40 |
| 16 | 44.27 | 40.60 | 40.62 | 45.96 |
| 32 | 47.08 | 40.62 | 38.81 | 46.03 |
| 64 | 86.11 | 79.17 | 90.07 | 90.67 |
| 128 | 159.62 | 146.80 | 165.11 | 169.22 |
| 256 | 301.75 | 260.71 | 316.04 | 321.80 |
| 512 | 581.06 | 564.57 | 621.28 | 630.54 |
| 1,024 | 1,071.81 | 964.44 | 1,115.76 | 1,169.59 |
| 2,048 | 1,453.49 | 1,424.76 | 1,603.21 | 1,394.94 |
| 4,096 | 1,834.86 | 1,684.21 | 1,978.57 | 1,824.40 |
| 8,192 | 2,092.05 | 1,997.50 | 2,205.88 | 2,236.20 |
| 16,384 | 2,212.39 | 2,133.33 | 2,388.06 | 2,407.83 |

### 结论与复测

1. **吞吐与更新频率的权衡**：在 16,384 网下，`A2C_STEPS=32` 比 `10` 的网步吞吐高约 8.8%，但整批更新频率从 13.5 降至 4.6 周期/s，激活缓存增至 3.2 倍。对更新延迟或显存敏感时，`A2C_STEPS=10` 仍是合理基线。
2. **无跨批量绝对最优值**：最大批次下 `A2C_STEPS=32` 仅领先 `24` 约 0.83%，而在 2,048 与 4,096 网下 `24` 反而更快。单轮计时不足以区分微小优势与波动；若据此调整默认值，应在目标批量上交替重复计时，并结合实际策略收敛效果综合评估。
3. **复测方法**：仅修改 benchmark 的 `A2C_STEPS` 常量，针对各取值重新构建 Release 版 `testAttnLstmBench` 并运行，通过输出中 `Measurement` 下的 `A2C cycle` 确认实际深度；测试完成后恢复 `A2C_STEPS=10` 并重新构建。
