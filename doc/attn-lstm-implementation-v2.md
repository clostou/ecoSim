# AttnLSTM CUDA 实现

## 概述

AttnLSTM 是 ecoSim 强化学习智能体的"大脑"网络，采用单 block = 单网络、grid = 网络数的执行模型，在 CUDA 上手工实现前向 / 反向。网络结构为 **Actor（GQA 注意力 + LSTM）+ FCN Critic**。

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
            KV["K/V 投影<br/>Wkv [(2+2)×8×8)]"]
            K["K [2×8×16]"]
            V["V [2×8×16]"]
            QP["Q 投影<br/>Wq [4×8×12]"]
            Q["Q [4×8]"]
            SDPA["SDPA 每头 ×4<br/>S = Q · Kᵀ / √D_E<br/>P = softmax(S)<br/>O = P · V"]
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
            WF["Wf [2×8] + bf [2]<br/>σ"]
            ACT["act [2]"]
        end
    end

    subgraph CRITIC["Critic: FCN (4层)"]
        L1["L1: Wc1[16×8]+bc1[16]<br/>max_pool(OBS_N=16)<br/>σ"]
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
    class LG1 inputVar;
    class LG2 midVar;
    class LG3 op;
    class LG4 opVar;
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

> 1. 除去 K、V、Q 投影矩阵的头维度，各层权重均为列优先储存（列主序）；
> 2. Actor 参数小计 3426，Critic 参数小计 833，且每个权重都有同形状的 `grad_*` 字段；
> 3. `AttnLstmWeights` 结构权重 4259 + 梯度 4259 = 8518 floats，`alignas(16)` 填充至 8520 floats = **33.3 KB**。

### 激活函数与数学运算

本小节给出单步前向 / 反向的完整运算拆解。数学依据为 `python/agent_numpy.py`（激活函数、耦合门、softmax 雅可比），布局依据为`net_config.cuh` 与 `python/tools/generate_golden_attnlstm.py`。

> **算子与符号约定**：
>
> 1. `@` 为矩阵乘，`⊗` 为向量外积（`u ⊗ v = u @ vᵀ`），`⊙` 为逐元素乘，`‖` 为向量拼接，`⟨u, v⟩` 为向量内积；
> 2. 记激活输出 `a = σ(z)`，则导数 `σ'(z) = σ(z) ⊙ (1 − σ(z)) = a ⊙ (1 − a)`；记 `a = tanh(z)`，则导数 `tanh'(z) = 1 − tanh(z) ⊙ tanh(z) = 1 − a ⊙ a`；
> 3. 键值头下标 `0 ≤ g < H_KV`，查询头下标 `0 ≤ h < H_Q`，查询头 `h` 对应的键值头下标为整数除法 `g = h // Q_N`（其中 `Q_N = H_Q / H_KV = 2`）。

#### Actor 前向

流程：键／值投影 → 查询投影 → 缩放点积注意力（得分 → 归一化 → 加权求和）→ 拼接并加偏置与激活 → 输入拼接 → 三门预激活与激活 → 耦合门单元 → 细胞态双曲正切与门控 → 输出解耦切片 → 动作输出层

| **编号** | **运算**                                   | **公式**                                                     | **MAC**  |
| -------- | ------------------------------------------ | ------------------------------------------------------------ | -------- |
| **AF1**  | 键投影（按 KV 头矩阵乘）                   | `K[g] = Wkv[g] @ observe`                                    | 2048     |
| **AF2**  | 值投影（按 KV 头矩阵乘）                   | `V[g] = Wkv[H_KV + g] @ observe`                             | 2048     |
| **AF3**  | 查询投影（按 Q 头矩阵乘）                  | `Q[h] = Wq[h] @ h_prev[0:D_H1]`                              | 384      |
| **AF4**  | 查询‐键点积并缩放（矩阵乘 + 标量除）       | `S_raw[h] = K[g]ᵀ @ Q[h]`（其中 `g = h // Q_N`）             | 512      |
|          |                                            | `S[h] = S_raw[h] / √D_E`                                     |          |
| **AF5**  | 注意力权重归一化（指数 + 求和 + 除法）     | `P[h] = exp(S[h] − max(S[h])) / Σⱼ exp(S[h, j] − max(S[h]))` | —        |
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
| **AF17** | 动作输出层（矩阵乘 + 逐元素加 + Sigmoid）  | `z_f = Wf @ lstm_o + bf`                                     | 16       |
|          |                                            | `act = σ(z_f)`                                               |          |
|          | **合计**                                   |                                                              | **8208** |

#### Critic 前向

流程：观测编码层（矩阵乘 → 激活 → 最大池化）→ 拼接内部状态 → 隐藏层第二层 → 隐藏层第三层 → 价值输出层

| **编号** | **运算**                                    | **公式**                                 | **MAC**  |
| -------- | ------------------------------------------- | ---------------------------------------- | -------- |
| **CF1**  | 观测编码层（矩阵乘 + 按列加偏置）           | `z_c1[:, j] = Wc1 @ observe[:, j] + bc1` | 2048     |
| **CF2**  | 观测编码激活（Sigmoid）                     | `a_c1 = σ(z_c1)`                         | —        |
| **CF3**  | 实体维最大池化（取最大值并记录下标）        | `c_h1[r] = maxⱼ a_c1[r, j]`              | —        |
|          |                                             | `j_max[r] = argmaxⱼ a_c1[r, j]`          |          |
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
| **AR1**  | 输出层激活反向（逐元素乘）                    | `d_z_f = d_act ⊙ σ'(z_f)`                                    | —         |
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

> **BPTT 状态传递**：`d_h_prev` 由 `AR9`（LSTM 分支赋初值）与 `AR20`（各查询头投影梯度累加）共同合成，`d_c_prev` 由 `AR5` 给出；二者作为 `t−1` 步的 `d_h_next` / `d_c_next` 进入下一轮迭代。窗口**最新步** `d_h_next = d_c_next = 0`。

#### Critic 反向

流程：价值层反向 → 隐藏层第三层 → 隐藏层第二层 → 隐藏输入拆分 → 观测编码层（最大池化反向 → 激活反向 → 权重与偏置梯度）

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
| **CR9**  | 最大池化反向（清零 + 按极值下标散入）    | `d_a_c1 = 0`                      | —        |
|          |                                          | `d_a_c1[r, j_max[r]] = d_c_h1[r]` |          |
| **CR10** | 观测编码激活反向（逐元素乘）             | `d_z_c1 = d_a_c1 ⊙ σ'(z_c1)`      | —        |
| **CR11** | 观测编码权重梯度（矩阵乘累加）           | `grad_Wc1 += d_z_c1 @ observeᵀ`   | 2048     |
| **CR12** | 观测编码偏置梯度（沿实体维求和累加）     | `grad_bc1[r] += Σⱼ d_z_c1[r, j]`  | —        |
|          | **合计**                                 |                                   | **3360** |

#### 计算量汇总

> 口径：`MAC` = 一次乘加，统计全部矩阵乘、向量内积与向量外积（含权重梯度外积及注意力键值梯度外积 `d_V`、`d_K`）；逐元素激活函数、偏置加、最大池化、指数归一化与切片拷贝不计入。

| **阶段**                                                 | **MAC**       | **占单步** | **反向/前向** |
| -------------------------------------------------------- | ------------- | ---------- | ------------- |
| Actor 前向（AF1-AF17）                                   | 8,208         | 30.8 %     | —             |
| Critic 前向（CF1-CF7）                                   | 2,704         | 10.1 %     | —             |
| **前向单步**                                             | **10,912**    | **40.9 %** | **—**         |
| Actor 反向（AR1-AR20）                                   | 12,384        | 46.5 %     | 1.51×         |
| Critic 反向（CR1-CR12）                                  | 3,360         | 12.6 %     | 1.24×         |
| **反向单步**                                             | **15,744**    | **59.1 %** | **1.44×**     |
| **单步合计**                                             | **26,656**    | 100 %      | —             |
| **A2C 周期**（10 前向 + 0.5 Actor 反向 + 1 Critic 反向） | **≤ 118,672** | **—**      | **—**         |

- **AR18（`Wkv` 权重梯度，4096 MAC）单点最大**，占 Actor 反向 33.1%、单步 15.4%。
- **注意力段前向（AF1-AF6）合计 5504 MAC**，占单步前向 50.4%（其中涉及实体维 `OBS_N=16` 的 `AF1/AF2/AF4/AF6` 占 5120 MAC），为前向主瓶颈。
- **前后向对称性**：除首层观测投影（`AF1+AF2` 4096 MAC、`CF1` 2048 MAC，因无需对输入 `observe` 求导故反向/前向为 1×）外，其余所有线性与双线性算子（`Q` 投影、`Q·Kᵀ`、`P·V`、LSTM 三门、动作输出层、Critic 后三层）反向与前向计算量均严格为 **2×**；注意力段整体反向/前向为 `6976 / 5504 ≈ 1.27×`（`6976 = 2×5504 − 4096 + 64`，多出的 64 MAC 来自 `AR15` Softmax 雅可比内积）。

#### GEMM 约定（过时内容）

本网络的矩阵与向量运算统一归纳为三类基本模式（其中 `m ∈ [0, M)`，`n ∈ [0, N)`，`k ∈ [0, K)`）：

1. **前向与矩阵乘（`D[m, n] = Σₖ A[m, k] \* B[k, n] + C[m]`）**：`A` 为列优先存储的权重矩阵 `W[k*M + m]`（或转置后的行优先矩阵），`B` 与 `D` 为行优先存储的激活矩阵（当 `N = 1` 时退化为向量乘 GEMV）；
2. **反向输入梯度（`d_x[k] = Σₘ W[m, k] \* d_z[m]`）**：对列优先权重矩阵 `W` 的转置做矩阵‐向量乘；
3. **秩 1 外积累加（`D[m, k] += u[m] \* v[k]`）**：用于权重梯度累加（列优先存储）及注意力键值梯度 `d_V`、`d_K` 累加（行优先存储）。

结合 `BLOCK_DIM = 128`（`4 warps × 32 lanes`）的线程配置与单网络小矩阵特性（`M, N, K ≤ 56`），对按 Warp 分组的最小计算单元 `thread` 做以下四条编排约定：

1. **单线程沿归约维串行累加（Output-Stationary）**

   单 `thread` 在私有寄存器中沿归约维 `k`（或转置乘中的 `m`）串行乘加，独立计算出 `D` 中的一个（或固定步长循环下的若干个）输出元素，避免跨线程累加与共享内存归约开销。仅在注意力 `AF5`（Softmax 极值与求和）和 `AR15`（长度为 `OBS_N = 16` 的向量内积）中，由同 Warp 内前 16 个 `lane` 通过 4 步蝴蝶洗牌指令 `__shfl_xor_sync`（偏移 `8, 4, 2, 1`）完成寄存器内归约。

2. **同 Warp 线程沿内存连续维铺开（合并访存与广播）**

   - **向量乘（`N = 1`，如 `AF10`、`CF5`、`CF6`）**：令线程号直接映射行下标 `m = tid`（`tid < M`）。在每步 `k` 迭代中，同 Warp 线程合并读取列优先权重中连续的 `W[k*M + m]`，并广播读取同一个输入标量 `x[k]`。
   - **行优先矩阵乘（`N = OBS_N = 16`，如 `AF1/AF2`、`CF1`）**：因行宽 `16` 恰好为半个 Warp，令 `n = lane % 16` 对齐实体连续维，`m` 按半 Warp（`lane / 16`）递增。每步 `k` 迭代中，半 Warp 内 16 个线程广播读取同一个权重元素 `W[m, k]`，并合并读写连续 16 个 `observe[k, n]` 与 `D[m, n]`。
   - **列优先矩阵乘与外积（如 `AR18`、`CR11` 及各层 `grad_W`）**：令线性线程索引的低位对齐列优先连续维 `m = idx % M`、高位对齐列维 `k = idx / M`，使相邻 `lane` 读写连续的列主序地址 `k*M + m`。

3. **多头注意力按 Warp 绑定并行（`1 Warp = 1 Head`）**

   注意力层的 4 路并行度（`2*H_KV = 4` 个键值投影头、`H_Q = 4` 个查询头）与 Block 内的 `4 Warps` 一一对应：令 `warp_id = tid / 32`（`0..3`）直接作为头下标 `h`（或键值投影下标 `b`），4 个 Warp 同步且独立地完成各自头的投影（`AF1–AF3`）、打分（`AF4`）、归一化（`AF5`）、加权（`AF6`）及反向梯度（`AR14–AR20`），头间无同步开销。

4. **超 128 元素算子的整块步长循环（Block-Stride Loop）**

   当输出矩阵元素总数 `M * N > 128`（如 `CF1` 的 `256` 元素、`grad_Wc2` 的 `384` 元素、`grad_Wico` 的 `2688` 元素）时，128 个线程以 `for (int idx = tid; idx < M * N; idx += 128)` 循环遍历输出空间，每次迭代独立完成一个输出位置的乘加或外积累加。

### 维度速查

```
所有维度常量（与 net_config.cuh DefaultConfig 一致）：

OBS_N     = 16    观测实体数 (M)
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
SMEM_PAD  = 32    共享内存填充
```

## 程序实现

本章节解释代码组织、函数调用关系与执行流程。

### 符号对照表

| 符号 | 全称 | 含义 |
|------|------|------|
| `S`（`S0..S3`） | Environment state | 第 t 步的环境状态 `S_t` |
| `obs` | Observation | 特定环境状态下的观测数据（Actor / Critic 输入） |
| `inn` | Inner state | 智能体的内部状态（Actor / Critic 输入） |
| `a`（`a0..a3`） | Action | 第 t 步的动作 `a_t`（Actor 输出） |
| `V` / `v`（`V0..V3`） | Value | 第 t 步对状态的预估价值 `V(S_t)`（Critic 输出） |
| `r`（`r0..r2`） | Reward | 第 t 步环境返回的即时奖励 `r_t` |
| `δ`（`δ0..δ2`） | TD Error | 时序差分误差 `δ_t = r_t + γ·V(S_{t+1}) − V(S_t)` |
| `A` / `adv`（`A0..A2`） | Advantage | 广义优势估计（GAE）得到的优势值 `A_t` |
| `γ` | gamma（折扣因子） | 权衡未来奖励的衰减因子 |
| `λ` | lambda（GAE 衰减） | GAE 中控制偏差-方差权衡的 trace 衰减参数，`γλ` 为组合因子 |
| `env`（`env1..env3`） | Environment | 第 n 个环境实例；执行动作后产生下一状态与奖励 |
| `t` / `step` | time step | 时间步下标（0, 1, 2, 3, …） |
| `step_a` / `step_v` | 窗口时间步 | Actor / Critic 自上次更新以来的步数，用于判断是否更新网络 |
| `r_max` | 最大奖励 | 一个时间窗口内的最大 `r`，用于判断是否更新网络 |
| `h` | Hidden state | LSTM 隐状态（`h` 和细胞状态 `c`） |
| `w_v` / `w_a` | Critic 权重 / Actor 权重 | 价值网络 / 策略网络的权重 |
| `grad_v` / `grad_a` | Critic 梯度 / Actor 梯度 | 当前时间窗口累计的价值 / 策略梯度 |
| `cache_v` / `cache_a` | Critic 缓存 / Actor 缓存 | 反向时读取的激活缓存 |
| `sgd_v` / `sgd_a` | SGD 优化器状态 | Critic / Actor 的 SGD 状态（如动量） |
| `net` | Network | 单个网络（一个智能体的"大脑"）实例 |
| `slot` | Slot | 多个连续 `net` 组成的块，GPU 每 block 处理一个 slot |
| `buffer` | Buffer | 多个连续 `slot` 组成的块，CPU/GPU 通信的批量粒度（缓冲区） |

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

详见 [A2C 在线学习流程图](./A2C 在线学习流程图.md)。

### 单步流程

CPU 和 GPU 通过流水线并行的方式合作处理 net（包括观测计算、网络的前向反向），流水线的批量粒度为一个个连续的 buffer，即 GPU 和 CPU 之间以 buffer 为单位进行通信。每个 buffer 由多个连续的 slot 构成，每个 slot 则由多个连续的 net 构成。

在 GPU 侧，**每 block 处理一个 slot，每 grid 处理多个连续 slot**。对于单个 slot，GPU 在一个时间步内的计算流程如下：

> 对于逐 net 处理的步骤，若其中涉及的小数据也逐个读取，访存效率很低。通过在 kernel 开头一次性读取整个 slot（分块存取）来实现访存合并，大数据则仍是处理一个 net 存取一个 net 的数据。

| 序号           | 输入数据                            | 执行细节                                  | 输出数据                   |
| -------------- | ----------------------------------- | ----------------------------------------- | -------------------------- |
| 1              | r, [step_a, step_v, r_max]          | slot 块内并行，更新 step 和最大 r         | [step_a ...]               |
| 2<br/>(可跳过) | [obs, inn], w_v,<br/>[step_a ...]   | 逐 net 计算计算预估价值 v                 | v                          |
|                | v, r,<br/>[step_a ...]              | slot 块内并行，计算 adv                   | adv                        |
| 3<br/>(可跳过) | adv, cache_v, w_v,<br/>[step_a ...] | 逐 net 计算当前时间窗口的 critic 累计梯度 | grad_v                     |
|                | sgd_v, grad_v                       | 更新 SGD 优化器状态                       | sgd_v                      |
|                | grad_v, w_v                         | 更新权重                                  | w_v                        |
| 4<br/>(可跳过) | adv, cache_a, w_a,<br/>[step_a ...] | 逐 net 计算当前时间窗口的 actor 累计梯度  | grad_a                     |
|                | sgd_a, grad_a                       | 更新 SGD 优化器状态                       | sgd_a                      |
|                | sgd_a, w_a                          | 更新权重                                  | w_a                        |
| 5              | [obs, inn], h,<br/>[step_a ...]     | 前向计算                                  | a, v,<br/>cache_a, cache_v |

在 CPU 侧，每 process 处理一个 buffer。对于单个buffer，CPU 在一个时间步内的计算流程如下：

| 序号 | 输入数据 | 执行细节 | 输出数据 |
| ---- | -------- | -------- | -------- |
| 1    | a        | 环境更新 | s, r     |
| 2    |          |          |          |
| 3    |          |          |          |



### 文件组织

| 文件 | 职责 |
|------|------|
| `agent/src/net_config.cuh` | 编译期配置（维度常量、SMEM_PAD、`NET_SIZE`/`TOTAL_BYTES` 计算） |
| `agent/src/warp_gemm.cuh` | 基础算子：warp 归约、激活函数、列优先 GEMM、三门融合 GEMM、注意力算子 |
| `agent/src/net_kernel.cuh` | 数据结构 + 前向 / 反向 kernel + 共享内存布局 |
| `agent/src/net_host.cuh` | Host 端管理器 `AttnLstmHandle`（分配、初始化、启动、SGD、状态推进） |
| `python/tools/generate_golden_attnlstm.py` | 单步 NumPy 参考实现 + golden 数据生成 |
| `python/tools/generate_golden_attnlstm_multi.py` | 多步 BPTT NumPy 参考实现 + golden 数据生成 |
| `test/test-attnlstm/src/attnlstm_test.cu` | 单步正确性测试 |
| `test/test-attnlstm/src/attnlstm_multi_test.cu` | 多步 BPTT 正确性测试 |
| `test/test-attnlstm/src/attnlstm_bench.cu` | 前向 / 反向吞吐与 A2C 工作负载基准 |

### 函数调用关系



### 数据结构关系



### 全局内存布局

全局内存分为以下 10 个独立的部分，每部分都在内存中连续储存：

- **Gmem 1：Actor 隐藏状态、权重、优化器缓存**

  ```
  [h_1, w_a_1, gard_1], [h_2, w_a_2, grad_2], ..., [h_n, w_a_n, grad_n]
  
  数据类型：
      隐状态 h:        AttnLstmPersistent
      权重 w_a:        AttnLstmWeights
      历史梯度 grad:    AttnLstmWeights
  序列长度：
  	n = 网络数量 (num_networks)
  存取粒度：
      单个 1, 2, ..., n（即逐 net）
  ```

- **Gmem 2：Actor 激活缓存**

  ```
  [cache_a_1_1, ..., cache_a_1_m], ..., [cache_a_n_1, ..., cache_a_n_m]
  
  数据类型：
      激活值:    AttnLstmCache
  序列长度：
  	n    = 网络数量 (num_networks)
  	m    = 窗口长度 (a2c_steps)
  存取粒度：
      成对 [1_1 1_2], ..., [1_m-1 1_m], ..., [n_m-1 n_m]（即逐 cache 对）
  ```

  > Cache 成对存取以实现访存合并，在不过渡占用 smem 的前提下减少 gmem 事务数。

- **Gmem 3：Critic 权重、优化器缓存**

  ```
  [w_c_1, gard_1], [w_c_2, grad_2], ..., [w_c_n, grad_n]
  
  数据类型：
      权重 w_c:        AttnFcnWeights
      历史梯度 grad:    AttnFcnWeights
  序列长度：
  	n = 网络数量 (num_networks)
  存取粒度：
      单个 1, 2, ..., n（即逐 net）
  ```

- **Gmem 4：Critic 激活缓存**

  ```
  [cache_c_1_1, ..., cache_c_1_m], ..., [cache_c_n_1, ..., cache_c_n_m]
  
  数据类型：
      激活值:    AttnFcnCache
  序列长度：
  	n    = 网络数量 (num_networks)
  	m    = 窗口长度 (a2c_steps)
  存取粒度：
      成对 [1_1 1_2], ..., [1_m-1 1_m], ..., [n_m-1 n_m]（即逐 cache 对）
  ```

- **Gmem 5：环境观测 obs 和内部状态 inn（网络输入）**

  ```
  input_1, input_2, ..., input_n
  
  数据类型：
      网络输入 input:    AttnInput
  序列长度：
  	n    = buffer大小 (buf_length)
  存取粒度：
      单个 1, 2, ..., n（即逐 net）
  ```

- **Gmem 6：动作 a 和可选的统计信息（网络输出）**

  ```
  output_1, output_2, ..., output_n
  
  数据类型：
      网络输出 output:    AttnOutput
  序列长度：
  	n    = buffer大小 (buf_length)
  存取粒度：
      分块 [1 2 ... m], [m+1 m+2 ... 2*m], [n-m n-m+1 ... n]（即逐 slot）
  ```

- **Gmem 7：窗口时间步和最大奖励（A2C 窗口状态）**

  

  ```
  win_1, win_2, ..., win_n
  
  数据类型：
      窗口状态 win:    AttnWindow
  序列长度：
  	n    = 网络数量 (num_networks)
  存取粒度：
      分块 [1 2 ... m], [m+1 m+2 ... 2*m], [n-m n-m+1 ... n]（即逐 slot）
  ```

- **Gmem 8~10：奖励、预估价值、优势值**

  奖励 r、预估价值 V、优势值 A 的储存方式均以 slot 为单位排列，但轴顺序有所不同：

  ```
  (((r *slot_length) *slot_per_buf) *a2c_steps) *buf_n
  (((V *slot_length) *slot_per_buf) *a2c_steps) *buf_n
  (((A *a2c_steps) *slot_length) *slot_per_buf) *buf_n
  
  序列长度：
      slot_length   : 每 slot 的 net 数
      slot_per_buf  : 每 buffer 的 slot 数
      a2c_steps     : 窗口长度
      buf_n         : 总 buffer 数
  	且满足 num_networks = buf_n * buf_length = buf_n * slot_per_buf * slot_length
  
  数据类型：
      float 32
  ```
  
  > r、V、A 的分块存取粒度和 A2C 步骤息息相关：
  >
  > |          | 奖励 r                    | 预估价值 V               | 优势值 A            |
  > | -------- | ------------------------- | ------------------------ | ------------------- |
  > | 写入环节 | CPU 发送给 GPU，逐 buffer | Critic 网络输出，逐 slot | 计算优势，逐 buffer |
  > | 读取环节 | 计算优势，逐窗口          | 计算优势，逐窗口         | 计算梯度，逐 slot   |
  >

其中，每次反向计算消耗的 `CACHE` 数 $a2c\_steps$ 和缓冲区长度 $buf\_length$ 保持不变，$num\_networks$ 会动态变化。也就是说， Gmem 5/6 作为 CPU-GPU 通信的缓冲区大小固定不变，其余 Gmem 的长度则会随着网络数量的增加而增加（实际实现中采用分块分配、释放的方式），

### 共享内存布局（过时内容）

`SmemLayoutXX<Config>` 在编译期计算共享内存各区域偏移，使用了双缓冲 + 填充：

1. 前向阶段`SmemLayoutFwd<Config>`：

   ```
   BUF_A   (256 floats)        ─┐ 双缓冲，GEMM 中交替使用
   + PAD(32)                    │
   BUF_B   (256 floats)        ─┘
   + PAD(32)
   STATE   (32 floats: h_prev + c_prev, 持久状态)
   + PAD(32)
   WEIGHTS (4260 floats, 仅权重)
   + PAD(32)
   CACHE   (1028 floats, 激活缓存)
   = 5960 floats = 23.3 KB < 48 KB 限制
   ```

   `SMEM_PAD=32` 在每段之间插入 32 floats，用于内存对齐。输入`AttnLstmInput`（仅观测和内部状态）在单步内拷贝至 Smem 的不同位置，输出`AttnLstmOutput`则直接在 BUF_A 处构造。

2. 反向阶段：

   ```
   BUF_A     (256 floats)        ─┐ 双缓冲，GEMM 中交替使用
   + PAD(32)                      │
   BUF_B     (256 floats)        ─┘
   + PAD(32)
   WEIGHTS_A (4260 floats, 权重或梯度)
   + PAD(32)
   WEIGHTS_B (4260 floats, 权重或梯度)
   + PAD(32)
   CACHE     (1028 floats)       ─┐ x N，按最大剩余内存批量加载 CACHE
   ...                           ─┘
   = 9160 + 1028*N floats < 48 KB 限制, 最大 N = 3
   ```

   输入`AttnLstmInput`（仅梯度）拷贝至 BUF_A 处，输出梯度用独立的同型 `AttnLstmWeights` buffer 表示。梯度计算完成后，通过`WEIGHTS_A/WEIGHTS_B`两区交替存权重/梯度，对权重应用带动量 SGD。

### 前向 kernel 执行流程



### 反向 kernel 执行流程



## 关键设计决策

### 1. 列优先权重 GEMM 

所有权重列优先存储。每个 lane 独立处理一行 K，无需 `warp_reduce_sum`：

```
W[k*M + m] — 列优先: 相邻 lane (m, m+1) 读相邻内存 → coalesced
C[m*N + n] = Σₖ W[k*M+m] · X[k*N+n]
```

### 2. 3D → 2D 权重重排

多维权重张量（Wkv、Wq）在列优先打包前必须先 reshape 到 2D：

```
Wkv [H_KV, D_E, 2*OBS_DIM] → reshape [H_KV*D_E, 2*OBS_DIM] → 列优先
Wq  [H_Q,  D_E, D_H1]      → reshape [H_Q*D_E,  D_H1]      → 列优先
```

GEMM 将其视为 `[M, K]` 矩阵，M = 第一维 × 第二维。Python golden 生成器必须在 `np.asfortranarray(arr).flatten('F')` 前应用相同 reshape。

### 3. U 折叠的 LSTM 权重

LSTM 递归权重（U_i、U_c、U_o）通过把 h_prev 拼进输入 x 折叠进 Wico：

```
x    = [h_prev(16) | inner(8) | o_cat(32)]
Wico = [Wi(16×56) | Wc(16×56) | Wo(16×56)]
```

无需单独的递归权重矩阵。

### 4. 耦合输入/遗忘门

```
c_new = (1-gate_i) · c_prev + gate_i · c_alt
```

反向导数与标准 LSTM 不同：

```
d_gate_i = d_c_new · (c_alt - c_prev) · sigmoid'(gate_i)
d_c_alt  = d_c_new · gate_i · tanh'(c_alt)
d_c_prev = d_c_new · (1 - gate_i)
```

### 5. 解耦的 h 切片

- Q 投影：用 `h_prev[0:12]`（D_H1=12）
- 输出层：用 `h_new[8:16]`（D_H2=8）
- LSTM 隐状态总维：D_H = 16

### 6. GQA 注意力 (h_kv=2, h_q=4, embed=8)

每个 warp 处理一对 (q_head, kv_head)，4 warp/block × 1 头/warp = 4 头/block。

前向每 warp SDPA：QK gemm → softmax → PV gemm → concat + bcat → σ → `o_cat`。

反向：每头并行（4 轮迭代 H_Q 头），先 σ 反向（`d_z_cat = d_o_cat ⊙ σ'(o_cat)`，见 AR10），再算 dV/dP/dS_raw/dK/dQ。梯度累加用全部 128 线程。

### 7. 双缓冲共享内存

见 [共享内存布局](#共享内存布局)。`SMEM_PAD=32`以确保内存对齐。

### 8. 多缓存 BPTT

前向把所有激活缓存到 global memory，反向则逆序遍历缓存：

```
for step in reversed(caches):
    输出层反向 (AR1-AR4)
    LSTM 门反向 (AR5-AR9)
    注意力反向 (AR10-AR20) — 每头并行
    BPTT 传递: d_h_prev / d_c_prev → 上一步
```

### 9. 滑动的 BPTT 窗口

由于 AttnLstm 智能体面对的主要是稀疏奖励，因此其反向更新的周期 $T ≥ a2c\_step$。如果上一次反向完成后的 $a2c\_step$ 步内都没有奖励，那么 BPTT 窗口将会向后滑动直至有非零奖励出现，然后再进行本次的反向计算。此过程中新产生的激活缓存 `CACHE` 将会依次覆盖最旧的激活缓存（即 ring-buffer）。

在实现 A2C 算法时还使用了延迟的策略更新技巧：Critic 按照上面的规则每步更新，Actor 则是每 2 步更新一次（或采用其他大于 0 的更新间隔）。因此 Actor 触发反向计算需要同时满足下面的条件 1、2、3，Critic 则仅需满足 1、2：

1. 距离上次窗口重置（反向计算）后，新窗口的长度大于等于 $a2c\_step$ ；
2. 距离上次窗口重置（反向计算）后，新窗口内存在非零奖励；
3. 上次反向后 Critic 存在一次更新；

### 10. ...

## Bug 修复记录

> 代码重构中，暂不测试和记录 bug。

### Bug 1: ...



### 修复后验证结果

| 测试项 | 结果 | 说明 |
|--------|------|------|
| ... | PASS | ... |

## 已知限制

1. **单网络批量 (NET_N=1)**：尚不支持多网络批处理（但可通过 grid 维度并行多网络）
2. **GEMM 维度限制**：由于每 wrap 固定 32 thread 并行，乘法 kernel（[M, K] x [K, N] -> [M, N]）要求 K ≤ 32
3. **Kernel 未融合**：kernel 函数的划分以功能为优先，较少考虑算子融合等性能提升手段，以保证 kernel 的通用性，方便调用和未来重构
4. ...

## 使用方法



## 测试与性能

### 正确性测试



### 误差分析



### 性能基准

