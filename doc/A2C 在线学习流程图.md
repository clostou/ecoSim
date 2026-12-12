# A2C 在线学习流程图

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

## 1. 节点说明

图中各节点表示**优势演员评论员**算法（Advantage Actor-Critic, A2C）轨迹采集和**广义优势估计**（Generalized Advantage Estimation, GAE）计算过程中涉及的主要变量，其含义如下表所示。

| 节点    | 名称        | 含义                             | 数学表示                                 |
| :------ | :---------- | :------------------------------- | :--------------------------------------- |
| `S_t`   | State       | 时刻 $t$ 的环境状态              | $s_t$                                    |
| `a_t`   | Action      | Actor 根据当前策略采样得到的动作 | $a_t\sim\pi_\theta(a\mid s_t)$           |
| `env_t` | Environment | 环境执行一步状态转移             | $(s_{t+1},r_t)\sim p(\cdot\mid s_t,a_t)$ |
| `r_t`   | Reward      | 环境返回的即时奖励               | $r_t=r(s_t,a_t,s_{t+1})$                 |
| `V_t`   | State Value | Critic 对当前状态价值的估计      | $V_t=V_\phi(s_t)$                        |
| `δ_t`   | TD Error    | 时序差分误差                     | $\delta_t=r_t+\gamma V_{t+1}-V_t$        |
| `A_t`   | Advantage   | 广义优势估计                     | $A_t=\delta_t+\gamma\lambda A_{t+1}$     |

其中：

- $\pi_\theta$ 为 Actor 网络；
- $V_\phi$ 为 Critic 网络；
- $\gamma$ 为折扣因子（Discount Factor）；
- $\lambda$ 为 GAE 衰减系数（GAE Parameter）。

---

## 2. 图中各步骤说明

### ① Critic 状态价值估计

对于每个时间步，当前状态首先输入 Critic 网络，对当前状态价值进行估计。

图中对应关系：

```text
S_t（当前环境状态） -→ V_t（当前状态价值估计）
```

数学表示为：

$$
V_t=V_\phi(s_t)
$$

---

### ② TD Error 与 GAE 计算

> 该步骤为反向传播专属，用于计算累计梯度并更新网络权重。
>
> 当 A2C 窗口未满或奖励不满足要求时，跳过该步骤，只进行前向计算，并记录每一时刻的奖励 r、值函数 V、网络激活值缓存等；
> 当 A2C 窗口长度达到设定阈值时，按照下面的步骤计算历史梯度（范围：从上一时间步到上一次反向）。

#### 计算 TD Error

环境完成一步交互后，利用即时奖励、当前状态价值和下一状态价值计算 TD Error（注意，该 TD Error 实际上为上一时间步）。

图中对应：

```text
V_t（当前状态价值）
r_t（即时奖励）
V_{t+1}（下一状态价值）
   ↓
δ_t（TD Error）
```

数学表示为：

$$
\delta_t
=
r_t
+
\gamma V(s_{t+1})
-
V(s_t)
$$

TD Error 衡量 Critic 当前价值估计与 Bellman 目标之间的误差，是后续 Advantage 计算的重要基础。

#### 递推 GAE

获得所有 TD Error 后，采用反向递推方式计算 Advantage。

图中对应：

```text
δ_t（TD Error） -→ A_t（优势估计）
```

数学表示为（记终止时间步为 $T$）：

$$
\begin{array}{ll}
A_T &=\ \delta_T \\
A_t &=\ \delta_t + \gamma\lambda A_{t+1}\ ,\quad t = T-1,\ T-2,\ ...,\ 0
\end{array}
$$

因此图中的计算顺序为：

$$
A_3=\delta_3
$$

$$
A_2=\delta_2+\gamma\lambda A_3
$$

$$
A_1=\delta_1+\gamma\lambda A_2
$$

即从最后一个时间步开始向前递推完成全部 Advantage 的计算。

#### 更新 Actor-Critic 梯度

完成 GAE 计算后，得到各时间步的优势函数估计 $A_t$，其作为策略梯度的权重用于 Actor 网络更新，同时结合状态价值估计构造 Critic 的监督目标。

- **Actor 更新：**

  Actor 的目标函数可表示为
  $$
  J(\theta)
  =
  \mathbb{E}
  \left[
  \log \pi_\theta(a_t|s_t)\,A_t
  \right].
  $$
  因此，其梯度更新为
  $$
  \nabla_\theta J(\theta)
  =
  \mathbb{E}
  \left[
  \nabla_\theta
  \log\pi_\theta(a_t|s_t)\,
  A_t
  \right].
  $$

- **Critic 更新：**

  GAE 得到 Advantage 后，可进一步构造价值回归目标
  $$
  R_t
  =
  A_t
  +
  V_\phi(s_t),
  $$
  其中 $R_t$ 表示状态价值目标（Return）。

  Critic 网络采用均方误差损失进行训练
  $$
  L_V
  =
  \frac12
  \left(
  V_\phi(s_t)
  -
  R_t
  \right)^2.
  $$
  梯度更新为
  $$
  \nabla_\phi L_V
  =
  -
  \mathbb{E}
  \left[
  \nabla_\phi
  V_\phi(s_t)\,
  A_t
  \right].
  $$

---

### ③ Actor 动作采样

Actor 根据当前状态采样动作，并输出用于与环境交互的动作。

图中对应：

```text
S_t（当前环境状态） -→ a_t（策略的动作采样）
```

数学表示为：

$$
a_t\sim\pi_\theta(a|s_t)
$$

对于连续动作空间，Actor 通常输出高斯分布参数：

$$
a_t
\sim
\mathcal N
\left(
\mu_\theta(s_t),
\sigma_\theta(s_t)
\right)
$$

若采用 Squashed Gaussian Policy，策略对原始样本取 `tanh`。本项目的 [AttnLSTM v3](attn-lstm-implementation-v3.md) 则对均值层取 `tanh`，在该均值上加高斯噪声，再将样本逐分量截断至 `[-1, 1]` 交给环境；训练仍使用未截断样本的高斯分数。

---

### ④ 环境交互

环境根据当前状态和动作执行一步状态转移，并返回下一状态及即时奖励。

图中对应：

```text
S_t
   \
    env -→ S_{t+1}, r_t
   /
a_t
```

数学表示为：

$$
\begin{array}{ll}
s_{t+1} &=\ p(s_t,a_t) \\
r_t &=\ r(s_t,a_t,s_{t+1})
\end{array}
$$

或者表示为强化学习中的状态转移概率：

$$
p(s',r|s,a)
$$

环境执行后产生：

- 下一状态

$$
s_{t+1}
$$

- 即时奖励

$$
r_t
$$

随后进入下一时间步继续采样。

---

## 3. 整体流程说明

整个 A2C 采样与 GAE 计算流程如下：

1. 根据窗口内时间步和历史奖励判断网络是否需要反向计算。若反向，跳到步骤 2；否则跳到步骤 4；
2. Critic 根据当前状态 $s_t$ 输出状态价值 $V(s_t)$，用于计算 $A_{t-1}$；
3. 计算整个窗口内的 TD Error 和 Advantage，使用缓存的激活值计算窗口内梯度并更新 Actor 和 Critic 的权重；
4. 当前状态 $s_t$ 同时输入 Actor 与 Critic，分别得到动作 $a_t$ 和状态价值 $V_\phi(s_t)$，并缓存 Actor 和 Critic 的激活值；
5. 环境根据当前状态和动作执行一步状态转移，得到下一状态 $s_{t+1}$ 以及即时奖励 $r_t$，时间步＋1。

```mermaid
flowchart TD

start([开始])

init["初始化环境、Actor、Critic<br/>时间步 t=0"]

judge{是否满足反向更新条件？}

critic["Critic计算当前状态价值<br/>V(s)"]

gae["计算窗口内TD Error<br/>计算GAE Advantage"]

update["利用缓存激活值反向传播<br/>更新Actor/Critic并重置窗口"]

actor["Actor根据当前状态采样动作<br/>Critic估计当前状态价值"]

cache["缓存Actor、Critic前向激活值"]

env["环境执行动作<br/>获得下一状态 s(t+1)<br/>和奖励 r(t)"]

step["推进窗口<br/>时间步 t=t+1"]

endjudge{运行结束？}

finish([结束])

start --> init
init --> judge

judge -- 是 --> critic
critic --> gae
gae --> update
update --> actor

judge -- 否 --> actor

actor --> cache
cache --> env
env --> step
step --> endjudge

endjudge -- 否 --> judge
endjudge -- 是 --> finish
```

---

## 4. Actor-Critic 梯度更新详解

策略网络（Actor）和价值网络（Critic）的更新方式起源于贝尔曼方程（Bellman Equation），经历了从原始 Actor-Critic（TD(0)）、到 TD($n$) / TD($\lambda$)、再到 A2C 和 PPO 等算法的发展脉络。

### 原始 Actor-Critic

原始 Actor-Critic 采用时序差分误差（TD Error）作为策略梯度的权重，Actor 和 Critic 分别进行更新。

Actor 的目标函数可表示为

$$
J(\theta)
=
\mathbb E
\left[
\log\pi_\theta(a_t|s_t)\,
\delta_t
\right],
$$

其梯度为

$$
\nabla_\theta J(\theta)
=
\mathbb E
\left[
\nabla_\theta
\log\pi_\theta(a_t|s_t)\,
\delta_t
\right].
$$

其中 TD Error 为回报（Return）和值函数的差值

$$
\delta_t
=
R_t
-
V_\phi(s_t)
=
r_t
+
\gamma V_\phi(s_{t+1})
-
V_\phi(s_t).
$$

Critic 通过最小化 TD Error 的平方进行训练，即

$$
L_V
=
\frac12
\delta_t^2.
$$

> 相比于蒙特卡洛（Monte Carlo）方法需要采集一条完整轨迹，时序差分学习每步环境交互都可以对梯度进行更新，从而提高学习效率，并使智能体的在线学习和终生学习成为可能。

---

### TD($n$) 和 TD($\lambda$)

原始 Actor-Critic 采用单步奖励来预估回报 $R_t$，虽然计算简单，但训练过程中容易产生较大的梯度波动，且对远期奖励传播能力有限。因此，引入多步时序差分 TD($n$) 来计算价值学习目标。

首先定义 $n$ 步回报为

$$
R_t^{(n)}
=
\sum_{k=0}^{n-1}
\gamma^k r_{t+k}
+
\gamma^n
V_\phi(s_{t+n}).
$$

Critic 损失函数变为

$$
L_V
=
\frac12
\left(
R_t^{(n)}
-
V_\phi(s_t)
\right)^2.
$$

其中括号内的项被称做优势（Advantage），表示为

$$
A_t^{(n)}
=
R_t^{(n)}
-
V_\phi(s_t),
$$

Actor 更新为

$$
\nabla_\theta J(\theta)
=
\mathbb E
\left[
\nabla_\theta
\log\pi_\theta(a_t|s_t)
A_t^{(n)}
\right].
$$

相比 TD(0)（即原始的单步 TD），TD($n$) 能够利用未来多个时间步的奖励信息，降低了原始 Actor-Critic 方法的方差。

后续提出的 TD($\lambda$) 可以看作对不同步长 TD($n$) 回报的指数加权平均，彻底统一了单步 TD 学习和 Monte Carlo 方法，借助超参数 $\lambda$ 在回报估计的偏差与方差之间取得更好的折中：
$$
R_t^\lambda
=
(1-\lambda)
\sum_{n=1}^{\infty}
\lambda^{n-1}
R_t^{(n)}
$$
因此 TD($\lambda$) 实际上包含了以下全部的信息

```TD(1)
TD(1)
TD(2)
TD(3)
...
TD(∞) = Monte Carlo
```

所以 TD($n$) 是 TD($\lambda$) 的基础，TD($\lambda$) 是 TD($n$) 的推广。

---

### A2C 中的 GAE

A2C 直接将 TD($\lambda$) 应用到 Advantage 的估计——广义优势估计（GAE），以降低策略梯度方差，提高训练稳定性。GAE 可看作对不同步长 TD($n$) Advantage 的指数加权平均，且可以由单步 TD Error 计算得到。其定义为
$$
A_t^{\rm GAE(\lambda)}
=
\sum_{l=0}^{\infty}
(\gamma\lambda)^l
\delta_{t+l},
$$

其中

$$
\delta_t
=
r_t
+
\gamma
V_\phi(s_{t+1})
-
V_\phi(s_t).
$$

递推形式为

$$
A_t
=
\delta_t
+
\gamma\lambda
A_{t+1}.
$$

随后构造价值目标（即回报）

$$
R_t
=
A_t
+
V_\phi(s_t),
$$

Critic 损失函数为

$$
L_V
=
\frac12
\left(
R_t
-
V_\phi(s_t)
\right)^2.
$$

Actor 梯度更新为

$$
\nabla_\theta J(\theta)
=
\mathbb E
\left[
\nabla_\theta
\log\pi_\theta(a_t|s_t)
A_t
\right].
$$

---

### PPO

PPO 在 A2C 的基础上进一步引入重要性采样和裁剪机制，限制单次策略更新幅度。

定义新旧策略概率比为

$$
r_t(\theta)
=
\frac
{\pi_\theta(a_t|s_t)}
{\pi_{\theta_{\rm old}}(a_t|s_t)}.
$$

Actor 损失函数采用裁剪目标

$$
L_{\text{clip}}
=
\mathbb E
\left[
\min
\left(
r_t(\theta)A_t,\;
\operatorname{clip}
\left(
r_t(\theta),
1-\epsilon,
1+\epsilon
\right)
A_t
\right)
\right].
$$

Critic 仍采用价值回归损失

$$
L_V
=
\frac12
\left(
V_\phi(s_t)
-
R_t
\right)^2.
$$

其中价值目标

$$
R_t
=
A_t
+
V_\phi(s_t).
$$

因此，GAE 计算得到的 Advantage 一方面作为 Actor 更新时的策略梯度权重，另一方面用于构造 Critic 的价值监督目标，从而完成整个 Actor-Critic 框架的联合优化。
