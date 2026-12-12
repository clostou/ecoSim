# AttnLSTM Host API 参考

本文列出 Windows x64 上的 CUDA/C++ 句柄、DLL C ABI v2 和示例程序接口。环境决定本步要推进哪些网络；Host 按逻辑块接收观测与控制消息，并按块返回动作。网络计算与内存布局见 [v3 设计](attn-lstm-implementation-v3.md#单步流程)。

**查阅入口：**[C++ 句柄](#cpp-host) · [DLL 导出与错误码](#c-abi) · [示例 CLI](#example-cli) · [常见问题与原理](#faq)

<a id="cpp-host"></a>

## 1. `agent_gpu::AttnLstmHandle<Config>`

原生目标在 CMake 中链接 `ecoSim::attnlstm`（`INTERFACE` 目标），不需要 DLL。调用方按职责选择头文件；下表中的 `C` 是两端共用的配置类型。

| 调用方 | 所需头文件 | 输入与输出 |
|---|---|---|
| 普通 C++ 翻译单元（`.cpp`） | `#include <attnlstm/net_memory.cuh>` | 环境代码可直接填写 `agent_gpu::AttnInput<C>`（观测和内部状态）与 `agent_gpu::AttnCtrl<C>`（奖励和命令），并从 `const agent_gpu::AttnOutput<C>&` 读取 `act`。只处理这些记录不需要 CUDA 编译器。 |
| CUDA 翻译单元（通常为 `.cu`） | `#include <attnlstm/net_host.cuh>` | 调度代码实例化并驱动 `agent_gpu::AttnLstmHandle<C>`，借出上述输入和控制记录，提交后取回输出记录。Host 头含 `<<<...>>>` kernel 启动语法，不能直接交给普通 C++ 编译器。 |

**每步流程：** `begin_step → acquire_input → 填写 inputs/controls → submit → acquire_output → 读取动作 → release → end_step`。例如，`.cu` 可把 `in.inputs()[j]` 和 `in.controls()[j]` 按引用传给 `.cpp` 中的环境函数填写，无需再定义一套结构体；该函数必须在 `submit()` 前完成写入。

下文用 `H` 表示句柄类型，用 `h` 表示一个实例。**空闲**表示当前没有开放的逻辑步；**租约**允许调用方在有效期内访问锁页内存，不转移所有权。

**线程约束：**每个句柄由一个 CPU 线程在创建时的 CUDA 设备上驱动。业务调用、诊断、租约析构和句柄销毁都受此约束。不同线程可以分别使用独立句柄。[为什么多条 GPU 通道不等于 CPU 线程安全？](#faq-threads)

### 构造、配置与寻址

`explicit H(int max_nets, const Params& options = Params{})` 要求 `max_nets > 0`。构造函数预留设备资源，并将所有槽位置为 `DEAD`。有效下标为 `[0,max_nets)`；句柄不可复制。句柄销毁前，调用方须结束所有租约对象的生命周期。

| `Params` 成员 | 默认值 | 范围与含义 |
|---|---|---|
| `sampling.{seed,sigma0,sigma_min,decay}` | `42, .1, .01, 1` | 种子为 `uint64_t`。两个标准差均须有限且大于 0；`0 < decay ≤ 1`。此处的种子用于动作，不用于出生。 |
| `actor`、`critic` 的 `{lr,beta,weight_decay,clip_norm}` | 每组均为 `1e-5, .9, 0, 0` | `lr`、`weight_decay` 有限且非负；`0 ≤ beta < 1`；`clip_norm` 有限，非正值关闭裁剪。 |
| `gamma`、`lambda` | `.99, .95` | 两者均在 `[0,1]`，分别用于折扣和 GAE。 |
| `mutation.{probability,stddev}` | `0, .01` | 概率在 `[0,1]`；标准差有限且非负。任一为零时，出生权重不发生突变。 |

[配置类型](../agent/include/attnlstm/net_config.cuh)定义块容量 `B = SLOT_PER_BUF × SLOT_LENGTH`。块 `b` 的首个全局下标是 `b×B`，有效条数是 `min(B, max_nets−b×B)`。逻辑块号不是 CUDA block 编号，也不是物理通道号。例如容量为 `B+2` 时，块 1 只有两条外部记录。DLL 调用方从 `attnlstm_info.chunk_size` 取得 B。

### 业务方法与嵌套类型

下表的 `AttnInput<C>`、`AttnCtrl<C>`、`AttnOutput<C>` 均为 `agent_gpu` 命名空间内的原生记录，仅在 [net_memory.cuh](../agent/include/attnlstm/net_memory.cuh) 中定义，和 C ABI 中的结构体无关。

| 方法 → 返回类型 | 契约 |
|---|---|
| `begin_step()` → `void` | 句柄从空闲进入开放步。一个句柄不能嵌套开启两步。 |
| `acquire_input(int block_id)` → `InputLease` | 调用方可乱序借入有效块。该块在本步不能已提交，也不能仍有输入租约。方法可能等待上次上传完成；若调用方必须先交还资源，方法抛出 `NeedCollect`。 |
| `InputLease::inputs()` / `controls()` → `AttnInput<C>*` / `AttnCtrl<C>*` | 两个指针分别指向可写输入和控制数组。调用方须填写全部 `count()` 条记录；缓冲区不保证清零。 |
| `InputLease::submit()` → `Ticket` | 句柄校验命令后下发工作。提交成功后输入指针失效。命令校验失败时，调用方可修正同一份数据再提交。 |
| `InputLease::abandon()` → `void` | 句柄放弃未提交的输入，不下发工作；同一步可重新借该块。输入租约的析构执行此操作。 |
| `acquire_output(Ticket)` / `acquire_output()` → `OutputLease` | 有参形式等待指定结果；无参形式优先取已就绪的可借结果，否则等待一个前序结果。接口不保证全局提交顺序。同一票据只能成功领取一次。 |
| `OutputLease::data()` → `const AttnOutput<C>*`；`release()` → `void` | 调用方在释放前可读动作。释放允许下一结果覆盖该输出区；输出租约的析构也会释放。 |
| 两类租约的 `block_id()`、`count()` → `std::size_t` | 租约报告逻辑块号及有效条数。两类租约都可移动、不可复制。租约、票据和指针都不能跨句柄使用。 |
| `end_step()` / `cancel_step()` → `void` | `end_step` 要求全部已借资源归还；`cancel_step` 排空已提交工作并使租约失效，不回滚。参见 [A/B/C 三块对照](#faq-end)。 |
| `net_stats(int i)` → `NetStats` | 空闲时按下标查询本生命期的状态、年龄和更新次数。该诊断不属于动作交付流程。参见 [按需查询与随动作输出的区别](#faq-stats)。 |

同一步可以提交零个或多个块。未提交的块不传输、不计算；其中的活体不推进，也不隐式死亡。

输入提交后，调用方不得再访问原输入指针；输出释放后，调用方不得再访问原输出指针。`NeedCollect` 表示调用方必须先处理现有租约，而非等待 GPU 即可恢复。参见[通道复用与背压](#faq-lane)。

### `AttnLstmHandle::Debug`

`debug()` 返回绑定到原句柄的 `Debug` 对象。以下方法只在业务步之外调用。读出的记录是副本；写方法才改变设备数据。表中 `i:int` 是全局槽位下标，`t:unsigned` 是逻辑步号，不是物理环下标。

| 方法 | 数据或作用 |
|---|---|
| `read_snapshot(i)` | 返回 Actor 记录、Critic 记录和窗口。两条网络记录包含权重和动量。 |
| `read_actor/write_actor`、`read_critic/write_critic` | 方法按 `i` 读写整条对应记录。 |
| `read_weights(i,aw,vw)` / `write_weights(i,aw,vw)` | 前者通过引用返回两组权重，后者只替换权重，不重置生命期或动量。 |
| `read_state(i)` / `write_state(i,state)` | 方法只读写 LSTM 的 `h/c`。`copy_persistent_to_host(dst)` 将全部 `max_nets` 条状态复制到调用方数组。 |
| `read_window(i)` / `write_window(i,w)` | 方法读写窗口；写操作同时更新 CPU 状态镜像，并使常驻调试批次失效。 |
| `actor_cache/critic_cache(i,t)`、`set_actor_cache/set_critic_cache(i,t,x)` | 方法按 `t % A2C_STEPS` 读写一条激活缓存；方法不检查历史是否已被覆盖。 |
| `read_ring(r,i,t)` / `write_ring(r,i,t,x)` | `r` 为 `Debug::Ring::{reward,value,advantage}`；一项数据为 `float`。价值环深为 `A2C_STEPS+1`，其他两环深为 `A2C_STEPS`。 |
| `load_active(i,aw,vw)` / `set_params(p)` | 前者设置权重、清零状态和动量、重置计数并置 ACTIVE，不执行出生流程。后者替换句柄超参。 |
| `upload_batch(in,ctrl)` | 方法上传一个可容纳整个预留种群的常驻批次；若一个通信缓冲装不下，方法拒绝执行。 |
| `update_window()`、`bootstrap()`、`compute_advantage()`、`critic_backward()`、`actor_backward()`、`critic_forward()`、`actor_forward()` | 各方法分别下发一个阶段。调用方负责输入、窗口、历史和执行顺序。`bootstrap()` 用更新前的 Critic 补窗口末端的 V，不覆盖历史激活。 |
| `prepare_window()`、`backward_networks(opt)`、`forward_networks()`、`step_resident()` | 前三者分别下发准备、反向、正常前向阶段组；后者下发完整周期。重复驱动会再次执行已上传的命令。 |
| `record_event(cudaEvent_t e)` / `wait()` | 前者在常驻计算流记录事件；后者等待本句柄的各条流完成。 |

示例：下列调用只更改槽位 0 的权重，不执行初始化，也不更改窗口。

```cpp
auto d = h.debug();
agent_gpu::AttnLstmWeights<agent_gpu::DefaultConfig> actor;
agent_gpu::AttnFcnWeights<agent_gpu::DefaultConfig> critic;
d.read_weights(0, actor, critic);
actor.bf[0] = 0.25f;
d.write_weights(0, actor, critic);
```

<a id="c-abi"></a>

## 2. C ABI v2：`attnlstm_*`

[attnlstm_api.h](../test/test-attnlstm/example/attnlstm_api.h) 是 DLL 唯一的公开头文件。它独立定义 Windows x64、`__cdecl`、自然对齐的 C 接口；DLL 调用方无需原生 CUDA 头文件。Windows 构建会自动将此头文件复制到 `<DLL dir>/include/attnlstm_api.h`。[DLL 实现](../test/test-attnlstm/example/attnlstm_dll.cu) 校验 ABI 记录与原生设备记录的布局，并在接口边界处理 C++ 异常。调用方先检查 ABI 版本和记录大小；FFI 不应使用 `pack(1)`，也不能用 32 位整数存放指针、seed 或 token。Python `ctypes` 的声明与调用见 [ABI 回归用例](../test/test-attnlstm/example/smoke_abi.py)。

### 数据结构

| 类型 | 字段、单位与取值 |
|---|---|
| `attnlstm_handle*`、`attnlstm_ticket` | 句柄为不透明指针；票据为 `uint64_t`，限定于原句柄和本步。票据 0 仅在 `acquire_output` 中表示“不指定结果”。 |
| `attnlstm_input_lease`、`attnlstm_output_lease` | 两者均含 `uint64_t token`、`uint32_t count` 和 `int32_t block_id`。前者提供可写 `inputs`、`controls` 指针；后者提供只读 `data` 指针。调用方不释放这些指针。 |
| `attnlstm_params`、`attnlstm_optimizer` | 参数字段对应 C++ `Params`，C 名称使用 `lambda_`、`mutation_probability`、`mutation_stddev`。`default_params` 写入完整默认值。 |
| `attnlstm_stats` | `uint64_t critic_updates, actor_updates; uint32_t age, status`。状态编码为 `NEW=0`、`ACTIVE=1`、`DEAD=2`。 |
| `attnlstm_info` | 记录分别报告 `abi_version`（外部调用约定）和 `implementation_version`（原生实现版本，编码 `0xMMmmpp`，例如 `0x000300` 表示 0.3.0），以及各公开记录和票据的字节数、观测与动作维度、窗口长度、Actor 更新间隔、块容量、通道数、CUDA Runtime/Driver 版本和设备数。 |

#### 每个 net 的三条通信记录（Windows x64，ABI v2）

每个块含三段独立的记录数组，不是按 net 交错排列的单一结构体。`acquire_input` 给出 INPUT 和 CTRL 的可写地址；`acquire_output` 给出 OUTPUT 的只读地址。下表偏移从**一条记录的起点**算起，单位是字节。

| 记录（方向；大小 / 对齐） | 字段（偏移：C 类型） | 含义 |
|---|---|---|
| `attnlstm_input`（H2D；544 / 4 B） | `0: float observe[128]`；`512: float inner[8]` | 观测按 `实体下标 × 8 + 特征下标` 排列。每个实体的最后一个特征为零时整槽无效，非零时按原值参与投影。空槽推荐全填零，不要填 NaN 或无穷值；`inner` 是本 net 的内部状态。 |
| `attnlstm_ctrl`（H2D；24 / 8 B） | `0: float reward`；`4: uint32_t command`；`8: int32_t net_index`；`12..15` 填充；`16: uint64_t seed` | `reward` 属于上次动作。命令为 `NONE=0`、`INITIALIZE=1`、`DISCARD=2`。初始化时亲代下标 `-1` 或自身表示 Xavier；全零记录的亲代字段是 0，不是 -1。`seed` 是出生种子。 |
| `attnlstm_output`（D2H；8 / 4 B） | `0: float act[2]` | 两个分量是采样后分别截断至 `[-1,1]` 的执行动作，调用方应直接使用有符号值；已提交块内的 DEAD 槽返回零动作。此记录不含均值、价值或更新次数。 |

**DLL 编译检查：** DLL 对 INPUT、CTRL、OUTPUT 分别断言公开 C 记录与 `DefaultConfig` 原生记录的 `sizeof` 相等。失败消息会标明记录名；大小一致时仍检查对齐、可平凡复制性、标准布局，以及各字段的偏移和类型（含数组长度）。不要通过关闭断言绕过不匹配。

**扩展字段不是仅改一个结构体。** [缓冲布局](../agent/include/attnlstm/net_memory.cuh)按原生记录的 `sizeof` 和对齐计算输入/输出区偏移、总字节数和共享内存输出区；传输也按条数乘记录大小。增加字段后，维护者还须实现字段写入，在 DLL 公开记录中同步字段，扩展布局断言、外部绑定、示例和测试，并检查新的共享内存预算。否则新字段不会自动产生有效值。改变动作记录的步长会破坏按旧步长读取输出数组的客户端，不能作为 ABI v2 的静默更新。

`initialize` 开始新生命期，清零 h/c、动量和窗口计数；该步只前向，不计转移。子代可与父代的正常训练并发，此时只保证单个权重值完整，不保证整网快照。同一步不能初始化既当亲代又当子代的槽位；自身 Xavier 不读取父权重。`discard` 当步不训练。未出生或已弃用的槽位收到 `none` 时仍为 DEAD。

### 导出函数

下表省略前缀 `attnlstm_`。除前两项外，返回类型均为 `int32_t` 状态码。`acquire_*` 的函数返回值是状态码，不是 token。成功时，输出参数中的 `lease.token` 是本次租约的不透明编号；`submit_input` 消耗输入 token 并通过 `out_ticket` 写回新的结果票据；领取动作后须以输出 token 释放租约。有效 token 非零，数值不编码地址、块号、net 下标或动作。复制结构体不会复制所有权。

| 函数（参数顺序） | 返回值或输出契约 |
|---|---|
| `abi_version(void)` | 返回 `uint32_t`，本接口值为 `2`。 |
| `last_error(void)` | 返回当前线程最近一次失败的 `const char*`；调用方在下次调用或卸载 DLL 前复制，不释放。 |
| `query_info(out,out_bytes)` | `out` 指向 `attnlstm_info`；调用方必须传 `sizeof(attnlstm_info)`（92 B）；成功时 DLL 写入全部字段，包括 `implementation_version`。88 B 旧结构和其他错误长度均返回 `INVALID_ARGUMENT`，没有兼容分支。该查询同时检查 CUDA 运行环境。 |
| `default_params(out)`；`create(networks,params,out_handle)` | 前者写入 `attnlstm_params`。后者创建固定容量的句柄，`networks:int32_t > 0`；`params=NULL` 使用默认值。 |
| `begin_step(h)`；`acquire_input(h,block_id,out_lease)` | 两者分别开启逻辑步、借入可写块。`block_id:int32_t` 从 0 起，不是首个 net 的下标。 |
| `submit_input(h,token,out_ticket)`；`abandon_input(h,token)` | 前者提交并写回非零票据；后者不执行该块。成功后原输入 token 和指针失效。 |
| `acquire_output(h,ticket,out_lease)`；`release_output(h,token)` | 前者等待结果并返回只读动作区；后者归还输出。领取同 lane 的后继前，调用方须释放前序输出。 |
| `end_step(h)`；`cancel_step(h)` | 两者分别检查正常收尾、放弃本步剩余工作。取消不回滚已提交工作。 |
| `net_stats(h,net,out)` | 可选只读诊断。`net:int32_t` 是全局下标，`out` 指向 `attnlstm_stats`。开放步内查询会失败。 |
| `destroy(h)` | DLL 销毁句柄并使全部视图和票据失效。即使排空时返回错误，句柄也已被消费，不能再用。 |

### 错误码

| 值 | 常量（前缀 `ATTNLSTM_`） | 条件或后续操作 |
|---:|---|---|
| 0 | `OK` | 操作成功。 |
| 1 | `INVALID_ARGUMENT` | 参数值、下标或 token 无效。输入校验失败时，调用方可修正同一租约后重提。 |
| 2 | `INVALID_STATE` | 当前状态不允许此操作，例如开放步内调用 `net_stats`，或有未释放输出时调用 `end_step`。 |
| 3 | `CUDA_ERROR` | CUDA 操作失败。若出错调用关联现有句柄，DLL 将其标为只能销毁。 |
| 4 | `OUT_OF_MEMORY` | DLL 将主机分配失败或容器长度错误映射到此码；CUDA 分配失败经 CUDA 错误路径返回。 |
| 5 | `INTERNAL_ERROR` | DLL 遇到编号溢出或未分类的内部错误。 |
| 6 | `NEED_COLLECT` | 当前调用需要调用方交还资源。调用方须释放输出，或先提交/放弃占用通道的输入，再重试。 |

<a id="example-cli"></a>

## 3. `attnlstm_example.exe`

[CLI 源码](../test/test-attnlstm/example/attnlstm_example.cpp)。构建目标为 `attnlstm_example`，它同时构建 DLL。EXE 编译时只使用 DLL 的公开头文件，运行时从自身目录加载 DLL，并校验导出、ABI、结构体大小、配置及 CUDA 设备。Release 部署需要同目录的 EXE/DLL、兼容 NVIDIA 驱动与设备，不需要 Python 或模型文件。

```text
attnlstm_example.exe [--file INPUT OUTPUT] [--nets N] [--seed S]
```

| 参数 | 默认值与行为 |
|---|---|
| `--file INPUT OUTPUT` | 调用方省略时，EXE 运行随机模式；提供时，EXE 回放到 EOF。输入和输出不能是同一文件。 |
| `--nets N` | 随机模式默认 `1`；文件模式省略时使用文件头的 N。显式值必须是 `[1, INT32_MAX]` 的整数；文件模式下还须匹配文件头。 |
| `--seed S` | 默认 `42`。S 是无符号 64 位整数。它设置动作采样种子，在随机模式下也用于生成示例数据。它不覆盖输入文件每行的出生种子。 |

随机模式在所有示例 net 完成首次 Actor 更新后退出。文件模式按输入步数运行。每步日志列出 `tick`、`ms`（CPU 墙钟毫秒数）、`actions`（动作记录数）、`first`（net 0 的动作）、`ops`（生命周期命令计数）与 `net0_updates`（net 0 的累计训练次数）。参见[默认随机运行的时间线](#faq-log)。

输入文件首行为 `ATTNLSTM_INPUT_V1 N`。其余行依次包含 `step net command reward parent seed`、128 个观测值、8 个内部值。命令文本为 `none`、`initialize` 或 `discard`。步号从 0 连续；每步须包含全部 N 个下标，每个下标恰好出现一次，行的顺序不限。示例拒绝缺行、重复下标、额外字段和非有限数值；至少需要一个完整步。输出首行为 `ATTNLSTM_ACTIONS_V1 N`，其后按步号及下标递增写 `step net action0 action1`。若后续输入无效，输出文件可能保留已完成前缀；退出码 0 表示成功。

```powershell
cmake --build build --config Release --target attnlstm_example
& ./build/test/test-attnlstm/Release/attnlstm_example.exe --nets 4 --seed 42
```

<a id="faq"></a>

## 附录：常见问题与原理

<a id="faq-threads"></a>

### 同一句柄能由多个 CPU 线程并发驱动吗？锁页内存不是已经“上锁”了吗？

**不能。** 例如线程 A 借块 0、线程 B 借块 1：虽然块号不同，两个调用仍要从同一组物理通道中选择空位，并修改租约标志。句柄没有用互斥锁保护这些标志，也不检查调用者的线程身份。只读诊断 `net_stats` 同样不能与提交并发。

“锁页”指操作系统保留内存页，供 CUDA 异步传输，不表示 CPU 线程互斥。CUDA stream 为同一通道的传输和计算排序；CUDA 事件标记传输完成。进程内的原子计数器只负责分配采样编号或 DLL token。这些机制都没有串行化两个 CPU 调用。

环境计算可以多线程执行。例如，一个提交线程先借入输入区，把不相交的记录区间交给工作线程填写，等所有工作线程写完后再调用 `submit()`。提交后，工作线程不能再访问原指针。另一种方式是每个线程各自创建、驱动和销毁独立句柄；GPU 是否同时执行它们的工作没有保证。

<a id="faq-lane"></a>

### 为什么 A 的输出还没读完，仍能提交 B，却有时会收到 `NEED_COLLECT`？

逻辑块号定位网络；物理通道只承载传输。CPU 可先提交块 2，再提交块 0，最终按输出租约的 `block_id` 分发动作。空块若未提交，就没有该块的传输、计算或输出；已提交块内的 DEAD 位置仍占一条记录，动作返回零。

同一通道的锁页输入区与输出区互不重叠。A 的输入上传完毕，CPU 就能填 B；A 的动作回到 CPU 后，GPU 可以计算 B。**只有 B 的动作回传必须等 A 的输出释放**，否则它会覆盖 CPU 手中仍有效的指针。因此，指定领取 B 而 A 尚未释放时，调用方须先领取并释放 A，再重试 B。如果资源被未提交的输入占用，调用方应先 `submit` 或 `abandon`。这两种情况都不是原地等待 GPU 就能解决的。

<a id="faq-end"></a>

### 同一步里有 A、B、C 三个块，`end_step` 和 `cancel_step` 有什么不同？

**`end_step` 检查调用方是否已经收好尾；`cancel_step` 放弃剩余交付，不撤销已提交的计算。** 下表描述同一个开放步，不是对三个块分别调用结束函数。

| 当前块状态 | `end_step(h)`：正常结束 | `cancel_step(h)`：取消剩余工作 |
|---|---|---|
| A 已提交，输出未领取或未释放 | 句柄拒绝结束。调用方须领取并释放输出；若已经领取，只需释放。 | 句柄等待已入队工作完成，不再交付未消费的动作。A 已执行的权重更新、h/c 和窗口推进保留。 |
| B 已借输入，只填了一半 | 句柄拒绝结束。调用方可填完并提交、收取结果，也可只放弃 B 的输入。 | B 的输入指针失效。未提交的数据不会执行。 |
| C 从未提交 | C 不影响结束，调用方无须补交。 | C 没有需要排空的工作。 |

在这个例子中，DLL 的 `end_step` 返回 `INVALID_STATE`，本步仍开放；处理完 A、B 后可重试。`cancel_step` 成功后本步已关闭，票据与租约均失效，已预留的随机编号也不回拨。若把整帧原样重跑，A 可能多走一步。对可用的空闲句柄，`cancel_step` 无操作，`end_step` 则报告状态错误。

<a id="faq-stats"></a>

### `net_stats` 和动作输出可以互相替代吗？

**两者回答的是不同的问题。** 输出租约回答“这个已提交的块在这一步产生了哪些动作”；`net_stats(h,i,&s)` 回答“槽位 i 当前处于什么状态，在本生命期更新过几次”。后者只在步外可用：句柄同步所有通道，回读一条窗口记录，不读权重、动量或梯度。

窗口中的 `W` 在下一次窗口判定时才结算上轮更新。对正常完成的业务步，`net_stats` 会把已执行但尚未计入 `W` 的本次 Critic 更新补上，再按 `ACTOR_LAG` 计算 Actor 次数。因此计数表示训练事件，不证明参数数值一定改变。弃用保留计数，重新出生清零。

若每帧都需要已提交个体的统计，将字段随动作批量返回可以省去逐个查询；但它只代表交付时的快照。未提交的块没有输出，取消的步可能没有交付，已释放的输出也不能重读。ABI v2 的 `act[2]` 不含统计字段；按需诊断保留独立入口，不能在不变更 ABI 布局的情况下直接扩大动作记录。

<a id="faq-log"></a>

### 为什么随机示例从 `tick=0` 打印到 `tick=20`？`none` 是没有执行计算吗？

随机模式使用默认窗口 `A2C_STEPS=10` 和更新间隔 `ACTOR_LAG=2`。`tick=0` 显式出生并生成第一个动作，此时还没有上一动作对应的转移。随后每步都有非零奖励：`tick=10` 收齐前十条转移，累计更新为 Critic 1 次、Actor 0 次；`tick=20` 收齐第二个窗口，累计更新为 Critic 2 次、Actor 1 次。模拟了 20 条转移，程序共提交 21 次。

`ops=none:1` 表示一条记录没有出生或弃用命令，不表示跳过网络计算。`actions=1` 表示一条含两个分量的动作记录；`first` 是采样后的动作，不是需要加和为 1 的概率。`ms` 包含主机驱动、数据传输、等待结果和 net 0 的统计查询，不能当作 GPU 前向耗时。
