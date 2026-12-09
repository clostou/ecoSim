# Stream PCA Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** 在 GPU 更新、发布和投影一个动态批在线 PCA 实例，并提供可重复的独立正确性及性能验证。

**Architecture:** 单一非拥有描述符 `stream_pca::State`，单头文件分层实现 `__device__` 阶段、薄 kernel 和 stream 编排函数。持久及候选状态均在预分配 workspace；数值状态和 CUDA 提交错误分开报告。

**Tech Stack:** C++17 / CUDA 17，CMake；独立 CUDA runtime 测试程序。

**Spec:** [接口与数值设计](../specs/2026-12-09-stream-pca-design.md)

## Global Constraints

- `1≤k≤D`，批容量固定而每次 B 可变；默认 B0=512，B0≥2。
- 输入输出行主序 FP32；能量和 Gram 用 FP64；不构建 D×D 全维协方差。
- 同一实例串行入队；无设备堆，无正常路径 host 等待。跨 stream 互斥由调用方负责。
- 只新增单头文件和独立测试模块，不改现有仿真流水线或已有工作树改动。

## Review Focus

- 空批与无效容量：不越界也不推进状态。
- 跨热启动边界时尾部 NaN：整批回滚，可原样改正重试。
- 热启动有效秩 < k：补齐正交基而非重复零列。
- 近重根/对齐退化：比较投影矩阵，不依赖列符号。
- 同一帧训练后不发布：坐标和版本均不得变化。

### 1. 状态、初始化与跨批热启动

**文件：** 新建 `agent/include/common/stream-pca.cuh`、`test/test-stream-pca/CMakeLists.txt` 和 `test/test-stream-pca/unit.cu`。在仓库根执行 `cmake -S test/test-stream-pca -B build/stream-pca -A x64`，后续所有验证均使用此独立 build。

**接口：** `size_t workspace_bytes(const State&)`（无效或溢出返回零）；`cudaError_t initialize(State,cudaStream_t)`、`cudaError_t train(State,const float*,int,cudaStream_t)`。描述符包含 workspace 地址、字节容量、D/k/容量/B0、超参；提供查询设备状态和版本的只读访问途径。

- [ ] 写测试：非法维度及小于要求的 workspace 返回错误；B0=4 按 2+3 行热启动，首批不 ready，第二批使用前两行完成首版并学习剩余一行；常数样本 k=D 时验证 WᵀW≈I。最后一行 NaN 后版本不变、修复后重试得到与干净实例相同的结果。
- [ ] 构建 `testStreamPca`，确认失败在头文件/接口尚不存在。
- [ ] 实现安全 workspace 布局、初始化、设备事务状态、跨批收集、中心化薄分解与正交补全。独立测试可不经仓库顶层配置。
- [ ] 运行目标的热启动用例；提交通过的增量。

### 2. 变批 Oja 与 Polar

**文件：** 同一头文件和 unit 测试。**接口：** 完成 task 1 的 `train`；持久化实际样本时钟、迹估计、最近 η。

- [ ] 用已知初始轴和斜向 mini-batch 建立 CPU 双精度一步 oracle，比较均值和子空间投影矩阵。对比放大 10 倍的副本及一个离群点导致的步长上界；k=1,2,32,33 和 B=0。
- [ ] 运行并确认尚未实现的在线步不匹配 oracle。
- [ ] 实现旧均值中心化、迹 EMA/离群限幅、mini-batch 更新与 FP64 Gram 极收缩；分阶段并行、k=1/2 快路径、通用 k fallback；成功后提交候选状态。
- [ ] 运行所有当前单测并提交。

### 3. 显示发布与投影

**文件：** 同一头文件和 unit 测试。**接口：** `cudaError_t publish(State,cudaStream_t)`；`cudaError_t project(State,const float*,int,float* coords,float* norms,double* ratio,float* residual,double* eigenvalues,cudaStream_t)`，最后两个数据输出可空。

- [ ] 对旋转与重复谱、正交子空间、空投影和零能量输入构建断言：发布前坐标不变、发布后版本推进；显式 CPU 残差与 GPU 一致、残差垂直于显示基、ρ 为能量比，降序 Ritz 值与已知谱一致。
- [ ] 确认缺少发布/投影行为的测试失败。
- [ ] 实现快照 Procrustes、角余弦、投影矩阵漂移量、平滑和极收缩；实现投影、残差、能量归约及按需子空间谱，给公开 device 入口注明 grid/block 契约。
- [ ] 运行单测、覆盖数值退化路径并提交。

### 4. 独立性能基准与交付

**文件：** 新建 `test/test-stream-pca/bench.cu`，补充独立 CMake 的 `benchStreamPca`。**接口：** 独立可执行文件，无运行时外部数据依赖。

- [ ] 用同一公开接口建立确定性数据和 CUDA events；预热，分别测热启动、训练、发布与投影，检查异步 CUDA 错误及设备状态；打印配置、耗时和吞吐。
- [ ] 构建并运行 Release 基准，含 D=5000/k=32/B=128 和 10000 行投影；报告实测，不设设备无关时间门槛。
- [ ] `cmake --build build/stream-pca --config <cfg>` 后 `ctest --test-dir build/stream-pca -C <cfg> --output-on-failure`，分别验证 Debug 和 Release。复查目标路径 diff，独立审阅，修复并重新验证，记录未能运行的任何检查。
