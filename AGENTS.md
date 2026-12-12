# ecoSim 开发指南

ecoSim 是用 C++17/CUDA 模拟捕食者与猎物的项目：`agent/` 管实体和决策，`world/` 管环境、空间索引和仿真步进，`main/` 是独立的 SFML 图形演示。

## 构建

在仓库根目录运行 PowerShell。需要 CMake 3.18+、MSVC x64 和 CUDA Toolkit。SFML、CUTLASS 由 CMake FetchContent 使用 `external/` 离线缓存；缺依赖时先核对 CMake 声明的版本与缓存，不修改供应商源码绕过错误。

```powershell
$cfg = 'Release'
cmake -S . -B build -G "Visual Studio 16 2019" -A x64  # 首次配置；已有缓存沿用原生成器
cmake --build build --config $cfg                       # 全量构建；加 --target 名称可只构建指定目标
```

没有统一的 lint 或独立类型检查命令；以受影响目标的编译和测试为准。模块构建目录在 `build/` 下，测试产物在 `build/test/<测试项目>/$cfg/`。

## 按改动验证

先构建下列目标，再运行同一配置的测试。**CTest 不覆盖所有测试**；独立 exe 必须实际运行并检查退出码。

| 改动 | 构建目标 → 验证命令 |
|---|---|
| 实体或决策 | `testAgent` → `& "./build/test/test-agent/$cfg/testAgent.exe"` |
| 世界步进或空间查询 | `testWorld` → `& "./build/test/test-world/$cfg/testWorld.exe"` |
| 两模块间的事件、槽位或帧时序 | 加跑 `testWorldAgent` → `& "./build/test/test-world-agent/$cfg/testWorldAgent.exe"`；改前读[世界与智能体契约](doc/world-design.md)。 |
| AttnLSTM 网络或主机接口 | `testAttnUnit` → `& "./build/test/test-attnlstm/$cfg/testAttnUnit.exe"`，再运行 `cmake --build build --config $cfg --target checkAttnLstmGolden`（需 Python、NumPy 和 NVIDIA GPU）。改异步租约或 DLL 前读 [Host API](doc/attnlstm-host-api.md)。 |
| 流式 PCA | 按 [PCA 测试说明](test/test-stream-pca/README.md)构建快、慢两条路径，再运行 `ctest --test-dir build -C $cfg -R '^stream-pca' --output-on-failure`。 |

[公共日志](include/logger.hpp)只在主机端调用；设备端记录状态码，主机回收结果时再输出。改公共头文件或二进制接口，需在 Debug 和 Release 验证受影响的调用方。

## 交付边界

- 先用 `git status --short` 区分已有改动；只修改、暂存或提交本任务的文件。删除用户数据、覆盖未提交改动或破坏已发布接口前，先确认。
- 构建产物和可再生的数值基准文件留在 `build/`。清理前将需保留的实测数据按[性能归档索引](doc/benchmarks/README.md)归档；不要提交凭据或本机绝对路径。
- 收尾时报告实际执行的命令、通过或失败结果，以及未执行项和原因。构建成功或 CTest 匹配到零项都不算测试通过。
