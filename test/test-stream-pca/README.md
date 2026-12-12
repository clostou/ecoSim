# 在线 PCA：容量、调用与复现

[生产头文件](../../agent/include/common/stream-pca.cuh)只依赖 CUDA C++17。模板规定容量，实际输入按行连续，以 `s.d` 为行跨度，不需要填充到 `max_d`。

```cuda
using Capacity = stream_pca::Config<5000, 32, 256, 10000, 512>;
stream_pca::State<Capacity> s;
s.d = 2688; s.burn = 512; s.publish_every = 16;
s.bytes = stream_pca::workspace_bytes(s);
cudaMalloc(&s.workspace, s.bytes);
stream_pca::initialize(s, stream);
stream_pca::warm_start(s, first512, 512, stream); // 或由 train 逐批收集，不能重复提交
stream_pca::train(s, batch, train_rows, stream);
stream_pca::project(s, live, live_rows, coords, norms, ratio, nullptr, nullptr, stream);
```

示例省略错误处理。检查 CUDA 返回值和设备数值状态；初始化绑定 `d`、`burn`，调 `alpha`、步长或发布频率不需重新实例化。`train(...,0)` 不消耗样本。零行投影允许空逐行指针，但需提供 ratio。每次调用保持借用缓冲区有效并以 stream/event 序列化同一 workspace。`status=5` 表示训练已提交而自动发布失败，应重试发布，不要重放训练。显示版本不变时，分块解释比可由每批 `last_proj_energy`、`last_total_energy` 分别求和后相除；不要平均各批 ratio。

默认 `STREAM_PCA_FAST_PATH=1`；设为 `0` 编译精确对照。同一程序内采用一致的宏设置以免违反 C++ 单一定义规则。`pull_diagnostics(s,&out,clear,stream)` 是显式同步点，不要在每个 kernel 后调用。`snapshot_max_bytes` 查询快照上界，`save_state` 和 `load_state` 在指定 stream 同步，面向主机字节缓冲区；稳态保存两套基、均值、角度和更新状态，收集阶段保存已提交的样本前缀。主机验证失败时原实例不变；FNV 校验用于发现损坏，并不验证来源。

[本轮实测：OldC / Exact / Fast](../../doc/benchmarks/stream-pca/handoff/report.md) · [交接审阅与适用边界](../../doc/benchmarks/stream-pca/handoff-review.md)

## 复现本轮三版本实验

```powershell
cmake -S . -B build -A x64 -DPCA_BENCH_REFERENCES=ON
cmake --build build --config Release --target testStreamPca testStreamPcaExact benchStreamPca benchStreamPcaExact benchStreamPcaOldC
ctest --test-dir build -R '^stream-pca' -C Release --output-on-failure
$bin='build/test/test-stream-pca/Release'; $raw='build/test/test-stream-pca/data'
python test/test-stream-pca/compare.py matrix --bin-dir $bin --out $raw
python test/test-stream-pca/summarize_compare.py $raw build/test/test-stream-pca/report
python test/test-stream-pca/compare.py profile --bin-dir $bin --out $raw --nsys '<path-to-nsys>'
```

只构建 PCA 而不配置整个工程时，用独立缓存目录 `cmake -S test/test-stream-pca -B build/test/stream-pca-standalone -A x64 -DPCA_BENCH_REFERENCES=ON`；后续构建、CTest、可执行文件和数据路径均使用这个独立目录，不与顶层构建生成的子目录共用缓存。

Debug 用同样的配置名构建并运行 CTest。`OldC` 的头文件从 Git 提交 `6099a032` 获取，不是当前代码关闭快路径；不构建历史对照时不需要 Git。每个形状内相邻运行三种变体；热启动预热后测 5 次，稳态 10 次预热、5 组 × 20 次，profiler 与正式计时分离。旧 A/B/C 实验保留在 [2026-12-09 报告](../../doc/benchmarks/stream-pca/report.md)。

`K` 的分档与显卡型号无关。部署可按 Toolkit 支持列表指定如 `-DCMAKE_CUDA_ARCHITECTURES="75;86;89"`。大阶热启动根据当前设备的协作启动支持及占用率选择路径，运行时间仍须在目标卡实测。
