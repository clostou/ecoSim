# 固定形状在线 PCA：调用和复现实验

生产实现是 [stream-pca.cuh](../../agent/include/common/stream-pca.cuh)，CUDA C++17。`State<Policy>` 不拥有设备内存；实例配置在编译期确定，指针和 stream 在调用时传递。下面只展示调用顺序，实际程序应检查每个 CUDA 返回值和异步设备状态。

```cuda
struct Policy : stream_pca::Config<5000, 32, 128, 10000, 512, 16> {
    static constexpr double step = 0.02;  // c
    static constexpr double cap = 0.1;    // c_max
};
stream_pca::State<Policy> s;
s.bytes = stream_pca::workspace_bytes(s);
cudaMalloc(&s.workspace, s.bytes);
stream_pca::initialize(s, stream);
stream_pca::warm_start(s, first512, stream); // 或由 train 跨批收集，不要二者重复提交
stream_pca::train(s, next128, stream);
stream_pca::project(s, live10000, coords, norms, ratio, nullptr, nullptr, stream);
// 状态/输出等到相应事件完成再读；最后一个使用者结束后释放 workspace。
```

模板实参依次是输入维数、子空间维数、每次训练行数、每次投影行数、热启动行数、自动发布周期。周期 0 禁用自动发布；手动 `publish` 不重置成功训练计数。一次自动发布失败不等同于训练失败，切勿把已提交的训练批重放。

## 在其他 NVIDIA GPU 上构建

`K` 是算法的矩阵阶数，不是 GPU 的计算能力。小阶数允许闭式计算或将求解矩阵驻留在线程块共享内存；不局限于测试的 2、16、32。运行大型热启动时，程序按当前设备的协作启动能力和实际占用率选择路径；不假设固定 SM 数量。不同设备的 FP64 吞吐和带宽不同，本机的加速比不自动适用。

独立测试工程接受 `CMAKE_CUDA_ARCHITECTURES`。举例：`-DCMAKE_CUDA_ARCHITECTURES="75;86;89"` 为支持这些目标的工具链构建多个架构版本；部署时应按目标卡及 CUDA Toolkit 实际支持列表选择。编译一个目标不等于已经在该架构上验证运行。

## 重现数值回归、实验与曲线

从仓库根目录执行（Windows PowerShell）：

```powershell
cmake -S test/test-stream-pca -B build/pca-perf -A x64 -DCMAKE_CUDA_ARCHITECTURES=75 -DPCA_BENCH_REFERENCES=ON
cmake --build build/pca-perf --config Release --target testStreamPca benchStreamPcaA benchStreamPcaB benchStreamPca
ctest --test-dir build/pca-perf -C Release --output-on-failure
$bin = 'build/pca-perf/Release'
$out = 'build/pca-perf/data'
python test/test-stream-pca/run_bench.py primary A B C --bin-dir $bin --out $out
python test/test-stream-pca/run_bench.py scan A C --bin-dir $bin --out $out
python test/test-stream-pca/run_bench.py audit A B C --bin-dir $bin
python test/test-stream-pca/plot_performance.py $out build/pca-perf/report
```

A 和 B 从固定 Git 提交提取，不是重新包装当前实现。只构建 C 或单测无需开启 `PCA_BENCH_REFERENCES`，也不需要 Git 历史。若安装 Nsight Systems，可以额外运行 `run_bench.py profile A B C --bin-dir ... --nsys ...`；归因用的 profiler 不参与最终时间统计。不要在同一 GPU 上同时跑测试、profiler 和正式基准。
