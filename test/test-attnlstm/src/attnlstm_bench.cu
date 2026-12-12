/**
 * attnlstm_bench.cu — AttnLSTM 性能基准测试
 *
 * 测量不同网络数量下的前向/反向吞吐量和延迟。
 *
 * Usage:
 *   cmake --build build --config Release --target testAttnLstmBench
 *   ./build/test/test-attnlstm/Release/testAttnLstmBench
 */

#include <cuda_runtime.h>
#include <cstdio>
#include <cstdlib>
#include <cmath>
#include <cstring>
#include <vector>

#include <attnlstm/net_config.cuh>
#include <attnlstm/net_memory.cuh>
#include <attnlstm/net_host.cuh>

constexpr int WARMUP_ITERS = 20;    // 预热迭代数
constexpr int TIMED_ITERS  = 100;    // 测试迭代数
constexpr int A2C_STEPS    = 10;    // (10×fwd + 1×bwd) per cycles

template<int Steps> struct BenchConfig : agent_gpu::DefaultConfig {
    static constexpr int SLOT_PER_BUF = 512; // one resident chunk covers the largest measured population
    static constexpr int A2C_STEPS = Steps, ACTOR_LAG = 1;
};
using Isolated = BenchConfig<1>;
using Cfg = BenchConfig<A2C_STEPS>;

#define CUDA_CHECK(call) \
    do { cudaError_t _e = (call); if (_e != cudaSuccess) { \
        fprintf(stderr, "CUDA error %s:%d: %s\n", __FILE__, __LINE__, cudaGetErrorString(_e)); exit(1); \
    } } while(0)

struct BenchResult {
    float fwd_us_per_net;
    float bwd_us_per_net;
    float win_us_per_net;           // rolled forwards + depth-10 backward, excluding prepare
    float combined_us_per_net;      // 10 forward + 1 backward cycle latency
    float cycle_per_s;              // cycle throughput
    float bw_gb_s;                  // effective bandwidth
};

// Resident batched inputs and nonzero rewards for the window/GAE kernels.
template<class C>
void upload_inputs(agent_gpu::AttnLstmHandle<C>& handle, int num_nets) {
    std::vector<agent_gpu::AttnInput<C>> inputs(num_nets);
    std::vector<agent_gpu::AttnCtrl<C>> ctrl(num_nets, {0.5f, agent_gpu::NetCommand::initialize});
    for (int i=0; i<num_nets; ++i) { ctrl[i].net_index=i; ctrl[i].seed=42u+i; }
    srand(1234);
    for (auto& input : inputs)
        for (float& x : input.observe) x = (float)rand() / RAND_MAX * 0.5f;
    for (auto& input : inputs)
        for (float& x : input.inner) x = (float)rand() / RAND_MAX * 0.5f;
    // Birth exactly once, outside timing. Every later prepare must advance, not rebirth.
    auto resident=handle.debug();
    resident.upload_batch(inputs.data(), ctrl.data());
    resident.prepare_window();
    resident.wait();
    for(auto& c:ctrl)c.command=agent_gpu::NetCommand::none;
    resident.upload_batch(inputs.data(), ctrl.data());
    resident.wait();
}

/// 单次测量：分配 → 初始化 → 预热 → 计时
BenchResult measure(int num_nets) {
    BenchResult r = {0};

    // ================================================================
    // Network benchmark: forward + backward in different network counts
    // ================================================================
    {
        agent_gpu::AttnLstmHandle<Isolated> handle(num_nets);
        upload_inputs(handle, num_nets);
        handle.debug().forward_networks();
        handle.debug().wait();

        // ---- Forward benchmark ----
        cudaEvent_t start, stop;
        cudaEventCreate(&start); cudaEventCreate(&stop);

        // Warmup
        for (int i = 0; i < WARMUP_ITERS; i++) {
            handle.debug().forward_networks();
            cudaDeviceSynchronize();
        }

        cudaEventRecord(start);
        for (int i = 0; i < TIMED_ITERS; i++) {
            handle.debug().forward_networks();
            handle.debug().wait();
        }
        cudaEventRecord(stop);
        cudaEventSynchronize(stop);
        float fwd_ms;
        cudaEventElapsedTime(&fwd_ms, start, stop);

        r.fwd_us_per_net   = (fwd_ms / TIMED_ITERS) * 1000.0f / num_nets;

        // ---- Backward benchmark ----
        // 先做一次前向填充缓存，再准备用于反复计时的单步窗口。
        handle.debug().forward_networks();
        cudaDeviceSynchronize();
        handle.debug().prepare_window();
        const agent_gpu::OptimizerParams opt{0.0f, 0.0f, 0.0f, 0.0f};

        for (int i = 0; i < WARMUP_ITERS; i++) {
            handle.debug().backward_networks(opt);
            cudaDeviceSynchronize();
        }

        cudaEventRecord(start);
        for (int i = 0; i < TIMED_ITERS; i++) {
            handle.debug().backward_networks(opt);
            handle.debug().wait();
        }
        cudaEventRecord(stop);
        cudaEventSynchronize(stop);
        float bwd_ms;
        cudaEventElapsedTime(&bwd_ms, start, stop);

        r.bwd_us_per_net   = (bwd_ms / TIMED_ITERS) * 1000.0f / num_nets;

        cudaEventDestroy(start); cudaEventDestroy(stop);
    }

    // ================================================================
    // A2C workload simulation: 10 forward + 1 backward per cycle
    // ================================================================
    // Allocate with enough caches for a2c_step
    agent_gpu::AttnLstmHandle<Cfg> a2c_handle(num_nets);
    upload_inputs(a2c_handle, num_nets);
    const agent_gpu::OptimizerParams opt{1e-5f, 0.9f, 0.0f, 0.0f};
    auto resident = a2c_handle.debug();
    struct Interval { cudaEvent_t start, stop; } spans[A2C_STEPS + 1];
    auto run_cycle = [&](bool time_stages) {
        for (int t = 0; t < A2C_STEPS; ++t) {
            if (time_stages) resident.record_event(spans[t].start);
            resident.forward_networks();
            if (time_stages) resident.record_event(spans[t].stop);
            // Advance the cache ring; on the final step also bootstrap and compute GAE.
            resident.prepare_window();
        }
        if (time_stages) resident.record_event(spans[A2C_STEPS].start);
        resident.backward_networks(opt);
        if (time_stages) resident.record_event(spans[A2C_STEPS].stop);
        resident.wait();
    };

    for (int w = 0; w < WARMUP_ITERS; ++w) run_cycle(false);

    // Whole workload, without per-stage event overhead.
    cudaEvent_t s, e;
    CUDA_CHECK(cudaEventCreate(&s)); CUDA_CHECK(cudaEventCreate(&e));
    resident.record_event(s);
    for (int cycle = 0; cycle < TIMED_ITERS; ++cycle) run_cycle(false);
    resident.record_event(e);
    CUDA_CHECK(cudaEventSynchronize(e));
    float total_ms;
    CUDA_CHECK(cudaEventElapsedTime(&total_ms, s, e));

    // Independent pass: only sum disjoint forward/backward intervals of real cycles.
    // Events are reused after each cycle completes; prepare never falls inside a span.
    for (auto& span : spans) {
        CUDA_CHECK(cudaEventCreate(&span.start)); CUDA_CHECK(cudaEventCreate(&span.stop));
    }
    double win_ms = 0;
    for (int cycle = 0; cycle < TIMED_ITERS; ++cycle) {
        run_cycle(true);
        for (auto& span : spans) {
            float ms;
            CUDA_CHECK(cudaEventElapsedTime(&ms, span.start, span.stop));
            win_ms += ms;
        }
    }
    for (auto& span : spans) {
        CUDA_CHECK(cudaEventDestroy(span.start)); CUDA_CHECK(cudaEventDestroy(span.stop));
    }
    r.win_us_per_net = float(win_ms * 1000.0 / TIMED_ITERS / num_nets);

    r.combined_us_per_net = (total_ms / TIMED_ITERS) * 1000.0f / num_nets;
    r.cycle_per_s = (float)TIMED_ITERS / (total_ms / 1000.0f);
    r.bw_gb_s = r.cycle_per_s * num_nets * (A2C_STEPS * (Cfg::OBS_DIM * Cfg::OBS_N + Cfg::INNER_DIM + Cfg::ACT_DIM + 1) * sizeof(float)) / 1e6f;

    cudaEventDestroy(s); cudaEventDestroy(e);

    return r;
}

/// 主函数
int main() {
    system("chcp 65001 > nul");  // Windows: UTF-8
    setvbuf(stdout, NULL, _IONBF, 0);

    CUDA_CHECK(cudaFree(0));

    int dev; cudaGetDevice(&dev);
    cudaDeviceProp prop;
    cudaGetDeviceProperties(&prop, dev);

    printf("AttnLSTM benchmark\n\nDevice\n");
    printf("  GPU: %s\n", prop.name);
    printf("  SMs: %d, max blocks/SM: %d, max warps/SM: %d\n",
           prop.multiProcessorCount,
           prop.maxBlocksPerMultiProcessor,
           prop.maxThreadsPerMultiProcessor / 32);
    using L = agent_gpu::SharedLayout<Cfg>;
    using I = agent_gpu::SharedLayout<Isolated>;
    printf("  Shared memory limit per block: %zu KiB\n", prop.sharedMemPerBlock / 1024);
    printf("\nNetwork\n");
    printf("  Observations: %d entities x %d features; inner: %d; actions: %d\n",
           Cfg::OBS_N, Cfg::OBS_DIM, Cfg::INNER_DIM, Cfg::ACT_DIM);
    printf("  Weights: %lld actor + %lld critic = %lld total\n",
           Cfg::ACTOR_PARAMS, Cfg::CRITIC_PARAMS, Cfg::NET_SIZE);
    printf("  Cache per step/network (actor/critic): %.1f/%.1f KiB\n",
           sizeof(agent_gpu::AttnLstmCache<Cfg>) / 1024.0f, sizeof(agent_gpu::AttnFcnCache<Cfg>) / 1024.0f);
    printf("\nKernel shared memory per block (actor/critic)\n");
    printf("  Forward: %.1f/%.1f KiB\n", L::ActorFwd::total / 1024.0f, L::CriticFwd::total / 1024.0f);
    printf("  Backward (N=%d): %.1f/%.1f KiB\n", Isolated::A2C_STEPS,
           I::ActorBwd::total / 1024.0f, I::CriticBwd::total / 1024.0f);
    printf("  Backward (N=%d): %.1f/%.1f KiB\n", Cfg::A2C_STEPS,
           L::ActorBwd::total / 1024.0f, L::CriticBwd::total / 1024.0f);

    // Occupancy estimation
    {
        size_t smem_per_block = L::ActorFwd::total;
        int max_blocks_by_smem = (int)(prop.sharedMemPerMultiprocessor / smem_per_block) * prop.multiProcessorCount;
        int max_blocks_by_hw = prop.maxBlocksPerMultiProcessor * prop.multiProcessorCount;
        printf("  Actor forward capacity from shared memory: %d blocks/SM, %d across device (hardware limit: %d)\n",
               (int)(prop.sharedMemPerMultiprocessor / smem_per_block), max_blocks_by_smem, max_blocks_by_hw);
    }
    printf("\nMeasurement\n");
    printf("  Resident chunk: %d slots (%d networks) per buffer\n", Cfg::SLOT_PER_BUF, Cfg::SLOT_PER_BUF * Cfg::SLOT_LENGTH);
    printf("  Iterations: %d warmup, %d timed\n", WARMUP_ITERS, TIMED_ITERS);
    printf("  A2C cycle: %d state-advancing forwards + 1 backward (BPTT, N=%d)\n", A2C_STEPS, A2C_STEPS);

    // 测试不同网络数量
    int net_counts[] = {1, 2, 4, 8, 16, 32, 64, 128, 256, 512, 1024, 2048, 4096, 8192, 16384};
    int num_tests = sizeof(net_counts) / sizeof(net_counts[0]);

    printf("  Population: %d sizes, from %d to %d networks\n", num_tests, net_counts[0], net_counts[num_tests - 1]);
    printf("\nResults (latency per network)\n");
    printf("  Fwd/Bwd: isolated single-step measurements.\n"
           "  Win: resident-stream time for %d rolled forwards + depth-%d backward, excluding prepare.\n"
           "  Workload: same cycle including window advance, bootstrap and GAE.\n", A2C_STEPS, A2C_STEPS);
    printf("\n%10s  %18s  %18s  %18s  %18s  %16s  %16s\n",
           "Nets", "Fwd Latency", "Bwd Latency", "Win Latency", "Workload Latency", "Throughput", "Bandwidth");
    printf("%10s  %18s  %18s  %18s  %18s  %16s  %16s\n",
           "", "μs", "μs", "μs", "μs", "cycle/s", "MB/s");
    printf("%10s  %18s  %18s  %18s  %18s  %16s  %16s\n",
           "------", "-------------", "-------------", "-------------", "------------------", "------------", "-----------");

    for (int i = 0; i < num_tests; i++) {
        int n = net_counts[i];
        BenchResult r = measure(n);

        printf("%10d  %18.2f  %18.2f  %18.2f  %18.2f  %16.1f  %16.1f\n",
               n,
               r.fwd_us_per_net,
               r.bwd_us_per_net,
               r.win_us_per_net,
               r.combined_us_per_net,
               r.cycle_per_s,
               r.bw_gb_s);
    }
    printf("\nDone.\n");

    return 0;
}
