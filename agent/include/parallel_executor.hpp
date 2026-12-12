/**
 * @file parallel_executor.hpp
 * @brief 定义零堆分配的块内数据并行抽象 IParallelFor、串行执行器与内置 C++17 持久线程池。
 *
 * 通过轻量栈函数视图 TaskView 分发互不重叠的 SlotRange 切片，避免每次并行调用分配 std::function；
 * 若任意工作线程抛出异常，池会等待本批所有工作线程退出临界范围后再向主调线程重抛，杜绝栈悬垂引用。
 */

#pragma once

#include "agent_types.hpp"
#include <atomic>
#include <condition_variable>
#include <cstddef>
#include <cstdint>
#include <exception>
#include <mutex>
#include <thread>
#include <vector>

namespace ecosim {
namespace agent {

/**
 * @brief 非拥有型无堆分配并行任务回调视图。
 */
struct ParallelTaskView {
    using InvokeFn = void (*)(void* ctx, SlotRange subrange, std::size_t worker_index);

    InvokeFn invoke = nullptr;
    void* ctx       = nullptr;
};

/**
 * @brief 面向块内切片的数据并行执行器抽象接口（可对接内置 ThreadPool、串行执行器或外部 OpenMP/TBB）。
 */
class IParallelFor {
public:
    virtual ~IParallelFor() = default;

    /// 硬件/逻辑并发度（含主调线程参与计数，最小为 1）。
    virtual std::size_t concurrency() const noexcept = 0;

    /// 将 [0, total_count) 按不小于 min_grain 的粒度切分并并发执行，全部完成后返回。
    virtual void execute_range(std::size_t total_count,
                               std::size_t min_grain,
                               ParallelTaskView task) = 0;

    /**
     * @brief 零分配泛型并行遍历辅助：fn 签名为 void(SlotRange) 或 void(SlotRange, std::size_t worker_id)。
     */
    template <class Fn>
    void parallel_for(std::size_t total_count, std::size_t min_grain, Fn&& fn) {
        if (total_count == 0) {
            return;
        }
        using Decayed = std::remove_reference_t<Fn>;
        Decayed* ptr  = &fn;
        ParallelTaskView view{};
        view.ctx = static_cast<void*>(ptr);
        if constexpr (std::is_invocable_v<Decayed&, SlotRange, std::size_t>) {
            view.invoke = [](void* c, SlotRange r, std::size_t wid) {
                (*static_cast<Decayed*>(c))(r, wid);
            };
        } else {
            view.invoke = [](void* c, SlotRange r, std::size_t /*wid*/) {
                (*static_cast<Decayed*>(c))(r);
            };
        }
        execute_range(total_count, min_grain == 0 ? 1 : min_grain, view);
    }
};

/**
 * @brief 零线程开销的确定性单线程串行执行器（适用于调试、小规模批次或单核基准对比）。
 */
class SerialExecutor final : public IParallelFor {
public:
    std::size_t concurrency() const noexcept override { return 1; }

    void execute_range(std::size_t total_count,
                       std::size_t /*min_grain*/,
                       ParallelTaskView task) override {
        if (total_count > 0 && task.invoke) {
            task.invoke(task.ctx, {0, total_count}, 0);
        }
    }
};

/**
 * @brief 基于原子动态分块抢占（Work-Stealing Chunking）的 C++17 持久工作线程池。
 *
 * 主调线程作为第 0 号参与者共同消费分块，后台创建 num_threads - 1 个常驻线程，
 * 兼顾缓存局部性、负载均衡与异常安全汇合。
 */
class ThreadPool final : public IParallelFor {
public:
    /// total_threads == 0 时自动采用 std::thread::hardware_concurrency()（回退为 4）。
    explicit ThreadPool(std::size_t total_threads = 0);
    ~ThreadPool() override;

    ThreadPool(const ThreadPool&)            = delete;
    ThreadPool& operator=(const ThreadPool&) = delete;

    std::size_t concurrency() const noexcept override { return total_threads_; }

    void execute_range(std::size_t total_count,
                       std::size_t min_grain,
                       ParallelTaskView task) override;

private:
    void worker_loop(std::size_t worker_index);
    void run_chunks_for_current_job(std::size_t worker_index) noexcept;

    std::size_t total_threads_ = 1;
    std::vector<std::thread> workers_{};

    std::mutex mutex_{};
    std::condition_variable cv_start_{};
    std::condition_variable cv_done_{};

    // 同一时刻限制单个主调线程在池上发起一批任务（若并发调用 execute_range 由 dispatch_mutex_ 串行化）
    std::mutex dispatch_mutex_{};

    std::uint64_t job_epoch_        = 0;
    bool stopping_                  = false;
    std::size_t job_total_          = 0;
    std::size_t job_grain_          = 1;
    ParallelTaskView current_task_{};
    std::atomic<std::size_t> next_idx_{0};
    std::size_t active_workers_     = 0;

    std::atomic<bool> has_exception_{false};
    std::mutex err_mutex_{};
    std::exception_ptr captured_exception_{nullptr};
};

} // namespace agent
} // namespace ecosim
