/**
 * @file parallel_executor.cpp
 * @brief C++17 常驻工作线程池实现。
 */

#include "parallel_executor.hpp"
#include <algorithm>

namespace ecosim {
namespace agent {

ThreadPool::ThreadPool(std::size_t total_threads) {
    if (total_threads == 0) {
        const unsigned hw = std::thread::hardware_concurrency();
        total_threads     = hw > 0 ? static_cast<std::size_t>(hw) : 4u;
    }
    total_threads_ = std::max<std::size_t>(1, total_threads);
    const std::size_t bg_count = total_threads_ - 1;
    workers_.reserve(bg_count);
    for (std::size_t i = 0; i < bg_count; ++i) {
        workers_.emplace_back(&ThreadPool::worker_loop, this, i + 1);
    }
}

ThreadPool::~ThreadPool() {
    {
        std::lock_guard<std::mutex> lk(mutex_);
        stopping_ = true;
        ++job_epoch_;
    }
    cv_start_.notify_all();
    for (auto& t : workers_) {
        if (t.joinable()) {
            t.join();
        }
    }
}

void ThreadPool::execute_range(std::size_t total_count,
                               std::size_t min_grain,
                               ParallelTaskView task) {
    if (total_count == 0 || !task.invoke) {
        return;
    }
    const std::size_t safe_min_grain = std::max<std::size_t>(1, min_grain);
    if (workers_.empty() || total_count <= safe_min_grain) {
        task.invoke(task.ctx, {0, total_count}, 0);
        return;
    }

    std::lock_guard<std::mutex> dispatch_guard(dispatch_mutex_);

    // 每个参与线程划分约 4 个分块，兼顾原子争用开销与尾部负载均衡
    const std::size_t target_chunks = total_threads_ * 4;
    const std::size_t dynamic_grain = (total_count + target_chunks - 1) / target_chunks;
    const std::size_t grain         = std::max(safe_min_grain, dynamic_grain);

    {
        std::lock_guard<std::mutex> lk(mutex_);
        job_total_          = total_count;
        job_grain_          = grain;
        current_task_       = task;
        next_idx_.store(0, std::memory_order_relaxed);
        has_exception_.store(false, std::memory_order_relaxed);
        captured_exception_ = nullptr;
        active_workers_     = workers_.size();
        ++job_epoch_;
    }
    cv_start_.notify_all();

    // 主调线程作为 0 号工作者共同执行分片
    run_chunks_for_current_job(0);

    // 屏障等待所有后台线程完成本批工作，确保栈上捕获上下文安全存活
    std::exception_ptr to_rethrow = nullptr;
    {
        std::unique_lock<std::mutex> lk(mutex_);
        cv_done_.wait(lk, [this]() { return active_workers_ == 0; });
        current_task_ = {};
        to_rethrow    = captured_exception_;
        captured_exception_ = nullptr;
    }
    if (to_rethrow) {
        std::rethrow_exception(to_rethrow);
    }
}

void ThreadPool::worker_loop(std::size_t worker_index) {
    std::uint64_t seen_epoch = 0;
    for (;;) {
        {
            std::unique_lock<std::mutex> lk(mutex_);
            cv_start_.wait(lk, [this, seen_epoch]() {
                return stopping_ || job_epoch_ != seen_epoch;
            });
            if (stopping_) {
                return;
            }
            seen_epoch = job_epoch_;
        }

        run_chunks_for_current_job(worker_index);

        {
            std::lock_guard<std::mutex> lk(mutex_);
            if (--active_workers_ == 0) {
                cv_done_.notify_one();
            }
        }
    }
}

void ThreadPool::run_chunks_for_current_job(std::size_t worker_index) noexcept {
    const std::size_t total = job_total_;
    const std::size_t grain = job_grain_;
    const ParallelTaskView task = current_task_;

    for (;;) {
        if (has_exception_.load(std::memory_order_relaxed)) {
            return;
        }
        const std::size_t beg = next_idx_.fetch_add(grain, std::memory_order_relaxed);
        if (beg >= total) {
            return;
        }
        const std::size_t end = std::min(total, beg + grain);
        try {
            task.invoke(task.ctx, {beg, end}, worker_index);
        } catch (...) {
            has_exception_.store(true, std::memory_order_relaxed);
            std::lock_guard<std::mutex> err_lk(err_mutex_);
            if (!captured_exception_) {
                captured_exception_ = std::current_exception();
            }
            return;
        }
    }
}

} // namespace agent
} // namespace ecosim
