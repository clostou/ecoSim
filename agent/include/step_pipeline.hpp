/**
 * @file step_pipeline.hpp
 * @brief 自适应双内存所有权模式的并行与跨块流水线调度器 StepPipeline 及异步票据 AsyncPipelineTicket。
 */

#pragma once

#include "agent_types.hpp"
#include "parallel_executor.hpp"
#include "policy_backend.hpp"
#include <cstddef>
#include <stdexcept>
#include <utility>
#include <vector>

namespace ecosim {
namespace agent {

namespace detail {

/**
 * @brief 围绕 IPolicyBackend 单步生命周期的 RAII 异常安全守卫。
 */
class StepSession {
public:
    StepSession() noexcept = default;
    explicit StepSession(IPolicyBackend& backend) : backend_(&backend), active_(true) {
        backend_->begin_step();
    }

    StepSession(const StepSession&)            = delete;
    StepSession& operator=(const StepSession&) = delete;

    StepSession(StepSession&& other) noexcept
        : backend_(other.backend_), active_(other.active_) {
        other.backend_ = nullptr;
        other.active_  = false;
    }

    StepSession& operator=(StepSession&& other) noexcept {
        if (this != &other) {
            if (active_ && backend_) {
                backend_->cancel_step();
            }
            backend_       = other.backend_;
            active_        = other.active_;
            other.backend_ = nullptr;
            other.active_  = false;
        }
        return *this;
    }

    ~StepSession() noexcept {
        if (active_ && backend_) {
            backend_->cancel_step();
        }
    }

    void finish() {
        if (!active_ || !backend_) {
            throw std::logic_error("StepSession::finish on inactive session");
        }
        backend_->end_step();
        active_ = false;
    }

    void cancel() noexcept {
        if (active_ && backend_) {
            backend_->cancel_step();
            active_ = false;
        }
    }

    constexpr bool active() const noexcept { return active_; }
    IPolicyBackend& backend() const noexcept { return *backend_; }

private:
    IPolicyBackend* backend_ = nullptr;
    bool active_             = false;
};

} // namespace detail

struct PipelineOptions {
    std::size_t produce_min_grain = 64;
    std::size_t consume_min_grain = 64;
};

/**
 * @brief 两段式异步流水线挂起票据（供 World 在提交尾块后原位更新环境场以隐藏 GPU 尾块延迟）。
 */
class AsyncPipelineTicket {
public:
    AsyncPipelineTicket() = default;

    AsyncPipelineTicket(detail::StepSession&& session,
                        IParallelFor* executor,
                        std::size_t in_flight,
                        std::size_t consume_grain) noexcept
        : session_(std::move(session)),
          executor_(executor),
          arena_(nullptr),
          in_flight_(in_flight),
          consume_grain_(consume_grain) {}

    AsyncPipelineTicket(detail::StepSession&& session,
                        IParallelFor* executor,
                        AgentIoArena* arena,
                        std::vector<SlotRange>&& cpu_ranges,
                        std::size_t consume_grain) noexcept
        : session_(std::move(session)),
          executor_(executor),
          arena_(arena),
          cpu_ranges_(std::move(cpu_ranges)),
          in_flight_(cpu_ranges_.size()),
          consume_grain_(consume_grain) {}

    AsyncPipelineTicket(const AsyncPipelineTicket&)            = delete;
    AsyncPipelineTicket& operator=(const AsyncPipelineTicket&) = delete;
    AsyncPipelineTicket(AsyncPipelineTicket&&) noexcept        = default;
    AsyncPipelineTicket& operator=(AsyncPipelineTicket&&) noexcept = default;

    constexpr std::size_t pending_blocks() const noexcept { return in_flight_; }
    constexpr bool active() const noexcept { return session_.active(); }
    void cancel() noexcept {
        cpu_ranges_.clear();
        in_flight_ = 0;
        session_.cancel();
    }

    template <class ConsumeFn>
    void collect_and_finish(ConsumeFn&& consume_fn) {
        IPolicyBackend& backend = session_.backend();
        if (arena_) {
            AgentInput* in_base   = arena_->inputs();
            AgentCtrl* ctrl_base  = arena_->controls();
            AgentOutput* out_base = arena_->outputs();

            for (const SlotRange& br : cpu_ranges_) {
                if (br.empty()) continue;
                if (executor_) {
                    executor_->parallel_for(br.size(), consume_grain_, [&](SlotRange local) {
                        const SlotRange sub{br.begin + local.begin, br.begin + local.end};
                        backend.evaluate_external_range(
                            sub, in_base + sub.begin, ctrl_base + sub.begin, out_base + sub.begin);
                        consume_fn(sub, Span<const AgentOutput>(out_base + sub.begin, sub.size()));
                    });
                } else {
                    backend.evaluate_external_range(
                        br, in_base + br.begin, ctrl_base + br.begin, out_base + br.begin);
                    consume_fn(br, Span<const AgentOutput>(out_base + br.begin, br.size()));
                }
            }
            cpu_ranges_.clear();
            in_flight_ = 0;
            session_.finish();
            return;
        }

        while (in_flight_ > 0) {
            BlockOutputLease out = backend.acquire_output();
            --in_flight_;
            const SlotRange br       = out.slot_range();
            const AgentOutput* o_ptr = out.data();
            if (executor_) {
                executor_->parallel_for(br.size(), consume_grain_, [&](SlotRange local) {
                    const SlotRange sub{br.begin + local.begin, br.begin + local.end};
                    consume_fn(sub, Span<const AgentOutput>(o_ptr + local.begin, local.size()));
                });
            } else {
                consume_fn(br, out.output_span());
            }
            out.release();
        }
        session_.finish();
    }

private:
    detail::StepSession session_{};
    IParallelFor* executor_ = nullptr;
    AgentIoArena* arena_    = nullptr;
    std::vector<SlotRange> cpu_ranges_{};
    std::size_t in_flight_     = 0;
    std::size_t consume_grain_ = 64;
};

/**
 * @brief 自适应双内存所有权模式的块流水线执行器。
 */
class StepPipeline {
public:
    StepPipeline(IPolicyBackend& backend,
                 IParallelFor& executor,
                 PipelineOptions options = {})
        : backend_(backend),
          executor_(executor),
          options_(options) {
        const BackendSpec s = backend_.spec();
        if (s.memory_owner == MemoryOwner::AgentModule) {
            arena_.allocate(s.max_agents);
        }
    }

    const AgentIoArena& agent_arena() const noexcept { return arena_; }
    AgentIoArena& agent_arena() noexcept { return arena_; }

    template <class ProduceFn, class DrainConsumeFn>
    AsyncPipelineTicket submit_step(ProduceFn&& produce_fn,
                                    DrainConsumeFn&& drain_consume_fn,
                                    std::size_t* out_submitted = nullptr) {
        return submit_step(
            std::forward<ProduceFn>(produce_fn),
            std::forward<DrainConsumeFn>(drain_consume_fn),
            [](std::size_t, SlotRange) { return true; },
            out_submitted);
    }

    template <class ProduceFn, class DrainConsumeFn, class BlockFilterFn>
    AsyncPipelineTicket submit_step(ProduceFn&& produce_fn,
                                    DrainConsumeFn&& drain_consume_fn,
                                    BlockFilterFn&& block_filter_fn,
                                    std::size_t* out_submitted = nullptr) {
        const BackendSpec spec = backend_.spec();
        const std::size_t nb   = spec.num_blocks();
        detail::StepSession session(backend_);

        if (spec.memory_owner == MemoryOwner::AgentModule) {
            std::vector<SlotRange> active_blocks;
            active_blocks.reserve(nb);
            AgentInput* in_base  = arena_.inputs();
            AgentCtrl* ctrl_base = arena_.controls();

            for (std::size_t b = 0; b < nb; ++b) {
                const SlotRange br = spec.block_range(b);
                if (br.empty() || !block_filter_fn(b, br)) {
                    continue;
                }
                executor_.parallel_for(br.size(), options_.produce_min_grain, [&](SlotRange local) {
                    const SlotRange sub{br.begin + local.begin, br.begin + local.end};
                    produce_fn(sub,
                               Span<AgentInput>(in_base + sub.begin, sub.size()),
                               Span<AgentCtrl>(ctrl_base + sub.begin, sub.size()));
                });
                backend_.prepare_external_lifecycles(br, ctrl_base + br.begin);
                active_blocks.push_back(br);
            }
            if (out_submitted) {
                *out_submitted = active_blocks.size();
            }
            return AsyncPipelineTicket(
                std::move(session), &executor_, &arena_, std::move(active_blocks), options_.consume_min_grain);
        }

        std::size_t in_flight = 0;
        std::size_t submitted = 0;
        for (std::size_t b = 0; b < nb; ++b) {
            const SlotRange br = spec.block_range(b);
            if (br.empty() || !block_filter_fn(b, br)) {
                continue;
            }
            BlockInputLease in_lease;
            while (backend_.try_acquire_input(b, in_lease) == AcquireStatus::NeedCollect) {
                if (in_flight == 0) {
                    throw BackendNeedCollect("StepPipeline: backend requested NeedCollect with 0 blocks in flight");
                }
                drain_one_gpu_output(drain_consume_fn);
                --in_flight;
            }
            AgentInput* in_ptr   = in_lease.inputs();
            AgentCtrl* ctrl_ptr  = in_lease.controls();
            executor_.parallel_for(br.size(), options_.produce_min_grain, [&](SlotRange local) {
                const SlotRange sub{br.begin + local.begin, br.begin + local.end};
                produce_fn(sub,
                           Span<AgentInput>(in_ptr + local.begin, local.size()),
                           Span<AgentCtrl>(ctrl_ptr + local.begin, local.size()));
            });
            (void)in_lease.submit();
            ++in_flight;
            ++submitted;
        }
        if (out_submitted) {
            *out_submitted = submitted;
        }
        return AsyncPipelineTicket(std::move(session), &executor_, in_flight, options_.consume_min_grain);
    }

    template <class ProduceFn, class ConsumeFn>
    std::size_t execute_step(ProduceFn&& produce_fn, ConsumeFn&& consume_fn) {
        std::size_t submitted = 0;
        auto ticket           = submit_step(std::forward<ProduceFn>(produce_fn), consume_fn, &submitted);
        ticket.collect_and_finish(std::forward<ConsumeFn>(consume_fn));
        return submitted;
    }

    template <class ProduceFn, class ConsumeFn, class BlockFilterFn>
    std::size_t execute_step(ProduceFn&& produce_fn,
                             ConsumeFn&& consume_fn,
                             BlockFilterFn&& block_filter_fn) {
        std::size_t submitted = 0;
        auto ticket           = submit_step(std::forward<ProduceFn>(produce_fn),
                                  consume_fn,
                                  std::forward<BlockFilterFn>(block_filter_fn),
                                  &submitted);
        ticket.collect_and_finish(std::forward<ConsumeFn>(consume_fn));
        return submitted;
    }

    // --- 显式逐块驱动流式接口（无需回调句柄，由外部按块推送观测事件并交错执行） ---
    void begin_streaming_step() {
        if (stream_session_.active()) {
            throw std::logic_error("StepPipeline::begin_streaming_step already active");
        }
        stream_cpu_ranges_.clear();
        stream_in_flight_ = 0;
        stream_session_   = detail::StepSession(backend_);
    }

    constexpr bool is_streaming_active() const noexcept { return stream_session_.active(); }

    template <class ProduceFn, class DrainConsumeFn>
    void submit_streaming_block(std::size_t block_id,
                                ProduceFn&& produce_fn,
                                DrainConsumeFn&& drain_consume_fn) {
        if (!stream_session_.active()) {
            throw std::logic_error("StepPipeline::submit_streaming_block without begin_streaming_step");
        }
        const BackendSpec spec = backend_.spec();
        const SlotRange br     = spec.block_range(block_id);
        if (br.empty()) {
            return;
        }

        if (spec.memory_owner == MemoryOwner::AgentModule) {
            AgentInput* in_base  = arena_.inputs();
            AgentCtrl* ctrl_base = arena_.controls();
            executor_.parallel_for(br.size(), options_.produce_min_grain, [&](SlotRange local) {
                const SlotRange sub{br.begin + local.begin, br.begin + local.end};
                produce_fn(sub,
                           Span<AgentInput>(in_base + sub.begin, sub.size()),
                           Span<AgentCtrl>(ctrl_base + sub.begin, sub.size()));
            });
            backend_.prepare_external_lifecycles(br, ctrl_base + br.begin);
            stream_cpu_ranges_.push_back(br);
            return;
        }

        BlockInputLease in_lease;
        while (backend_.try_acquire_input(block_id, in_lease) == AcquireStatus::NeedCollect) {
            if (stream_in_flight_ == 0) {
                throw BackendNeedCollect("StepPipeline: NeedCollect with 0 blocks in flight");
            }
            drain_one_gpu_output(drain_consume_fn);
            --stream_in_flight_;
        }
        AgentInput* in_ptr  = in_lease.inputs();
        AgentCtrl* ctrl_ptr = in_lease.controls();
        executor_.parallel_for(br.size(), options_.produce_min_grain, [&](SlotRange local) {
            const SlotRange sub{br.begin + local.begin, br.begin + local.end};
            produce_fn(sub,
                       Span<AgentInput>(in_ptr + local.begin, local.size()),
                       Span<AgentCtrl>(ctrl_ptr + local.begin, local.size()));
        });
        (void)in_lease.submit();
        ++stream_in_flight_;
    }

    template <class ConsumeFn>
    void finish_streaming_step(ConsumeFn&& consume_fn) {
        if (!stream_session_.active()) {
            throw std::logic_error("StepPipeline::finish_streaming_step without begin_streaming_step");
        }
        const BackendSpec spec = backend_.spec();
        AsyncPipelineTicket ticket = (spec.memory_owner == MemoryOwner::AgentModule)
            ? AsyncPipelineTicket(std::move(stream_session_),
                                  &executor_,
                                  &arena_,
                                  std::move(stream_cpu_ranges_),
                                  options_.consume_min_grain)
            : AsyncPipelineTicket(std::move(stream_session_),
                                  &executor_,
                                  stream_in_flight_,
                                  options_.consume_min_grain);
        stream_in_flight_ = 0;
        ticket.collect_and_finish(std::forward<ConsumeFn>(consume_fn));
    }

    void cancel_streaming_step() noexcept {
        stream_cpu_ranges_.clear();
        stream_in_flight_ = 0;
        stream_session_.cancel();
    }

private:
    template <class ConsumeFn>
    void drain_one_gpu_output(ConsumeFn&& consume_fn) {
        BlockOutputLease out     = backend_.acquire_output();
        const SlotRange br       = out.slot_range();
        const AgentOutput* o_ptr = out.data();
        executor_.parallel_for(br.size(), options_.consume_min_grain, [&](SlotRange local) {
            const SlotRange sub{br.begin + local.begin, br.begin + local.end};
            consume_fn(sub, Span<const AgentOutput>(o_ptr + local.begin, local.size()));
        });
        out.release();
    }

    IPolicyBackend& backend_;
    IParallelFor& executor_;
    PipelineOptions options_;
    AgentIoArena arena_{};

    detail::StepSession stream_session_{};
    std::vector<SlotRange> stream_cpu_ranges_{};
    std::size_t stream_in_flight_ = 0;
};

} // namespace agent
} // namespace ecosim
