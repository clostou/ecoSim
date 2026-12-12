/**
 * @file fcn_backend.hpp
 * @brief 简单前馈网络智能体后端适配器（MemoryOwner::AgentModule，接收外部固定内存裸指针）。
 */

#pragma once

#include "fcn/fcn_config.hpp"
#include "policy_backend.hpp"
#include <cstddef>
#include <memory>

namespace ecosim {
namespace agent {

struct FcnBackendConfig {
    std::size_t chunk_size = 2048; ///< 逻辑分块大小
    agent_fcn::SamplingParams sampling{};
    agent_fcn::OptimizerParams actor_opt{1.0e-3f, 0.9f, 0.0f, 1.0f};
    agent_fcn::OptimizerParams critic_opt{2.0e-3f, 0.9f, 0.0f, 1.0f};
    float gamma = 0.98f;
    agent_fcn::MutationParams mutation{0.05f, 0.03f};
    bool enable_online_a2c = true;
};

/// 前馈网络策略后端适配器：由调用方持有固定通信内存，支持多线程无锁范围评估。
class FcnBackend final : public IPolicyBackend {
public:
    explicit FcnBackend(int max_agents, const FcnBackendConfig& config = {});
    ~FcnBackend() override;

    FcnBackend(const FcnBackend&)            = delete;
    FcnBackend& operator=(const FcnBackend&) = delete;

    BackendSpec spec() const noexcept override;
    void begin_step() override;
    void end_step() override;
    void cancel_step() noexcept override;
    AgentDiagnostics agent_diagnostics(std::size_t slot) const override;

    void prepare_external_lifecycles(SlotRange range, const AgentCtrl* ctrls) override;
    void evaluate_external_range(SlotRange range,
                                 const AgentInput* inputs,
                                 const AgentCtrl* optional_ctrls,
                                 AgentOutput* outputs) override;

private:
    struct Impl;
    std::unique_ptr<Impl> impl_;
};

std::unique_ptr<IPolicyBackend> make_fcn_backend(int max_agents, const FcnBackendConfig& config = {});

} // namespace agent
} // namespace ecosim
