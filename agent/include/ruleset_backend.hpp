/**
 * @file ruleset_backend.hpp
 * @brief 预设规则集智能体后端适配器（MemoryOwner::AgentModule，直接接收 agent 模块固定内存指针）。
 */

#pragma once

#include "policy_backend.hpp"
#include "ruleset/rule_config.hpp"
#include <cstddef>
#include <cstdint>
#include <memory>
#include <vector>

namespace ecosim {
namespace agent {

struct RulesetBackendConfig {
    std::uint64_t seed      = 42;
    std::size_t chunk_size  = 2048; ///< 逻辑分块大小（用于空块跳过粒度）
    std::vector<agent_rule::RuleWeights> profiles = {
        agent_rule::RuleWeights::prey_preset(),
        agent_rule::RuleWeights::predator_preset()
    };
    agent_rule::CustomRuleEvalFn custom_eval = nullptr;
};

/// 预设规则集策略后端适配器：由调用方持有固定通信内存，无内部 I/O 缓冲。
class RulesetBackend final : public IPolicyBackend {
public:
    explicit RulesetBackend(int max_agents, RulesetBackendConfig config = {});
    ~RulesetBackend() override;

    RulesetBackend(const RulesetBackend&)            = delete;
    RulesetBackend& operator=(const RulesetBackend&) = delete;

    void set_slot_profile(std::size_t slot, std::uint32_t profile_index);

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

std::unique_ptr<IPolicyBackend> make_ruleset_backend(int max_agents, RulesetBackendConfig config = {});

} // namespace agent
} // namespace ecosim
