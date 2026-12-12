/**
 * @file ruleset_backend.cpp
 * @brief RulesetBackend 外部指针直传实现（子模块不分配任何通信缓冲）。
 */

#include "ruleset_backend.hpp"
#include "ruleset/rule_engine.hpp"
#include <stdexcept>
#include <utility>

namespace ecosim {
namespace agent {

struct RulesetBackend::Impl {
    using Engine = agent_rule::RuleEngine<agent_rule::DefaultRuleConfig>;

    std::size_t chunk_size = 2048;
    Engine engine;
    std::vector<Vec2f> last_actions;
    bool step_open = false;

    static Engine::Params build_params(RulesetBackendConfig& cfg) {
        Engine::Params p{};
        p.seed        = cfg.seed;
        p.profiles    = std::move(cfg.profiles);
        p.custom_eval = cfg.custom_eval;
        return p;
    }

    Impl(int max_agents, RulesetBackendConfig cfg)
        : chunk_size(cfg.chunk_size > 0 ? cfg.chunk_size : 2048),
          engine(max_agents, build_params(cfg)),
          last_actions(static_cast<std::size_t>(max_agents > 0 ? max_agents : 0)) {}
};

RulesetBackend::RulesetBackend(int max_agents, RulesetBackendConfig config)
    : impl_(std::make_unique<Impl>(max_agents, std::move(config))) {}

RulesetBackend::~RulesetBackend() = default;

void RulesetBackend::set_slot_profile(std::size_t slot, std::uint32_t profile_index) {
    impl_->engine.set_slot_profile(slot, profile_index);
}

BackendSpec RulesetBackend::spec() const noexcept {
    BackendSpec s{};
    s.name         = "ruleset";
    s.max_agents   = static_cast<std::size_t>(impl_->engine.max_nets());
    s.chunk_size   = impl_->chunk_size;
    s.num_lanes    = 1;
    s.memory_owner = MemoryOwner::AgentModule;
    s.uses_gpu     = false;
    return s;
}

void RulesetBackend::begin_step() {
    if (impl_->step_open) {
        throw std::logic_error("RulesetBackend::begin_step step already open");
    }
    impl_->engine.begin_step();
    impl_->step_open = true;
}

void RulesetBackend::end_step() {
    if (!impl_->step_open) {
        throw std::logic_error("RulesetBackend::end_step without begin_step");
    }
    impl_->step_open = false;
}

void RulesetBackend::cancel_step() noexcept {
    impl_->step_open = false;
}

AgentDiagnostics RulesetBackend::agent_diagnostics(std::size_t slot) const {
    if (impl_->step_open) {
        throw std::logic_error("RulesetBackend::agent_diagnostics requires idle state");
    }
    const auto st = impl_->engine.net_stats(slot);
    AgentDiagnostics d{};
    d.status     = static_cast<SlotStatus>(st.status);
    d.policy_age = st.age;
    if (slot < impl_->last_actions.size() && d.status == SlotStatus::Active) {
        d.raw_action = impl_->last_actions[slot];
    }
    return d;
}

void RulesetBackend::prepare_external_lifecycles(SlotRange range, const AgentCtrl* ctrls) {
    if (!impl_->step_open) {
        throw std::logic_error("RulesetBackend::prepare_external_lifecycles requires begin_step");
    }
    impl_->engine.prepare_lifecycles(range.begin, range.size(), ctrls);
}

void RulesetBackend::evaluate_external_range(SlotRange range,
                                             const AgentInput* inputs,
                                             const AgentCtrl* /*optional_ctrls*/,
                                             AgentOutput* outputs) {
    if (!impl_->step_open) {
        throw std::logic_error("RulesetBackend::evaluate_external_range requires begin_step");
    }
    if (range.end > static_cast<std::size_t>(impl_->engine.max_nets())) {
        throw std::out_of_range("RulesetBackend::evaluate_external_range range out of bounds");
    }
    impl_->engine.evaluate_range(range.begin, range.size(), inputs, outputs);
    for (std::size_t i = 0; i < range.size(); ++i) {
        impl_->last_actions[range.begin + i] = outputs[i].as_vec();
    }
}

std::unique_ptr<IPolicyBackend> make_ruleset_backend(int max_agents, RulesetBackendConfig config) {
    return std::make_unique<RulesetBackend>(max_agents, std::move(config));
}

} // namespace agent
} // namespace ecosim
