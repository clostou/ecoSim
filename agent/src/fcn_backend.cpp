/**
 * @file fcn_backend.cpp
 * @brief FcnBackend 外部指针直传实现（MemoryOwner::AgentModule，支持多线程无锁范围评估与在线单步 A2C）。
 */

#include "fcn_backend.hpp"
#include "fcn/fcn_engine.hpp"
#include <stdexcept>

namespace ecosim {
namespace agent {

struct FcnBackend::Impl {
    using Engine = agent_fcn::FcnEngine<agent_fcn::DefaultFcnConfig>;

    std::size_t chunk_size = 2048;
    Engine engine;
    bool step_open = false;

    static Engine::Params build_params(const FcnBackendConfig& cfg) {
        Engine::Params p{};
        p.sampling          = cfg.sampling;
        p.actor             = cfg.actor_opt;
        p.critic            = cfg.critic_opt;
        p.gamma             = cfg.gamma;
        p.mutation          = cfg.mutation;
        p.enable_online_a2c = cfg.enable_online_a2c;
        return p;
    }

    Impl(int max_agents, const FcnBackendConfig& cfg)
        : chunk_size(cfg.chunk_size > 0 ? cfg.chunk_size : 2048),
          engine(max_agents, build_params(cfg)) {}
};

FcnBackend::FcnBackend(int max_agents, const FcnBackendConfig& config)
    : impl_(std::make_unique<Impl>(max_agents, config)) {}

FcnBackend::~FcnBackend() = default;

BackendSpec FcnBackend::spec() const noexcept {
    BackendSpec s{};
    s.name         = "fcn";
    s.max_agents   = static_cast<std::size_t>(impl_->engine.max_nets());
    s.chunk_size   = impl_->chunk_size;
    s.num_lanes    = 1;
    s.memory_owner = MemoryOwner::AgentModule;
    s.uses_gpu     = false;
    return s;
}

void FcnBackend::begin_step() {
    if (impl_->step_open) {
        throw std::logic_error("FcnBackend::begin_step step already open");
    }
    impl_->engine.begin_step();
    impl_->step_open = true;
}

void FcnBackend::end_step() {
    if (!impl_->step_open) {
        throw std::logic_error("FcnBackend::end_step without begin_step");
    }
    impl_->step_open = false;
}

void FcnBackend::cancel_step() noexcept {
    impl_->step_open = false;
}

AgentDiagnostics FcnBackend::agent_diagnostics(std::size_t slot) const {
    if (impl_->step_open) {
        throw std::logic_error("FcnBackend::agent_diagnostics requires idle state");
    }
    const auto st = impl_->engine.net_stats(slot);
    AgentDiagnostics d{};
    d.status               = static_cast<SlotStatus>(st.status);
    d.value_updates        = st.critic_updates;
    d.policy_updates       = st.actor_updates;
    d.policy_age           = st.age;
    d.raw_action           = {st.raw_act[0], st.raw_act[1]};
    d.has_extended_metrics = (d.status == SlotStatus::Active);
    d.value_estimate       = st.value_estimate;
    d.last_advantage       = st.last_advantage;
    d.action_log_prob      = st.action_log_prob;
    d.policy_entropy       = st.policy_entropy;
    d.weight_l2_norm       = st.weight_l2_norm;
    d.weight_abs_max       = st.weight_abs_max;
    d.last_grad_norm       = st.last_grad_norm;
    return d;
}

void FcnBackend::prepare_external_lifecycles(SlotRange range, const AgentCtrl* ctrls) {
    if (!impl_->step_open) {
        throw std::logic_error("FcnBackend::prepare_external_lifecycles requires begin_step");
    }
    impl_->engine.prepare_lifecycles(range.begin, range.size(), ctrls);
}

void FcnBackend::evaluate_external_range(SlotRange range,
                                         const AgentInput* inputs,
                                         const AgentCtrl* optional_ctrls,
                                         AgentOutput* outputs) {
    if (!impl_->step_open) {
        throw std::logic_error("FcnBackend::evaluate_external_range requires begin_step");
    }
    if (range.end > static_cast<std::size_t>(impl_->engine.max_nets())) {
        throw std::out_of_range("FcnBackend::evaluate_external_range range out of bounds");
    }
    impl_->engine.evaluate_range(range.begin, range.size(), inputs, optional_ctrls, outputs);
}

std::unique_ptr<IPolicyBackend> make_fcn_backend(int max_agents, const FcnBackendConfig& config) {
    return std::make_unique<FcnBackend>(max_agents, config);
}

} // namespace agent
} // namespace ecosim
