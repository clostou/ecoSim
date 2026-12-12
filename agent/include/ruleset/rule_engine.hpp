/**
 * @file rule_engine.hpp
 * @brief 预设规则集智能体引擎 RuleEngine（外部固定内存指针直传，支持无锁范围并发）。
 *
 * 内部仅保存每个槽位的轻量游走状态，不分配输入/输出通信缓冲；
 * 调用方按范围传入 (inputs, outputs) 固定内存裸指针直接计算。
 */

#pragma once

#include "rule_config.hpp"
#include <cstddef>
#include <cstdint>
#include <stdexcept>
#include <type_traits>
#include <utility>
#include <vector>

namespace agent_rule {

enum class RuleStatus : std::uint32_t {
    NEW    = 0,
    ACTIVE = 1,
    DEAD   = 2
};

enum RuleCommand : std::uint32_t {
    none       = 0,
    initialize = 1,
    discard    = 2
};

template <class C = DefaultRuleConfig>
struct RuleInput {
    float observe[C::OBS_DIM * C::OBS_N];
    float inner[C::INNER_DIM];
};

template <class C = DefaultRuleConfig>
struct RuleCtrl {
    float reward;
    std::uint32_t command;
    std::int32_t net_index;
    std::uint64_t seed;
};

template <class C = DefaultRuleConfig>
struct RuleOutput {
    float act[C::ACT_DIM]; ///< act[0] = vx, act[1] = vy ∈ [-1, 1]
};

static_assert(sizeof(RuleInput<>) == 544 && alignof(RuleInput<>) == 4);
static_assert(sizeof(RuleCtrl<>) == 24 && alignof(RuleCtrl<>) == 8);
static_assert(sizeof(RuleOutput<>) == 8 && alignof(RuleOutput<>) == 4);
static_assert(std::is_standard_layout_v<RuleInput<>> && std::is_trivial_v<RuleInput<>>);
static_assert(std::is_standard_layout_v<RuleCtrl<>> && std::is_trivial_v<RuleCtrl<>>);
static_assert(std::is_standard_layout_v<RuleOutput<>> && std::is_trivial_v<RuleOutput<>>);

struct RuleStats {
    std::uint32_t age = 0;
    RuleStatus status = RuleStatus::DEAD;
};

/// 单槽位规则评估纯核函数（定义于 rule_engine.cpp）。
void evaluate_default_rule(const float* observe,
                           int obs_n,
                           int obs_dim,
                           const float* inner,
                           const RuleWeights& weights,
                           float& io_wander_angle,
                           float step_rand_sym,
                           float out_act[2]) noexcept;

template <class Config = DefaultRuleConfig>
class RuleEngine {
    using C            = Config;
    using NativeInput  = RuleInput<C>;
    using NativeCtrl   = RuleCtrl<C>;
    using NativeOutput = RuleOutput<C>;

    template <class H, class D>
    static constexpr bool compatible_wire =
        std::is_standard_layout_v<H> && std::is_trivial_v<H> &&
        sizeof(H) == sizeof(D) && alignof(H) == alignof(D);

public:
    struct Params {
        std::uint64_t seed               = 42;
        std::vector<RuleWeights> profiles = {
            RuleWeights::prey_preset(),
            RuleWeights::predator_preset()
        };
        CustomRuleEvalFn custom_eval     = nullptr;
    };

    explicit RuleEngine(int max_nets, Params options = Params{})
        : num_nets_(validate_size(max_nets)),
          params_(std::move(options)),
          slots_(num_nets_),
          newborn_epoch_(num_nets_, 0),
          parent_epoch_(num_nets_, 0) {
        if (params_.profiles.empty()) {
            params_.profiles.push_back(RuleWeights::prey_preset());
        }
    }

    int max_nets() const noexcept { return static_cast<int>(num_nets_); }

    void set_slot_profile(std::size_t slot, std::uint32_t profile_idx) {
        if (slot >= num_nets_ || profile_idx >= params_.profiles.size()) {
            throw std::out_of_range("RuleEngine::set_slot_profile index out of range");
        }
        slots_[slot].profile = profile_idx;
    }

    /// 推进全局步计数并重置本步父子冲突纪元标记（每步开始时由协调线程调用一次）。
    void begin_step() {
        if (epoch_ == UINT64_MAX) {
            throw std::overflow_error("RuleEngine epoch overflow");
        }
        ++epoch_;
        ++step_counter_;
    }

    /**
     * @brief 校验并应用生命周期控制命令（Initialize / Discard），继承父代预设档案并派生初始游走角。
     *
     * 若本步存在跨槽父子继承，须在多线程并发调用 evaluate_range() 前由单线程完成此阶段。
     */
    template <class CtrlT>
    void prepare_lifecycles(std::size_t slot_offset, std::size_t count, const CtrlT* ctrls) {
        static_assert(compatible_wire<CtrlT, NativeCtrl> &&
                          offsetof(CtrlT, reward) == offsetof(NativeCtrl, reward) &&
                          offsetof(CtrlT, command) == offsetof(NativeCtrl, command) &&
                          offsetof(CtrlT, net_index) == offsetof(NativeCtrl, net_index) &&
                          offsetof(CtrlT, seed) == offsetof(NativeCtrl, seed),
                      "Incompatible RuleEngine CtrlT layout");
        if (count == 0 || !ctrls) {
            return;
        }
        if (slot_offset > num_nets_ || count > num_nets_ - slot_offset) {
            throw std::out_of_range("RuleEngine::prepare_lifecycles range out of bounds");
        }

        // 先执行纯校验（无副作用）
        for (std::size_t i = 0; i < count; ++i) {
            const std::size_t net = slot_offset + i;
            const auto& c         = ctrls[i];
            if (c.command != RuleCommand::none &&
                c.command != RuleCommand::initialize &&
                c.command != RuleCommand::discard) {
                throw std::invalid_argument("RuleEngine unknown command");
            }
            if (!is_birth(slots_[net].status, c.command)) {
                continue;
            }
            if (parent_epoch_[net] == epoch_) {
                throw std::invalid_argument("RuleEngine: referenced parent cannot initialize in same step");
            }
            if (c.net_index == -1 || c.net_index == static_cast<std::int32_t>(net)) {
                continue;
            }
            if (c.net_index < 0 || static_cast<std::size_t>(c.net_index) >= num_nets_) {
                throw std::out_of_range("RuleEngine parent slot index out of range");
            }
            const auto p = static_cast<std::size_t>(c.net_index);
            if (newborn_epoch_[p] == epoch_ ||
                (p >= slot_offset && p < slot_offset + count &&
                 is_birth(slots_[p].status, ctrls[p - slot_offset].command))) {
                throw std::invalid_argument("RuleEngine: parent and offspring cannot both initialize in same step");
            }
        }

        for (std::size_t i = 0; i < count; ++i) {
            const std::size_t net = slot_offset + i;
            const auto& c         = ctrls[i];
            SlotState& s          = slots_[net];
            if (is_birth(s.status, c.command)) {
                newborn_epoch_[net] = epoch_;
                if (c.net_index >= 0 && c.net_index != static_cast<std::int32_t>(net)) {
                    const auto p     = static_cast<std::size_t>(c.net_index);
                    parent_epoch_[p] = epoch_;
                    s.profile        = slots_[p].profile;
                }
                s.seed         = splitmix(c.seed ^ params_.seed ^ net);
                s.wander_angle = sym_rand(s.seed) * 3.1415926535f;
                s.age          = 0;
                s.status       = RuleStatus::ACTIVE;
                s.born_epoch   = epoch_;
            } else if (c.command == RuleCommand::discard) {
                s.status = RuleStatus::DEAD;
            }
        }
    }

    /**
     * @brief 无锁范围并行评估：直接从外部固定内存指针 inputs 读取 8×16 观测与 8 维内部状态，
     *        将输出的 (vx, vy) ∈ [-1, 1]^2 写入外部固定内存指针 outputs。
     *
     * @par Thread Safety
     * 只要不同线程传入的 [slot_offset, slot_offset + count) 互不重叠，即可完全无锁并发执行。
     */
    template <class InT, class OutT>
    void evaluate_range(std::size_t slot_offset,
                        std::size_t count,
                        const InT* inputs,
                        OutT* outputs) noexcept {
        static_assert(compatible_wire<InT, NativeInput> &&
                          offsetof(InT, observe) == offsetof(NativeInput, observe) &&
                          offsetof(InT, inner) == offsetof(NativeInput, inner),
                      "Incompatible RuleEngine InT layout");
        static_assert(compatible_wire<OutT, NativeOutput> &&
                          offsetof(OutT, act) == offsetof(NativeOutput, act),
                      "Incompatible RuleEngine OutT layout");

        if (count == 0 || !inputs || !outputs) {
            return;
        }
        const std::size_t end       = (slot_offset + count <= num_nets_) ? (slot_offset + count) : num_nets_;
        const std::uint64_t step_no = step_counter_;

        for (std::size_t net = slot_offset; net < end; ++net) {
            const std::size_t i = net - slot_offset;
            SlotState& s        = slots_[net];
            OutT& out           = outputs[i];

            if (s.status != RuleStatus::ACTIVE) {
                out.act[0] = 0.f;
                out.act[1] = 0.f;
                continue;
            }

            if (s.born_epoch != epoch_ && s.age < 0xffffffffu) {
                ++s.age;
            }
            const RuleWeights& w = params_.profiles[s.profile % params_.profiles.size()];
            const float r_sym    = sym_rand(splitmix(s.seed ^ (step_no * 0x9e3779b97f4a7c15ULL)));
            const InT& in        = inputs[i];

            if (params_.custom_eval) {
                params_.custom_eval(in.observe, in.inner, w, s.wander_angle, r_sym, out.act);
            } else {
                evaluate_default_rule(
                    in.observe, C::OBS_N, C::OBS_DIM, in.inner, w, s.wander_angle, r_sym, out.act);
            }
        }
    }

    RuleStats net_stats(std::size_t slot) const {
        if (slot >= num_nets_) {
            throw std::out_of_range("RuleEngine::net_stats slot out of range");
        }
        return {slots_[slot].age, slots_[slot].status};
    }

private:
    struct SlotState {
        std::uint64_t seed       = 42;
        std::uint64_t born_epoch = 0;
        float wander_angle       = 0.f;
        std::uint32_t age        = 0;
        RuleStatus status        = RuleStatus::DEAD;
        std::uint32_t profile    = 0;
    };

    static std::size_t validate_size(int n) {
        if (n <= 0) {
            throw std::invalid_argument("RuleEngine max_nets must be > 0");
        }
        return static_cast<std::size_t>(n);
    }

    static constexpr bool is_birth(RuleStatus st, std::uint32_t cmd) noexcept {
        return cmd != RuleCommand::discard &&
               (st == RuleStatus::NEW || cmd == RuleCommand::initialize);
    }

    static constexpr std::uint64_t splitmix(std::uint64_t x) noexcept {
        x += 0x9e3779b97f4a7c15ULL;
        x = (x ^ (x >> 30)) * 0xbf58476d1ce4e5b9ULL;
        x = (x ^ (x >> 27)) * 0x94d049bb133111ebULL;
        return x ^ (x >> 31);
    }

    static constexpr float sym_rand(std::uint64_t bits) noexcept {
        return 2.0f * (static_cast<float>(bits >> 40) * (1.0f / 16777216.0f)) - 1.0f;
    }

    std::size_t num_nets_ = 0;
    Params params_{};
    std::vector<SlotState> slots_{};
    std::vector<std::uint64_t> newborn_epoch_{};
    std::vector<std::uint64_t> parent_epoch_{};
    std::uint64_t epoch_        = 0;
    std::uint64_t step_counter_ = 0;
};

} // namespace agent_rule
