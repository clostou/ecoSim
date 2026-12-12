/**
 * @file rule_config.hpp
 * @brief 预设规则集智能体子项目（ecoSim::ruleset）的维度配置、势场/效用超参与自定义回调定义。
 *
 * 独立 CMake 子项目，不持有任何输入/输出通信缓冲，统一接收 8×16 外部观测与 8 维内部状态指针，
 * 输出期望速度 (vx, vy) ∈ [-1, 1]^2。
 */

#pragma once

#include <cstddef>
#include <cstdint>

namespace agent_rule {

template <int M_ = 16, int D_obs_ = 8, int D_inn_ = 8, int d_o_ = 2>
struct RuleConfig {
    static_assert(M_ == 16 && D_obs_ == 8 && D_inn_ == 8 && d_o_ == 2,
                  "RuleConfig IO dimensions must match global 8x16 obs + 8 inner -> 2 action contract");

    static constexpr int OBS_N     = M_;
    static constexpr int OBS_DIM   = D_obs_;
    static constexpr int INNER_DIM = D_inn_;
    static constexpr int ACT_DIM   = d_o_;
};

using DefaultRuleConfig = RuleConfig<>;

struct RuleWeights {
    float obstacle_repulse       = 1.6f;
    float obstacle_safe_dist     = 0.45f;

    float type100_attract        = -2.4f; ///< <0 逃离天敌（猎物），>0 追捕猎物（捕食者）
    float intercept_lead_gain    = 0.55f;

    float food_base_attract      = 0.6f;
    float food_hunger_attract    = 1.8f;

    float ally_cohesion_weight   = 0.20f;
    float ally_separation_dist   = 0.18f;
    float ally_separation_weight = 0.50f;
    float ally_vel_align_weight  = 0.15f;

    float sprint_urgency_gate    = 0.85f;
    float sprint_min_stamina     = 0.25f;
    float cruise_throttle        = 0.42f;

    float wander_strength        = 0.35f;
    float wander_jitter          = 0.30f;

    static constexpr RuleWeights prey_preset() noexcept {
        RuleWeights w{};
        w.obstacle_repulse      = 1.6f;
        w.type100_attract       = -2.8f;
        w.intercept_lead_gain   = 0.40f;
        w.food_base_attract     = 0.50f;
        w.food_hunger_attract   = 1.80f;
        w.ally_cohesion_weight  = 0.22f;
        w.ally_vel_align_weight = 0.20f;
        w.sprint_urgency_gate   = 0.75f;
        w.sprint_min_stamina    = 0.15f;
        w.cruise_throttle       = 0.42f;
        return w;
    }

    static constexpr RuleWeights predator_preset() noexcept {
        RuleWeights w{};
        w.obstacle_repulse       = 1.5f;
        w.type100_attract        = 2.2f;
        w.intercept_lead_gain    = 0.75f;
        w.food_base_attract      = 1.50f;
        w.food_hunger_attract    = 2.20f;
        w.ally_cohesion_weight   = 0.08f;
        w.ally_separation_dist   = 0.25f;
        w.ally_separation_weight = 0.65f;
        w.ally_vel_align_weight  = 0.10f;
        w.sprint_urgency_gate    = 1.05f;
        w.sprint_min_stamina     = 0.30f;
        w.cruise_throttle        = 0.38f;
        w.wander_strength        = 0.45f;
        return w;
    }
};

using CustomRuleEvalFn = void (*)(const float* observe,
                                  const float* inner,
                                  const RuleWeights& weights,
                                  float& io_wander,
                                  float step_rand,
                                  float out_act[2]);

} // namespace agent_rule
