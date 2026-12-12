/**
 * @file reward.hpp
 * @brief 强化学习标量奖励范围计算接口 IRewardStage 与内部单步结算反馈摘要 detail::StepFeedback。
 */

#pragma once

#include "agent_types.hpp"
#include "hyperparams.hpp"
#include <cstdint>
#include <stdexcept>

namespace ecosim {
namespace agent {

namespace detail {

/**
 * @brief 单只动物在一个时间步内完成接触结算与生理代谢后的合并内部反馈摘要。
 */
struct StepFeedback {
    bool alive                = true;
    bool bred                 = false;
    bool died                 = false;
    float child_reserve       = 0.f;
    float corpse_energy       = 0.f;
    float net_energy_gained   = 0.f;
    float metabolic_cost      = 0.f;
    float damage_dealt        = 0.f;
    float damage_taken        = 0.f;
    float wall_normal_impulse = 0.f;
    float kills               = 0.f;
};

struct DefaultRewardFormula {
    static constexpr float compute(const StepFeedback& fb, const RewardParams& rp) noexcept {
        float r = 0.f;
        if (fb.alive && !fb.died) {
            r += rp.alive_bonus;
        }
        if (fb.died) {
            r -= rp.death_penalty;
        }
        r += rp.eat_energy_scale * fb.net_energy_gained;
        r -= rp.metabolic_cost_scale * fb.metabolic_cost;
        r += rp.damage_dealt_scale * fb.damage_dealt;
        r -= rp.damage_taken_scale * fb.damage_taken;
        r -= rp.wall_collision_penalty_scale * fb.wall_normal_impulse;
        r += rp.kill_bonus * fb.kills;
        if (fb.bred) {
            r += rp.breed_bonus;
        }
        return r;
    }
};

} // namespace detail

/**
 * @brief 奖励计算阶段抽象接口（支持运行期热替换奖励塑形策略）。
 */
class IRewardStage {
public:
    virtual ~IRewardStage() = default;

    virtual float compute_one(const detail::StepFeedback& fb, const RewardParams& params) const noexcept = 0;

    virtual void compute_range(Span<const SpeciesId> species_slice,
                               Span<const detail::StepFeedback> feedback_slice,
                               const SpeciesCatalog& catalog,
                               Span<float> out_rewards) const = 0;
};

template <class Formula = detail::DefaultRewardFormula>
class RewardStage final : public IRewardStage {
public:
    float compute_one(const detail::StepFeedback& fb, const RewardParams& params) const noexcept override {
        return Formula::compute(fb, params);
    }

    void compute_range(Span<const SpeciesId> species_slice,
                       Span<const detail::StepFeedback> feedback_slice,
                       const SpeciesCatalog& catalog,
                       Span<float> out_rewards) const override {
        if (feedback_slice.size() < species_slice.size() || out_rewards.size() < species_slice.size()) {
            throw std::invalid_argument("RewardStage::compute_range buffer size mismatch");
        }
        for (std::size_t i = 0; i < species_slice.size(); ++i) {
            out_rewards[i] = Formula::compute(feedback_slice[i], catalog.at(species_slice[i]).reward);
        }
    }
};

} // namespace agent
} // namespace ecosim
