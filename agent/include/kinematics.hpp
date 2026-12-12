/**
 * @file kinematics.hpp
 * @brief 面向 AnimalPool SoA 范围并行的两阶段运动学滤波与物理碰撞结果提交接口。
 */

#pragma once

#include "agent_types.hpp"
#include "entity_pools.hpp"
#include "hyperparams.hpp"
#include "policy_backend.hpp"
#include <algorithm>
#include <cmath>
#include <stdexcept>

namespace ecosim {
namespace agent {

namespace detail {

struct DefaultKinematicsFormula {
    static inline Vec2f clamp_unit_disk(Vec2f v_o) noexcept {
        if (!std::isfinite(v_o.x) || !std::isfinite(v_o.y)) {
            return {0.f, 0.f};
        }
        const float n2 = v_o.norm_sq();
        if (n2 > 1.0f) {
            const float inv_n = 1.0f / std::sqrt(n2);
            return {v_o.x * inv_n, v_o.y * inv_n};
        }
        return v_o;
    }

    static inline Vec2f step_filtered_velocity(Vec2f desired_action,
                                               Vec2f current_vel,
                                               float stamina,
                                               const KinematicsParams& p) noexcept {
        Vec2f cmd = clamp_unit_disk(desired_action);
        if (stamina <= 0.f) {
            const float n2    = cmd.norm_sq();
            const float r_max = p.cruise_ratio;
            if (n2 > r_max * r_max) {
                cmd *= (r_max / std::sqrt(n2));
            }
        }
        const Vec2f target_v = cmd * p.v_max;
        const float keep     = 1.0f - p.alpha;
        return {
            keep * current_vel.x + p.alpha * target_v.x,
            keep * current_vel.y + p.alpha * target_v.y
        };
    }
};

} // namespace detail

/**
 * @brief 面向 AnimalPool 的范围运动学阶段抽象接口。
 */
class IKinematicsStage {
public:
    virtual ~IKinematicsStage() = default;

    /// 按范围将智能体输出滤波为试探速度写入 next_vel_x/y 与 drive_effort_sq（保持 vel_x/y 快照不变）。
    virtual void apply_actions_range(SlotRange range,
                                     AnimalPool& animals,
                                     const AgentOutput* actions,
                                     const SpeciesCatalog& catalog) const = 0;

    /// 提交物理碰撞解算后的真实位置与速度至 pos_x/y、vel_x/y（resolved_vel 传 nullptr 时采用 next_vel）。
    virtual void commit_physics_range(SlotRange range,
                                      AnimalPool& animals,
                                      const float* resolved_pos_x,
                                      const float* resolved_pos_y,
                                      const float* resolved_vel_x = nullptr,
                                      const float* resolved_vel_y = nullptr,
                                      float* out_wall_impulses = nullptr) const noexcept = 0;
};

template <class Formula = detail::DefaultKinematicsFormula>
class KinematicsStage final : public IKinematicsStage {
public:
    void apply_actions_range(SlotRange range,
                             AnimalPool& animals,
                             const AgentOutput* actions,
                             const SpeciesCatalog& catalog) const override {
        if (!actions && !range.empty()) {
            throw std::invalid_argument("KinematicsStage::apply_actions_range null actions pointer");
        }
        const std::size_t cap       = animals.capacity();
        const std::uint8_t* alive_p = animals.alive();
        const SpeciesId* sp_p       = animals.species();
        const float* stam_p         = animals.stamina();
        const float* cur_vx_p       = animals.vel_x();
        const float* cur_vy_p       = animals.vel_y();

        float* next_vx_p = animals.mutable_next_vel_x();
        float* next_vy_p = animals.mutable_next_vel_y();
        float* effort_p  = animals.mutable_drive_effort_sq();

        for (std::size_t s = range.begin; s < range.end && s < cap; ++s) {
            const std::size_t local = s - range.begin;
            if (alive_p[s] == 0u) {
                next_vx_p[s] = 0.f;
                next_vy_p[s] = 0.f;
                effort_p[s]  = 0.f;
                continue;
            }
            const KinematicsParams& kp = catalog.at(sp_p[s]).kinematics;
            const Vec2f v_next         = Formula::step_filtered_velocity(
                actions[local].as_vec(), {cur_vx_p[s], cur_vy_p[s]}, stam_p[s], kp);

            next_vx_p[s]       = v_next.x;
            next_vy_p[s]       = v_next.y;
            const float inv_vm = 1.0f / kp.v_max;
            effort_p[s]        = clampf(v_next.norm_sq() * (inv_vm * inv_vm), 0.f, 1.f);
        }
    }

    void commit_physics_range(SlotRange range,
                              AnimalPool& animals,
                              const float* resolved_pos_x,
                              const float* resolved_pos_y,
                              const float* resolved_vel_x = nullptr,
                              const float* resolved_vel_y = nullptr,
                              float* out_wall_impulses = nullptr) const noexcept override {
        const std::size_t cap       = animals.capacity();
        const std::uint8_t* alive_p = animals.alive();
        const float* next_vx_p      = animals.next_vel_x();
        const float* next_vy_p      = animals.next_vel_y();
        float* px_p                 = animals.mutable_pos_x();
        float* py_p                 = animals.mutable_pos_y();
        float* vx_p                 = animals.mutable_vel_x();
        float* vy_p                 = animals.mutable_vel_y();

        for (std::size_t s = range.begin; s < range.end && s < cap; ++s) {
            const std::size_t local = s - range.begin;
            if (alive_p[s] == 0u) {
                if (out_wall_impulses) out_wall_impulses[local] = 0.f;
                continue;
            }
            if (resolved_pos_x && resolved_pos_y) {
                px_p[s] = resolved_pos_x[local];
                py_p[s] = resolved_pos_y[local];
            }
            const float nvx = next_vx_p[s];
            const float nvy = next_vy_p[s];
            const float rvx = (resolved_vel_x && resolved_vel_y) ? resolved_vel_x[local] : nvx;
            const float rvy = (resolved_vel_x && resolved_vel_y) ? resolved_vel_y[local] : nvy;

            if (out_wall_impulses) {
                const float dvx          = nvx - rvx;
                const float dvy          = nvy - rvy;
                out_wall_impulses[local] = std::sqrt(dvx * dvx + dvy * dvy);
            }
            vx_p[s] = rvx;
            vy_p[s] = rvy;
        }
    }
};

} // namespace agent
} // namespace ecosim
