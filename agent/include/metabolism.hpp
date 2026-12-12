/**
 * @file metabolism.hpp
 * @brief 全体有机具能实体（Animal、Plant、Food）统一的内部状态演化计算式与范围并行阶段接口。
 *
 * 将三类有机实体统一在单一状态演化阶段抽象 IMetabolismStage 下：
 * - 动物（DefaultAnimalFormula）：进食传递、耐力管理、受气候与局部同类密度调制的代谢及克隆门槛、自愈、死亡转尸；
 * - 植物（DefaultPlantFormula）：被啃食扣减、障碍受迫扣能、全天候维持呼吸（含黑夜耗能）、光照阈值光合固碳、
 *   受局部植物密度调制的逻辑斯蒂无性分株、冠层密度与疏冠半径动态松弛；
 * - 食物（DefaultFoodFormula）：被进食扣减、受气候与局部尸体聚集调制的线性加比例混合腐败、坍缩半径与风化清零。
 */

#pragma once

#include "agent_types.hpp"
#include "entity_pools.hpp"
#include "hyperparams.hpp"
#include "reward.hpp"
#include <algorithm>
#include <cmath>
#include <stdexcept>

namespace ecosim {
namespace agent {

namespace detail {

/**
 * @brief 默认动物单步内部状态更新公式（含同类局部密度中观阻尼）。
 */
struct DefaultAnimalFormula {
    static inline StepFeedback step_one(float effort_speed_ratio2,
                                        float& io_reserve,
                                        float& io_health,
                                        float& io_stamina,
                                        float& io_breed,
                                        std::uint32_t& io_age,
                                        float raw_food_taken,
                                        float stamina_attack_spent,
                                        float damage_taken,
                                        float damage_dealt,
                                        float kills,
                                        float wall_normal_impulse,
                                        float env_habitability,
                                        float local_kin_density,
                                        const KinematicsParams& kp,
                                        const MetabolismParams& mp,
                                        EnergyAuditLedger& io_ledger) noexcept {
        StepFeedback fb{};
        fb.damage_dealt        = std::max(0.f, damage_dealt);
        fb.damage_taken        = std::max(0.f, damage_taken);
        fb.wall_normal_impulse = std::max(0.f, wall_normal_impulse);
        fb.kills               = std::max(0.f, kills);

        float r = std::max(0.f, io_reserve);

        // 1. 进食营养级传递与满储溢出耗散
        const float raw_food = std::max(0.f, raw_food_taken);
        if (raw_food > 0.f) {
            const float transferred = mp.eat_transfer_eta * raw_food;
            const float room        = std::max(0.f, mp.e_max - r);
            const float absorbed    = std::min(transferred, room);
            r += absorbed;
            fb.net_energy_gained = absorbed;
            io_ledger.animal_eat_net += static_cast<double>(absorbed);
            io_ledger.eat_digest_loss += static_cast<double>(raw_food - absorbed);
        } else if (r > mp.e_max) {
            io_ledger.eat_digest_loss += static_cast<double>(r - mp.e_max);
            r = mp.e_max;
        }

        // 2. 扣除攻击体力开销，随后按驱动运动强度结算体力平方消耗 / 巡航恢复
        if (stamina_attack_spent > 0.f) {
            io_stamina = clampf(io_stamina - stamina_attack_spent, 0.f, 1.f);
        }
        const float ratio2  = clampf(effort_speed_ratio2, 0.f, 1.f);
        const float cruise2 = kp.cruise_ratio * kp.cruise_ratio;
        if (ratio2 > cruise2) {
            io_stamina = clampf(io_stamina - mp.stamina_drain * ratio2, 0.f, 1.f);
        } else {
            io_stamina = clampf(io_stamina + mp.stamina_recover, 0.f, 1.f);
        }

        // 3. 受气候恶劣度与局部同类超标密度共同调制的基础代谢与运动耗能
        const float env_clamped = clampf(env_habitability, 0.f, 1.f);
        const float env_mod     = 1.0f + mp.env_harshness_gain * (1.0f - env_clamped);
        const float crowd_over  = std::max(0.f, (std::max(0.f, local_kin_density) / mp.crowd_ref_density) - 1.0f);
        const float crowd_mod   = 1.0f + mp.crowd_metabolic_gain * crowd_over;

        const float want_basal = mp.basal_cost * crowd_mod * env_mod;
        const float want_move  = mp.move_cost * ratio2 * env_mod;
        const float want_tot   = want_basal + want_move;
        const float actual_met = std::min(r, want_tot);
        r -= actual_met;
        fb.metabolic_cost = actual_met;

        const float basal_share = (want_tot > 0.f) ? (actual_met * (want_basal / want_tot)) : 0.f;
        const float move_share  = actual_met - basal_share;
        io_ledger.animal_basal_loss += static_cast<double>(basal_share);
        io_ledger.animal_move_loss += static_cast<double>(move_share);

        // 4. 受击扣血、饥饿掉血与耗能自愈
        float hp = clampf(io_health - fb.damage_taken, 0.f, 1.f);
        if (r <= 0.f) {
            r  = 0.f;
            hp = std::max(0.f, hp - mp.starve_damage);
        } else if (hp > 0.f && hp < 1.0f && (r / mp.e_max) > mp.heal_reserve_threshold) {
            const float want_dh   = std::min(1.0f - hp, mp.heal_rate);
            const float max_dh    = r / mp.heal_energy_kappa;
            const float actual_dh = std::min(want_dh, max_dh);
            const float heal_e    = actual_dh * mp.heal_energy_kappa;
            hp                    = std::min(1.0f, hp + actual_dh);
            r                     = std::max(0.f, r - heal_e);
            io_ledger.animal_heal_loss += static_cast<double>(heal_e);
        }

        // 5. 寿命递进与死亡转尸结算
        ++io_age;
        if (hp <= 0.f || io_age >= mp.age_max) {
            const float corpse_e = mp.corpse_transfer_eta * r;
            io_ledger.death_corpse_loss += static_cast<double>(r - corpse_e);
            r                = 0.f;
            hp               = 0.f;
            io_breed         = 0.f;
            fb.alive         = false;
            fb.died          = true;
            fb.corpse_energy = corpse_e;
            io_reserve       = 0.f;
            io_health        = 0.f;
            return fb;
        }

        // 6. 受局部同类密度制约的单父无性克隆（过密时上调所需能量门槛）
        const float eff_breed_thresh = clampf(
            mp.breed_reserve_threshold + mp.crowd_breed_shift * crowd_over, 0.f, 0.98f);
        if ((r / mp.e_max) > eff_breed_thresh && hp >= mp.breed_min_health) {
            io_breed += mp.breed_rate;
            if (io_breed >= 1.0f) {
                io_breed            = 0.f;
                const float split_e = mp.breed_split_beta * r;
                r -= split_e;
                const float child_e = mp.breed_transfer_eta * split_e;
                io_ledger.animal_breed_loss += static_cast<double>(split_e - child_e);
                fb.bred          = true;
                fb.child_reserve = child_e;
            }
        } else {
            io_breed = clampf(io_breed, 0.f, 1.f);
        }

        io_reserve = r;
        io_health  = hp;
        return fb;
    }
};

/**
 * @brief 默认植物范围状态更新公式（全天候维持呼吸、光合启动阈值、障碍限损、逻辑斯蒂限密扩张与双半径松弛）。
 */
struct DefaultPlantFormula {
    static inline void update_range(SlotRange range,
                                    PlantPool& plants,
                                    const EntityStepEnv& env,
                                    const PlantParams& params,
                                    const ContactEvalContext* contacts_ctx,
                                    LocalPlantEvents* out_events,
                                    EnergyAuditLedger* out_ledger) {
        const std::size_t beg = range.begin;
        const std::size_t end = std::min<std::size_t>(range.end, plants.high_water_mark());
        if (beg >= end) {
            return;
        }

        const std::uint8_t* __restrict alive_p = plants.alive();
        const float* __restrict px_p           = plants.pos_x();
        const float* __restrict py_p           = plants.pos_y();
        float* __restrict res_p                = plants.mutable_reserve();
        float* __restrict den_p                = plants.mutable_density();
        float* __restrict spr_p                = plants.mutable_spread_accum();
        float* __restrict rad_p                = plants.mutable_radius();

        const float* eaten_arr = (contacts_ctx && !contacts_ctx->plant_eaten_raw.empty())
                                     ? contacts_ctx->plant_eaten_raw.data()
                                     : nullptr;
        const std::size_t eaten_n = contacts_ctx ? contacts_ctx->plant_eaten_raw.size() : 0;

        const std::uint8_t* obs_arr = (contacts_ctx && !contacts_ctx->plant_obs_mask.empty())
                                          ? contacts_ctx->plant_obs_mask.data()
                                          : nullptr;
        const std::size_t obs_n = contacts_ctx ? contacts_ctx->plant_obs_mask.size() : 0;

        const float e_max       = params.e_max;
        const float inv_emax    = 1.0f / e_max;
        const float phi_light   = clampf((env.day_tick - params.light_threshold) /
                                             std::max(1.0e-6f, 1.0f - params.light_threshold),
                                         0.f,
                                         1.f);
        const float g_rate      = params.growth_energy_rate;
        const float k_sat       = params.growth_saturation;
        const float resp_b      = params.respire_basal_rate;
        const float resp_m      = params.respire_mass_rate;
        const float obs_wither  = params.obstacle_wither_rate;
        const float obs_s_decay = params.obstacle_spread_decay;
        const float inv_rhomax  = 1.0f / params.max_local_density;
        const float spr_thresh  = params.spread_threshold;
        const float spr_rate    = params.spread_rate;
        const float split_beta  = params.spread_split_beta;
        const float trans_eta   = params.spread_transfer_eta;

        const bool has_slot_env   = (env.plant_env.size() >= end);
        const bool has_clim_grid  = !env.climate_grid.empty();
        const bool has_dens_grid  = !env.plant_density.empty();

        double sum_photo     = 0.0;
        double sum_eaten     = 0.0;
        double sum_overflow  = 0.0;
        double sum_env_limit = 0.0;
        double sum_thermal   = 0.0;

        // 第一趟：无分支掩码推进啃食扣减、障碍受迫扣能、昼夜呼吸耗散、光合固碳与逻辑斯蒂扩张累积
        for (std::size_t i = beg; i < end; ++i) {
            const float mask = static_cast<float>(alive_p[i]);
            const float px   = px_p[i];
            const float py   = py_p[i];

            float raw_env = 1.0f;
            if (has_slot_env) {
                raw_env = env.plant_env[i];
            } else if (has_clim_grid) {
                raw_env = env.climate_grid.sample(px, py, 0u, 1.0f);
            }
            const float env_i  = clampf(raw_env, 0.f, 1.f);
            const float rho_p  = has_dens_grid ? std::max(0.f, env.plant_density.sample(px, py, 0u, 0.f)) : 0.f;
            const float logit  = 1.0f - clampf(rho_p * inv_rhomax, 0.f, 1.f);

            // 静态地理障碍接触与存活植株间根茎重叠共享瞬时受迫掩码 m_obs（重叠解除后剩余植株自然恢复光合）
            const float m_obs  = (obs_arr && i < obs_n) ? static_cast<float>(obs_arr[i] != 0u) * mask : 0.f;
            const float free_m = (1.0f - m_obs) * mask;

            float r = res_p[i] * mask;
            if (eaten_arr && i < eaten_n) {
                const float eaten = std::min(r, eaten_arr[i] * mask);
                r                 = std::max(0.f, r - eaten);
                sum_eaten += static_cast<double>(eaten);
            }

            // 地理障碍受迫扣能 -> 物理/环境限制损失
            const float obs_loss = std::min(r, m_obs * obs_wither);
            r -= obs_loss;
            sum_env_limit += static_cast<double>(obs_loss);

            // 全天候（含黑夜）基础与生物量维持呼吸 -> 生理热耗散损失
            const float e_hat_pre = clampf(r * inv_emax, 0.f, 1.f);
            const float resp_loss = std::min(r, mask * (resp_b + resp_m * e_hat_pre));
            r -= resp_loss;
            sum_thermal += static_cast<double>(resp_loss);

            // 超出光照启动阈值时的光合固碳与满储溢出
            const float e_hat    = clampf(r * inv_emax, 0.f, 1.f);
            const float d_photo  = free_m * g_rate * (phi_light * env_i) * (1.0f - k_sat * e_hat);
            const float raw_next = r + d_photo;
            const float next_r   = std::min(e_max, raw_next);
            const float overflow = std::max(0.f, raw_next - e_max);

            res_p[i] = next_r;
            sum_photo += static_cast<double>(d_photo);
            sum_overflow += static_cast<double>(overflow);

            const float can_spread = (next_r * inv_emax >= spr_thresh) ? 1.0f : 0.0f;
            const float next_spr   = spr_p[i] + free_m * spr_rate * env_i * logit * can_spread - m_obs * obs_s_decay;
            spr_p[i]               = std::max(0.f, next_spr) * mask;
        }

        // 第二趟：处理分株触发、枯萎清零与存活植株的疏冠观测半径松弛
        for (std::size_t i = beg; i < end; ++i) {
            if (alive_p[i] == 0u) {
                continue;
            }
            if (spr_p[i] >= 1.0f) {
                spr_p[i]            = 0.f;
                const float split_e = split_beta * res_p[i];
                res_p[i] -= split_e;
                const float child_e = trans_eta * split_e;
                // 无性分株传递损耗 (1 - η_spread) -> 生理热耗散损失
                sum_thermal += static_cast<double>(split_e - child_e);
                if (out_events) {
                    out_events->spawns.push_back(
                        PlantSpawnEvent{static_cast<std::uint32_t>(i), px_p[i], py_p[i], child_e});
                } else {
                    sum_env_limit += static_cast<double>(child_e);
                }
            }

            if (res_p[i] <= params.wither_eps) {
                // 残株枯萎清零能量 -> 生理热耗散损失
                sum_thermal += static_cast<double>(std::max(0.f, res_p[i]));
                res_p[i] = 0.f;
                den_p[i] = 0.f;
                rad_p[i] = params.min_radius;
                if (out_events) {
                    out_events->withered_slots.push_back(static_cast<std::uint32_t>(i));
                }
                continue;
            }

            const float e_hat      = clampf(res_p[i] * inv_emax, 0.f, 1.f);
            const float rho_target = std::pow(e_hat, params.canopy_exponent);
            const float rho_next   = (1.0f - params.canopy_relax_rate) * den_p[i] +
                                     params.canopy_relax_rate * rho_target;
            den_p[i]               = clampf(rho_next, 0.f, 1.f);
            rad_p[i]               = params.min_radius + (params.max_radius - params.min_radius) * den_p[i];
        }

        if (out_ledger) {
            out_ledger->photosynthesis_in += sum_photo;
            out_ledger->plant_eaten_raw += sum_eaten;
            out_ledger->plant_overflow_loss += sum_overflow;
            out_ledger->plant_env_limit_loss += sum_env_limit;
            out_ledger->plant_thermal_loss += sum_thermal;
        }
    }
};

/**
 * @brief 默认食物/尸体范围状态更新公式（进食扣减、受气候与局部聚集调制的混合腐败及坍缩半径）。
 */
struct DefaultFoodFormula {
    static inline void update_range(SlotRange range,
                                    FoodPool& foods,
                                    const EntityStepEnv& env,
                                    const CorpseParams& params,
                                    const ContactEvalContext* contacts_ctx,
                                    LocalFoodEvents* out_events,
                                    EnergyAuditLedger* out_ledger) {
        double sum_eaten = 0.0;
        double sum_decay = 0.0;

        const float* eaten_arr = (contacts_ctx && !contacts_ctx->food_eaten_raw.empty())
                                     ? contacts_ctx->food_eaten_raw.data()
                                     : nullptr;
        const std::size_t eaten_n = contacts_ctx ? contacts_ctx->food_eaten_raw.size() : 0;

        const float* px_p          = foods.pos_x();
        const float* py_p          = foods.pos_y();
        const float* decay_col     = foods.decay_rate();
        float* res_p               = foods.mutable_reserve();
        float* rad_p               = foods.mutable_radius();
        std::uint32_t* ticks_p     = foods.mutable_ticks_left();

        const bool has_slot_env  = (env.food_env.size() >= range.end);
        const bool has_clim_grid = !env.climate_grid.empty();
        const bool has_dens_grid = !env.food_density.empty();
        const float inv_ref      = 1.0f / std::max(1.0e-6f, params.ref_energy);

        foods.slot_columns().for_each_alive(range, [&](std::uint32_t s) {
            float r = res_p[s];
            if (eaten_arr && s < eaten_n) {
                const float eaten = std::min(r, eaten_arr[s]);
                r                 = std::max(0.f, r - eaten);
                sum_eaten += static_cast<double>(eaten);
            }

            const float fx = px_p[s];
            const float fy = py_p[s];
            float raw_env  = 1.0f;
            if (has_slot_env) {
                raw_env = env.food_env[s];
            } else if (has_clim_grid) {
                raw_env = env.climate_grid.sample(fx, fy, 0u, 1.0f);
            }
            const float env_f      = clampf(raw_env, 0.f, 1.f);
            const float rho_f      = has_dens_grid ? std::max(0.f, env.food_density.sample(fx, fy, 0u, 0.f)) : 0.f;
            const float crowd_over = std::max(0.f, (rho_f / params.crowd_ref_density) - 1.0f);
            const float psi        = (1.0f + params.env_decay_gain * env_f) *
                                     (1.0f + params.crowd_decay_gain * crowd_over);

            const float c_lin   = decay_col[s] > 0.f ? decay_col[s] : params.decay_energy_rate;
            const float d_decay = std::min(r, psi * (c_lin + params.decay_prop_rate * r));
            r -= d_decay;
            sum_decay += static_cast<double>(d_decay);

            if (ticks_p[s] > 0u) {
                --ticks_p[s];
                if (ticks_p[s] == 0u && r > 0.f) {
                    sum_decay += static_cast<double>(r);
                    r = 0.f;
                }
            }

            if (r <= params.expire_eps) {
                sum_decay += static_cast<double>(std::max(0.f, r));
                r        = 0.f;
                rad_p[s] = params.min_radius;
                if (out_events) {
                    out_events->expired_slots.push_back(s);
                }
            } else {
                const float e_hat = clampf(r * inv_ref, 0.f, 1.f);
                rad_p[s]          = params.min_radius + (params.max_radius - params.min_radius) * std::sqrt(e_hat);
            }
            res_p[s] = r;
        });

        if (out_ledger) {
            out_ledger->food_eaten_raw += sum_eaten;
            out_ledger->corpse_decay_loss += sum_decay;
        }
    }
};

} // namespace detail

/**
 * @brief 全体有机具能实体（Animal / Plant / Food）统一的内部状态演化阶段接口。
 */
class IMetabolismStage {
public:
    virtual ~IMetabolismStage() = default;

    virtual void update_animals_range(SlotRange range,
                                      AnimalPool& animals,
                                      const EntityStepEnv& env,
                                      const SpeciesCatalog& catalog,
                                      const detail::ContactEvalContext* contacts_ctx = nullptr,
                                      const IRewardStage* optional_reward_stage = nullptr,
                                      detail::LocalAnimalEvents* out_events = nullptr,
                                      EnergyAuditLedger* out_ledger = nullptr) const = 0;

    virtual void update_plants_range(SlotRange range,
                                     PlantPool& plants,
                                     const EntityStepEnv& env,
                                     const PlantParams& params,
                                     const detail::ContactEvalContext* contacts_ctx = nullptr,
                                     detail::LocalPlantEvents* out_events = nullptr,
                                     EnergyAuditLedger* out_ledger = nullptr) const = 0;

    virtual void update_foods_range(SlotRange range,
                                    FoodPool& foods,
                                    const EntityStepEnv& env,
                                    const CorpseParams& params,
                                    const detail::ContactEvalContext* contacts_ctx = nullptr,
                                    detail::LocalFoodEvents* out_events = nullptr,
                                    EnergyAuditLedger* out_ledger = nullptr) const = 0;
};

template <class AnimalFormula = detail::DefaultAnimalFormula,
          class PlantFormula  = detail::DefaultPlantFormula,
          class FoodFormula   = detail::DefaultFoodFormula>
class MetabolismStage final : public IMetabolismStage {
public:
    void update_animals_range(SlotRange range,
                              AnimalPool& animals,
                              const EntityStepEnv& env,
                              const SpeciesCatalog& catalog,
                              const detail::ContactEvalContext* contacts_ctx = nullptr,
                              const IRewardStage* optional_reward_stage = nullptr,
                              detail::LocalAnimalEvents* out_events = nullptr,
                              EnergyAuditLedger* out_ledger = nullptr) const override {
        const std::size_t hwm = animals.high_water_mark();
        const std::size_t end = std::min<std::size_t>(range.end, hwm);

        auto raw_food_at = [&](std::size_t s) noexcept -> float {
            if (!contacts_ctx) return 0.f;
            float e = 0.f;
            if (s < contacts_ctx->animal_plant_eaten.size()) e += contacts_ctx->animal_plant_eaten[s];
            if (s < contacts_ctx->animal_food_eaten.size()) e += contacts_ctx->animal_food_eaten[s];
            return e;
        };

        if (range.begin >= end) {
            if (out_ledger && contacts_ctx) {
                for (std::size_t s = range.begin; s < range.end; ++s) {
                    out_ledger->eat_digest_loss += static_cast<double>(raw_food_at(s));
                }
            }
            return;
        }

        const std::uint8_t* alive_col = animals.alive();
        const SpeciesId* sp_col       = animals.species();
        const float* px_col           = animals.pos_x();
        const float* py_col           = animals.pos_y();
        const float* rad_col          = animals.radius();
        const float* vx_col           = animals.vel_x();
        const float* vy_col           = animals.vel_y();
        const float* nvx_col          = animals.next_vel_x();
        const float* nvy_col          = animals.next_vel_y();
        const float* effort_col       = animals.drive_effort_sq();

        float* res_col     = animals.mutable_reserve();
        float* hp_col      = animals.mutable_health();
        float* stam_col    = animals.mutable_stamina();
        float* breed_col   = animals.mutable_breed();
        std::uint32_t* age = animals.mutable_age();
        float* rwd_col     = animals.mutable_pending_reward();

        const bool has_slot_env  = (env.animal_env.size() >= end);
        const bool has_clim_grid = !env.climate_grid.empty();
        const bool has_kin_grid  = !env.animal_density.empty();

        RewardStage<detail::DefaultRewardFormula> default_reward{};
        const IRewardStage& rwd_stage = optional_reward_stage ? *optional_reward_stage : default_reward;

        EnergyAuditLedger local_ledger{};

        for (std::size_t s = range.begin; s < range.end; ++s) {
            const float raw_eaten = raw_food_at(s);
            if (s >= end || alive_col[s] == 0u) {
                if (raw_eaten > 0.f) {
                    local_ledger.eat_digest_loss += static_cast<double>(raw_eaten);
                }
                continue;
            }

            const float stam_spent = (contacts_ctx && s < contacts_ctx->animal_stamina_spent.size())
                                         ? contacts_ctx->animal_stamina_spent[s]
                                         : 0.f;
            const float dmg_taken  = (contacts_ctx && s < contacts_ctx->animal_damage_taken.size())
                                         ? contacts_ctx->animal_damage_taken[s]
                                         : 0.f;
            const float dmg_dealt  = (contacts_ctx && s < contacts_ctx->animal_damage_dealt.size())
                                         ? contacts_ctx->animal_damage_dealt[s]
                                         : 0.f;
            const float kills      = (contacts_ctx && s < contacts_ctx->animal_kills.size())
                                         ? contacts_ctx->animal_kills[s]
                                         : 0.f;

            const float ax     = px_col[s];
            const float ay     = py_col[s];
            const SpeciesId sp = sp_col[s];

            float env_val = 1.0f;
            if (has_slot_env) {
                env_val = env.animal_env[s];
            } else if (has_clim_grid) {
                env_val = env.climate_grid.sample(ax, ay, 0u, 1.0f);
            }
            const float kin_dens = has_kin_grid
                                       ? env.animal_density.sample(ax, ay, static_cast<std::uint32_t>(sp), 0.f)
                                       : 0.f;

            const float dvx          = nvx_col[s] - vx_col[s];
            const float dvy          = nvy_col[s] - vy_col[s];
            const float wall_impulse = std::sqrt(dvx * dvx + dvy * dvy);

            const SpeciesProfile& pro          = catalog.at(sp);
            const detail::StepFeedback outcome = AnimalFormula::step_one(
                effort_col[s],
                res_col[s],
                hp_col[s],
                stam_col[s],
                breed_col[s],
                age[s],
                raw_eaten,
                stam_spent,
                dmg_taken,
                dmg_dealt,
                kills,
                wall_impulse,
                env_val,
                kin_dens,
                pro.kinematics,
                pro.metabolism,
                local_ledger);

            rwd_col[s] += rwd_stage.compute_one(outcome, pro.reward);

            if (outcome.bred) {
                if (out_events) {
                    out_events->spawns.push_back(detail::AnimalSpawnEvent{
                        static_cast<std::uint32_t>(s),
                        sp,
                        ax,
                        ay,
                        rad_col[s],
                        outcome.child_reserve
                    });
                } else {
                    local_ledger.animal_breed_loss += static_cast<double>(outcome.child_reserve);
                }
            }

            if (outcome.died) {
                if (out_events) {
                    out_events->deaths.push_back(detail::AnimalDeathEvent{
                        static_cast<std::uint32_t>(s),
                        sp,
                        ax,
                        ay,
                        rad_col[s],
                        outcome.corpse_energy
                    });
                } else {
                    local_ledger.death_corpse_loss += static_cast<double>(outcome.corpse_energy);
                }
            }
        }

        if (out_ledger) {
            *out_ledger += local_ledger;
        }
    }

    void update_plants_range(SlotRange range,
                             PlantPool& plants,
                             const EntityStepEnv& env,
                             const PlantParams& params,
                             const detail::ContactEvalContext* contacts_ctx = nullptr,
                             detail::LocalPlantEvents* out_events = nullptr,
                             EnergyAuditLedger* out_ledger = nullptr) const override {
        PlantFormula::update_range(range, plants, env, params, contacts_ctx, out_events, out_ledger);
    }

    void update_foods_range(SlotRange range,
                            FoodPool& foods,
                            const EntityStepEnv& env,
                            const CorpseParams& params,
                            const detail::ContactEvalContext* contacts_ctx = nullptr,
                            detail::LocalFoodEvents* out_events = nullptr,
                            EnergyAuditLedger* out_ledger = nullptr) const override {
        FoodFormula::update_range(range, foods, env, params, contacts_ctx, out_events, out_ledger);
    }
};

} // namespace agent
} // namespace ecosim
