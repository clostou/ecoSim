/**
 * @file perception.hpp
 * @brief 基于观测事件 ObservationEvent[]，跨三大实体池并行组装 8×16 观测与 8 维内部状态。
 */

#pragma once

#include "agent_types.hpp"
#include "entity_pools.hpp"
#include "hyperparams.hpp"
#include "policy_backend.hpp"
#include <algorithm>
#include <cmath>
#include <cstring>
#include <stdexcept>
#include <vector>

namespace ecosim {
namespace agent {

namespace detail {

/**
 * @brief 按逻辑块将无序 ObservationEvent 序列索引为每槽连续切片的内部 CSR 结构。
 */
struct ObservationIndexCSR {
    SlotRange block_range{0, 0};
    std::vector<std::uint32_t> offsets{};
    std::vector<ObservationEvent> events{};
    std::vector<std::uint32_t> cursor_{};

    void build(SlotRange br, Span<const ObservationEvent> raw_events, const AnimalPool& animals) {
        block_range          = br;
        const std::size_t n  = br.size();
        const std::size_t hm = animals.high_water_mark();
        offsets.assign(n + 1, 0u);
        if (n == 0 || raw_events.empty()) {
            events.clear();
            return;
        }

        for (const ObservationEvent& e : raw_events) {
            if (e.observer_slot >= br.begin && e.observer_slot < br.end &&
                e.observer_slot < hm && animals.alive()[e.observer_slot] != 0u) {
                ++offsets[e.observer_slot - br.begin + 1];
            }
        }
        for (std::size_t i = 1; i <= n; ++i) {
            offsets[i] += offsets[i - 1];
        }
        events.resize(offsets[n]);
        cursor_.assign(offsets.begin(), offsets.begin() + n);

        for (const ObservationEvent& e : raw_events) {
            if (e.observer_slot >= br.begin && e.observer_slot < br.end &&
                e.observer_slot < hm && animals.alive()[e.observer_slot] != 0u) {
                const std::size_t idx  = e.observer_slot - br.begin;
                events[cursor_[idx]++] = e;
            }
        }
    }

    Span<const ObservationEvent> for_slot(std::size_t slot) const noexcept {
        if (slot < block_range.begin || slot >= block_range.end) {
            return {};
        }
        const std::size_t idx = slot - block_range.begin;
        const std::uint32_t b = offsets[idx];
        const std::uint32_t e = offsets[idx + 1];
        return Span<const ObservationEvent>(events.data() + b, e - b);
    }
};

struct DefaultPerceptionFormula {
    static inline Vec2f compress_offset(float dx, float dy, float dist, const SensorParams& p) noexcept {
        const float clamped_d = dist < p.vision_radius ? dist : p.vision_radius;
        const float r         = ((1.0f + p.radial_k) * clamped_d) / (p.vision_radius + p.radial_k * clamped_d);
        const float scale     = r / (dist + p.eps);
        return {clampf(dx * scale, -1.0f, 1.0f), clampf(dy * scale, -1.0f, 1.0f)};
    }

    static constexpr Vec2f encode_rel_velocity(float self_vx,
                                               float self_vy,
                                               float target_vx,
                                               float target_vy,
                                               float v_max) noexcept {
        const float inv_2vmax = 0.5f / v_max;
        return {
            clampf((target_vx - self_vx) * inv_2vmax, -1.0f, 1.0f),
            clampf((target_vy - self_vy) * inv_2vmax, -1.0f, 1.0f)
        };
    }

    /// 计算用于 Top-16 排序的表面净距平方（若外部已填 sort_dist_sq > 0 或目标为障碍则优先使用，否则结合池内观测半径自动补算）。
    static inline float effective_sort_dist_sq(const ObservationEvent& ev,
                                               const AnimalPool& animals,
                                               const PlantPool& plants,
                                               const FoodPool& foods) noexcept {
        if (ev.sort_dist_sq > 0.f) {
            return ev.sort_dist_sq;
        }
        const float d_ctr = std::sqrt(ev.dx * ev.dx + ev.dy * ev.dy);
        float r_obs       = 0.f;
        switch (ev.target_kind) {
        case EntityKind::Plant:
            if (ev.target_slot < plants.capacity()) r_obs = plants.radius()[ev.target_slot];
            break;
        case EntityKind::Food:
            if (ev.target_slot < foods.capacity()) r_obs = foods.radius()[ev.target_slot];
            break;
        case EntityKind::Animal:
            if (ev.target_slot < animals.capacity()) r_obs = animals.radius()[ev.target_slot];
            break;
        default:
            break;
        }
        const float d_edg = std::max(0.f, d_ctr - r_obs);
        return d_edg * d_edg;
    }

    /**
     * @brief 解析单条 ObservationEvent 并编码 8 维观测槽位：
     * - 静态地理障碍 Obstacle：type = 000，flag = 1.0；
     * - 植物 Plant：对食草动物编码为 type = 001（flag 按食物能量）；对非食草动物（捕食者）编码为 type = 000，
     *   且 flag 按植物的真实物理碰撞体积 (r_{p,min} / r_ref)^2 计算，而非疏冠观测体积；
     * - 尸体 Food：对食肉/食腐动物编码为 type = 001（flag 按食物能量）；
     * - 动物 Animal：同类编码为 110，异种编码为 100。
     */
    static inline bool encode_observation_event(std::uint32_t self_slot,
                                                SpeciesId self_species,
                                                float self_vx,
                                                float self_vy,
                                                const ObservationEvent& ev,
                                                const AnimalPool& animals,
                                                const PlantPool& plants,
                                                const FoodPool& foods,
                                                const SpeciesCatalog& catalog,
                                                const SpeciesProfile& self_profile,
                                                float out_slot[kObsEntityDim]) noexcept {
        const SensorParams& sp      = self_profile.sensor;
        const InteractionParams& ip = self_profile.interaction;
        const float sort_d2         = effective_sort_dist_sq(ev, animals, plants, foods);
        if (sort_d2 > sp.vision_radius * sp.vision_radius) {
            return false;
        }

        float target_vx = 0.f;
        float target_vy = 0.f;
        float t0 = 0.f, t1 = 0.f, t2 = 0.f, flag = 0.f;

        switch (ev.target_kind) {
        case EntityKind::Obstacle: {
            if (!sp.perceive_obstacles) return false;
            flag = 1.0f;
            break;
        }
        case EntityKind::Plant: {
            if (!sp.perceive_plants) return false;
            const std::uint32_t idx = ev.target_slot;
            if (idx >= plants.capacity() || plants.alive()[idx] == 0u) return false;
            if (ip.can_eat_plants) {
                t2   = 1.f;
                flag = clampf(plants.reserve()[idx] / sp.food_ref_energy, 0.f, 1.f);
            } else {
                // 捕食者视角：type = 000，flag 按植物真实物理碰撞面积体积比 (r_{p,min} / r_ref)^2 计算
                const float ratio = plants.collision_radius() / sp.obstacle_ref_radius;
                flag              = clampf(ratio * ratio, 0.f, 1.f);
            }
            break;
        }
        case EntityKind::Food: {
            if (!sp.perceive_corpses || !ip.can_eat_corpses) return false;
            const std::uint32_t idx = ev.target_slot;
            if (idx >= foods.capacity() || foods.alive()[idx] == 0u) return false;
            t2   = 1.f;
            flag = clampf(foods.reserve()[idx] / sp.food_ref_energy, 0.f, 1.f);
            break;
        }
        case EntityKind::Animal: {
            const std::uint32_t idx = ev.target_slot;
            if (idx == self_slot || idx >= animals.capacity() || animals.alive()[idx] == 0u) {
                return false;
            }
            const SpeciesId target_sp = animals.species()[idx];
            target_vx                 = animals.vel_x()[idx];
            target_vy                 = animals.vel_y()[idx];
            const float th            = clampf(animals.health()[idx], 0.f, 1.f);
            const float ts            = clampf(animals.stamina()[idx], 0.f, 1.f);

            if (target_sp == self_species) {
                if (!sp.perceive_allies) return false;
                t0   = 1.f;
                t1   = 1.f;
                flag = clampf(0.5f * (th + ts), 0.f, 1.f);
            } else {
                if (!sp.perceive_other_species) return false;
                t0 = 1.f;
                if (sp.other_species_is_prey) {
                    const float target_emax = catalog.contains(target_sp)
                                                  ? catalog[target_sp].metabolism.e_max
                                                  : sp.food_ref_energy;
                    const float r_norm      = clampf(animals.reserve()[idx] / target_emax, 0.f, 1.f);
                    flag                    = clampf(r_norm * (1.0f - sp.prey_hurt_bonus * th), 0.f, 1.f);
                } else {
                    flag = clampf(th * ts, 0.f, 1.f);
                }
            }
            break;
        }
        default:
            return false;
        }

        if (flag <= 0.f) {
            return false;
        }

        const float center_dist = std::sqrt(ev.dx * ev.dx + ev.dy * ev.dy);
        const Vec2f rel_pos     = compress_offset(ev.dx, ev.dy, center_dist, sp);
        const Vec2f rel_vel     = encode_rel_velocity(
            self_vx, self_vy, target_vx, target_vy, self_profile.kinematics.v_max);

        out_slot[0] = rel_pos.x;
        out_slot[1] = rel_pos.y;
        out_slot[2] = rel_vel.x;
        out_slot[3] = rel_vel.y;
        out_slot[4] = t0;
        out_slot[5] = t1;
        out_slot[6] = t2;
        out_slot[7] = flag;
        return true;
    }

    static inline void encode_inner(float health,
                                    float reserve,
                                    float stamina,
                                    float breed,
                                    float real_vx,
                                    float real_vy,
                                    float env_habitability,
                                    float day_tick,
                                    const SpeciesProfile& profile,
                                    float out_inner[kInnerStateDim]) noexcept {
        const float inv_emax = 1.0f / profile.metabolism.e_max;
        const float inv_vmax = 1.0f / profile.kinematics.v_max;
        out_inner[0]         = clampf(health, 0.f, 1.f);
        out_inner[1]         = clampf(reserve * inv_emax, 0.f, 1.f);
        out_inner[2]         = clampf(stamina, 0.f, 1.f);
        out_inner[3]         = clampf(breed, 0.f, 1.f);
        out_inner[4]         = clampf(real_vx * inv_vmax, -1.f, 1.f);
        out_inner[5]         = clampf(real_vy * inv_vmax, -1.f, 1.f);
        out_inner[6]         = clampf(env_habitability, 0.f, 1.f);
        out_inner[7]         = clampf(day_tick, 0.f, 1.f);
    }
};

} // namespace detail

/**
 * @brief 栈上零分配距离最近 Top-K 观测事件收集器（按 sort_dist_sq 表面距离升序维护，供螺旋搜索早停剪枝）。
 */
template <std::size_t MaxK = kObsEntities>
class TopKNeighborCollector {
public:
    constexpr void reset(float max_radius) noexcept {
        count_          = 0;
        cutoff_dist_sq_ = max_radius * max_radius;
    }

    constexpr float cutoff_dist_sq() const noexcept { return cutoff_dist_sq_; }
    constexpr std::size_t size() const noexcept { return count_; }

    inline bool try_push(const ObservationEvent& candidate) noexcept {
        const float dist_sq = candidate.sort_dist_sq;
        if (dist_sq > cutoff_dist_sq_) {
            return false;
        }
        std::size_t pos = count_;
        if (count_ < MaxK) {
            ++count_;
        } else if (dist_sq >= entries_[MaxK - 1].sort_dist_sq) {
            return false;
        } else {
            pos = MaxK - 1;
        }
        while (pos > 0 && dist_sq < entries_[pos - 1].sort_dist_sq) {
            entries_[pos] = entries_[pos - 1];
            --pos;
        }
        entries_[pos] = candidate;
        if (count_ == MaxK) {
            cutoff_dist_sq_ = entries_[MaxK - 1].sort_dist_sq;
        }
        return true;
    }

    template <class Container>
    inline void append_to(Container& out) const {
        for (std::size_t i = 0; i < count_; ++i) {
            out.push_back(entries_[i]);
        }
    }

private:
    std::size_t count_    = 0;
    float cutoff_dist_sq_ = 0.f;
    ObservationEvent entries_[MaxK]{};
};

/**
 * @brief 对单个逻辑块内的存活槽位按二维空间网格号执行计数桶排序，优化网格与 SDF 查询缓存命中率。
 */
inline std::size_t sort_block_slots_by_cell(SlotRange block_range,
                                            const AnimalPool& animals,
                                            std::uint32_t cell_shift,
                                            std::uint32_t grid_cols,
                                            std::uint32_t grid_rows,
                                            std::uint32_t* out_sorted_local) {
    if (!out_sorted_local && !block_range.empty()) {
        throw std::invalid_argument("sort_block_slots_by_cell null output buffer");
    }
    const std::size_t total_cells = static_cast<std::size_t>(grid_cols) * static_cast<std::size_t>(grid_rows);
    if (block_range.empty() || total_cells == 0) {
        return 0;
    }

    const float* px = animals.pos_x();
    const float* py = animals.pos_y();

    std::vector<std::uint32_t> counts(total_cells + 1, 0u);
    std::vector<std::uint32_t> active_locals;
    std::vector<std::uint32_t> active_cells;
    active_locals.reserve(block_range.size());
    active_cells.reserve(block_range.size());

    animals.slot_columns().for_each_alive(block_range, [&](std::uint32_t slot) {
        const auto local = static_cast<std::uint32_t>(slot - block_range.begin);
        const int gx     = std::clamp(static_cast<int>(px[slot]) >> static_cast<int>(cell_shift),
                                      0, static_cast<int>(grid_cols) - 1);
        const int gy     = std::clamp(static_cast<int>(py[slot]) >> static_cast<int>(cell_shift),
                                      0, static_cast<int>(grid_rows) - 1);
        const auto cid   = static_cast<std::uint32_t>(gy) * grid_cols + static_cast<std::uint32_t>(gx);
        active_locals.push_back(local);
        active_cells.push_back(cid);
        ++counts[cid + 1];
    });

    const std::size_t n_alive = active_locals.size();
    if (n_alive == 0) {
        return 0;
    }
    for (std::size_t c = 1; c <= total_cells; ++c) {
        counts[c] += counts[c - 1];
    }
    for (std::size_t i = 0; i < n_alive; ++i) {
        const std::uint32_t cid         = active_cells[i];
        out_sorted_local[counts[cid]++] = active_locals[i];
    }
    return n_alive;
}

/**
 * @brief 面向范围并行的感知组装抽象接口。
 */
class IPerceptionStage {
public:
    virtual ~IPerceptionStage() = default;

    virtual void encode_indexed_range(SlotRange range,
                                      const AnimalPool& animals,
                                      const PlantPool& plants,
                                      const FoodPool& foods,
                                      const detail::ObservationIndexCSR& obs_index,
                                      const float* env_habitability,
                                      float day_tick,
                                      const SpeciesCatalog& catalog,
                                      AgentInput* out_inputs) const = 0;
};

template <class Formula = detail::DefaultPerceptionFormula>
class PerceptionStage final : public IPerceptionStage {
public:
    void encode_indexed_range(SlotRange range,
                              const AnimalPool& animals,
                              const PlantPool& plants,
                              const FoodPool& foods,
                              const detail::ObservationIndexCSR& obs_index,
                              const float* env_habitability,
                              float day_tick,
                              const SpeciesCatalog& catalog,
                              AgentInput* out_inputs) const override {
        if (!out_inputs && !range.empty()) {
            throw std::invalid_argument("PerceptionStage::encode_indexed_range null out_inputs");
        }
        const std::size_t cap       = animals.capacity();
        const std::uint8_t* alive_p = animals.alive();
        const SpeciesId* sp_p       = animals.species();
        const float* vx_p           = animals.vel_x();
        const float* vy_p           = animals.vel_y();
        const float* hp_p           = animals.health();
        const float* res_p          = animals.reserve();
        const float* stam_p         = animals.stamina();
        const float* breed_p        = animals.breed();

        struct RankedCand {
            const ObservationEvent* ev = nullptr;
            float key_dist_sq          = 0.f;
        };

        for (std::size_t s = range.begin; s < range.end; ++s) {
            const std::size_t local = s - range.begin;
            AgentInput& dst         = out_inputs[local];
            std::memset(&dst, 0, sizeof(AgentInput));

            if (s >= cap || alive_p[s] == 0u) {
                continue;
            }

            const SpeciesId self_sp            = sp_p[s];
            const SpeciesProfile& self_profile = catalog.at(self_sp);
            const float self_vx                = vx_p[s];
            const float self_vy                = vy_p[s];

            const Span<const ObservationEvent> cands = obs_index.for_slot(s);
            if (cands.size() <= kObsEntities) {
                RankedCand ordered[kObsEntities];
                std::size_t cnt = 0;
                for (const ObservationEvent& ev : cands) {
                    ordered[cnt++] = RankedCand{
                        &ev, Formula::effective_sort_dist_sq(ev, animals, plants, foods)};
                }
                for (std::size_t i = 1; i < cnt; ++i) {
                    const RankedCand cur = ordered[i];
                    std::size_t j        = i;
                    while (j > 0 && cur.key_dist_sq < ordered[j - 1].key_dist_sq) {
                        ordered[j] = ordered[j - 1];
                        --j;
                    }
                    ordered[j] = cur;
                }
                std::size_t written = 0;
                for (std::size_t i = 0; i < cnt && written < kObsEntities; ++i) {
                    float* slot_ptr = dst.observe + written * kObsEntityDim;
                    if (Formula::encode_observation_event(static_cast<std::uint32_t>(s),
                                                          self_sp,
                                                          self_vx,
                                                          self_vy,
                                                          *ordered[i].ev,
                                                          animals,
                                                          plants,
                                                          foods,
                                                          catalog,
                                                          self_profile,
                                                          slot_ptr)) {
                        ++written;
                    } else {
                        std::memset(slot_ptr, 0, sizeof(float) * kObsEntityDim);
                    }
                }
            } else {
                std::vector<RankedCand> sorted_cands(cands.size());
                for (std::size_t i = 0; i < cands.size(); ++i) {
                    sorted_cands[i] = RankedCand{
                        &cands[i], Formula::effective_sort_dist_sq(cands[i], animals, plants, foods)};
                }
                std::sort(sorted_cands.begin(), sorted_cands.end(),
                          [](const RankedCand& a, const RankedCand& b) {
                              return a.key_dist_sq < b.key_dist_sq;
                          });
                std::size_t written = 0;
                for (const RankedCand& rc : sorted_cands) {
                    if (written >= kObsEntities) break;
                    float* slot_ptr = dst.observe + written * kObsEntityDim;
                    if (Formula::encode_observation_event(static_cast<std::uint32_t>(s),
                                                          self_sp,
                                                          self_vx,
                                                          self_vy,
                                                          *rc.ev,
                                                          animals,
                                                          plants,
                                                          foods,
                                                          catalog,
                                                          self_profile,
                                                          slot_ptr)) {
                        ++written;
                    } else {
                        std::memset(slot_ptr, 0, sizeof(float) * kObsEntityDim);
                    }
                }
            }

            const float env_val = env_habitability ? env_habitability[local] : 1.0f;
            Formula::encode_inner(hp_p[s],
                                  res_p[s],
                                  stam_p[s],
                                  breed_p[s],
                                  self_vx,
                                  self_vy,
                                  env_val,
                                  day_tick,
                                  self_profile,
                                  dst.inner);
        }
    }

    void encode_events_range(SlotRange range,
                             const AnimalPool& animals,
                             const PlantPool& plants,
                             const FoodPool& foods,
                             Span<const ObservationEvent> observations,
                             const float* env_habitability,
                             float day_tick,
                             const SpeciesCatalog& catalog,
                             AgentInput* out_inputs) const {
        detail::ObservationIndexCSR idx;
        idx.build(range, observations, animals);
        encode_indexed_range(range, animals, plants, foods, idx, env_habitability, day_tick, catalog, out_inputs);
    }
};

} // namespace agent
} // namespace ecosim
