/**
 * @file entity_pools.hpp
 * @brief 基于无虚函数 SoA 基类的统一有机实体池（OrganicEntityPoolBase 及 PlantPool、FoodPool、AnimalPool）。
 *
 * 本模块仅负责三类实体的连续原始数据存储、槽位生命周期与变更流水记录、紧凑代理提取；
 * 空间网格与静态链表索引完全归属外部 World 模块维护，单步生理及能量状态演化统一实现于 metabolism.hpp 中。
 */

#pragma once

#include "agent_types.hpp"
#include "hyperparams.hpp"
#include "policy_backend.hpp"
#include "soa_columns.hpp"
#include <cstddef>
#include <cstdint>
#include <vector>

namespace ecosim {
namespace agent {

class PlantPool;
class FoodPool;
class AnimalPool;

namespace detail {

struct PlantSpawnEvent {
    std::uint32_t parent_slot = 0;
    float parent_x            = 0.f;
    float parent_y            = 0.f;
    float offspring_reserve   = 0.f;
};

struct LocalPlantEvents {
    std::vector<PlantSpawnEvent> spawns{};
    std::vector<std::uint32_t> withered_slots{};

    void clear() noexcept {
        spawns.clear();
        withered_slots.clear();
    }
};

struct LocalFoodEvents {
    std::vector<std::uint32_t> expired_slots{};

    void clear() noexcept { expired_slots.clear(); }
};

struct AnimalSpawnEvent {
    std::uint32_t parent_slot = 0;
    SpeciesId species         = kSpeciesPrey;
    float x                   = 0.f;
    float y                   = 0.f;
    float radius              = 4.f;
    float child_reserve       = 0.f;
};

struct AnimalDeathEvent {
    std::uint32_t dead_slot  = 0;
    SpeciesId origin_species = kSpeciesPrey;
    float x                  = 0.f;
    float y                  = 0.f;
    float radius             = 4.f;
    float corpse_energy      = 0.f;
};

struct LocalAnimalEvents {
    std::vector<AnimalSpawnEvent> spawns{};
    std::vector<AnimalDeathEvent> deaths{};

    void clear() noexcept {
        spawns.clear();
        deaths.clear();
    }
};

/**
 * @brief 模块内部基于 t 时刻只读状态快照构建的双向接触评估上下文。
 */
struct ContactEvalContext {
    std::vector<float> plant_eaten_raw{};
    std::vector<std::uint8_t> plant_obs_mask{};
    std::vector<float> food_eaten_raw{};

    std::vector<float> animal_plant_eaten{};
    std::vector<float> animal_food_eaten{};
    std::vector<float> animal_stamina_spent{};
    std::vector<float> animal_damage_dealt{};
    std::vector<float> animal_damage_taken{};
    std::vector<float> animal_kills{};
    std::vector<std::uint8_t> animal_obs_mask{};

    void build(Span<const ContactEvent> contacts,
               const AnimalPool& animals,
               const PlantPool& plants,
               const FoodPool& foods,
               const SpeciesCatalog& catalog);
};

} // namespace detail

/**
 * @brief 所有有机具能实体池（Animal / Plant / Food）共享的无虚函数 SoA 公共基类。
 *
 * 统一抽象“固定槽位生命周期 + 按序槽位变更流水 + 二维空间几何 + 唯一能量标尺 reserve + 紧凑代理提取”，
 * 使三类实体池保持一致的纯原始数据列访问语义，不掺杂任何外部空间网格或链表字段。
 */
class OrganicEntityPoolBase {
public:
    std::uint32_t capacity() const noexcept { return slots_.capacity; }
    std::uint32_t active_count() const noexcept { return slots_.active_count; }
    std::uint32_t high_water_mark() const noexcept { return slots_.high_water_mark; }
    bool full() const noexcept { return slots_.full(); }
    bool is_valid(EntityHandle h) const noexcept { return slots_.is_valid(h); }
    EntityHandle handle_at(std::uint32_t slot) const noexcept { return slots_.make_handle(slot); }

    /// 汇总当前池内所有存活实体的 reserve 总能量（使用 64-bit alive_bits 快速跳空累加）。
    double total_reserve() const noexcept {
        double sum = 0.0;
        slots_.for_each_alive({0, slots_.high_water_mark}, [&](std::uint32_t s) {
            sum += static_cast<double>(reserve_[s]);
        });
        return sum;
    }

    /// 读取自上次清空以来按发生顺序记录的槽位释放/生成流水（供 World O(ΔN) 增量同步静态空间网格）。
    Span<const SlotLifecycleEvent> lifecycle_events() const noexcept {
        return {lifecycle_events_.data(), lifecycle_events_.size()};
    }

    /// 清空已消费的槽位生命周期变更流水（保留底层缓冲容量避免运行期堆分配）。
    void clear_lifecycle_events() noexcept { lifecycle_events_.clear(); }

    const std::uint8_t* alive() const noexcept { return slots_.alive.data(); }
    const std::uint64_t* alive_bits() const noexcept { return slots_.alive_bits.data(); }
    const std::uint32_t* generation() const noexcept { return slots_.generation.data(); }

    const float* pos_x() const noexcept { return spatial_.pos_x.data(); }
    const float* pos_y() const noexcept { return spatial_.pos_y.data(); }
    const float* radius() const noexcept { return spatial_.radius.data(); }
    const float* reserve() const noexcept { return reserve_.data(); }

    float* mutable_pos_x() noexcept { return spatial_.pos_x.data(); }
    float* mutable_pos_y() noexcept { return spatial_.pos_y.data(); }
    float* mutable_radius() noexcept { return spatial_.radius.data(); }
    float* mutable_reserve() noexcept { return reserve_.data(); }

    /// 按 64-bit 占空位图快速遍历指定区间内的全部存活槽位下标。
    template <class Fn>
    void for_each_alive(SlotRange range, Fn&& fn) const {
        slots_.for_each_alive(range, std::forward<Fn>(fn));
    }

    const detail::SlotColumns& slot_columns() const noexcept { return slots_; }

protected:
    OrganicEntityPoolBase() = default;

    void init_core(std::uint32_t max_capacity, float default_radius) {
        slots_.init(max_capacity);
        spatial_.init(max_capacity, default_radius);
        reserve_.resize_and_fill(max_capacity, 0.f);
        lifecycle_events_.clear();
        lifecycle_events_.reserve(std::min<std::uint32_t>(max_capacity, 1024u));
    }

    void record_slot_spawned(std::uint32_t slot) {
        lifecycle_events_.push_back(SlotLifecycleEvent{slot, LifecycleOp::Spawned, {0, 0, 0}});
    }

    void record_slot_released(std::uint32_t slot) {
        lifecycle_events_.push_back(SlotLifecycleEvent{slot, LifecycleOp::Released, {0, 0, 0}});
    }

    std::uint32_t extract_proxies_common(EntityKind kind,
                                         SlotRange range,
                                         const SpeciesId* optional_species_col,
                                         SpeciesId fallback_species,
                                         bool skip_zero_reserve,
                                         EntityProxy* out_proxies) const noexcept {
        if (!out_proxies) {
            return 0;
        }
        std::uint32_t written = 0;
        slots_.for_each_alive(range, [&](std::uint32_t s) {
            if (skip_zero_reserve && !(reserve_[s] > 0.f)) {
                return;
            }
            const SpeciesId sp     = optional_species_col ? optional_species_col[s] : fallback_species;
            out_proxies[written++] = EntityProxy{
                spatial_.pos_x[s],
                spatial_.pos_y[s],
                s,
                EntityProxy::pack_meta(kind, sp, spatial_.radius[s])
            };
        });
        return written;
    }

    detail::SlotColumns slots_{};
    detail::SpatialColumns spatial_{};
    detail::AlignedColumn<float> reserve_{};
    std::vector<SlotLifecycleEvent> lifecycle_events_{};
};

// =============================================================================
// 1. 植物池 PlantPool（双半径：collision_radius 真实物理树干体积 + radius 动态疏冠观测半径）
// =============================================================================
class PlantPool : public OrganicEntityPoolBase {
public:
    static constexpr std::uint32_t kDefaultCapacity = 32768;

    explicit PlantPool(std::uint32_t max_capacity = kDefaultCapacity, float collision_radius = 2.0f);

    /// 分配一株新植物（radius 为疏冠观测半径 r_p），并追加 Spawned 槽位变更记录。
    EntityHandle spawn(float x,
                       float y,
                       float canopy_radius,
                       float initial_reserve,
                       float density = 1.0f);

    /// 回收槽位至 FreeList，并追加 Released 槽位变更记录。
    bool release(std::uint32_t slot);

    std::uint32_t extract_proxies_range(SlotRange range, EntityProxy* out_proxies) const noexcept {
        return extract_proxies_common(EntityKind::Plant, range, nullptr, 0, true, out_proxies);
    }

    /// 植物真实物理碰撞半径 r_{p,min}（用于动物动力学排斥、根茎重叠判定及非食草动物观测 flag 编码）。
    float collision_radius() const noexcept { return collision_radius_; }
    void set_collision_radius(float r) noexcept {
        if (r > 0.f) collision_radius_ = r;
    }

    const float* density() const noexcept { return density_.data(); }
    const float* spread_accum() const noexcept { return spread_accum_.data(); }

    float* mutable_density() noexcept { return density_.data(); }
    float* mutable_spread_accum() noexcept { return spread_accum_.data(); }

private:
    float collision_radius_ = 2.0f;
    detail::AlignedColumn<float> density_{};
    detail::AlignedColumn<float> spread_accum_{};
};

// =============================================================================
// 2. 食物（尸体）池 FoodPool
// =============================================================================
class FoodPool : public OrganicEntityPoolBase {
public:
    static constexpr std::uint32_t kDefaultCapacity = 4096;

    explicit FoodPool(std::uint32_t max_capacity = kDefaultCapacity);

    EntityHandle spawn(float x,
                       float y,
                       float radius,
                       float initial_reserve,
                       SpeciesId origin_species = kSpeciesPrey,
                       float decay_rate = 0.1f,
                       std::uint32_t max_ticks = 600);

    bool release(std::uint32_t slot);

    std::uint32_t extract_proxies_range(SlotRange range, EntityProxy* out_proxies) const noexcept {
        return extract_proxies_common(
            EntityKind::Food, range, origin_species_.data(), kSpeciesPrey, true, out_proxies);
    }

    const float* decay_rate() const noexcept { return decay_rate_.data(); }
    const std::uint32_t* ticks_left() const noexcept { return ticks_left_.data(); }
    const SpeciesId* origin_species() const noexcept { return origin_species_.data(); }

    float* mutable_decay_rate() noexcept { return decay_rate_.data(); }
    std::uint32_t* mutable_ticks_left() noexcept { return ticks_left_.data(); }

private:
    detail::AlignedColumn<float> decay_rate_{};
    detail::AlignedColumn<std::uint32_t> ticks_left_{};
    detail::AlignedColumn<SpeciesId> origin_species_{};
};

// =============================================================================
// 3. 动态动物池 AnimalPool（猎物与捕食者共存 SoA + 1:1 智能体槽绑定 + 延迟安全回收）
// =============================================================================
class AnimalPool : public OrganicEntityPoolBase {
public:
    static constexpr std::uint32_t kDefaultCapacity = 8192;

    explicit AnimalPool(std::uint32_t max_capacity = kDefaultCapacity);

    EntityHandle spawn(SpeciesId species,
                       float x,
                       float y,
                       float radius,
                       float initial_reserve,
                       std::uint64_t birth_seed,
                       std::int32_t parent_slot = -1);

    bool mark_dead(std::uint32_t slot, float terminal_reward = 0.f);
    std::size_t reclaim_discarded_slots();

    std::uint32_t extract_proxies_range(SlotRange range, EntityProxy* out_proxies) const noexcept {
        return extract_proxies_common(
            EntityKind::Animal, range, species_.data(), kSpeciesPrey, false, out_proxies);
    }

    void consume_controls_range(SlotRange range, AgentCtrl* out_ctrls) noexcept;
    bool has_block_work(SlotRange block_range) const noexcept;

    const SpeciesId* species() const noexcept { return species_.data(); }
    const float* vel_x() const noexcept { return kinematics_.vel_x.data(); }
    const float* vel_y() const noexcept { return kinematics_.vel_y.data(); }
    const float* next_vel_x() const noexcept { return kinematics_.next_vel_x.data(); }
    const float* next_vel_y() const noexcept { return kinematics_.next_vel_y.data(); }
    const float* drive_effort_sq() const noexcept { return kinematics_.drive_effort_sq.data(); }

    const float* health() const noexcept { return vitals_.health.data(); }
    const float* stamina() const noexcept { return vitals_.stamina.data(); }
    const float* breed() const noexcept { return vitals_.breed.data(); }
    const std::uint32_t* age() const noexcept { return vitals_.age.data(); }
    const float* pending_reward() const noexcept { return pending_reward_.data(); }

    float* mutable_vel_x() noexcept { return kinematics_.vel_x.data(); }
    float* mutable_vel_y() noexcept { return kinematics_.vel_y.data(); }
    float* mutable_next_vel_x() noexcept { return kinematics_.next_vel_x.data(); }
    float* mutable_next_vel_y() noexcept { return kinematics_.next_vel_y.data(); }
    float* mutable_drive_effort_sq() noexcept { return kinematics_.drive_effort_sq.data(); }

    float* mutable_health() noexcept { return vitals_.health.data(); }
    float* mutable_stamina() noexcept { return vitals_.stamina.data(); }
    float* mutable_breed() noexcept { return vitals_.breed.data(); }
    std::uint32_t* mutable_age() noexcept { return vitals_.age.data(); }
    float* mutable_pending_reward() noexcept { return pending_reward_.data(); }

private:
    detail::KinematicsColumns kinematics_{};
    detail::VitalityColumns vitals_{};
    detail::AlignedColumn<SpeciesId> species_{};

    detail::AlignedColumn<std::uint32_t> ctrl_command_{};
    detail::AlignedColumn<std::int32_t> parent_slot_{};
    detail::AlignedColumn<std::uint64_t> birth_seed_{};
    detail::AlignedColumn<float> pending_reward_{};

    std::vector<std::uint32_t> pending_discards_{};
};

} // namespace agent
} // namespace ecosim
