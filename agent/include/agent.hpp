/**
 * @file agent.hpp
 * @brief ecoSim 智能体模块（ecoSim::agent）统一入口头文件（纯 C++17，无需 CUDA 编译器）。
 */

#pragma once

#include "agent_rng.hpp"
#include "agent_types.hpp"
#include "attnlstm_backend.hpp"
#include "entity_pools.hpp"
#include "fcn_backend.hpp"
#include "hyperparams.hpp"
#include "kinematics.hpp"
#include "metabolism.hpp"
#include "parallel_executor.hpp"
#include "perception.hpp"
#include "policy_backend.hpp"
#include "reward.hpp"
#include "ruleset_backend.hpp"
#include "soa_columns.hpp"
#include "step_pipeline.hpp"
#include <algorithm>
#include <cmath>
#include <vector>

namespace ecosim {
namespace agent {

/// 内置策略后端类型枚举。
enum class PolicyBackendKind : std::uint8_t {
    AttnLstm = 0, ///< GPU CUDA GQA + LSTM + A2C（子模块持有固定锁页内存）
    Fcn      = 1, ///< 简单前馈网络（agent 持有固定内存并传裸指针）
    Ruleset  = 2  ///< 预设规则集（agent 持有固定内存并传裸指针）
};

inline std::unique_ptr<IPolicyBackend> create_policy_backend(PolicyBackendKind kind, int max_agents) {
    switch (kind) {
    case PolicyBackendKind::AttnLstm: return make_attnlstm_backend(max_agents);
    case PolicyBackendKind::Fcn:      return make_fcn_backend(max_agents);
    case PolicyBackendKind::Ruleset:  return make_ruleset_backend(max_agents);
    default: throw std::invalid_argument("create_policy_backend: unknown PolicyBackendKind");
    }
}

/**
 * @brief 面向 World 与 UI 模块的全体有机实体管理、决策流水线与内部状态演化门面。
 */
class EcosystemAgentManager {
public:
    EcosystemAgentManager(std::uint32_t max_animals,
                          std::uint32_t max_plants,
                          std::uint32_t max_foods,
                          std::unique_ptr<IPolicyBackend> backend,
                          std::size_t num_threads = 0,
                          SpeciesCatalog catalog = SpeciesCatalog::make_default(),
                          std::uint64_t sim_seed = 0xec051a2026ULL)
        : catalog_(std::move(catalog)),
          animals_(max_animals),
          plants_(max_plants, plant_params_.min_radius),
          foods_(max_foods),
          thread_pool_(num_threads),
          backend_(std::move(backend)),
          perception_(std::make_unique<PerceptionStage<>>()),
          kinematics_(std::make_unique<KinematicsStage<>>()),
          metabolism_(std::make_unique<MetabolismStage<>>()),
          reward_(std::make_unique<RewardStage<>>()),
          sim_seed_(sim_seed) {
        if (!backend_) {
            throw std::invalid_argument("EcosystemAgentManager: null policy backend");
        }
        if (backend_->spec().max_agents < max_animals) {
            throw std::invalid_argument("EcosystemAgentManager: backend max_agents < max_animals");
        }
        pipeline_ = std::make_unique<StepPipeline>(*backend_, thread_pool_);
    }

    // --- 实体池、统一类型多态查询、超参数与能量账本访问 ---
    AnimalPool& animals() noexcept { return animals_; }
    const AnimalPool& animals() const noexcept { return animals_; }

    PlantPool& plants() noexcept { return plants_; }
    const PlantPool& plants() const noexcept { return plants_; }

    FoodPool& foods() noexcept { return foods_; }
    const FoodPool& foods() const noexcept { return foods_; }

    /// 跨实体类型的统一池视图（Animal / Plant / Food 均直接继承无虚函数 OrganicEntityPoolBase）。
    OrganicEntityPoolBase* mutable_pool_of(EntityKind kind) noexcept {
        switch (kind) {
        case EntityKind::Animal: return &animals_;
        case EntityKind::Plant:  return &plants_;
        case EntityKind::Food:   return &foods_;
        default: return nullptr;
        }
    }

    const OrganicEntityPoolBase* pool_of(EntityKind kind) const noexcept {
        switch (kind) {
        case EntityKind::Animal: return &animals_;
        case EntityKind::Plant:  return &plants_;
        case EntityKind::Food:   return &foods_;
        default: return nullptr;
        }
    }

    /// 读取指定实体池自上次清空以来的有序槽位释放/生成流水（供 World O(ΔN) 增量同步静态空间网格）。
    Span<const SlotLifecycleEvent> lifecycle_events(EntityKind kind) const noexcept {
        const auto* p = pool_of(kind);
        return p ? p->lifecycle_events() : Span<const SlotLifecycleEvent>{};
    }

    /// 清空指定实体池已由 World 消费的槽位生命周期流水。
    void clear_lifecycle_events(EntityKind kind) noexcept {
        if (auto* p = mutable_pool_of(kind)) {
            p->clear_lifecycle_events();
        }
    }

    std::uint32_t entity_count(EntityKind kind) const noexcept {
        const auto* p = pool_of(kind);
        return p ? p->active_count() : 0u;
    }

    std::uint32_t entity_capacity(EntityKind kind) const noexcept {
        const auto* p = pool_of(kind);
        return p ? p->capacity() : 0u;
    }

    double entity_total_reserve(EntityKind kind) const noexcept {
        const auto* p = pool_of(kind);
        return p ? p->total_reserve() : 0.0;
    }

    std::uint32_t extract_proxies(EntityKind kind, SlotRange range, EntityProxy* out_proxies) const noexcept {
        switch (kind) {
        case EntityKind::Animal: return animals_.extract_proxies_range(range, out_proxies);
        case EntityKind::Plant:  return plants_.extract_proxies_range(range, out_proxies);
        case EntityKind::Food:   return foods_.extract_proxies_range(range, out_proxies);
        default: return 0u;
        }
    }

    SpeciesCatalog& catalog() noexcept { return catalog_; }
    const SpeciesCatalog& catalog() const noexcept { return catalog_; }

    PlantParams& plant_params() noexcept { return plant_params_; }
    const PlantParams& plant_params() const noexcept { return plant_params_; }

    CorpseParams& corpse_params() noexcept { return corpse_params_; }
    const CorpseParams& corpse_params() const noexcept { return corpse_params_; }

    const EnergyAuditLedger& energy_ledger() const noexcept { return energy_ledger_; }
    void reset_energy_ledger() noexcept { energy_ledger_ = EnergyAuditLedger{}; }

    /// 汇总三类有机实体池存活个体的总生物储备能量。
    double total_biomass_energy() const noexcept {
        return plants_.total_reserve() + animals_.total_reserve() + foods_.total_reserve();
    }

    IPolicyBackend& backend() noexcept { return *backend_; }
    const IPolicyBackend& backend() const noexcept { return *backend_; }

    StepPipeline& pipeline() noexcept { return *pipeline_; }
    const StepPipeline& pipeline() const noexcept { return *pipeline_; }

    IParallelFor& executor() noexcept { return thread_pool_; }

    // --- 运行期替换内部计算阶段 ---
    void set_perception_stage(std::unique_ptr<IPerceptionStage> s) {
        if (s) perception_ = std::move(s);
    }
    void set_kinematics_stage(std::unique_ptr<IKinematicsStage> s) {
        if (s) kinematics_ = std::move(s);
    }
    void set_metabolism_stage(std::unique_ptr<IMetabolismStage> s) {
        if (s) metabolism_ = std::move(s);
    }
    void set_reward_stage(std::unique_ptr<IRewardStage> s) {
        if (s) reward_ = std::move(s);
    }

    const IPerceptionStage& perception_stage() const noexcept { return *perception_; }
    const IKinematicsStage& kinematics_stage() const noexcept { return *kinematics_; }
    const IMetabolismStage& metabolism_stage() const noexcept { return *metabolism_; }
    const IRewardStage& reward_stage() const noexcept { return *reward_; }

    // --- 外部显式投放接口 ---
    EntityHandle spawn_animal(SpeciesId species,
                              float x,
                              float y,
                              float initial_reserve,
                              std::uint64_t birth_seed,
                              bool record_external_energy = false) {
        const float r        = catalog_.at(species).body_radius;
        const EntityHandle h = animals_.spawn(species, x, y, r, initial_reserve, birth_seed, -1);
        if (!h.is_null() && record_external_energy) {
            energy_ledger_.external_spawn_in += static_cast<double>(std::max(0.f, initial_reserve));
        }
        return h;
    }

    EntityHandle spawn_plant(float x,
                             float y,
                             float initial_reserve,
                             bool record_external_energy = false) {
        plants_.set_collision_radius(plant_params_.min_radius);
        const float e_hat = clampf(initial_reserve / plant_params_.e_max, 0.f, 1.f);
        const float den   = std::pow(e_hat, plant_params_.canopy_exponent);
        const float rad   = plant_params_.min_radius +
                            (plant_params_.max_radius - plant_params_.min_radius) * den;
        const EntityHandle h = plants_.spawn(x, y, rad, initial_reserve, den);
        if (!h.is_null() && record_external_energy) {
            energy_ledger_.external_spawn_in += static_cast<double>(std::max(0.f, initial_reserve));
        }
        return h;
    }

    EntityHandle spawn_food(float x,
                            float y,
                            float initial_reserve,
                            SpeciesId origin_species = kSpeciesPrey,
                            bool record_external_energy = false) {
        const float e_hat = clampf(initial_reserve / corpse_params_.ref_energy, 0.f, 1.f);
        const float rad   = corpse_params_.min_radius +
                            (corpse_params_.max_radius - corpse_params_.min_radius) * std::sqrt(e_hat);
        const EntityHandle h = foods_.spawn(x,
                                            y,
                                            rad,
                                            initial_reserve,
                                            origin_species,
                                            corpse_params_.decay_energy_rate,
                                            corpse_params_.max_ticks);
        if (!h.is_null() && record_external_energy) {
            energy_ledger_.external_spawn_in += static_cast<double>(std::max(0.f, initial_reserve));
        }
        return h;
    }

    // =========================================================================
    // 阶段 ①b、②、③a：纯数据驱动（ObservationEvent[]）的感知组装、决策与速度滤波
    // =========================================================================
    std::size_t num_decision_blocks() const noexcept { return backend_->spec().num_blocks(); }
    SlotRange decision_block_range(std::size_t block_id) const noexcept {
        return backend_->spec().block_range(block_id);
    }
    bool has_block_work(SlotRange block_range) const noexcept {
        return animals_.has_block_work(block_range);
    }

    void begin_decision_step(float day_tick) {
        plants_.set_collision_radius(plant_params_.min_radius);
        stream_day_tick_ = day_tick;
        pipeline_->begin_streaming_step();
    }

    void submit_decision_block(std::size_t block_id,
                               Span<const ObservationEvent> block_observations,
                               Span<const float> block_animal_env = {}) {
        const SlotRange br = decision_block_range(block_id);
        if (br.empty() || !animals_.has_block_work(br)) {
            return;
        }
        obs_index_.build(br, block_observations, animals_);
        pipeline_->submit_streaming_block(
            block_id,
            [&](SlotRange sub, Span<AgentInput> ins, Span<AgentCtrl> ctrls) {
                const float* sub_env = nullptr;
                if (block_animal_env.size() >= br.size()) {
                    sub_env = block_animal_env.data() + (sub.begin - br.begin);
                }
                perception_->encode_indexed_range(sub,
                                                  animals_,
                                                  plants_,
                                                  foods_,
                                                  obs_index_,
                                                  sub_env,
                                                  stream_day_tick_,
                                                  catalog_,
                                                  ins.data());
                animals_.consume_controls_range(sub, ctrls.data());
            },
            [&](SlotRange sub, Span<const AgentOutput> outs) {
                kinematics_->apply_actions_range(sub, animals_, outs.data(), catalog_);
            });
    }

    void finish_decision_step() {
        pipeline_->finish_streaming_step([&](SlotRange sub, Span<const AgentOutput> outs) {
            kinematics_->apply_actions_range(sub, animals_, outs.data(), catalog_);
        });
        animals_.reclaim_discarded_slots();
    }

    void cancel_decision_step() noexcept { pipeline_->cancel_streaming_step(); }

    AsyncPipelineTicket submit_decision_step(Span<const ObservationEvent> observations,
                                             Span<const float> animal_env,
                                             float day_tick,
                                             std::size_t* out_submitted_blocks = nullptr) {
        plants_.set_collision_radius(plant_params_.min_radius);
        obs_index_.build({0, animals_.capacity()}, observations, animals_);
        return pipeline_->submit_step(
            [&](SlotRange r, Span<AgentInput> ins, Span<AgentCtrl> ctrls) {
                const float* sub_env = (animal_env.size() >= r.end) ? (animal_env.data() + r.begin) : nullptr;
                perception_->encode_indexed_range(r,
                                                  animals_,
                                                  plants_,
                                                  foods_,
                                                  obs_index_,
                                                  sub_env,
                                                  day_tick,
                                                  catalog_,
                                                  ins.data());
                animals_.consume_controls_range(r, ctrls.data());
            },
            [&](SlotRange r, Span<const AgentOutput> outs) {
                kinematics_->apply_actions_range(r, animals_, outs.data(), catalog_);
            },
            [this](std::size_t /*block_id*/, SlotRange br) {
                return animals_.has_block_work(br);
            },
            out_submitted_blocks);
    }

    void finish_decision_step(AsyncPipelineTicket& ticket) {
        ticket.collect_and_finish([&](SlotRange r, Span<const AgentOutput> outs) {
            kinematics_->apply_actions_range(r, animals_, outs.data(), catalog_);
        });
        animals_.reclaim_discarded_slots();
    }

    std::size_t step_perception_and_decision(Span<const ObservationEvent> observations,
                                             Span<const float> animal_env,
                                             float day_tick) {
        std::size_t submitted       = 0;
        AsyncPipelineTicket pending = submit_decision_step(observations, animal_env, day_tick, &submitted);
        finish_decision_step(pending);
        return submitted;
    }

    // =========================================================================
    // 阶段 ③b：提交物理碰撞解算后的真实位置与速度
    // =========================================================================
    void commit_physics(const float* resolved_pos_x,
                        const float* resolved_pos_y,
                        const float* resolved_vel_x = nullptr,
                        const float* resolved_vel_y = nullptr,
                        float* out_wall_impulses = nullptr) {
        const std::size_t hwm = animals_.high_water_mark();
        if (hwm == 0) {
            return;
        }
        thread_pool_.parallel_for(hwm, 64, [&](SlotRange r) {
            kinematics_->commit_physics_range(r,
                                              animals_,
                                              resolved_pos_x ? (resolved_pos_x + r.begin) : nullptr,
                                              resolved_pos_y ? (resolved_pos_y + r.begin) : nullptr,
                                              resolved_vel_x ? (resolved_vel_x + r.begin) : nullptr,
                                              resolved_vel_y ? (resolved_vel_y + r.begin) : nullptr,
                                              out_wall_impulses ? (out_wall_impulses + r.begin) : nullptr);
        });
    }

    // =========================================================================
    // 阶段 ④：全体具能实体统一状态演化与内部生命周期闭环（接收 ContactEvent[] 与网格密度视图）
    // =========================================================================
    void step_entities(Span<const ContactEvent> contacts, const EntityStepEnv& env = {}) {
        ++entity_step_counter_;
        plants_.set_collision_radius(plant_params_.min_radius);
        contact_ctx_.build(contacts, animals_, plants_, foods_, catalog_);

        const std::size_t a_chunks = run_chunked_pool_update(
            animals_, animal_events_buf_, [&](SlotRange seg, detail::LocalAnimalEvents& ev, EnergyAuditLedger& led) {
                metabolism_->update_animals_range(
                    seg, animals_, env, catalog_, &contact_ctx_, reward_.get(), &ev, &led);
            });

        const std::size_t p_chunks = run_chunked_pool_update(
            plants_, plant_events_buf_, [&](SlotRange seg, detail::LocalPlantEvents& ev, EnergyAuditLedger& led) {
                metabolism_->update_plants_range(
                    seg, plants_, env, plant_params_, &contact_ctx_, &ev, &led);
            });

        const std::size_t f_chunks = run_chunked_pool_update(
            foods_, food_events_buf_, [&](SlotRange seg, detail::LocalFoodEvents& ev, EnergyAuditLedger& led) {
                metabolism_->update_foods_range(
                    seg, foods_, env, corpse_params_, &contact_ctx_, &ev, &led);
            });

        commit_internal_lifecycles(a_chunks, p_chunks, f_chunks, env);
    }

    // =========================================================================
    // 统一实体检视接口（供 UI 面板按槽位或安全句柄查看任意类型实体详情）
    // =========================================================================
    EntityStats inspect_entity(EntityKind kind, std::uint32_t slot) const {
        EntityStats st{};
        st.kind = kind;
        const OrganicEntityPoolBase* base = pool_of(kind);
        if (!base || slot >= base->capacity()) {
            return st;
        }
        st.handle  = base->handle_at(slot);
        st.alive   = (base->alive()[slot] != 0u);
        st.pos     = {base->pos_x()[slot], base->pos_y()[slot]};
        st.radius  = base->radius()[slot];
        st.reserve = base->reserve()[slot];

        switch (kind) {
        case EntityKind::Animal: {
            st.collision_radius = st.radius;
            st.species          = animals_.species()[slot];
            st.vel              = {animals_.vel_x()[slot], animals_.vel_y()[slot]};
            st.next_vel         = {animals_.next_vel_x()[slot], animals_.next_vel_y()[slot]};
            st.drive_effort_sq  = animals_.drive_effort_sq()[slot];
            st.health           = animals_.health()[slot];
            st.stamina          = animals_.stamina()[slot];
            st.breed            = animals_.breed()[slot];
            st.age              = animals_.age()[slot];
            st.pending_reward   = animals_.pending_reward()[slot];
            st.agent            = backend_->agent_diagnostics(slot);
            break;
        }
        case EntityKind::Plant: {
            st.collision_radius   = plants_.collision_radius();
            st.plant_density      = plants_.density()[slot];
            st.plant_spread_accum = plants_.spread_accum()[slot];
            break;
        }
        case EntityKind::Food: {
            st.collision_radius = st.radius;
            st.origin_species   = foods_.origin_species()[slot];
            st.decay_rate       = foods_.decay_rate()[slot];
            st.ticks_left       = foods_.ticks_left()[slot];
            break;
        }
        default:
            break;
        }
        return st;
    }

    EntityStats inspect_entity(EntityKind kind, EntityHandle handle) const {
        if (handle.is_null()) {
            return EntityStats{};
        }
        EntityStats st = inspect_entity(kind, handle.slot);
        if (st.handle != handle) {
            st.alive = false;
        }
        return st;
    }

private:
    /// 跨实体池统一的 64 槽缓存行对齐并行分片与能量账本归约模板。
    template <class PoolT, class EventBufT, class StepChunkFn>
    std::size_t run_chunked_pool_update(const PoolT& pool,
                                        std::vector<EventBufT>& events_buf,
                                        StepChunkFn&& fn) {
        const std::uint32_t hwm  = pool.high_water_mark();
        const std::size_t chunks = (hwm + 63u) / 64u;
        events_buf.resize(chunks);
        chunk_ledgers_buf_.assign(chunks, EnergyAuditLedger{});
        for (auto& ev : events_buf) ev.clear();

        if (chunks > 0) {
            thread_pool_.parallel_for(chunks, 1, [&](SlotRange cr) {
                for (std::size_t c = cr.begin; c < cr.end; ++c) {
                    const std::size_t beg = c * 64u;
                    const std::size_t end = std::min<std::size_t>((c + 1u) * 64u, hwm);
                    fn(SlotRange{beg, end}, events_buf[c], chunk_ledgers_buf_[c]);
                }
            });
            for (std::size_t c = 0; c < chunks; ++c) {
                energy_ledger_ += chunk_ledgers_buf_[c];
            }
        }
        return chunks;
    }

    void commit_internal_lifecycles(std::size_t a_chunks,
                                    std::size_t p_chunks,
                                    std::size_t f_chunks,
                                    const EntityStepEnv& env) {
        constexpr float kTwoPi = 6.28318530717958647692f;

        for (std::size_t c = 0; c < p_chunks; ++c) {
            for (std::uint32_t ws : plant_events_buf_[c].withered_slots) {
                plants_.release(ws);
            }
        }
        for (std::size_t c = 0; c < f_chunks; ++c) {
            for (std::uint32_t es : food_events_buf_[c].expired_slots) {
                foods_.release(es);
            }
        }

        for (std::size_t c = 0; c < a_chunks; ++c) {
            for (const auto& d : animal_events_buf_[c].deaths) {
                const float final_rwd = animals_.pending_reward()[d.dead_slot];
                animals_.mark_dead(d.dead_slot, final_rwd);
                if (d.corpse_energy > corpse_params_.expire_eps) {
                    const float e_hat = clampf(d.corpse_energy / corpse_params_.ref_energy, 0.f, 1.f);
                    const float r_f   = corpse_params_.min_radius +
                                        (corpse_params_.max_radius - corpse_params_.min_radius) * std::sqrt(e_hat);
                    const EntityHandle fh = foods_.spawn(d.x,
                                                         d.y,
                                                         r_f,
                                                         d.corpse_energy,
                                                         d.origin_species,
                                                         corpse_params_.decay_energy_rate,
                                                         corpse_params_.max_ticks);
                    if (!fh.is_null()) {
                        energy_ledger_.death_to_corpse += static_cast<double>(d.corpse_energy);
                    } else {
                        energy_ledger_.death_corpse_loss += static_cast<double>(d.corpse_energy);
                    }
                } else if (d.corpse_energy > 0.f) {
                    energy_ledger_.death_corpse_loss += static_cast<double>(d.corpse_energy);
                }
            }

            for (const auto& b : animal_events_buf_[c].spawns) {
                detail::AgentRng rng = detail::AgentRng::from_step_slot(
                    sim_seed_, entity_step_counter_, b.parent_slot, 0x11u);
                const float phi  = kTwoPi * rng.uniform01();
                const float dist = 2.0f * b.radius;
                float cx         = b.x + dist * std::cos(phi);
                float cy         = b.y + dist * std::sin(phi);
                if (env.world_width > 2.f * b.radius) {
                    cx = clampf(cx, b.radius, env.world_width - b.radius);
                }
                if (env.world_height > 2.f * b.radius) {
                    cy = clampf(cy, b.radius, env.world_height - b.radius);
                }
                const EntityHandle ch = animals_.spawn(b.species,
                                                       cx,
                                                       cy,
                                                       b.radius,
                                                       b.child_reserve,
                                                       rng.next_u64(),
                                                       static_cast<std::int32_t>(b.parent_slot));
                if (!ch.is_null()) {
                    energy_ledger_.animal_breed_child += static_cast<double>(b.child_reserve);
                } else {
                    energy_ledger_.animal_breed_loss += static_cast<double>(b.child_reserve);
                }
            }
        }

        // 提交植物环形等面积无性分株（越界或池满未落池归入 plant_env_limit_loss；根茎重叠由后续 ContactEvent 驱动双亡）
        for (std::size_t c = 0; c < p_chunks; ++c) {
            for (const auto& spw : plant_events_buf_[c].spawns) {
                detail::AgentRng rng = detail::AgentRng::from_step_slot(
                    sim_seed_, entity_step_counter_, spw.parent_slot, 0x22u);
                const float phi  = kTwoPi * rng.uniform01();
                const float r2_0 = plant_params_.spread_dist_min * plant_params_.spread_dist_min;
                const float r2_1 = plant_params_.spread_dist_max * plant_params_.spread_dist_max;
                const float dist = std::sqrt(r2_0 + rng.uniform01() * (r2_1 - r2_0));
                const float cx   = spw.parent_x + dist * std::cos(phi);
                const float cy   = spw.parent_y + dist * std::sin(phi);

                if (env.world_width > 0.f && env.world_height > 0.f &&
                    (cx < 0.f || cx >= env.world_width || cy < 0.f || cy >= env.world_height)) {
                    energy_ledger_.plant_env_limit_loss += static_cast<double>(spw.offspring_reserve);
                    continue;
                }

                const float e_hat = clampf(spw.offspring_reserve / plant_params_.e_max, 0.f, 1.f);
                const float den   = std::pow(e_hat, plant_params_.canopy_exponent);
                const float rad   = plant_params_.min_radius +
                                    (plant_params_.max_radius - plant_params_.min_radius) * den;
                const EntityHandle ph = plants_.spawn(cx, cy, rad, spw.offspring_reserve, den);
                if (!ph.is_null()) {
                    energy_ledger_.plant_spread_child += static_cast<double>(spw.offspring_reserve);
                } else {
                    energy_ledger_.plant_env_limit_loss += static_cast<double>(spw.offspring_reserve);
                }
            }
        }

        // 全图稀疏风媒种子传播（空地概率最高，满密度区受 (1 - ρ_p/ρ_{p,max}) 自然抑制）
        if (plant_params_.wind_seed_rate > 0.f && !plants_.full() &&
            env.world_width > 0.f && env.world_height > 0.f) {
            detail::AgentRng wind_rng = detail::AgentRng::from_step_slot(
                sim_seed_, entity_step_counter_, 0u, 0x33u);
            const float lam              = plant_params_.wind_seed_rate;
            const auto base_k            = static_cast<std::uint32_t>(lam);
            const std::uint32_t k_trials = base_k + (wind_rng.uniform01() < (lam - static_cast<float>(base_k)) ? 1u : 0u);

            for (std::uint32_t k = 0; k < k_trials && !plants_.full(); ++k) {
                const float sx = wind_rng.uniform01() * env.world_width;
                const float sy = wind_rng.uniform01() * env.world_height;

                if (!env.sdf_grid.empty() &&
                    env.sdf_grid.sample(sx, sy, 0u, 1.0e6f) <= plant_params_.min_radius) {
                    continue;
                }

                const float rho_p = env.plant_density.empty()
                                        ? 0.f
                                        : std::max(0.f, env.plant_density.sample(sx, sy, 0u, 0.f));
                const float space_room = 1.0f - clampf(rho_p / plant_params_.max_local_density, 0.f, 1.f);
                if (!(space_room > 0.f)) {
                    continue;
                }

                const float local_e = clampf(env.climate_grid.sample(sx, sy, 0u, 1.0f), 0.f, 1.f);
                if (local_e < plant_params_.wind_min_env || wind_rng.uniform01() >= local_e * space_room) {
                    continue;
                }

                (void)spawn_plant(sx, sy, plant_params_.wind_seed_energy, true);
            }
        }
    }

    SpeciesCatalog catalog_;
    PlantParams plant_params_{};
    CorpseParams corpse_params_{};
    EnergyAuditLedger energy_ledger_{};

    AnimalPool animals_;
    PlantPool plants_;
    FoodPool foods_;
    ThreadPool thread_pool_;
    std::unique_ptr<IPolicyBackend> backend_;
    std::unique_ptr<StepPipeline> pipeline_;

    std::unique_ptr<IPerceptionStage> perception_;
    std::unique_ptr<IKinematicsStage> kinematics_;
    std::unique_ptr<IMetabolismStage> metabolism_;
    std::unique_ptr<IRewardStage> reward_;

    std::uint64_t sim_seed_            = 0xec051a2026ULL;
    std::uint64_t entity_step_counter_ = 0;
    float stream_day_tick_             = 1.0f;

    detail::ObservationIndexCSR obs_index_{};
    detail::ContactEvalContext contact_ctx_{};
    std::vector<detail::LocalAnimalEvents> animal_events_buf_{};
    std::vector<detail::LocalPlantEvents> plant_events_buf_{};
    std::vector<detail::LocalFoodEvents> food_events_buf_{};
    std::vector<EnergyAuditLedger> chunk_ledgers_buf_{};
};

} // namespace agent
} // namespace ecosim
