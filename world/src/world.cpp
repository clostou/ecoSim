/**
 * @file world.cpp
 * @brief 生态世界主控制器（EcosystemWorld）单帧分块邻域感知、Gather 刚体碰撞解算、双向接触收集与跨帧预取实现。
 */

#include "world.hpp"
#include <algorithm>
#include <cmath>
#include <stdexcept>

namespace ecosim {
namespace world {

EcosystemWorld::EcosystemWorld(const WorldConfig& cfg) {
    reset(cfg);
}

void EcosystemWorld::reset(const WorldConfig& cfg) {
    cfg.validate();
    config_       = cfg;
    spatial_spec_ = cfg.spatial_grid_spec();

    const GridSpec sdf_spec = cfg.sdf_grid_spec();
    sdf_map_.reset_empty(sdf_spec.cols, sdf_spec.rows, sdf_spec.cell_size);
    env_field_.reset(cfg);

    dynamic_grid_.reset(spatial_spec_, cfg.num_species);
    plant_grid_.reset(spatial_spec_, 0u);
    food_grid_.reset(spatial_spec_, 0u);
    density_fields_.reset(spatial_spec_, cfg.num_species);

    attached_mgr_         = nullptr;
    step_count_           = 0u;
    frame_day_tick_       = env_field_.day_tick();
    max_animal_radius_    = 4.0f;
    frame_prefetched_     = false;
    next_block_to_submit_ = 0u;
    contacts_.clear();
}

void EcosystemWorld::bake_obstacles(ecosim::agent::Span<const ObstacleBox> boxes,
                                    ecosim::agent::Span<const ObstacleCircle> circles,
                                    bool solid_border) {
    sdf_map_.bake_from_primitives(boxes, circles, solid_border);
}

void EcosystemWorld::bake_obstacles_from_mask(ecosim::agent::Span<const std::uint8_t> occupied_mask) {
    sdf_map_.bake_from_mask(occupied_mask);
}

void EcosystemWorld::clear_obstacles() {
    const GridSpec sdf_spec = config_.sdf_grid_spec();
    sdf_map_.reset_empty(sdf_spec.cols, sdf_spec.rows, sdf_spec.cell_size);
}

void EcosystemWorld::rebuild_static_grids(ecosim::agent::EcosystemAgentManager& mgr) {
    plant_grid_.reset(spatial_spec_, mgr.plants().capacity());
    plant_grid_.rebuild_from_pool(mgr.plants());
    mgr.clear_lifecycle_events(ecosim::agent::EntityKind::Plant);

    food_grid_.reset(spatial_spec_, mgr.foods().capacity());
    food_grid_.rebuild_from_pool(mgr.foods());
    mgr.clear_lifecycle_events(ecosim::agent::EntityKind::Food);

    attached_mgr_ = &mgr;
}

void EcosystemWorld::sync_static_grids(ecosim::agent::EcosystemAgentManager& mgr) {
    if (attached_mgr_ != &mgr ||
        plant_grid_.max_slots() != mgr.plants().capacity() ||
        food_grid_.max_slots() != mgr.foods().capacity()) {
        rebuild_static_grids(mgr);
        return;
    }
    plant_grid_.sync_from_manager(mgr, ecosim::agent::EntityKind::Plant);
    food_grid_.sync_from_manager(mgr, ecosim::agent::EntityKind::Food);
}

float EcosystemWorld::compute_max_animal_radius(const ecosim::agent::SpeciesCatalog& catalog) const noexcept {
    float max_r = 0.0f;
    const std::size_t n = catalog.size();
    for (std::size_t i = 0; i < n; ++i) {
        const auto sp = static_cast<ecosim::agent::SpeciesId>(i);
        if (catalog.contains(sp)) {
            max_r = std::max(max_r, catalog[sp].body_radius);
        }
    }
    return max_r > 0.0f ? max_r : 4.0f;
}

void EcosystemWorld::prepare_spatial_state(ecosim::agent::EcosystemAgentManager& mgr) {
    sync_static_grids(mgr);

    const std::uint32_t num_sp = std::max<std::uint32_t>(
        config_.num_species, static_cast<std::uint32_t>(mgr.catalog().size()));
    max_animal_radius_ = compute_max_animal_radius(mgr.catalog());

    dynamic_grid_.extract_and_build(mgr.animals(), mgr.executor(), num_sp);
    density_fields_.update(dynamic_grid_, plant_grid_, food_grid_);
}

void EcosystemWorld::submit_single_decision_block(ecosim::agent::EcosystemAgentManager& mgr,
                                                  std::size_t block_id) {
    using namespace ecosim::agent;

    const SlotRange br = mgr.decision_block_range(block_id);
    if (br.empty() || !mgr.has_block_work(br)) {
        return;
    }

    const AnimalPool& animals      = mgr.animals();
    const PlantPool& plants        = mgr.plants();
    const FoodPool& foods          = mgr.foods();
    const SpeciesCatalog& catalog  = mgr.catalog();
    const ScalarGridView clim_view = env_field_.as_grid_view();

    sorted_local_slots_.resize(br.size());
    const std::size_t n_alive = sort_block_slots_by_cell(
        br,
        animals,
        spatial_spec_.pow2_shift,
        spatial_spec_.cols,
        spatial_spec_.rows,
        sorted_local_slots_.data());

    // 若块内无存活个体但存在待投递的死亡 Discard 控制命令，仍需提交空观测块确保后端回收槽位
    if (n_alive == 0u) {
        mgr.submit_decision_block(block_id, {}, {});
        return;
    }

    block_animal_env_.assign(br.size(), 1.0f);

    const std::size_t chunks = (n_alive + 63u) / 64u;
    if (chunk_obs_bufs_.size() < chunks) {
        chunk_obs_bufs_.resize(chunks);
    }
    for (std::size_t c = 0; c < chunks; ++c) {
        chunk_obs_bufs_[c].clear();
    }

    const float* a_px          = animals.pos_x();
    const float* a_py          = animals.pos_y();
    const float* a_rad         = animals.radius();
    const float* a_res         = animals.reserve();
    const float* a_hp          = animals.health();
    const float* a_stam        = animals.stamina();
    const std::uint8_t* a_alv  = animals.alive();
    const SpeciesId* a_sp      = animals.species();

    const float* p_px          = plants.pos_x();
    const float* p_py          = plants.pos_y();
    const float* p_rad         = plants.radius();
    const float* p_res         = plants.reserve();
    const std::uint8_t* p_alv  = plants.alive();
    const std::uint32_t p_cap  = plants.capacity();

    const float* f_px          = foods.pos_x();
    const float* f_py          = foods.pos_y();
    const float* f_rad         = foods.radius();
    const float* f_res         = foods.reserve();
    const std::uint8_t* f_alv  = foods.alive();
    const std::uint32_t f_cap  = foods.capacity();

    const float max_plant_r = std::max(plants.collision_radius(), mgr.plant_params().max_radius);
    const float max_food_r  = mgr.corpse_params().max_radius;
    const float max_anim_r  = max_animal_radius_;
    const bool check_los    = config_.enable_terrain_los && sdf_map_.has_obstacles();

    mgr.executor().parallel_for(chunks, 1u, [&](SlotRange cr) {
        for (std::size_t c = cr.begin; c < cr.end; ++c) {
            const std::size_t idx_beg = c * 64u;
            const std::size_t idx_end = std::min<std::size_t>((c + 1u) * 64u, n_alive);
            auto& out_obs             = chunk_obs_bufs_[c];

            TopKNeighborCollector<kObsEntities> collector{};

            for (std::size_t k = idx_beg; k < idx_end; ++k) {
                const std::uint32_t local_slot = sorted_local_slots_[k];
                const auto obs_slot            = static_cast<std::uint32_t>(br.begin + local_slot);
                if (obs_slot >= animals.capacity() || a_alv[obs_slot] == 0u) {
                    continue;
                }

                const float ox = a_px[obs_slot];
                const float oy = a_py[obs_slot];
                block_animal_env_[local_slot] = clampf(clim_view.sample(ox, oy, 0u, 1.0f), 0.0f, 1.0f);

                const SpeciesId self_sp          = a_sp[obs_slot];
                const SpeciesProfile& profile    = catalog.at(self_sp);
                const SensorParams& sp           = profile.sensor;
                const InteractionParams& ip      = profile.interaction;
                const float vision_r             = sp.vision_radius;
                if (!(vision_r > 0.0f)) {
                    continue;
                }

                collector.reset(vision_r);

                // 1. 视野内静态地形障碍采样（先读 SDF 早停，命中视野时可选 8 方向球追踪或单最近垂足）
                if (sp.perceive_obstacles && sdf_map_.has_obstacles()) {
                    if (config_.enable_multi_dir_obstacle_obs) {
                        ObservationEvent dir_evs[SdfMap::kNumObstacleDirs];
                        const std::size_t n_obs = sdf_map_.collect_directional_obstacles(
                            obs_slot, ox, oy, vision_r, dir_evs);
                        for (std::size_t oi = 0u; oi < n_obs; ++oi) {
                            (void)collector.try_push(dir_evs[oi]);
                        }
                    } else {
                        ObservationEvent obs_ev{};
                        if (sdf_map_.make_obstacle_observation(obs_slot, ox, oy, vision_r, obs_ev)) {
                            (void)collector.try_push(obs_ev);
                        }
                    }
                }

                // 2. 动态动物网格扫描
                if (sp.perceive_allies || sp.perceive_other_species) {
                    const float reach      = vision_r + max_anim_r;
                    const std::int32_t gx0 = spatial_spec_.clamp_col(ox - reach);
                    const std::int32_t gx1 = spatial_spec_.clamp_col(ox + reach);
                    const std::int32_t gy0 = spatial_spec_.clamp_row(oy - reach);
                    const std::int32_t gy1 = spatial_spec_.clamp_row(oy + reach);

                    for (std::int32_t gy = gy0; gy <= gy1; ++gy) {
                        const std::uint32_t row_base = static_cast<std::uint32_t>(gy) * spatial_spec_.cols;
                        for (std::int32_t gx = gx0; gx <= gx1; ++gx) {
                            const std::uint32_t cid = row_base + static_cast<std::uint32_t>(gx);
                            if (!dynamic_grid_.is_cell_occupied(cid)) {
                                continue;
                            }
                            for (const EntityProxy& prx : dynamic_grid_.cell_proxies(cid)) {
                                const std::uint32_t tgt = prx.pool_id;
                                if (tgt == obs_slot || tgt >= animals.capacity() || a_alv[tgt] == 0u) {
                                    continue;
                                }
                                const SpeciesId tgt_sp = prx.species();
                                if (tgt_sp == self_sp) {
                                    if (!sp.perceive_allies) continue;
                                    if ((a_hp[tgt] + a_stam[tgt]) <= 0.0f) continue;
                                } else {
                                    if (!sp.perceive_other_species) continue;
                                    if (sp.other_species_is_prey) {
                                        if (!(a_res[tgt] > 0.0f)) continue;
                                    } else {
                                        if (!(a_hp[tgt] * a_stam[tgt] > 0.0f)) continue;
                                    }
                                }

                                const float dx     = prx.x - ox;
                                const float dy     = prx.y - oy;
                                const float d_ctr  = std::sqrt(dx * dx + dy * dy);
                                const float d_edge = std::max(0.0f, d_ctr - std::max(0.0f, a_rad[tgt]));
                                const float d2     = d_edge * d_edge;
                                if (d2 > collector.cutoff_dist_sq()) {
                                    continue;
                                }
                                if (check_los && !sdf_map_.has_line_of_sight(ox, oy, prx.x, prx.y)) {
                                    continue;
                                }

                                ObservationEvent ev{};
                                ev.observer_slot = obs_slot;
                                ev.target_kind   = EntityKind::Animal;
                                ev.target_slot   = tgt;
                                ev.dx            = dx;
                                ev.dy            = dy;
                                ev.sort_dist_sq  = d2;
                                (void)collector.try_push(ev);
                            }
                        }
                    }
                }

                // 3. 静态植物网格扫描（按外圈疏冠观测半径 r_p 计算表面净距）
                if (sp.perceive_plants && plant_grid_.total_active() > 0u) {
                    const float reach      = vision_r + max_plant_r;
                    const std::int32_t gx0 = spatial_spec_.clamp_col(ox - reach);
                    const std::int32_t gx1 = spatial_spec_.clamp_col(ox + reach);
                    const std::int32_t gy0 = spatial_spec_.clamp_row(oy - reach);
                    const std::int32_t gy1 = spatial_spec_.clamp_row(oy + reach);

                    for (std::int32_t gy = gy0; gy <= gy1; ++gy) {
                        const std::uint32_t row_base = static_cast<std::uint32_t>(gy) * spatial_spec_.cols;
                        for (std::int32_t gx = gx0; gx <= gx1; ++gx) {
                            const std::uint32_t cid = row_base + static_cast<std::uint32_t>(gx);
                            if (plant_grid_.cell_head(cid) == kInvalidSlot) {
                                continue;
                            }
                            plant_grid_.for_each_in_cell(cid, [&](std::uint32_t p) {
                                if (p >= p_cap || p_alv[p] == 0u) {
                                    return;
                                }
                                if (ip.can_eat_plants && !(p_res[p] > 0.0f)) {
                                    return;
                                }
                                const float tx     = p_px[p];
                                const float ty     = p_py[p];
                                const float dx     = tx - ox;
                                const float dy     = ty - oy;
                                const float d_ctr  = std::sqrt(dx * dx + dy * dy);
                                const float d_edge = std::max(0.0f, d_ctr - std::max(0.0f, p_rad[p]));
                                const float d2     = d_edge * d_edge;
                                if (d2 > collector.cutoff_dist_sq()) {
                                    return;
                                }
                                if (check_los && !sdf_map_.has_line_of_sight(ox, oy, tx, ty)) {
                                    return;
                                }

                                ObservationEvent ev{};
                                ev.observer_slot = obs_slot;
                                ev.target_kind   = EntityKind::Plant;
                                ev.target_slot   = p;
                                ev.dx            = dx;
                                ev.dy            = dy;
                                ev.sort_dist_sq  = d2;
                                (void)collector.try_push(ev);
                            });
                        }
                    }
                }

                // 4. 静态食物（尸体）网格扫描
                if (sp.perceive_corpses && ip.can_eat_corpses && food_grid_.total_active() > 0u) {
                    const float reach      = vision_r + max_food_r;
                    const std::int32_t gx0 = spatial_spec_.clamp_col(ox - reach);
                    const std::int32_t gx1 = spatial_spec_.clamp_col(ox + reach);
                    const std::int32_t gy0 = spatial_spec_.clamp_row(oy - reach);
                    const std::int32_t gy1 = spatial_spec_.clamp_row(oy + reach);

                    for (std::int32_t gy = gy0; gy <= gy1; ++gy) {
                        const std::uint32_t row_base = static_cast<std::uint32_t>(gy) * spatial_spec_.cols;
                        for (std::int32_t gx = gx0; gx <= gx1; ++gx) {
                            const std::uint32_t cid = row_base + static_cast<std::uint32_t>(gx);
                            if (food_grid_.cell_head(cid) == kInvalidSlot) {
                                continue;
                            }
                            food_grid_.for_each_in_cell(cid, [&](std::uint32_t f) {
                                if (f >= f_cap || f_alv[f] == 0u || !(f_res[f] > 0.0f)) {
                                    return;
                                }
                                const float tx     = f_px[f];
                                const float ty     = f_py[f];
                                const float dx     = tx - ox;
                                const float dy     = ty - oy;
                                const float d_ctr  = std::sqrt(dx * dx + dy * dy);
                                const float d_edge = std::max(0.0f, d_ctr - std::max(0.0f, f_rad[f]));
                                const float d2     = d_edge * d_edge;
                                if (d2 > collector.cutoff_dist_sq()) {
                                    return;
                                }
                                if (check_los && !sdf_map_.has_line_of_sight(ox, oy, tx, ty)) {
                                    return;
                                }

                                ObservationEvent ev{};
                                ev.observer_slot = obs_slot;
                                ev.target_kind   = EntityKind::Food;
                                ev.target_slot   = f;
                                ev.dx            = dx;
                                ev.dy            = dy;
                                ev.sort_dist_sq  = d2;
                                (void)collector.try_push(ev);
                            });
                        }
                    }
                }

                collector.append_to(out_obs);
            }
        }
    });

    std::size_t total_obs = 0;
    for (std::size_t c = 0; c < chunks; ++c) {
        total_obs += chunk_obs_bufs_[c].size();
    }
    merged_block_obs_.clear();
    if (merged_block_obs_.capacity() < total_obs) {
        merged_block_obs_.reserve(total_obs);
    }
    for (std::size_t c = 0; c < chunks; ++c) {
        const auto& cb = chunk_obs_bufs_[c];
        merged_block_obs_.insert(merged_block_obs_.end(), cb.begin(), cb.end());
    }

    mgr.submit_decision_block(
        block_id,
        Span<const ObservationEvent>(merged_block_obs_.data(), merged_block_obs_.size()),
        Span<const float>(block_animal_env_.data(), block_animal_env_.size()));
}

void EcosystemWorld::resolve_physics_and_collect_contacts(ecosim::agent::EcosystemAgentManager& mgr) {
    // 确保独立调用时空间网格与当前实体池同步
    prepare_spatial_state(mgr);
    resolve_physics_and_collect_contacts_ready(mgr);
}

void EcosystemWorld::resolve_physics_and_collect_contacts_ready(ecosim::agent::EcosystemAgentManager& mgr) {
    using namespace ecosim::agent;

    AnimalPool& animals     = mgr.animals();
    const PlantPool& plants = mgr.plants();
    const FoodPool& foods   = mgr.foods();

    const std::uint32_t a_hwm = animals.high_water_mark();
    const std::uint32_t p_hwm = plants.high_water_mark();

    const std::size_t a_chunks = (a_hwm + 63u) / 64u;
    const std::size_t p_chunks = (p_hwm + 63u) / 64u;

    const float dt         = config_.dt;
    const float world_w    = config_.width;
    const float world_h    = config_.height;
    const float slop       = config_.contact_slop;
    const float k_anim     = config_.animal_repulsion_stiffness;
    const float k_plant    = config_.plant_repulsion_stiffness;
    const float r_trunk    = plants.collision_radius();
    const bool has_sdf_obs = sdf_map_.has_obstacles();

    float max_vmax = 4.0f;
    for (std::size_t i = 0; i < mgr.catalog().size(); ++i) {
        const auto sp = static_cast<SpeciesId>(i);
        if (mgr.catalog().contains(sp)) {
            max_vmax = std::max(max_vmax, mgr.catalog()[sp].kinematics.v_max);
        }
    }

    // -------------------------------------------------------------------------
    // 第一阶段：64 槽对齐全核并行 Gather 刚体排斥、SDF 投影、边界夹紧与 commit_physics
    // -------------------------------------------------------------------------
    float actual_max_disp = max_vmax * dt;
    if (a_hwm > 0u) {
        resolved_pos_x_.assign(a_hwm, 0.0f);
        resolved_pos_y_.assign(a_hwm, 0.0f);
        resolved_vel_x_.assign(a_hwm, 0.0f);
        resolved_vel_y_.assign(a_hwm, 0.0f);
        animal_hit_obstacle_.assign(a_hwm, 0u);
        chunk_max_disp_.assign(a_chunks, 0.0f);

        const std::uint8_t* a_alv = animals.alive();
        const float* a_px         = animals.pos_x();
        const float* a_py         = animals.pos_y();
        const float* a_rad        = animals.radius();
        const float* a_nvx        = animals.next_vel_x();
        const float* a_nvy        = animals.next_vel_y();

        const std::uint8_t* p_alv = plants.alive();
        const float* p_px         = plants.pos_x();
        const float* p_py         = plants.pos_y();
        const std::uint32_t p_cap = plants.capacity();

        const float step_pad = max_vmax * dt;

        mgr.executor().parallel_for(a_chunks, 1u, [&](SlotRange cr) {
            for (std::size_t c = cr.begin; c < cr.end; ++c) {
                const std::size_t beg = c * 64u;
                const std::size_t end = std::min<std::size_t>((c + 1u) * 64u, a_hwm);
                float local_max_disp  = 0.0f;

                for (std::size_t i = beg; i < end; ++i) {
                    if (a_alv[i] == 0u) {
                        continue;
                    }

                    const float ox  = a_px[i];
                    const float oy  = a_py[i];
                    const float r_i = std::max(0.0f, a_rad[i]);
                    const float nvx = a_nvx[i];
                    const float nvy = a_nvy[i];

                    const float tx_i = ox + nvx * dt;
                    const float ty_i = oy + nvy * dt;

                    float corr_x = 0.0f;
                    float corr_y = 0.0f;
                    float rvx    = nvx;
                    float rvy    = nvy;

                    // 1. 邻近存活个体刚体排斥
                    {
                        const float reach      = r_i + max_animal_radius_ + step_pad;
                        const std::int32_t gx0 = spatial_spec_.clamp_col(tx_i - reach);
                        const std::int32_t gx1 = spatial_spec_.clamp_col(tx_i + reach);
                        const std::int32_t gy0 = spatial_spec_.clamp_row(ty_i - reach);
                        const std::int32_t gy1 = spatial_spec_.clamp_row(ty_i + reach);

                        for (std::int32_t gy = gy0; gy <= gy1; ++gy) {
                            const std::uint32_t row_base = static_cast<std::uint32_t>(gy) * spatial_spec_.cols;
                            for (std::int32_t gx = gx0; gx <= gx1; ++gx) {
                                const std::uint32_t cid = row_base + static_cast<std::uint32_t>(gx);
                                if (!dynamic_grid_.is_cell_occupied(cid)) {
                                    continue;
                                }
                                for (const EntityProxy& prx : dynamic_grid_.cell_proxies(cid)) {
                                    const std::uint32_t j = prx.pool_id;
                                    if (j == i || j >= a_hwm || a_alv[j] == 0u) {
                                        continue;
                                    }
                                    const float tx_j   = a_px[j] + a_nvx[j] * dt;
                                    const float ty_j   = a_py[j] + a_nvy[j] * dt;
                                    const float dx     = tx_i - tx_j;
                                    const float dy     = ty_i - ty_j;
                                    const float min_d  = r_i + std::max(0.0f, a_rad[j]);
                                    const float d2     = dx * dx + dy * dy;
                                    if (d2 >= min_d * min_d) {
                                        continue;
                                    }

                                    float nx = 0.0f;
                                    float ny = 0.0f;
                                    float d  = 0.0f;
                                    if (d2 > 1.0e-12f) {
                                        d              = std::sqrt(d2);
                                        const float id = 1.0f / d;
                                        nx             = dx * id;
                                        ny             = dy * id;
                                    } else {
                                        nx = (i < j) ? 1.0f : -1.0f;
                                        ny = 0.0f;
                                    }

                                    const float overlap = min_d - d;
                                    corr_x += k_anim * overlap * nx;
                                    corr_y += k_anim * overlap * ny;

                                    const float rel_vn = (rvx - a_nvx[j]) * nx + (rvy - a_nvy[j]) * ny;
                                    if (rel_vn < 0.0f) {
                                        rvx -= k_anim * rel_vn * nx;
                                        rvy -= k_anim * rel_vn * ny;
                                    }
                                }
                            }
                        }
                    }

                    // 2. 静态植物中心树干刚体排斥（严格采用 collision_radius r_{p,min}，保留外圈疏冠可自由进入）
                    if (plant_grid_.total_active() > 0u && r_trunk > 0.0f) {
                        const float reach      = r_i + r_trunk;
                        const std::int32_t gx0 = spatial_spec_.clamp_col(tx_i - reach);
                        const std::int32_t gx1 = spatial_spec_.clamp_col(tx_i + reach);
                        const std::int32_t gy0 = spatial_spec_.clamp_row(ty_i - reach);
                        const std::int32_t gy1 = spatial_spec_.clamp_row(ty_i + reach);

                        for (std::int32_t gy = gy0; gy <= gy1; ++gy) {
                            const std::uint32_t row_base = static_cast<std::uint32_t>(gy) * spatial_spec_.cols;
                            for (std::int32_t gx = gx0; gx <= gx1; ++gx) {
                                const std::uint32_t cid = row_base + static_cast<std::uint32_t>(gx);
                                if (plant_grid_.cell_head(cid) == kInvalidSlot) {
                                    continue;
                                }
                                plant_grid_.for_each_in_cell(cid, [&](std::uint32_t p) {
                                    if (p >= p_cap || p_alv[p] == 0u) {
                                        return;
                                    }
                                    const float dx    = tx_i - p_px[p];
                                    const float dy    = ty_i - p_py[p];
                                    const float min_d = r_i + r_trunk;
                                    const float d2    = dx * dx + dy * dy;
                                    if (d2 >= min_d * min_d) {
                                        return;
                                    }

                                    float nx = 1.0f;
                                    float ny = 0.0f;
                                    float d  = 0.0f;
                                    if (d2 > 1.0e-12f) {
                                        d              = std::sqrt(d2);
                                        const float id = 1.0f / d;
                                        nx             = dx * id;
                                        ny             = dy * id;
                                    } else {
                                        const float odx = ox - p_px[p];
                                        const float ody = oy - p_py[p];
                                        const float od2 = odx * odx + ody * ody;
                                        if (od2 > 1.0e-12f) {
                                            const float oid = 1.0f / std::sqrt(od2);
                                            nx              = odx * oid;
                                            ny              = ody * oid;
                                        }
                                    }

                                    const float overlap = min_d - d;
                                    corr_x += k_plant * overlap * nx;
                                    corr_y += k_plant * overlap * ny;

                                    const float vn = rvx * nx + rvy * ny;
                                    if (vn < 0.0f) {
                                        rvx -= vn * nx;
                                        rvy -= vn * ny;
                                    }
                                });
                            }
                        }
                    }

                    float rx          = tx_i + corr_x;
                    float ry          = ty_i + corr_y;
                    bool hit_obstacle = false;

                    // 3. 地形 SDF 静态障碍硬投影（最多迭代 2 次以稳健处理凹角交界）
                    if (has_sdf_obs) {
                        for (int iter = 0; iter < 2; ++iter) {
                            const float d_sdf = sdf_map_.sample_distance(rx, ry);
                            if (d_sdf < r_i) {
                                hit_obstacle      = true;
                                const Vec2f n_out = sdf_map_.sample_gradient(rx, ry);
                                if (n_out.norm_sq() > 1.0e-12f) {
                                    const float push = r_i - d_sdf;
                                    rx += n_out.x * push;
                                    ry += n_out.y * push;
                                    const float vn = rvx * n_out.x + rvy * n_out.y;
                                    if (vn < 0.0f) {
                                        rvx -= vn * n_out.x;
                                        rvy -= vn * n_out.y;
                                    }
                                } else {
                                    break;
                                }
                            } else {
                                if (iter == 0 && d_sdf <= r_i + slop) {
                                    hit_obstacle = true;
                                }
                                break;
                            }
                        }
                    }

                    // 4. 世界矩形外边界夹紧 [r_i, W - r_i] × [r_i, H - r_i]
                    const float min_bx = std::min(r_i, 0.5f * world_w);
                    const float max_bx = std::max(min_bx, world_w - r_i);
                    const float min_by = std::min(r_i, 0.5f * world_h);
                    const float max_by = std::max(min_by, world_h - r_i);

                    if (rx < min_bx) {
                        rx = min_bx;
                        if (rvx < 0.0f) rvx = 0.0f;
                        hit_obstacle = true;
                    } else if (rx > max_bx) {
                        rx = max_bx;
                        if (rvx > 0.0f) rvx = 0.0f;
                        hit_obstacle = true;
                    }

                    if (ry < min_by) {
                        ry = min_by;
                        if (rvy < 0.0f) rvy = 0.0f;
                        hit_obstacle = true;
                    } else if (ry > max_by) {
                        ry = max_by;
                        if (rvy > 0.0f) rvy = 0.0f;
                        hit_obstacle = true;
                    }

                    resolved_pos_x_[i]      = rx;
                    resolved_pos_y_[i]      = ry;
                    resolved_vel_x_[i]      = rvx;
                    resolved_vel_y_[i]      = rvy;
                    animal_hit_obstacle_[i] = hit_obstacle ? 1u : 0u;

                    const float disp = std::max(std::fabs(rx - ox), std::fabs(ry - oy));
                    if (disp > local_max_disp) {
                        local_max_disp = disp;
                    }
                }

                chunk_max_disp_[c] = local_max_disp;
            }
        });

        for (std::size_t c = 0; c < a_chunks; ++c) {
            actual_max_disp = std::max(actual_max_disp, chunk_max_disp_[c]);
        }

        mgr.commit_physics(
            resolved_pos_x_.data(),
            resolved_pos_y_.data(),
            resolved_vel_x_.data(),
            resolved_vel_y_.data());
    }

    // -------------------------------------------------------------------------
    // 第二阶段：无锁分片收集全部双向与障碍接触事件 ContactEvent[]
    // -------------------------------------------------------------------------
    const std::size_t total_contact_chunks = a_chunks + p_chunks;
    if (total_contact_chunks == 0u) {
        contacts_.clear();
        return;
    }

    if (chunk_contact_bufs_.size() < total_contact_chunks) {
        chunk_contact_bufs_.resize(total_contact_chunks);
    }
    for (std::size_t c = 0; c < total_contact_chunks; ++c) {
        chunk_contact_bufs_[c].clear();
    }

    const std::uint8_t* a_alv = animals.alive();
    const float* a_px         = animals.pos_x();
    const float* a_py         = animals.pos_y();
    const float* a_rad        = animals.radius();

    const std::uint8_t* p_alv = plants.alive();
    const float* p_px         = plants.pos_x();
    const float* p_py         = plants.pos_y();
    const float* p_rad        = plants.radius();
    const std::uint32_t p_cap = plants.capacity();

    const std::uint8_t* f_alv = foods.alive();
    const float* f_px         = foods.pos_x();
    const float* f_py         = foods.pos_y();
    const float* f_rad        = foods.radius();
    const std::uint32_t f_cap = foods.capacity();

    const float max_plant_r = std::max(r_trunk, mgr.plant_params().max_radius);
    const float max_food_r  = mgr.corpse_params().max_radius;

    // 2A. 动物相关接触：Animal-Obstacle、Animal-Animal (i < j)、Animal-Plant (外圈疏冠 r_p)、Animal-Food
    if (a_chunks > 0u) {
        mgr.executor().parallel_for(a_chunks, 1u, [&](SlotRange cr) {
            for (std::size_t c = cr.begin; c < cr.end; ++c) {
                const std::size_t beg = c * 64u;
                const std::size_t end = std::min<std::size_t>((c + 1u) * 64u, a_hwm);
                auto& out_ev          = chunk_contact_bufs_[c];

                for (std::size_t i_sz = beg; i_sz < end; ++i_sz) {
                    const auto i = static_cast<std::uint32_t>(i_sz);
                    if (a_alv[i] == 0u) {
                        continue;
                    }
                    const float ax  = a_px[i];
                    const float ay  = a_py[i];
                    const float r_i = std::max(0.0f, a_rad[i]);

                    if (animal_hit_obstacle_[i] != 0u) {
                        ContactEvent::push_pair(out_ev, EntityKind::Animal, i, EntityKind::Obstacle, 0u);
                    }

                    // Animal - Animal (仅收集 i < j 避免同一无向对双向重复产生)
                    {
                        const float reach      = r_i + max_animal_radius_ + slop + actual_max_disp;
                        const std::int32_t gx0 = spatial_spec_.clamp_col(ax - reach);
                        const std::int32_t gx1 = spatial_spec_.clamp_col(ax + reach);
                        const std::int32_t gy0 = spatial_spec_.clamp_row(ay - reach);
                        const std::int32_t gy1 = spatial_spec_.clamp_row(ay + reach);

                        for (std::int32_t gy = gy0; gy <= gy1; ++gy) {
                            const std::uint32_t row_base = static_cast<std::uint32_t>(gy) * spatial_spec_.cols;
                            for (std::int32_t gx = gx0; gx <= gx1; ++gx) {
                                const std::uint32_t cid = row_base + static_cast<std::uint32_t>(gx);
                                if (!dynamic_grid_.is_cell_occupied(cid)) {
                                    continue;
                                }
                                for (const EntityProxy& prx : dynamic_grid_.cell_proxies(cid)) {
                                    const std::uint32_t j = prx.pool_id;
                                    if (j <= i || j >= a_hwm || a_alv[j] == 0u) {
                                        continue;
                                    }
                                    const float dx     = a_px[j] - ax;
                                    const float dy     = a_py[j] - ay;
                                    const float thresh = r_i + std::max(0.0f, a_rad[j]) + slop;
                                    if (dx * dx + dy * dy <= thresh * thresh) {
                                        ContactEvent::push_pair(out_ev, EntityKind::Animal, i, EntityKind::Animal, j);
                                    }
                                }
                            }
                        }
                    }

                    // Animal - Plant 外圈疏冠进食接触（采用疏冠外径 plants.radius()[p]）
                    if (plant_grid_.total_active() > 0u) {
                        const float reach      = r_i + max_plant_r + slop;
                        const std::int32_t gx0 = spatial_spec_.clamp_col(ax - reach);
                        const std::int32_t gx1 = spatial_spec_.clamp_col(ax + reach);
                        const std::int32_t gy0 = spatial_spec_.clamp_row(ay - reach);
                        const std::int32_t gy1 = spatial_spec_.clamp_row(ay + reach);

                        for (std::int32_t gy = gy0; gy <= gy1; ++gy) {
                            const std::uint32_t row_base = static_cast<std::uint32_t>(gy) * spatial_spec_.cols;
                            for (std::int32_t gx = gx0; gx <= gx1; ++gx) {
                                const std::uint32_t cid = row_base + static_cast<std::uint32_t>(gx);
                                if (plant_grid_.cell_head(cid) == kInvalidSlot) {
                                    continue;
                                }
                                plant_grid_.for_each_in_cell(cid, [&](std::uint32_t p) {
                                    if (p >= p_cap || p_alv[p] == 0u) {
                                        return;
                                    }
                                    const float dx     = p_px[p] - ax;
                                    const float dy     = p_py[p] - ay;
                                    const float thresh = r_i + std::max(0.0f, p_rad[p]) + slop;
                                    if (dx * dx + dy * dy <= thresh * thresh) {
                                        ContactEvent::push_pair(out_ev, EntityKind::Animal, i, EntityKind::Plant, p);
                                    }
                                });
                            }
                        }
                    }

                    // Animal - Food 进食接触
                    if (food_grid_.total_active() > 0u) {
                        const float reach      = r_i + max_food_r + slop;
                        const std::int32_t gx0 = spatial_spec_.clamp_col(ax - reach);
                        const std::int32_t gx1 = spatial_spec_.clamp_col(ax + reach);
                        const std::int32_t gy0 = spatial_spec_.clamp_row(ay - reach);
                        const std::int32_t gy1 = spatial_spec_.clamp_row(ay + reach);

                        for (std::int32_t gy = gy0; gy <= gy1; ++gy) {
                            const std::uint32_t row_base = static_cast<std::uint32_t>(gy) * spatial_spec_.cols;
                            for (std::int32_t gx = gx0; gx <= gx1; ++gx) {
                                const std::uint32_t cid = row_base + static_cast<std::uint32_t>(gx);
                                if (food_grid_.cell_head(cid) == kInvalidSlot) {
                                    continue;
                                }
                                food_grid_.for_each_in_cell(cid, [&](std::uint32_t f) {
                                    if (f >= f_cap || f_alv[f] == 0u) {
                                        return;
                                    }
                                    const float dx     = f_px[f] - ax;
                                    const float dy     = f_py[f] - ay;
                                    const float thresh = r_i + std::max(0.0f, f_rad[f]) + slop;
                                    if (dx * dx + dy * dy <= thresh * thresh) {
                                        ContactEvent::push_pair(out_ev, EntityKind::Animal, i, EntityKind::Food, f);
                                    }
                                });
                            }
                        }
                    }
                }
            }
        });
    }

    // 2B. 植物相关接触：Plant-Obstacle（d_sdf < r_p）与 Plant-Plant 根茎重叠（p1 < p2 且 d < 2 * r_{p,min}）
    if (p_chunks > 0u) {
        const float trunk_overlap_dist = 2.0f * r_trunk;
        const float trunk_overlap_d2   = trunk_overlap_dist * trunk_overlap_dist;
        const std::int32_t cell_span   = std::max<std::int32_t>(
            1, static_cast<std::int32_t>(std::ceil(trunk_overlap_dist * spatial_spec_.inv_cell_size)));
        const auto max_gx = static_cast<std::int32_t>(spatial_spec_.cols) - 1;
        const auto max_gy = static_cast<std::int32_t>(spatial_spec_.rows) - 1;

        mgr.executor().parallel_for(p_chunks, 1u, [&](SlotRange cr) {
            for (std::size_t c = cr.begin; c < cr.end; ++c) {
                const std::size_t beg = c * 64u;
                const std::size_t end = std::min<std::size_t>((c + 1u) * 64u, p_hwm);
                auto& out_ev          = chunk_contact_bufs_[a_chunks + c];

                for (std::size_t p_sz = beg; p_sz < end; ++p_sz) {
                    const auto p1 = static_cast<std::uint32_t>(p_sz);
                    if (p_alv[p1] == 0u) {
                        continue;
                    }

                    const float px1 = p_px[p1];
                    const float py1 = p_py[p1];
                    const float rp1 = std::max(0.0f, p_rad[p1]);

                    // 植物外冠侵入静态地形障碍
                    if (has_sdf_obs && sdf_map_.sample_distance(px1, py1) < rp1) {
                        ContactEvent::push_pair(out_ev, EntityKind::Plant, p1, EntityKind::Obstacle, 0u);
                    }

                    // 植物间中心刚体树干根茎重叠检测（周围 3×3 邻格，仅当 d < 2 * r_{p,min} 时触发）
                    if (trunk_overlap_d2 > 0.0f) {
                        const std::int32_t gxc = spatial_spec_.clamp_col(px1);
                        const std::int32_t gyc = spatial_spec_.clamp_row(py1);
                        const std::int32_t gx0 = std::max<std::int32_t>(0, gxc - cell_span);
                        const std::int32_t gx1 = std::min<std::int32_t>(max_gx, gxc + cell_span);
                        const std::int32_t gy0 = std::max<std::int32_t>(0, gyc - cell_span);
                        const std::int32_t gy1 = std::min<std::int32_t>(max_gy, gyc + cell_span);

                        for (std::int32_t gy = gy0; gy <= gy1; ++gy) {
                            const std::uint32_t row_base = static_cast<std::uint32_t>(gy) * spatial_spec_.cols;
                            for (std::int32_t gx = gx0; gx <= gx1; ++gx) {
                                const std::uint32_t cid = row_base + static_cast<std::uint32_t>(gx);
                                if (plant_grid_.cell_head(cid) == kInvalidSlot) {
                                    continue;
                                }
                                plant_grid_.for_each_in_cell(cid, [&](std::uint32_t p2) {
                                    if (p2 <= p1 || p2 >= p_cap || p_alv[p2] == 0u) {
                                        return;
                                    }
                                    const float dx = p_px[p2] - px1;
                                    const float dy = p_py[p2] - py1;
                                    if (dx * dx + dy * dy < trunk_overlap_d2) {
                                        ContactEvent::push_pair(out_ev, EntityKind::Plant, p1, EntityKind::Plant, p2);
                                    }
                                });
                            }
                        }
                    }
                }
            }
        });
    }

    std::size_t total_contacts = 0;
    for (std::size_t c = 0; c < total_contact_chunks; ++c) {
        total_contacts += chunk_contact_bufs_[c].size();
    }
    contacts_.clear();
    if (contacts_.capacity() < total_contacts) {
        contacts_.reserve(total_contacts);
    }
    for (std::size_t c = 0; c < total_contact_chunks; ++c) {
        const auto& cb = chunk_contact_bufs_[c];
        contacts_.insert(contacts_.end(), cb.begin(), cb.end());
    }
}

ecosim::agent::EntityStepEnv EcosystemWorld::make_entity_step_env(float frame_day_tick) const noexcept {
    ecosim::agent::EntityStepEnv env{};
    env.day_tick       = frame_day_tick;
    env.world_width    = config_.width;
    env.world_height   = config_.height;
    env.climate_grid   = env_field_.as_grid_view();
    env.animal_density = density_fields_.animal_density_view();
    env.plant_density  = density_fields_.plant_density_view();
    env.food_density   = density_fields_.food_density_view();
    env.sdf_grid       = sdf_map_.as_grid_view();
    return env;
}

void EcosystemWorld::begin_frame_and_prefetch_block0(ecosim::agent::EcosystemAgentManager& mgr) {
    if (frame_prefetched_) {
        throw std::logic_error("EcosystemWorld::begin_frame_and_prefetch_block0: previous prefetched frame not finished");
    }

    // 静态网格前置同步 + 动态动物 CSR 网格与三套 3×3 平滑密度表重建
    prepare_spatial_state(mgr);

    frame_day_tick_ = env_field_.day_tick();
    mgr.begin_decision_step(frame_day_tick_);

    next_block_to_submit_        = 0u;
    const std::size_t num_blocks = mgr.num_decision_blocks();
    while (next_block_to_submit_ < num_blocks) {
        const ecosim::agent::SlotRange br = mgr.decision_block_range(next_block_to_submit_);
        if (!br.empty() && mgr.has_block_work(br)) {
            submit_single_decision_block(mgr, next_block_to_submit_);
            ++next_block_to_submit_;
            break;
        }
        ++next_block_to_submit_;
    }

    frame_prefetched_ = true;
}

void EcosystemWorld::finish_prefetched_frame(ecosim::agent::EcosystemAgentManager& mgr) {
    if (!frame_prefetched_) {
        begin_frame_and_prefetch_block0(mgr);
    }

    try {
        const std::size_t num_blocks = mgr.num_decision_blocks();
        for (std::size_t b = next_block_to_submit_; b < num_blocks; ++b) {
            const ecosim::agent::SlotRange br = mgr.decision_block_range(b);
            if (!br.empty() && mgr.has_block_work(br)) {
                submit_single_decision_block(mgr, b);
            }
        }

        // 在尾块异步决策等待窗口期内原位更新二维气候场并推进下一帧昼夜标量
        ++step_count_;
        env_field_.step_in_place(mgr.executor(), config_.initial_tick + step_count_);

        // 回收全部决策动作并写入试探速度 next_vel_x/y
        mgr.finish_decision_step();
        frame_prefetched_     = false;
        next_block_to_submit_ = 0u;
    } catch (...) {
        mgr.cancel_decision_step();
        frame_prefetched_     = false;
        next_block_to_submit_ = 0u;
        throw;
    }

    // 全核 Gather 刚体排斥 + SDF 投影 + commit_physics + 双向 ContactEvent 收集
    resolve_physics_and_collect_contacts_ready(mgr);

    // 全体有机具能实体统一演化 + 消费 SlotLifecycleEvent 增量同步静态网格
    const ecosim::agent::EntityStepEnv step_env = make_entity_step_env(frame_day_tick_);
    mgr.step_entities(
        ecosim::agent::Span<const ecosim::agent::ContactEvent>(contacts_.data(), contacts_.size()),
        step_env);
    sync_static_grids(mgr);
}

void EcosystemWorld::cancel_prefetched_frame(ecosim::agent::EcosystemAgentManager& mgr) noexcept {
    if (frame_prefetched_) {
        mgr.cancel_decision_step();
        frame_prefetched_     = false;
        next_block_to_submit_ = 0u;
    }
}

void EcosystemWorld::step(ecosim::agent::EcosystemAgentManager& mgr) {
    begin_frame_and_prefetch_block0(mgr);
    finish_prefetched_frame(mgr);
}

} // namespace world
} // namespace ecosim
