/**
 * @file test_world_main.cpp
 * @brief ecosim::world 模块独立单元测试套件：
 * 1. SdfMap 线性时间欧氏距离场精度（矩形与圆形障碍内外有向距离、单位外法线梯度、地形视线遮挡、最近障碍观测生成）；
 * 2. DynamicCSRGrid 64 槽并行代理提取与单线程三趟构建、64-bit occ_mask 位图、多物种分格计数及非 2 幂边长回退；
 * 3. StaticEntityGrid 按序消费 SlotLifecycleEvent（含同槽同帧先释放后跨格重生迁移、头中尾节点摘除与计数守恒）；
 * 4. DensityFieldSet 横纵可分离 3×3 盒式均值平滑数值精度与多层动物密度视图；
 * 5. EnvironmentField 行块并行原位气候更新（单线程与多线程位级一致性、值域有界性、昼夜节律）；
 * 6. EcosystemWorld 物理几何规则（植物内圈树干刚体排斥与外圈疏冠自由驻留啃食、植株间仅树干根茎重叠触发双亡接触、SDF 贴墙硬投影不穿墙）及单帧/跨帧预取闭环守恒验证。
 */

#include <world.hpp>

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <vector>

using namespace ecosim::agent;
using namespace ecosim::world;

namespace {

int g_failures = 0;

#define CHECK_TRUE(expr)                                                                     \
    do {                                                                                     \
        if (!(expr)) {                                                                       \
            std::fprintf(stderr, "[FAIL] %s:%d: %s\n", __FILE__, __LINE__, #expr);           \
            ++g_failures;                                                                    \
        }                                                                                    \
    } while (0)

#define CHECK_NEAR(a, b, tol)                                                                \
    do {                                                                                     \
        const double _da = static_cast<double>(a);                                           \
        const double _db = static_cast<double>(b);                                           \
        if (std::fabs(_da - _db) > static_cast<double>(tol)) {                               \
            std::fprintf(stderr, "[FAIL] %s:%d: |%g - %g| > %g (%s vs %s)\n",                \
                         __FILE__, __LINE__, _da, _db, static_cast<double>(tol), #a, #b);    \
            ++g_failures;                                                                    \
        }                                                                                    \
    } while (0)

// -----------------------------------------------------------------------------
// 1. SdfMap 精确欧氏有向距离、外法线梯度与地形视线判定测试
// -----------------------------------------------------------------------------
void test_sdf_map_accuracy_and_los() {
    // 1A. 空地图默认状态
    SdfMap empty_sdf(64, 64, 4.0f);
    CHECK_TRUE(!empty_sdf.has_obstacles());
    CHECK_NEAR(empty_sdf.sample_distance(50.f, 60.f), SdfMap::kFarDistance, 1.0f);
    CHECK_TRUE(empty_sdf.has_line_of_sight(10.f, 10.f, 200.f, 200.f));

    ObservationEvent dummy_ev{};
    CHECK_TRUE(!empty_sdf.make_obstacle_observation(0u, 50.f, 50.f, 100.f, dummy_ev));

    // 1B. 栅格对齐矩形障碍：[80, 160] × [100, 180]（cell_size = 2.0，格心完整落入闭区间 [80,160]x[100,180]）
    SdfMap box_sdf(128, 128, 2.0f);
    const ObstacleBox box = ObstacleBox::from_min_max(80.0f, 100.0f, 160.0f, 180.0f);
    box_sdf.bake_from_primitives(Span<const ObstacleBox>(&box, 1), {});
    CHECK_TRUE(box_sdf.has_obstacles());

    // 矩形左侧外部点 (50, 140)：精确距离 80 - 50 = +30，外法线 (-1, 0)
    CHECK_NEAR(box_sdf.sample_distance(50.0f, 140.0f), 30.0f, 1.0e-3f);
    const Vec2f n_left = box_sdf.sample_gradient(50.0f, 140.0f);
    CHECK_NEAR(n_left.x, -1.0f, 1.0e-3f);
    CHECK_NEAR(n_left.y, 0.0f, 1.0e-3f);

    // 矩形右侧外部点 (185, 140)：精确距离 185 - 160 = +25，外法线 (+1, 0)
    CHECK_NEAR(box_sdf.sample_distance(185.0f, 140.0f), 25.0f, 1.0e-3f);
    const Vec2f n_right = box_sdf.sample_gradient(185.0f, 140.0f);
    CHECK_NEAR(n_right.x, 1.0f, 1.0e-3f);
    CHECK_NEAR(n_right.y, 0.0f, 1.0e-3f);

    // 矩形右上外角点 (190, 220)：距角点 (160, 180) 欧氏距离 sqrt(30^2 + 40^2) = 50
    CHECK_NEAR(box_sdf.sample_distance(190.0f, 220.0f), 50.0f, 1.2f);
    const Vec2f n_corner = box_sdf.sample_gradient(190.0f, 220.0f);
    CHECK_NEAR(n_corner.x, 0.6f, 0.05f);
    CHECK_NEAR(n_corner.y, 0.8f, 0.05f);

    // 矩形内部点 (100, 140)：距左边界 80 最近，负嵌入深度 -20，外法线指向左 (-1, 0)
    CHECK_NEAR(box_sdf.sample_distance(100.0f, 140.0f), -20.0f, 1.0e-3f);
    const Vec2f n_inside = box_sdf.sample_gradient(100.0f, 140.0f);
    CHECK_NEAR(n_inside.x, -1.0f, 1.0e-3f);
    CHECK_NEAR(n_inside.y, 0.0f, 1.0e-3f);

    // 最近障碍表面观测事件：在 (60, 140) 距左壁 x=80 距离为 20，相对位移应为 (+20, 0)
    ObservationEvent obs_ev{};
    CHECK_TRUE(box_sdf.make_obstacle_observation(7u, 60.0f, 140.0f, 30.0f, obs_ev));
    CHECK_TRUE(obs_ev.observer_slot == 7u && obs_ev.target_kind == EntityKind::Obstacle);
    CHECK_NEAR(obs_ev.dx, 20.0f, 0.05f);
    CHECK_NEAR(obs_ev.dy, 0.0f, 0.05f);
    CHECK_NEAR(obs_ev.sort_dist_sq, 400.0f, 2.0f);
    CHECK_TRUE(!box_sdf.make_obstacle_observation(7u, 60.0f, 140.0f, 15.0f, obs_ev));

    // 地形视线判定：穿过矩形被阻挡，绕过矩形上方通畅
    CHECK_TRUE(!box_sdf.has_line_of_sight(50.0f, 140.0f, 190.0f, 140.0f));
    CHECK_TRUE(!box_sdf.has_line_of_sight(50.0f, 90.0f, 190.0f, 190.0f));
    CHECK_TRUE(box_sdf.has_line_of_sight(50.0f, 80.0f, 190.0f, 80.0f));
    CHECK_TRUE(!box_sdf.has_line_of_sight(120.0f, 140.0f, 190.0f, 140.0f)); // 起点在障碍内

    // 1C. 圆形障碍：圆心 (128, 128)，半径 40（cell_size = 2.0）
    SdfMap cir_sdf(128, 128, 2.0f);
    const ObstacleCircle circle{128.0f, 128.0f, 40.0f};
    cir_sdf.bake_from_primitives({}, Span<const ObstacleCircle>(&circle, 1));

    // 沿 36.87 度方向 (cos=0.8, sin=0.6) 测试圆外 r=75 与圆内 r=20
    const float ext_x = 128.0f + 75.0f * 0.8f;
    const float ext_y = 128.0f + 75.0f * 0.6f;
    CHECK_NEAR(cir_sdf.sample_distance(ext_x, ext_y), 35.0f, 1.2f);
    const Vec2f n_cir = cir_sdf.sample_gradient(ext_x, ext_y);
    CHECK_NEAR(n_cir.x, 0.8f, 0.04f);
    CHECK_NEAR(n_cir.y, 0.6f, 0.04f);

    const float int_x = 128.0f + 20.0f * 0.8f;
    const float int_y = 128.0f + 20.0f * 0.6f;
    CHECK_NEAR(cir_sdf.sample_distance(int_x, int_y), -20.0f, 1.2f);

    // 1D. 带 SDF 距离早停的 8 方向球追踪测试（纵向狭窄走廊：左墙 [0, 80]，右墙 [116, 256]，上下贯通）
    SdfMap corridor_sdf(128, 128, 2.0f);
    const ObstacleBox corridor_walls[2] = {
        ObstacleBox::from_min_max(0.0f, 0.0f, 80.0f, 256.0f),
        ObstacleBox::from_min_max(116.0f, 0.0f, 256.0f, 256.0f)
    };
    corridor_sdf.bake_from_primitives(Span<const ObstacleBox>(corridor_walls, 2), {});

    ObservationEvent dir_evs[SdfMap::kNumObstacleDirs]{};
    // 观测点 (96, 128) 距左墙 16、距右墙 20：若 max_radius=12 (< d0=16)，首步 SDF 读取直接早停返回 0
    CHECK_TRUE(corridor_sdf.collect_directional_obstacles(3u, 96.0f, 128.0f, 12.0f, dir_evs) == 0u);
    // 若 max_radius=60：左右及四条对角线共 6 个方向均命中墙面，正上与正下贯通方向不命中
    const std::size_t n_hits = corridor_sdf.collect_directional_obstacles(3u, 96.0f, 128.0f, 60.0f, dir_evs);
    CHECK_TRUE(n_hits == 6u);
    bool hit_left = false;
    bool hit_right = false;
    for (std::size_t i = 0; i < n_hits; ++i) {
        if (dir_evs[i].dx < -14.0f && std::fabs(dir_evs[i].dy) < 1e-3f) hit_left = true;
        if (dir_evs[i].dx >  18.0f && std::fabs(dir_evs[i].dy) < 1e-3f) hit_right = true;
    }
    CHECK_TRUE(hit_left && hit_right);
}

// -----------------------------------------------------------------------------
// 2. DynamicCSRGrid 三趟构建、occ_mask 占空位图与多物种分格统计测试
// -----------------------------------------------------------------------------
void test_dynamic_csr_grid() {
    // 校验 2 幂位移与非 2 幂除法两种坐标规格
    const GridSpec pow2_spec    = GridSpec::make(512.0f, 512.0f, 32.0f); // 16×16 = 256 格 (4 个 64-bit 字)
    const GridSpec nonpow2_spec = GridSpec::make(500.0f, 500.0f, 25.0f); // 20×20 = 400 格
    CHECK_TRUE(pow2_spec.use_pow2_shift && pow2_spec.pow2_shift == 5u);
    CHECK_TRUE(pow2_spec.cols == 16u && pow2_spec.rows == 16u);
    CHECK_TRUE(!nonpow2_spec.use_pow2_shift && nonpow2_spec.cols == 20u && nonpow2_spec.rows == 20u);
    CHECK_TRUE(nonpow2_spec.cell_index(60.0f, 80.0f) == (3u * 20u + 2u));

    AnimalPool animals(256);
    ThreadPool pool(4);

    std::vector<std::uint32_t> expected_prey(pow2_spec.num_cells(), 0u);
    std::vector<std::uint32_t> expected_pred(pow2_spec.num_cells(), 0u);

    // 跨多个 64 槽分片投放 160 只猎物与捕食者，随后随机标记部分死亡制造位图空洞
    std::vector<EntityHandle> handles;
    for (int i = 0; i < 160; ++i) {
        const SpeciesId sp = (i % 3 == 0) ? kSpeciesPredator : kSpeciesPrey;
        const float x      = std::fmod(static_cast<float>(i * 37 + 11), 512.0f);
        const float y      = std::fmod(static_cast<float>(i * 53 + 19), 512.0f);
        handles.push_back(animals.spawn(sp, x, y, 4.0f, 50.0f, static_cast<std::uint64_t>(i + 1)));
    }
    for (int i = 0; i < 160; i += 5) {
        CHECK_TRUE(animals.mark_dead(handles[static_cast<std::size_t>(i)].slot, 0.0f));
    }

    for (std::uint32_t s = 0; s < animals.high_water_mark(); ++s) {
        if (animals.alive()[s] == 0u) {
            continue;
        }
        const std::uint32_t cid = pow2_spec.cell_index(animals.pos_x()[s], animals.pos_y()[s]);
        if (animals.species()[s] == kSpeciesPrey) {
            ++expected_prey[cid];
        } else {
            ++expected_pred[cid];
        }
    }

    DynamicCSRGrid grid(pow2_spec, 2u);
    grid.extract_and_build(animals, pool, 2u);

    CHECK_TRUE(grid.total_proxies() == animals.active_count());
    CHECK_TRUE(grid.cell_start().size() == pow2_spec.num_cells() + 1u);
    CHECK_TRUE(grid.cell_start()[pow2_spec.num_cells()] == animals.active_count());

    const auto prey_counts = grid.species_cell_counts(kSpeciesPrey);
    const auto pred_counts = grid.species_cell_counts(kSpeciesPredator);

    for (std::uint32_t cid = 0; cid < pow2_spec.num_cells(); ++cid) {
        const auto cell_span    = grid.cell_proxies(cid);
        const std::uint32_t tot = expected_prey[cid] + expected_pred[cid];
        CHECK_TRUE(cell_span.size() == tot);
        CHECK_TRUE(prey_counts[cid] == expected_prey[cid]);
        CHECK_TRUE(pred_counts[cid] == expected_pred[cid]);
        CHECK_TRUE(grid.is_cell_occupied(cid) == (tot > 0u));

        for (const EntityProxy& p : cell_span) {
            CHECK_TRUE(p.kind() == EntityKind::Animal);
            CHECK_TRUE(animals.alive()[p.pool_id] != 0u);
            CHECK_TRUE(pow2_spec.cell_index(p.x, p.y) == cid);
        }
    }
}

// -----------------------------------------------------------------------------
// 3. StaticEntityGrid 按序消费 SlotLifecycleEvent（含同槽同帧释放即跨格重生）测试
// -----------------------------------------------------------------------------
void verify_static_grid_invariants(const StaticEntityGrid& grid, const OrganicEntityPoolBase& pool) {
    CHECK_TRUE(grid.total_active() == pool.active_count());
    std::uint32_t sum_counts = 0;

    for (std::uint32_t cid = 0; cid < grid.num_cells(); ++cid) {
        const std::uint32_t cnt = grid.cell_count(cid);
        sum_counts += cnt;

        std::uint32_t walked = 0;
        std::int32_t prev_id = kInvalidSlot;
        std::int32_t cur_id  = grid.cell_head(cid);
        while (cur_id != kInvalidSlot) {
            const auto s = static_cast<std::uint32_t>(cur_id);
            CHECK_TRUE(s < pool.capacity() && pool.alive()[s] != 0u);
            CHECK_TRUE(grid.slot_cell(s) == static_cast<std::int32_t>(cid));
            CHECK_TRUE(grid.prev_slot(s) == prev_id);
            CHECK_TRUE(grid.cell_index(pool.pos_x()[s], pool.pos_y()[s]) == cid);

            prev_id = cur_id;
            cur_id  = grid.next_slot(s);
            ++walked;
            CHECK_TRUE(walked <= pool.capacity());
        }
        CHECK_TRUE(walked == cnt);
    }
    CHECK_TRUE(sum_counts == pool.active_count());
}

void test_static_entity_grid_lifecycle_replay() {
    const GridSpec spec = GridSpec::make(256.0f, 256.0f, 32.0f); // 8×8 = 64 格
    PlantPool plants(64, 2.0f);
    StaticEntityGrid plant_grid(spec, 64);

    // 在 cell(0,0)=0 中连续放入 3 株植物 (slot 0, 1, 2)，在 cell(2,1)=10 放入 1 株 (slot 3)
    const EntityHandle h0 = plants.spawn(8.0f, 8.0f, 5.0f, 20.0f, 0.8f);
    const EntityHandle h1 = plants.spawn(12.0f, 10.0f, 5.0f, 25.0f, 0.8f);
    const EntityHandle h2 = plants.spawn(16.0f, 14.0f, 5.0f, 30.0f, 0.8f);
    const EntityHandle h3 = plants.spawn(70.0f, 40.0f, 5.0f, 35.0f, 0.8f);
    CHECK_TRUE(h0.slot == 0u && h1.slot == 1u && h2.slot == 2u && h3.slot == 3u);

    plant_grid.sync_from_pool(plants);
    CHECK_TRUE(plants.lifecycle_events().empty());
    CHECK_TRUE(plant_grid.cell_count(0u) == 3u);
    CHECK_TRUE(plant_grid.cell_count(10u) == 1u);
    verify_static_grid_invariants(plant_grid, plants);

    // 同一帧内不先同步：
    // 1) 释放 cell 0 链表中间节点 slot 1；
    // 2) 立刻在新坐标 (200, 170) [cell(6,5)=46] 生成新植物 -> LIFO 空闲栈必定立刻复用 slot 1 覆写其坐标！
    // 3) 再释放 cell 0 链表头节点 slot 2，不复用；
    // 4) 生成一株临时植物 (slot 2) 又在同一帧内立即释放 (Spawned -> Released 序列)。
    CHECK_TRUE(plants.release(h1.slot));
    const EntityHandle h1_reborn = plants.spawn(200.0f, 170.0f, 6.0f, 40.0f, 0.9f);
    CHECK_TRUE(h1_reborn.slot == h1.slot && h1_reborn.generation == h1.generation + 1u);

    CHECK_TRUE(plants.release(h2.slot));
    const EntityHandle h_temp = plants.spawn(100.0f, 100.0f, 4.0f, 10.0f, 0.5f);
    CHECK_TRUE(h_temp.slot == h2.slot);
    CHECK_TRUE(plants.release(h_temp.slot));

    // 按序回放全部生命周期流水后验证链表迁移与计数守恒
    plant_grid.sync_from_pool(plants);
    CHECK_TRUE(plants.lifecycle_events().empty());
    CHECK_TRUE(plant_grid.cell_count(0u) == 1u);  // 仅剩 slot 0
    CHECK_TRUE(plant_grid.cell_count(10u) == 1u); // slot 3
    CHECK_TRUE(plant_grid.cell_count(46u) == 1u); // slot 1 已精确迁移至新格 46
    CHECK_TRUE(plant_grid.slot_cell(h1.slot) == 46);
    CHECK_TRUE(plant_grid.slot_cell(h2.slot) == kInvalidSlot);
    verify_static_grid_invariants(plant_grid, plants);
}

// -----------------------------------------------------------------------------
// 4. DensityFieldSet 横纵可分离 3×3 盒式平滑数值精度测试
// -----------------------------------------------------------------------------
void test_density_field_box3x3() {
    const GridSpec spec = GridSpec::from_dims(4u, 3u, 10.0f);
    // 构造脉冲计数网格：仅 (col=0, row=0)=9 与 (col=2, row=1)=18
    const std::uint32_t raw[12] = {
        9u, 0u,  0u, 0u,
        0u, 0u, 18u, 0u,
        0u, 0u,  0u, 0u
    };
    float scratch[12]{};
    float out[12]{};
    DensityFieldSet::smooth_box3x3(Span<const std::uint32_t>(raw, 12), 4u, 3u, scratch, out);

    // 左上角 (0,0)：边界夹紧采样 (0,0) 重复 4 次，其余 0 -> 4 * 9 / 9 = 4.0
    CHECK_NEAR(out[0], 4.0f, 1.0e-5f);
    // 内部点 (1,1)：3×3 覆盖 [0..2]×[0..2]，包含 9 与 18 各一次 -> (9 + 18) / 9 = 3.0
    CHECK_NEAR(out[1 * 4 + 1], 3.0f, 1.0e-5f);
    // 右边界点 (3,1)：横向夹紧采样 {2, 3, 3}，纵向 {0, 1, 2}，包含 (2,1)=18 一次 -> 18 / 9 = 2.0
    CHECK_NEAR(out[1 * 4 + 3], 2.0f, 1.0e-5f);

    // 常数场保持性校验：全 7 网格经边界夹紧 3×3 滤波后处处严格等于 7.0
    const std::uint32_t uniform_counts[12] = {7u, 7u, 7u, 7u, 7u, 7u, 7u, 7u, 7u, 7u, 7u, 7u};
    DensityFieldSet::smooth_box3x3(Span<const std::uint32_t>(uniform_counts, 12), 4u, 3u, scratch, out);
    for (float v : out) {
        CHECK_NEAR(v, 7.0f, 1.0e-5f);
    }

    // 联动 DynamicCSRGrid 与 StaticEntityGrid 测试多层视图导出
    DynamicCSRGrid dyn(spec, 2u);
    StaticEntityGrid pg(spec, 16u);
    StaticEntityGrid fg(spec, 16u);

    EntityProxy proxies[3]{};
    proxies[0] = EntityProxy{5.0f, 5.0f, 0u, EntityProxy::pack_meta(EntityKind::Animal, kSpeciesPrey, 4.0f)};
    proxies[1] = EntityProxy{6.0f, 6.0f, 1u, EntityProxy::pack_meta(EntityKind::Animal, kSpeciesPrey, 4.0f)};
    proxies[2] = EntityProxy{25.0f, 15.0f, 2u, EntityProxy::pack_meta(EntityKind::Animal, kSpeciesPredator, 5.0f)};
    dyn.build_from_proxies(Span<const EntityProxy>(proxies, 3), 2u);

    DensityFieldSet dfs(spec, 2u);
    dfs.update(dyn, pg, fg);

    const ScalarGridView anim_view = dfs.animal_density_view();
    CHECK_TRUE(anim_view.layers == 2u && anim_view.cols == 4u && anim_view.rows == 3u);
    // Prey 在 (0,0) 有 2 只，夹紧四角权重 4 -> 8/9；Predator 在 (2,1) 有 1 只，在 (2,1) 处为 1/9
    CHECK_NEAR(anim_view.sample(5.0f, 5.0f, kSpeciesPrey), 8.0f / 9.0f, 1.0e-5f);
    CHECK_NEAR(anim_view.sample(25.0f, 15.0f, kSpeciesPredator), 1.0f / 9.0f, 1.0e-5f);
}

// -----------------------------------------------------------------------------
// 5. EnvironmentField 行块并行原位更新确定性与昼夜标量测试
// -----------------------------------------------------------------------------
void test_environment_field_inplace() {
    CHECK_NEAR(EnvironmentField::compute_day_tick(0u, 600u), 0.0f, 1.0e-6f);
    CHECK_NEAR(EnvironmentField::compute_day_tick(150u, 600u), 0.5f, 1.0e-5f);
    CHECK_NEAR(EnvironmentField::compute_day_tick(300u, 600u), 1.0f, 1.0e-6f);
    CHECK_NEAR(EnvironmentField::compute_day_tick(450u, 600u), 0.5f, 1.0e-5f);
    CHECK_NEAR(EnvironmentField::compute_day_tick(600u, 600u), 0.0f, 1.0e-5f);

    WorldConfig cfg{};
    cfg.width             = 512.0f;
    cfg.height            = 512.0f;
    cfg.climate_cell_size = 8.0f; // 64×64
    cfg.climate_tile_rows = 7u;   // 故意采用非整除行块高度检验跨行块 Halo 边界一致性

    EnvironmentField env_serial(cfg);
    EnvironmentField env_mt(cfg);
    const float* orig_ptr = env_mt.as_grid_view().data.data();

    SerialExecutor serial_exec{};
    ThreadPool mt_exec(4);

    for (std::uint64_t t = 1; t <= 15; ++t) {
        env_serial.step_in_place(serial_exec, t);
        env_mt.step_in_place(mt_exec, t);
    }

    // 原位更新不得重分配底层缓冲，且多线程行块结果与单线程严格一致、全部在 [0, 1] 内
    CHECK_TRUE(env_mt.as_grid_view().data.data() == orig_ptr);
    CHECK_NEAR(env_serial.day_tick(), env_mt.day_tick(), 1.0e-7f);
    const auto s_data = env_serial.raw_climate();
    const auto m_data = env_mt.raw_climate();
    CHECK_TRUE(s_data.size() == m_data.size());
    for (std::size_t i = 0; i < m_data.size(); ++i) {
        CHECK_TRUE(m_data[i] >= 0.0f && m_data[i] <= 1.0f);
        CHECK_NEAR(s_data[i], m_data[i], 1.0e-6f);
    }
}

// -----------------------------------------------------------------------------
// 6. EcosystemWorld 物理几何规则与端到端闭环守恒测试
// -----------------------------------------------------------------------------
bool has_directed_contact(Span<const ContactEvent> events,
                          EntityKind self_kind,
                          std::uint32_t self_slot,
                          EntityKind other_kind,
                          std::uint32_t other_slot = 0u) {
    for (const ContactEvent& ev : events) {
        if (ev.self_kind == self_kind && ev.self_slot == self_slot &&
            ev.other_kind == other_kind &&
            (other_kind == EntityKind::Obstacle || ev.other_slot == other_slot)) {
            return true;
        }
    }
    return false;
}

void test_world_plant_dual_radius_and_sdf_projection() {
    WorldConfig cfg{};
    cfg.width        = 256.0f;
    cfg.height       = 256.0f;
    cfg.cell_size    = 32.0f;
    cfg.sdf_cell_size = 2.0f;
    cfg.dt           = 1.0f;
    cfg.contact_slop = 0.2f;

    EcosystemWorld world(cfg);
    // 在 x ∈ [200, 220], y ∈ [40, 220] 烘焙一堵南北走向静态岩壁
    const ObstacleBox wall = ObstacleBox::from_min_max(200.0f, 40.0f, 220.0f, 220.0f);
    world.bake_obstacles(Span<const ObstacleBox>(&wall, 1), {});

    EcosystemAgentManager mgr(64, 64, 64, create_policy_backend(PolicyBackendKind::Ruleset, 64), 2);
    mgr.plant_params().min_radius = 2.0f; // 树干刚体碰撞半径 r_{p,min} = 2.0
    mgr.plant_params().max_radius = 6.5f; // 成熟疏冠外径 r_{p,max} = 6.5

    // 情况 A：植株 p_center 位于 (80, 80)，满储外圈疏冠半径 r_p = 6.5，中心树干 r_{p,min} = 2.0
    const EntityHandle p_center = mgr.spawn_plant(80.0f, 80.0f, 50.0f, true);
    CHECK_NEAR(mgr.plants().collision_radius(), 2.0f, 1.0e-6f);
    CHECK_NEAR(mgr.plants().radius()[p_center.slot], 6.5f, 1.0e-5f);

    // 动物 a_trunk (r_a = 4.0) 位于 (85.0, 80.0)，向左冲向树干圆心 (next_vel_x = -1.0 -> 试探距离 4.0 < 4.0 + 2.0 = 6.0)
    const EntityHandle a_trunk = mgr.spawn_animal(kSpeciesPrey, 85.0f, 80.0f, 50.0f, 101ULL, true);
    mgr.animals().mutable_next_vel_x()[a_trunk.slot] = -1.0f;
    mgr.animals().mutable_next_vel_y()[a_trunk.slot] = 0.0f;

    // 动物 a_canopy (r_a = 4.0) 位于 (80.0, 88.5)，距植株圆心 8.5 ∈ (6.0, 10.5)，处于外圈疏冠区内静止驻留
    const EntityHandle a_canopy = mgr.spawn_animal(kSpeciesPrey, 80.0f, 88.5f, 50.0f, 102ULL, true);
    mgr.animals().mutable_next_vel_x()[a_canopy.slot] = 0.0f;
    mgr.animals().mutable_next_vel_y()[a_canopy.slot] = 0.0f;

    // 情况 B：两株仅外圈疏冠重叠但树干未重叠的毗邻植物 (圆心距 8.0 >= 2 * r_{p,min} = 4.0，且 8.0 < 2 * r_p = 13.0)
    const EntityHandle p_adj0 = mgr.spawn_plant(40.0f, 160.0f, 50.0f, true);
    const EntityHandle p_adj1 = mgr.spawn_plant(48.0f, 160.0f, 50.0f, true);

    // 情况 C：两株树干根茎发生重叠的植物 (圆心距 3.0 < 2 * r_{p,min} = 4.0)
    const EntityHandle p_ov0 = mgr.spawn_plant(120.0f, 160.0f, 50.0f, true);
    const EntityHandle p_ov1 = mgr.spawn_plant(123.0f, 160.0f, 50.0f, true);

    // 情况 D：岸边外冠侵入岩壁 x=200 的植物 (圆心 x=196.0 -> d_sdf = 4.0 < r_p = 6.5)
    const EntityHandle p_wall = mgr.spawn_plant(196.0f, 100.0f, 50.0f, true);

    // 情况 E：向右高速撞向岩壁 x=200 的动物 a_wall (r_a = 4.0，起点 x=197.5, next_vel_x = +4.0 -> 试探 x=201.5 穿入墙内)
    const EntityHandle a_wall = mgr.spawn_animal(kSpeciesPrey, 197.5f, 140.0f, 50.0f, 103ULL, true);
    mgr.animals().mutable_next_vel_x()[a_wall.slot] = 4.0f;
    mgr.animals().mutable_next_vel_y()[a_wall.slot] = 1.5f;

    world.resolve_physics_and_collect_contacts(mgr);
    const Span<const ContactEvent> contacts = world.last_contacts();

    // 校验 A1：a_trunk 被中心树干 r_{p,min}=2.0 刚体排斥推回至距离 >= 6.0，且向内法向速度被裁切至 >= 0，同时触发进食接触
    const float trunk_dist = mgr.animals().pos_x()[a_trunk.slot] - 80.0f;
    CHECK_NEAR(trunk_dist, 6.0f, 1.0e-4f);
    CHECK_TRUE(mgr.animals().vel_x()[a_trunk.slot] >= -1.0e-5f);
    CHECK_TRUE(has_directed_contact(contacts, EntityKind::Animal, a_trunk.slot, EntityKind::Plant, p_center.slot));
    CHECK_TRUE(has_directed_contact(contacts, EntityKind::Plant, p_center.slot, EntityKind::Animal, a_trunk.slot));

    // 校验 A2：a_canopy 在外圈疏冠 [6.0, 10.5] 内零排斥自由驻留（坐标精确保持 88.5），且双向进食接触事件正常触发
    CHECK_NEAR(mgr.animals().pos_x()[a_canopy.slot], 80.0f, 1.0e-5f);
    CHECK_NEAR(mgr.animals().pos_y()[a_canopy.slot], 88.5f, 1.0e-5f);
    CHECK_TRUE(has_directed_contact(contacts, EntityKind::Animal, a_canopy.slot, EntityKind::Plant, p_center.slot));
    CHECK_TRUE(has_directed_contact(contacts, EntityKind::Plant, p_center.slot, EntityKind::Animal, a_canopy.slot));

    // 校验 B：仅外圈疏冠相交的两株正常毗邻植物绝不产生 Plant-Plant 接触
    CHECK_TRUE(!has_directed_contact(contacts, EntityKind::Plant, p_adj0.slot, EntityKind::Plant, p_adj1.slot));
    CHECK_TRUE(!has_directed_contact(contacts, EntityKind::Plant, p_adj1.slot, EntityKind::Plant, p_adj0.slot));

    // 校验 C：中心根茎距离 < 2 * r_{p,min} 的两株植物准确产生对称双向 Plant-Plant 接触
    CHECK_TRUE(has_directed_contact(contacts, EntityKind::Plant, p_ov0.slot, EntityKind::Plant, p_ov1.slot));
    CHECK_TRUE(has_directed_contact(contacts, EntityKind::Plant, p_ov1.slot, EntityKind::Plant, p_ov0.slot));

    // 校验 D：外冠侵入岩壁的植物产生单向 Plant-Obstacle 接触
    CHECK_TRUE(has_directed_contact(contacts, EntityKind::Plant, p_wall.slot, EntityKind::Obstacle));

    // 校验 E：撞墙动物被 SDF 硬投影贴合在墙外 x <= 196.0，指向墙内的 x 速度被裁切为 <= 0，保留切向 y 速度，并收到 Obstacle 接触
    const float resolved_wall_x = mgr.animals().pos_x()[a_wall.slot];
    const float resolved_sdf    = world.sdf_map().sample_distance(resolved_wall_x, mgr.animals().pos_y()[a_wall.slot]);
    CHECK_NEAR(resolved_wall_x, 196.0f, 0.25f);
    CHECK_TRUE(resolved_sdf >= 3.85f);
    CHECK_TRUE(mgr.animals().vel_x()[a_wall.slot] <= 1.0e-4f);
    CHECK_NEAR(mgr.animals().vel_y()[a_wall.slot], 1.5f, 1.0e-4f);
    CHECK_TRUE(has_directed_contact(contacts, EntityKind::Animal, a_wall.slot, EntityKind::Obstacle));

    // 将接触送入 step_entities 后验证：满储毗邻植株维持满储 50.0，而根茎重叠双方因停产扣能显著跌落
    mgr.step_entities(contacts, world.make_entity_step_env(1.0f));
    world.sync_static_grids(mgr);
    CHECK_NEAR(mgr.plants().reserve()[p_adj0.slot], 50.0f, 1.0e-4f);
    CHECK_NEAR(mgr.plants().reserve()[p_adj1.slot], 50.0f, 1.0e-4f);
    CHECK_TRUE(mgr.plants().reserve()[p_ov0.slot] < 49.8f);
    CHECK_TRUE(mgr.plants().reserve()[p_ov1.slot] < 49.8f);
}

class ProbePolicyBackend final : public IPolicyBackend {
public:
    explicit ProbePolicyBackend(std::size_t max_agents)
        : max_agents_(max_agents), captured_inputs_(max_agents) {}

    BackendSpec spec() const noexcept override {
        BackendSpec s{};
        s.name         = "probe";
        s.max_agents   = max_agents_;
        s.chunk_size   = 64;
        s.num_lanes    = 1;
        s.memory_owner = MemoryOwner::AgentModule;
        s.uses_gpu     = false;
        return s;
    }

    void begin_step() override {}
    void end_step() override {}
    void cancel_step() noexcept override {}

    AgentDiagnostics agent_diagnostics(std::size_t /*slot*/) const override {
        return AgentDiagnostics{};
    }

    void prepare_external_lifecycles(SlotRange /*range*/, const AgentCtrl* /*ctrls*/) override {}

    void evaluate_external_range(SlotRange range,
                                 const AgentInput* inputs,
                                 const AgentCtrl* /*optional_ctrls*/,
                                 AgentOutput* outputs) override {
        for (std::size_t i = 0; i < range.size(); ++i) {
            captured_inputs_[range.begin + i] = inputs[i];
            outputs[i]                        = AgentOutput{{0.0f, 0.0f}};
        }
    }

    const AgentInput& input_at(std::size_t slot) const { return captured_inputs_[slot]; }

private:
    std::size_t max_agents_ = 0;
    std::vector<AgentInput> captured_inputs_{};
};

void test_world_perception_los_and_canopy_hiding() {
    WorldConfig cfg{};
    cfg.width              = 512.0f;
    cfg.height             = 512.0f;
    cfg.cell_size          = 32.0f;
    cfg.sdf_cell_size      = 2.0f;
    cfg.enable_terrain_los = true;

    EcosystemWorld world(cfg);
    // 在 x ∈ [120, 132], y ∈ [40, 220] 放置隔断墙
    const ObstacleBox wall = ObstacleBox::from_min_max(120.0f, 40.0f, 132.0f, 220.0f);
    world.bake_obstacles(Span<const ObstacleBox>(&wall, 1), {});

    auto probe     = std::make_unique<ProbePolicyBackend>(32);
    auto* probe_p  = probe.get();
    EcosystemAgentManager mgr(32, 64, 32, std::move(probe), 2);

    // 捕食者位于墙左侧 (100, 128)，猎物位于墙右侧 (155, 128) [圆心距 55 < Predator 视野半径]，同侧同伴位于 (100, 155)
    const EntityHandle pred         = mgr.spawn_animal(kSpeciesPredator, 100.0f, 128.0f, 80.0f, 1ULL);
    const EntityHandle hidden_prey  = mgr.spawn_animal(kSpeciesPrey, 155.0f, 128.0f, 80.0f, 2ULL);
    const EntityHandle visible_ally = mgr.spawn_animal(kSpeciesPredator, 100.0f, 155.0f, 80.0f, 3ULL);
    (void)hidden_prey;
    (void)visible_ally;

    world.step(mgr);

    const AgentInput& pred_in = probe_p->input_at(pred.slot);
    bool saw_obstacle = false;
    bool saw_ally     = false;
    bool saw_prey     = false;
    for (std::size_t k = 0; k < kObsEntities; ++k) {
        const float* sl = pred_in.observe + k * kObsEntityDim;
        if (sl[7] <= 0.0f) continue;
        if (sl[4] == 0.0f && sl[5] == 0.0f && sl[6] == 0.0f && sl[7] > 0.99f) saw_obstacle = true;
        if (sl[4] == 1.0f && sl[5] == 1.0f && sl[6] == 0.0f) saw_ally = true;
        if (sl[4] == 1.0f && sl[5] == 0.0f && sl[6] == 0.0f) saw_prey = true;
    }
    CHECK_TRUE(saw_obstacle);
    CHECK_TRUE(saw_ally);
    CHECK_TRUE(!saw_prey); // 隔墙猎物被地形视线判定准确过滤

    // 在开阔区 (360, 360) 测试 16 株高冠幅灌木按表面净距挤出深处猎物
    auto probe2    = std::make_unique<ProbePolicyBackend>(32);
    auto* probe2_p = probe2.get();
    EcosystemAgentManager mgr2(32, 64, 32, std::move(probe2), 2);
    EcosystemWorld open_world(cfg);

    const EntityHandle pred2 = mgr2.spawn_animal(kSpeciesPredator, 300.0f, 300.0f, 80.0f, 10ULL);
    // 猎物距捕食者圆心 44.0 (r_prey = 4.0 -> 表面净距 40.0)
    (void)mgr2.spawn_animal(kSpeciesPrey, 344.0f, 300.0f, 80.0f, 11ULL);
    // 16 株满冠植物分布在圆心距 43.0 的圆弧上 (疏冠半径 r_p = 6.5 -> 表面净距 36.5 < 40.0)
    for (int i = 0; i < 16; ++i) {
        const float ang = -0.75f + 0.10f * static_cast<float>(i);
        const float px  = 300.0f + 43.0f * std::cos(ang);
        const float py  = 300.0f + 43.0f * std::sin(ang);
        (void)mgr2.spawn_plant(px, py, 50.0f, false);
    }

    open_world.step(mgr2);
    const AgentInput& pred2_in = probe2_p->input_at(pred2.slot);
    bool saw_prey_in_bush = false;
    std::size_t bush_slots = 0;
    for (std::size_t k = 0; k < kObsEntities; ++k) {
        const float* sl = pred2_in.observe + k * kObsEntityDim;
        if (sl[7] <= 0.0f) continue;
        if (sl[4] == 1.0f && sl[5] == 0.0f && sl[6] == 0.0f) saw_prey_in_bush = true;
        if (sl[4] == 0.0f && sl[5] == 0.0f && sl[6] == 0.0f && sl[7] < 0.5f) ++bush_slots;
    }
    CHECK_TRUE(bush_slots == 16u);
    CHECK_TRUE(!saw_prey_in_bush);
}

void test_world_full_pipeline_prefetch_and_conservation() {
    WorldConfig cfg{};
    cfg.width            = 512.0f;
    cfg.height           = 512.0f;
    cfg.cell_size        = 32.0f;
    cfg.sdf_cell_size    = 4.0f;
    cfg.climate_cell_size = 32.0f;
    cfg.day_period_ticks = 200u;
    cfg.initial_tick     = 50u;

    EcosystemWorld world(cfg);
    const ObstacleCircle central_rock{256.0f, 256.0f, 36.0f};
    world.bake_obstacles({}, Span<const ObstacleCircle>(&central_rock, 1));

    EcosystemAgentManager mgr(256, 512, 128, create_policy_backend(PolicyBackendKind::Fcn, 256), 4);

    // 投放初始植物、食物、猎物与捕食者（不计入 external_spawn_in，记录初始存量 E0）
    for (int i = 0; i < 60; ++i) {
        const float px = 32.0f + std::fmod(static_cast<float>(i * 43), 448.0f);
        const float py = 32.0f + std::fmod(static_cast<float>(i * 67), 448.0f);
        if (world.sdf_map().sample_distance(px, py) > 10.0f) {
            (void)mgr.spawn_plant(px, py, 35.0f, false);
        }
    }
    for (int i = 0; i < 24; ++i) {
        const float ax = 48.0f + std::fmod(static_cast<float>(i * 59), 416.0f);
        const float ay = 48.0f + std::fmod(static_cast<float>(i * 83), 416.0f);
        if (world.sdf_map().sample_distance(ax, ay) > 10.0f) {
            const SpeciesId sp = (i % 4 == 0) ? kSpeciesPredator : kSpeciesPrey;
            (void)mgr.spawn_animal(sp, ax, ay, 75.0f, static_cast<std::uint64_t>(500 + i), false);
        }
    }
    (void)mgr.spawn_food(80.0f, 80.0f, 30.0f, kSpeciesPrey, false);

    mgr.reset_energy_ledger();
    const double initial_energy = mgr.total_biomass_energy();

    // 前 25 步通过单帧入口 world.step(mgr) 推进
    for (int step = 0; step < 25; ++step) {
        world.step(mgr);
        CHECK_TRUE(!world.has_prefetched_frame());
        verify_static_grid_invariants(world.plant_grid(), mgr.plants());
        verify_static_grid_invariants(world.food_grid(), mgr.foods());
    }

    // 后 25 步通过跨帧首块预取流水入口 begin_frame_and_prefetch_block0 + finish_prefetched_frame 推进
    for (int step = 0; step < 25; ++step) {
        world.begin_frame_and_prefetch_block0(mgr);
        CHECK_TRUE(world.has_prefetched_frame());
        world.finish_prefetched_frame(mgr);
        CHECK_TRUE(!world.has_prefetched_frame());
        verify_static_grid_invariants(world.plant_grid(), mgr.plants());
        verify_static_grid_invariants(world.food_grid(), mgr.foods());
    }

    CHECK_TRUE(world.step_count() == 50u);

    // 验证所有存活个体均未被挤入中央圆形静态障碍内部
    mgr.animals().for_each_alive({0u, mgr.animals().high_water_mark()}, [&](std::uint32_t s) {
        const float ax = mgr.animals().pos_x()[s];
        const float ay = mgr.animals().pos_y()[s];
        const float ra = mgr.animals().radius()[s];
        CHECK_TRUE(ax >= ra - 1.0e-3f && ax <= cfg.width - ra + 1.0e-3f);
        CHECK_TRUE(ay >= ra - 1.0e-3f && ay <= cfg.height - ra + 1.0e-3f);
        CHECK_TRUE(world.sdf_map().sample_distance(ax, ay) >= ra - 0.6f * cfg.sdf_cell_size);
    });

    // 验证 50 步全系统能量账本守恒残差接近 0
    const double final_energy = mgr.total_biomass_energy();
    const double residual     = mgr.energy_ledger().conservation_residual(initial_energy, final_energy);
    CHECK_NEAR(residual, 0.0, 1.0e-3);
}

} // namespace

int main() {
    std::printf("[testWorld] 1/6 SdfMap exact EDT, gradient & terrain LoS...\n");
    test_sdf_map_accuracy_and_los();

    std::printf("[testWorld] 2/6 DynamicCSRGrid 3-pass build, occ_mask & species counts...\n");
    test_dynamic_csr_grid();

    std::printf("[testWorld] 3/6 StaticEntityGrid sequential SlotLifecycleEvent replay...\n");
    test_static_entity_grid_lifecycle_replay();

    std::printf("[testWorld] 4/6 DensityFieldSet separable 3x3 box smoothing...\n");
    test_density_field_box3x3();

    std::printf("[testWorld] 5/6 EnvironmentField row-tile parallel in-place update...\n");
    test_environment_field_inplace();

    std::printf("[testWorld] 6/6 EcosystemWorld dual-radius physics, SDF projection & prefetch loop...\n");
    test_world_plant_dual_radius_and_sdf_projection();
    test_world_perception_los_and_canopy_hiding();
    test_world_full_pipeline_prefetch_and_conservation();

    if (g_failures == 0) {
        std::printf("[testWorld] ALL TESTS PASSED.\n");
        return 0;
    }
    std::fprintf(stderr, "[testWorld] FAILED with %d error(s).\n", g_failures);
    return 1;
}
