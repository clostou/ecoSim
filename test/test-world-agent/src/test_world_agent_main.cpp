/**
 * @file test_world_agent_main.cpp
 * @brief ecoSim::world 与 ecoSim::agent 双模块协同功能与正确性集成测试套件：
 * 1. 空间网格职责隔离与生命周期变更流水同步（含同帧植物槽位释放即跨格复用迁移校验）；
 * 2. 表面边缘净距感知、地形 SDF 视线阻挡及 16 株茂密灌木“挤出 Top-16”涌现藏匿与啃秃暴露闭环；
 * 3. 植物内外双半径动力学分工（中心树干刚体排斥 + 外圈疏冠自由驻留进食）与 SDF 贴墙冲量惩罚；
 * 4. 植物分株直接落池、根茎重叠（d < 2*r_{p,min}）对称锁存双亡与岸边地形冠幅修剪对比；
 * 5. World 双网格计数 3×3 可分离盒式平滑密度场与 Agent 三池中观阻尼联动；
 * 6. 多逻辑块跨块速度快照隔离、跨帧首块预取流水等价性与 1 帧死槽控制命令闭环；
 * 7. 多昼夜周期多线程完整生态演替闭环与双精度能量账本零漂移守恒验证。
 */

#include <world.hpp>
#include <agent.hpp>

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <memory>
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

/**
 * @brief 面向 World-Agent 契约验证的确定性探针策略后端：
 * - 采用 MemoryOwner::AgentModule 固定内存模式，支持自定义逻辑块大小以覆盖多块流式调度；
 * - 记录 Agent 组装后的真实 AgentInput（16×8 外部观测 + 8 维内部状态）与 AgentCtrl（奖励及生死控制命令）；
 * - 按槽位输出预设期望动作向量，使物理运动轨迹与接触边界严格可控。
 */
class ScriptedProbeBackend final : public IPolicyBackend {
public:
    ScriptedProbeBackend(std::size_t max_agents, std::size_t chunk_size = 64)
        : max_agents_(max_agents),
          chunk_size_(chunk_size),
          desired_actions_(max_agents, Vec2f{0.0f, 0.0f}),
          recorded_inputs_(max_agents, AgentInput{}),
          recorded_ctrls_(max_agents, AgentCtrl::none(0.0f)),
          slot_status_(max_agents, SlotStatus::Dead),
          policy_age_(max_agents, 0u),
          init_count_(max_agents, 0u),
          discard_count_(max_agents, 0u),
          last_terminal_reward_(max_agents, 0.0f) {}

    BackendSpec spec() const noexcept override {
        BackendSpec s{};
        s.name         = "scripted_probe";
        s.max_agents   = max_agents_;
        s.chunk_size   = chunk_size_;
        s.num_lanes    = 1;
        s.memory_owner = MemoryOwner::AgentModule;
        s.uses_gpu     = false;
        return s;
    }

    void begin_step() override {}
    void end_step() override {}
    void cancel_step() noexcept override {}

    AgentDiagnostics agent_diagnostics(std::size_t slot) const override {
        AgentDiagnostics d{};
        if (slot < max_agents_) {
            d.status     = slot_status_[slot];
            d.policy_age = policy_age_[slot];
            d.raw_action = desired_actions_[slot];
        }
        return d;
    }

    void prepare_external_lifecycles(SlotRange range, const AgentCtrl* ctrls) override {
        if (!ctrls) return;
        for (std::size_t i = range.begin; i < range.end && i < max_agents_; ++i) {
            const AgentCtrl& c = ctrls[i - range.begin];
            recorded_ctrls_[i] = c;
            if (c.command == static_cast<std::uint32_t>(PolicyCommand::Initialize)) {
                slot_status_[i] = SlotStatus::Active;
                policy_age_[i]  = 0u;
                ++init_count_[i];
            } else if (c.command == static_cast<std::uint32_t>(PolicyCommand::Discard)) {
                slot_status_[i]          = SlotStatus::Dead;
                policy_age_[i]           = 0u;
                last_terminal_reward_[i] = c.reward;
                ++discard_count_[i];
            }
        }
    }

    void evaluate_external_range(SlotRange range,
                                 const AgentInput* inputs,
                                 const AgentCtrl* /*optional_ctrls*/,
                                 AgentOutput* outputs) override {
        for (std::size_t i = range.begin; i < range.end && i < max_agents_; ++i) {
            const std::size_t local = i - range.begin;
            recorded_inputs_[i]     = inputs[local];
            if (slot_status_[i] == SlotStatus::Active) {
                ++policy_age_[i];
                outputs[local] = AgentOutput{{desired_actions_[i].x, desired_actions_[i].y}};
            } else {
                outputs[local] = AgentOutput{{0.0f, 0.0f}};
            }
        }
    }

    void set_action(std::uint32_t slot, float vx, float vy) {
        if (slot < max_agents_) {
            desired_actions_[slot] = Vec2f{vx, vy};
        }
    }

    const AgentInput& last_input(std::uint32_t slot) const { return recorded_inputs_.at(slot); }
    const AgentCtrl& last_ctrl(std::uint32_t slot) const { return recorded_ctrls_.at(slot); }
    std::uint32_t init_count(std::uint32_t slot) const { return init_count_.at(slot); }
    std::uint32_t discard_count(std::uint32_t slot) const { return discard_count_.at(slot); }
    float last_terminal_reward(std::uint32_t slot) const { return last_terminal_reward_.at(slot); }

private:
    std::size_t max_agents_ = 0;
    std::size_t chunk_size_ = 64;
    std::vector<Vec2f> desired_actions_;
    std::vector<AgentInput> recorded_inputs_;
    std::vector<AgentCtrl> recorded_ctrls_;
    std::vector<SlotStatus> slot_status_;
    std::vector<std::uint32_t> policy_age_;
    std::vector<std::uint32_t> init_count_;
    std::vector<std::uint32_t> discard_count_;
    std::vector<float> last_terminal_reward_;
};

/// 全量一致性校验：验证 World 侧 StaticEntityGrid 双向链表与格计数严格匹配 Agent 侧实体池存活快照。
void verify_static_grid_consistency(const StaticEntityGrid& grid, const OrganicEntityPoolBase& pool) {
    CHECK_TRUE(grid.total_active() == pool.active_count());
    CHECK_TRUE(pool.lifecycle_events().empty());

    std::uint32_t counted_total = 0;
    std::vector<std::uint8_t> visited(pool.capacity(), 0u);

    for (std::uint32_t cid = 0; cid < grid.num_cells(); ++cid) {
        std::uint32_t cell_n = 0;
        std::int32_t prev_s  = kInvalidSlot;
        std::int32_t cur_s   = grid.cell_head(cid);

        while (cur_s != kInvalidSlot) {
            const auto s = static_cast<std::uint32_t>(cur_s);
            CHECK_TRUE(s < pool.capacity());
            CHECK_TRUE(visited[s] == 0u);
            visited[s] = 1u;

            CHECK_TRUE(pool.alive()[s] != 0u);
            CHECK_TRUE(grid.slot_cell(s) == static_cast<std::int32_t>(cid));
            CHECK_TRUE(grid.prev_slot(s) == prev_s);

            const std::uint32_t expected_cid = grid.cell_index(pool.pos_x()[s], pool.pos_y()[s]);
            CHECK_TRUE(expected_cid == cid);

            prev_s = cur_s;
            cur_s  = grid.next_slot(s);
            ++cell_n;
        }
        CHECK_TRUE(cell_n == grid.cell_count(cid));
        counted_total += cell_n;
    }

    CHECK_TRUE(counted_total == pool.active_count());
    for (std::uint32_t s = 0; s < pool.high_water_mark(); ++s) {
        if (pool.alive()[s] != 0u) {
            CHECK_TRUE(visited[s] == 1u);
        } else {
            CHECK_TRUE(grid.slot_cell(s) == kInvalidSlot);
        }
    }
}

// -----------------------------------------------------------------------------
// 1. 空间网格职责隔离与同帧槽位释放即复用双向同步测试
// -----------------------------------------------------------------------------
void test_spatial_sync_and_same_step_slot_recycling() {
    WorldConfig wcfg{};
    wcfg.width     = 256.0f;
    wcfg.height    = 256.0f;
    wcfg.cell_size = 32.0f; // 8×8 = 64 格

    EcosystemWorld world(wcfg);
    auto probe_uptr            = std::make_unique<ScriptedProbeBackend>(32, 16);
    ScriptedProbeBackend* prob = probe_uptr.get();
    EcosystemAgentManager mgr(32, 32, 32, std::move(probe_uptr), 2);

    mgr.plant_params().wind_seed_rate     = 0.0f;
    mgr.plant_params().growth_energy_rate = 0.0f;
    mgr.plant_params().respire_basal_rate = 2.0f;
    mgr.plant_params().respire_mass_rate  = 0.0f;
    mgr.plant_params().spread_threshold   = 0.5f;
    mgr.plant_params().spread_rate        = 1.5f; // 单步必定跨过 1.0 触发分株
    mgr.plant_params().spread_dist_min    = 40.0f;
    mgr.plant_params().spread_dist_max    = 60.0f;

    // 植物 p_parent 位于左上格 (20, 20)，p_dying 位于右下格 (210, 210) 且将在本帧因呼吸耗尽枯萎释放槽位 1；
    // 紧接着同一帧内 p_parent 分株产生的新子株将从 LIFO 空闲栈弹出同一个槽位 1 并落入左上邻格！
    const EntityHandle p_parent = mgr.spawn_plant(20.0f, 20.0f, 45.0f);
    const EntityHandle p_dying  = mgr.spawn_plant(210.0f, 210.0f, 1.0f);
    const EntityHandle a_dying  = mgr.spawn_animal(kSpeciesPrey, 140.0f, 140.0f, 60.0f, 42ULL);
    const EntityHandle a_pred   = mgr.spawn_animal(kSpeciesPredator, 142.0f, 140.0f, 80.0f, 43ULL);
    (void)prob;
    (void)a_pred;

    // 让捕食者一击必杀猎物以同帧触发动物死亡转尸体（FoodPool 新增槽位）
    SpeciesProfile pred_pro            = mgr.catalog().at(kSpeciesPredator);
    pred_pro.interaction.attack_damage = 2.0f;
    mgr.catalog().upsert(pred_pro);

    world.sync_static_grids(mgr);
    verify_static_grid_consistency(world.plant_grid(), mgr.plants());
    verify_static_grid_consistency(world.food_grid(), mgr.foods());

    const std::uint32_t old_dying_cell = world.plant_grid().cell_index(210.0f, 210.0f);
    CHECK_TRUE(p_dying.slot == 1u);
    CHECK_TRUE(world.plant_grid().cell_count(old_dying_cell) == 1u);

    // 驱动完整单帧：p_dying 枯萎释放 slot 1 -> p_parent 分株复用 slot 1 迁往左上区域；a_dying 被杀转化为 Food 槽位 0
    world.step(mgr);

    CHECK_TRUE(!mgr.plants().is_valid(p_dying));
    CHECK_TRUE(mgr.plants().is_valid(p_parent));
    CHECK_TRUE(mgr.plants().alive()[1u] != 0u);
    CHECK_TRUE(mgr.plants().generation()[1u] == p_dying.generation + 1u);

    const std::uint32_t new_reused_cell = world.plant_grid().cell_index(
        mgr.plants().pos_x()[1u], mgr.plants().pos_y()[1u]);
    CHECK_TRUE(new_reused_cell != old_dying_cell);
    CHECK_TRUE(world.plant_grid().cell_count(old_dying_cell) == 0u);
    CHECK_TRUE(world.plant_grid().slot_cell(1u) == static_cast<std::int32_t>(new_reused_cell));

    CHECK_TRUE(!mgr.animals().is_valid(a_dying));
    CHECK_TRUE(mgr.foods().active_count() == 1u);

    verify_static_grid_consistency(world.plant_grid(), mgr.plants());
    verify_static_grid_consistency(world.food_grid(), mgr.foods());

    std::printf("[PASS] 1/7 test_spatial_sync_and_same_step_slot_recycling\n");
}

// -----------------------------------------------------------------------------
// 2. 表面边缘净距感知、地形 SDF 视线阻挡及 16 株灌木“挤出 Top-16”藏匿与暴露闭环测试
// -----------------------------------------------------------------------------
void test_perception_sdf_los_and_bush_hiding() {
    WorldConfig wcfg{};
    wcfg.width              = 512.0f;
    wcfg.height             = 512.0f;
    wcfg.cell_size          = 32.0f;
    wcfg.sdf_cell_size      = 2.0f;
    wcfg.enable_terrain_los = true;

    EcosystemWorld world(wcfg);
    auto probe_uptr            = std::make_unique<ScriptedProbeBackend>(32, 32);
    ScriptedProbeBackend* prob = probe_uptr.get();
    EcosystemAgentManager mgr(32, 64, 16, std::move(probe_uptr), 2);
    mgr.plant_params().wind_seed_rate     = 0.0f;
    mgr.plant_params().min_radius         = 2.0f;
    mgr.plant_params().max_radius         = 7.5f;
    mgr.plant_params().growth_energy_rate = 0.0f;
    mgr.plant_params().respire_basal_rate = 0.0f;
    mgr.plant_params().respire_mass_rate  = 0.0f;

    const EntityHandle pred = mgr.spawn_animal(kSpeciesPredator, 100.0f, 100.0f, 80.0f, 1ULL);
    const EntityHandle prey = mgr.spawn_animal(kSpeciesPrey, 160.0f, 100.0f, 70.0f, 2ULL);

    // 2.1 在捕食者(100,100)与猎物(160,100)之间烘焙一道纵向岩壁 [126, 134] × [70, 130]
    const ObstacleBox wall = ObstacleBox::from_min_max(126.0f, 70.0f, 134.0f, 130.0f);
    world.bake_obstacles(Span<const ObstacleBox>(&wall, 1u), {}, false);

    world.step(mgr);

    // 捕食者应能观测到最近静态地理障碍（type = 000, flag == 1.0），且岩壁后的猎物（type0 == 1）因视线被挡不出现
    const AgentInput& in_occluded = prob->last_input(pred.slot);
    bool saw_static_wall          = false;
    bool saw_prey_behind_wall     = false;
    for (std::size_t m = 0; m < kObsEntities; ++m) {
        const float t0 = in_occluded.observe[m * 8 + 4];
        const float fl = in_occluded.observe[m * 8 + 7];
        if (fl <= 0.0f) continue;
        if (t0 == 0.0f && std::fabs(fl - 1.0f) < 1e-5f) saw_static_wall = true;
        if (t0 == 1.0f) saw_prey_behind_wall = true;
    }
    CHECK_TRUE(saw_static_wall);
    CHECK_TRUE(!saw_prey_behind_wall);

    // 2.2 移除地形岩壁，验证猎物立刻进入捕食者视野；随后在猎物前方种下 16 株满储茂密灌木将其挤出 Top-16
    world.clear_obstacles();
    world.step(mgr);
    {
        bool saw_prey_open = false;
        const AgentInput& in_open = prob->last_input(pred.slot);
        for (std::size_t m = 0; m < kObsEntities; ++m) {
            if (in_open.observe[m * 8 + 7] > 0.0f && in_open.observe[m * 8 + 4] == 1.0f) {
                saw_prey_open = true;
            }
        }
        CHECK_TRUE(saw_prey_open);
    }

    // 猎物距捕食者圆心 60.0 (r_prey=4.0 -> d_edge = 56.0)；
    // 16 株满储灌木圆心距捕食者约 61.0（圆心比猎物更远，但疏冠外径 r_p = 7.5 -> d_edge ≈ 53.5 < 56.0！）
    std::vector<EntityHandle> bushes;
    for (int i = 0; i < 16; ++i) {
        const float by = 85.0f + static_cast<float>(i) * 2.0f;
        const float bx = std::sqrt(61.0f * 61.0f - (by - 100.0f) * (by - 100.0f)) + 100.0f;
        bushes.push_back(mgr.spawn_plant(bx, by, 50.0f)); // 满储 -> r_p = 7.5
    }

    world.step(mgr);

    const float expected_trunk_flag = (2.0f / 6.0f) * (2.0f / 6.0f);
    const AgentInput& in_hidden     = prob->last_input(pred.slot);
    for (std::size_t m = 0; m < kObsEntities; ++m) {
        // 16 个观测槽全被灌木占满（编码为 type=000 且 flag 按树干物理碰撞面积 1/9 计算），猎物成功隐蔽！
        CHECK_NEAR(in_hidden.observe[m * 8 + 4], 0.0f, 1e-6f);
        CHECK_NEAR(in_hidden.observe[m * 8 + 5], 0.0f, 1e-6f);
        CHECK_NEAR(in_hidden.observe[m * 8 + 6], 0.0f, 1e-6f);
        CHECK_NEAR(in_hidden.observe[m * 8 + 7], expected_trunk_flag, 1e-5f);
    }

    // 2.3 当灌木被啃秃（储备骤降、疏冠半径收缩回树干半径 r_{p,min}=2.0 -> d_edge = 59.0 > 56.0）后，猎物重新暴露！
    mgr.plant_params().canopy_relax_rate = 1.0f;
    for (const EntityHandle& bh : bushes) {
        mgr.plants().mutable_reserve()[bh.slot] = 0.05f;
    }
    world.step(mgr); // 第一步收缩灌木疏冠半径至 ~2.0
    world.step(mgr); // 第二步用收缩后的疏冠半径重新扫描邻域

    bool prey_reexposed = false;
    const AgentInput& in_exposed = prob->last_input(pred.slot);
    for (std::size_t m = 0; m < kObsEntities; ++m) {
        if (in_exposed.observe[m * 8 + 7] > 0.0f && in_exposed.observe[m * 8 + 4] == 1.0f) {
            prey_reexposed = true;
        }
    }
    CHECK_TRUE(prey_reexposed);

    // 2.4 验证狭窄走廊下“单最近垂足 vs 8 方向球追踪”的可选切换与 Top-16 排序
    {
        const ObstacleBox walls[2] = {
            ObstacleBox::from_min_max(0.0f, 0.0f, 86.0f, 512.0f),   // 左墙距 (100,100) 距离 14
            ObstacleBox::from_min_max(118.0f, 0.0f, 512.0f, 512.0f) // 右墙距 (100,100) 距离 18
        };

        // 先测单最近垂足模式（enable_multi_dir_obstacle_obs = false）：仅能看到左墙 1 个障碍槽
        WorldConfig single_cfg                    = wcfg;
        single_cfg.enable_multi_dir_obstacle_obs  = false;
        EcosystemWorld single_world(single_cfg);
        single_world.bake_obstacles(Span<const ObstacleBox>(walls, 2u), {}, false);

        auto p_single_uptr             = std::make_unique<ScriptedProbeBackend>(8, 8);
        ScriptedProbeBackend* p_single = p_single_uptr.get();
        EcosystemAgentManager m_single(8, 8, 8, std::move(p_single_uptr), 1);
        m_single.plant_params().wind_seed_rate = 0.0f;
        const EntityHandle a0 = m_single.spawn_animal(kSpeciesPrey, 100.0f, 100.0f, 70.0f, 77ULL);
        single_world.step(m_single);

        std::size_t single_obs_cnt = 0;
        for (std::size_t m = 0; m < kObsEntities; ++m) {
            if (p_single->last_input(a0.slot).observe[m * 8 + 7] > 0.99f) ++single_obs_cnt;
        }
        CHECK_TRUE(single_obs_cnt == 1u);

        // 再测默认 8 方向球追踪模式（enable_multi_dir_obstacle_obs = true）：同时看到左墙、右墙与四条对角线共 6 个障碍槽
        WorldConfig multi_cfg                   = wcfg;
        multi_cfg.enable_multi_dir_obstacle_obs = true;
        EcosystemWorld multi_world(multi_cfg);
        multi_world.bake_obstacles(Span<const ObstacleBox>(walls, 2u), {}, false);

        auto p_multi_uptr             = std::make_unique<ScriptedProbeBackend>(8, 8);
        ScriptedProbeBackend* p_multi = p_multi_uptr.get();
        EcosystemAgentManager m_multi(8, 8, 8, std::move(p_multi_uptr), 1);
        m_multi.plant_params().wind_seed_rate = 0.0f;
        const EntityHandle a1 = m_multi.spawn_animal(kSpeciesPrey, 100.0f, 100.0f, 70.0f, 78ULL);
        multi_world.step(m_multi);

        std::size_t multi_obs_cnt = 0;
        bool saw_left_wall        = false;
        bool saw_right_wall       = false;
        const AgentInput& mi      = p_multi->last_input(a1.slot);
        for (std::size_t m = 0; m < kObsEntities; ++m) {
            if (mi.observe[m * 8 + 7] > 0.99f) {
                ++multi_obs_cnt;
                if (mi.observe[m * 8 + 0] < -0.1f && std::fabs(mi.observe[m * 8 + 1]) < 1e-4f) saw_left_wall = true;
                if (mi.observe[m * 8 + 0] >  0.1f && std::fabs(mi.observe[m * 8 + 1]) < 1e-4f) saw_right_wall = true;
            }
        }
        CHECK_TRUE(multi_obs_cnt == 6u);
        CHECK_TRUE(saw_left_wall && saw_right_wall);
        // Top-16 首槽为距离更近的左墙（dx' < 0），第 1 槽为次近的右墙（dx' > 0）
        CHECK_TRUE(mi.observe[0 * 8 + 0] < 0.0f);
        CHECK_TRUE(mi.observe[1 * 8 + 0] > 0.0f);
    }

    std::printf("[PASS] 2/7 test_perception_sdf_los_and_bush_hiding\n");
}

// -----------------------------------------------------------------------------
// 3. 植物双半径动力学分工（中心树干刚体排斥 + 外圈疏冠进食）与 SDF 贴墙冲量惩罚测试
// -----------------------------------------------------------------------------
void test_dual_radius_physics_feeding_and_wall_collision() {
    WorldConfig wcfg{};
    wcfg.width         = 256.0f;
    wcfg.height        = 256.0f;
    wcfg.cell_size     = 32.0f;
    wcfg.sdf_cell_size = 2.0f;
    wcfg.contact_slop  = 0.2f;

    EcosystemWorld world(wcfg);
    auto probe_uptr            = std::make_unique<ScriptedProbeBackend>(16, 16);
    ScriptedProbeBackend* prob = probe_uptr.get();
    EcosystemAgentManager mgr(16, 16, 16, std::move(probe_uptr), 1);

    mgr.plant_params().wind_seed_rate     = 0.0f;
    mgr.plant_params().e_max              = 150.0f;
    mgr.plant_params().min_radius         = 2.0f; // 树干刚体半径 r_{p,min} = 2.0
    mgr.plant_params().max_radius         = 8.0f; // 疏冠进食外径 r_p = 8.0
    mgr.plant_params().growth_energy_rate = 0.0f;
    mgr.plant_params().respire_basal_rate = 0.0f;
    mgr.plant_params().respire_mass_rate  = 0.0f;

    // 植物固定于 (100, 100)，树干排斥边界为 r_prey(4.0) + r_{p,min}(2.0) = 6.0，疏冠进食边界为 4.0 + 8.0 = 12.0
    const EntityHandle bush = mgr.spawn_plant(100.0f, 100.0f, 150.0f);
    // 猎物从 (86, 100)（距离 14 > 12）持续向右 (+x) 全速冲向植物圆心
    const EntityHandle prey = mgr.spawn_animal(kSpeciesPrey, 86.0f, 100.0f, 40.0f, 10ULL);
    prob->set_action(prey.slot, 1.0f, 0.0f);

    // 另外放置一只动物在 (40, 200) 全速撞向位于 x = 50 的垂直 SDF 岩壁，验证贴墙投影与撞墙惩罚
    const ObstacleBox wall = ObstacleBox::from_min_max(50.0f, 160.0f, 70.0f, 240.0f);
    world.bake_obstacles(Span<const ObstacleBox>(&wall, 1u), {}, false);
    const EntityHandle rammer = mgr.spawn_animal(kSpeciesPrey, 44.0f, 200.0f, 80.0f, 11ULL);
    prob->set_action(rammer.slot, 1.0f, 0.0f);

    bool entered_canopy_ring = false;
    for (int t = 0; t < 15; ++t) {
        world.step(mgr);
        const float dx   = mgr.animals().pos_x()[prey.slot] - 100.0f;
        const float dy   = mgr.animals().pos_y()[prey.slot] - 100.0f;
        const float dist = std::sqrt(dx * dx + dy * dy);

        // 绝不穿透中心刚体树干（距离始终 >= r_prey + r_{p,min} = 6.0 - 数值容差）
        CHECK_TRUE(dist >= 6.0f - 1e-3f);
        // 但能够顺畅进入外圈疏冠区 (dist < r_prey + r_p = 12.0) 驻留啃食
        if (dist < 10.5f) {
            entered_canopy_ring = true;
        }

        // 撞墙个体中心距岩壁表面始终被 SDF 硬投影限制在 >= r_prey(4.0) 之外（即 pos_x <= 46.5 附近）
        CHECK_TRUE(mgr.animals().pos_x()[rammer.slot] <= 47.0f);
    }

    CHECK_TRUE(entered_canopy_ring);
    CHECK_TRUE(mgr.plants().is_valid(bush));
    CHECK_TRUE(mgr.energy_ledger().plant_eaten_raw > 0.0);
    CHECK_TRUE(mgr.plants().reserve()[bush.slot] < 150.0f);

    std::printf("[PASS] 3/7 test_dual_radius_physics_feeding_and_wall_collision\n");
}

// -----------------------------------------------------------------------------
// 4. 植物根茎重叠（d < 2*r_{p,min}）无锁存竞争恢复/同储双亡 vs 疏冠毗邻共处 vs 岸边地形修剪测试
// -----------------------------------------------------------------------------
void test_plant_root_overlap_competition_and_shoreline_pruning() {
    WorldConfig wcfg{};
    wcfg.width         = 256.0f;
    wcfg.height        = 256.0f;
    wcfg.cell_size     = 32.0f;
    wcfg.sdf_cell_size = 1.0f;
    wcfg.initial_tick  = 300; // 正午强光照

    EcosystemWorld world(wcfg);
    // 在 x >= 200 烘焙水岸岩壁
    const ObstacleBox cliff = ObstacleBox::from_min_max(200.0f, 0.0f, 256.0f, 256.0f);
    world.bake_obstacles(Span<const ObstacleBox>(&cliff, 1u), {}, false);

    EcosystemAgentManager mgr(16, 32, 16, std::make_unique<ScriptedProbeBackend>(16, 16), 2);
    mgr.plant_params().wind_seed_rate        = 0.0f;
    mgr.plant_params().spread_rate           = 0.0f;
    mgr.plant_params().min_radius            = 2.0f; // 2 * r_{p,min} = 4.0
    mgr.plant_params().max_radius            = 7.0f;
    mgr.plant_params().growth_energy_rate    = 0.60f;
    mgr.plant_params().respire_basal_rate    = 0.02f;
    mgr.plant_params().respire_mass_rate     = 0.02f;
    mgr.plant_params().obstacle_wither_rate  = 3.50f;
    mgr.plant_params().canopy_relax_rate     = 0.50f;

    // A1. 强弱根茎重叠对（间距 2.5 < 4.0）：重叠期双方共同受损，低储幼苗 (5.0) 死后高储老株 (32.0) 恢复生长
    const EntityHandle p_mature = mgr.spawn_plant(50.0f, 50.0f, 32.0f);
    const EntityHandle p_seed   = mgr.spawn_plant(52.5f, 50.0f, 5.0f);

    // A2. 同等低储幼苗重叠对（间距 2.5 < 4.0）：两株同步扣能直至双双枯死
    const EntityHandle p_twin1 = mgr.spawn_plant(50.0f, 150.0f, 6.0f);
    const EntityHandle p_twin2 = mgr.spawn_plant(52.5f, 150.0f, 6.0f);

    // B. 正常毗邻对（间距 6.0 >= 4.0，但 < 2 * r_p = 14.0 疏冠重叠）：不触发根茎受迫，始终健康生长
    const EntityHandle p_adj1 = mgr.spawn_plant(100.0f, 100.0f, 25.0f);
    const EntityHandle p_adj2 = mgr.spawn_plant(106.0f, 100.0f, 25.0f);

    // C. 岸边良土灌木（位于 x = 195.5，距 x=200 岩壁约 4.5：r_{p,min}=2.0 < 4.5 < r_{p,max}=7.0）：外冠触壁自然修剪
    const EntityHandle p_shore = mgr.spawn_plant(195.5f, 100.0f, 48.0f);

    const double init_stock = mgr.total_biomass_energy();
    mgr.reset_energy_ledger();

    // 第 1~2 步：低储幼苗与双生幼苗枯萎淘汰，老株储备因重叠竞争明显下降
    world.step(mgr);
    CHECK_TRUE(mgr.plants().reserve()[p_mature.slot] < 29.0f);
    world.step(mgr);
    const float post_competition_res = mgr.plants().reserve()[p_mature.slot];
    CHECK_TRUE(!mgr.plants().is_valid(p_seed));
    CHECK_TRUE(!mgr.plants().is_valid(p_twin1));
    CHECK_TRUE(!mgr.plants().is_valid(p_twin2));
    CHECK_TRUE(mgr.plants().is_valid(p_mature));

    // 继续推进 20 步：幼苗摘除后老株不再重叠，储备回升恢复生长；能量账本全程零泄漏守恒
    for (int step = 0; step < 20; ++step) {
        world.step(mgr);
    }

    CHECK_TRUE(mgr.plants().is_valid(p_mature));
    CHECK_TRUE(mgr.plants().reserve()[p_mature.slot] > post_competition_res + 4.0f);
    CHECK_TRUE(world.plant_grid().slot_cell(p_seed.slot) == kInvalidSlot);
    CHECK_TRUE(world.plant_grid().slot_cell(p_twin1.slot) == kInvalidSlot);
    CHECK_TRUE(world.plant_grid().slot_cell(p_twin2.slot) == kInvalidSlot);

    CHECK_TRUE(mgr.plants().is_valid(p_adj1) && mgr.plants().is_valid(p_adj2));
    CHECK_TRUE(mgr.plants().reserve()[p_adj1.slot] > 25.0f);

    CHECK_TRUE(mgr.plants().is_valid(p_shore));
    CHECK_TRUE(mgr.plants().radius()[p_shore.slot] < mgr.plant_params().max_radius - 0.5f);

    verify_static_grid_consistency(world.plant_grid(), mgr.plants());
    CHECK_NEAR(mgr.energy_ledger().conservation_residual(init_stock, mgr.total_biomass_energy()), 0.0, 1e-4);

    std::printf("[PASS] 4/7 test_plant_root_overlap_competition_and_shoreline_pruning\n");
}

// -----------------------------------------------------------------------------
// 5. World 双网格计数 3×3 可分离平滑密度场与 Agent 三池中观阻尼端到端联动测试
// -----------------------------------------------------------------------------
void test_world_density_smoothing_to_agent_mesoscopic_damping() {
    WorldConfig wcfg{};
    wcfg.width        = 512.0f;
    wcfg.height       = 256.0f;
    wcfg.cell_size    = 32.0f;
    wcfg.initial_tick = 300; // 正午

    EcosystemWorld world(wcfg);
    world.environment().fill_uniform(0.90f);

    EcosystemAgentManager mgr(64, 128, 64, std::make_unique<ScriptedProbeBackend>(64, 32), 2);
    mgr.plant_params().wind_seed_rate     = 0.0f;
    mgr.plant_params().max_local_density  = 3.0f;
    mgr.plant_params().spread_threshold   = 0.5f;
    mgr.plant_params().spread_rate        = 0.15f;
    mgr.corpse_params().crowd_ref_density = 1.5f;
    mgr.corpse_params().crowd_decay_gain  = 1.2f;
    SpeciesProfile prey_pro                  = mgr.catalog().at(kSpeciesPrey);
    prey_pro.metabolism.crowd_ref_density    = 1.5f;
    prey_pro.metabolism.crowd_metabolic_gain = 0.8f;
    prey_pro.metabolism.crowd_breed_shift    = 0.25f;
    mgr.catalog().upsert(prey_pro);

    // 左侧稀疏区（各占独立格中心且互不进食接触）：仅各放 1 个植物、猎物与尸体
    const EntityHandle p_sparse = mgr.spawn_plant(16.0f, 48.0f, 45.0f);
    const EntityHandle a_sparse = mgr.spawn_animal(kSpeciesPrey, 16.0f, 144.0f, 68.0f, 1ULL);
    const EntityHandle f_sparse = mgr.spawn_food(16.0f, 240.0f, 35.0f, kSpeciesPrey);

    // 右侧三个互不重叠的 3×3 高密团块（分别对准格中心 (144,144)、(272,144)、(400,144)，避免猎物啃食植物干扰代谢对比）
    EntityHandle p_dense{};
    EntityHandle a_dense{};
    EntityHandle f_dense{};
    for (int dy = -1; dy <= 1; ++dy) {
        for (int dx = -1; dx <= 1; ++dx) {
            const float cy = 144.0f + static_cast<float>(dy) * 32.0f;

            // 植物高密斑块中心 (144, 144)：每格 4 株互不重叠树干 -> 中心格 3×3 平滑密度严格为 4.0 > max_local_density(3.0)
            const float px_c = 144.0f + static_cast<float>(dx) * 32.0f;
            for (int k = 0; k < 4; ++k) {
                const float ox = (k % 2 == 0) ? -6.0f : 6.0f;
                const float oy = (k < 2) ? -6.0f : 6.0f;
                const auto ph  = mgr.spawn_plant(px_c + ox, cy + oy, 45.0f);
                if (dx == 0 && dy == 0 && k == 0) p_dense = ph;
            }

            // 猎物高密斑块中心 (272, 144)：每格 3 只猎物 -> 中心格 3×3 平滑同类密度严格为 3.0 > crowd_ref_density(1.5)
            const float ax_c = 272.0f + static_cast<float>(dx) * 32.0f;
            for (int k = 0; k < 3; ++k) {
                const auto ah = mgr.spawn_animal(
                    kSpeciesPrey, ax_c - 8.0f + static_cast<float>(k) * 8.0f, cy, 68.0f, 100ULL + k);
                if (dx == 0 && dy == 0 && k == 0) a_dense = ah;
            }

            // 尸体高密斑块中心 (400, 144)：每格 3 具尸体 -> 中心格 3×3 平滑尸体密度严格为 3.0 > crowd_ref_density(1.5)
            const float fx_c = 400.0f + static_cast<float>(dx) * 32.0f;
            for (int k = 0; k < 3; ++k) {
                const auto fh = mgr.spawn_food(fx_c - 6.0f + static_cast<float>(k) * 6.0f, cy, 35.0f, kSpeciesPrey);
                if (dx == 0 && dy == 0 && k == 0) f_dense = fh;
            }
        }
    }

    world.step(mgr);

    // 验证 World 计算出的平滑密度精确等于单格投放密度
    CHECK_NEAR(world.density_fields().plant_density_view().sample(144.0f, 144.0f), 4.0f, 1e-5f);
    CHECK_NEAR(world.density_fields().animal_density_view().sample(272.0f, 144.0f, kSpeciesPrey), 3.0f, 1e-5f);
    CHECK_NEAR(world.density_fields().food_density_view().sample(400.0f, 144.0f), 3.0f, 1e-5f);

    // 验证高密区植物分株进度被压制为 0，而稀疏区正常累积
    CHECK_TRUE(mgr.plants().spread_accum()[p_sparse.slot] > 0.0f);
    CHECK_NEAR(mgr.plants().spread_accum()[p_dense.slot], 0.0f, 1e-6f);

    // 验证高密区猎物代谢更快且繁育进度被拥挤阈值抑制
    CHECK_TRUE(mgr.animals().reserve()[a_dense.slot] < mgr.animals().reserve()[a_sparse.slot]);
    CHECK_TRUE(mgr.animals().breed()[a_sparse.slot] > 0.0f);
    CHECK_NEAR(mgr.animals().breed()[a_dense.slot], 0.0f, 1e-6f);

    // 验证高密区尸体微生物分解更快
    CHECK_TRUE(mgr.foods().reserve()[f_dense.slot] < mgr.foods().reserve()[f_sparse.slot]);

    std::printf("[PASS] 5/7 test_world_density_smoothing_to_agent_mesoscopic_damping\n");
}

// -----------------------------------------------------------------------------
// 6. 多逻辑块跨块速度快照隔离、跨帧首块预取等价性与死槽控制面闭环测试
// -----------------------------------------------------------------------------
void test_velocity_snapshot_and_cross_frame_prefetch_pipeline() {
    auto build_identical_pair = [](EcosystemWorld& out_world,
                                   EcosystemAgentManager*& out_mgr_ptr,
                                   std::unique_ptr<EcosystemAgentManager>& holder,
                                   ScriptedProbeBackend*& out_probe) {
        WorldConfig cfg{};
        cfg.width         = 512.0f;
        cfg.height        = 512.0f;
        cfg.cell_size     = 32.0f;
        cfg.sdf_cell_size = 4.0f;
        out_world.reset(cfg);

        const ObstacleCircle rock{256.0f, 256.0f, 28.0f};
        out_world.bake_obstacles({}, Span<const ObstacleCircle>(&rock, 1u), false);

        // 192 个槽位，每块 64 槽 -> 切分为 3 个决策逻辑块（Block 0, Block 1, Block 2）
        auto probe  = std::make_unique<ScriptedProbeBackend>(192, 64);
        out_probe   = probe.get();
        holder      = std::make_unique<EcosystemAgentManager>(192, 128, 64, std::move(probe), 3);
        out_mgr_ptr = holder.get();

        for (int i = 0; i < 150; ++i) {
            const SpeciesId sp = (i % 3 == 0) ? kSpeciesPredator : kSpeciesPrey;
            const float x      = 30.0f + static_cast<float>((i * 29) % 440);
            const float y      = 30.0f + static_cast<float>((i * 47) % 440);
            const auto h       = out_mgr_ptr->spawn_animal(sp, x, y, 75.0f, 900ULL + i);
            out_probe->set_action(h.slot, std::cos(0.3f * float(i)), std::sin(0.3f * float(i)));
        }
        for (int p = 0; p < 40; ++p) {
            const float x = 40.0f + static_cast<float>((p * 53) % 420);
            const float y = 40.0f + static_cast<float>((p * 37) % 420);
            (void)out_mgr_ptr->spawn_plant(x, y, 35.0f);
        }
    };

    EcosystemWorld world_sync;
    EcosystemWorld world_pipe;
    std::unique_ptr<EcosystemAgentManager> mgr_sync_holder;
    std::unique_ptr<EcosystemAgentManager> mgr_pipe_holder;
    EcosystemAgentManager* mgr_sync   = nullptr;
    EcosystemAgentManager* mgr_pipe   = nullptr;
    ScriptedProbeBackend* probe_sync  = nullptr;
    ScriptedProbeBackend* probe_pipe  = nullptr;

    build_identical_pair(world_sync, mgr_sync, mgr_sync_holder, probe_sync);
    build_identical_pair(world_pipe, mgr_pipe, mgr_pipe_holder, probe_pipe);

    // 验证预取后取消再恢复的幂等安全性
    world_pipe.begin_frame_and_prefetch_block0(*mgr_pipe);
    CHECK_TRUE(world_pipe.has_prefetched_frame());
    world_pipe.cancel_prefetched_frame(*mgr_pipe);
    CHECK_TRUE(!world_pipe.has_prefetched_frame());

    // 重新构建干净镜像，对比 20 帧标准整帧步进 vs 跨帧预取 Block0 流水步进的逐槽位状态一致性
    build_identical_pair(world_pipe, mgr_pipe, mgr_pipe_holder, probe_pipe);

    world_pipe.begin_frame_and_prefetch_block0(*mgr_pipe);
    for (int step = 0; step < 20; ++step) {
        world_sync.step(*mgr_sync);

        world_pipe.finish_prefetched_frame(*mgr_pipe);
        if (step == 8) {
            // 在帧间（模拟 UI 事件阶段）杀死 1 只个体，验证 1 帧 Discard 控制命令准确投递到后端
            mgr_sync->animals().mark_dead(5u, -1.0f);
            mgr_pipe->animals().mark_dead(5u, -1.0f);
        }
        if (step + 1 < 20) {
            world_pipe.begin_frame_and_prefetch_block0(*mgr_pipe);
        }
    }

    CHECK_TRUE(probe_sync->discard_count(5u) == 1u);
    CHECK_TRUE(probe_pipe->discard_count(5u) == 1u);
    CHECK_NEAR(probe_pipe->last_terminal_reward(5u), -1.0f, 1e-6f);

    CHECK_TRUE(mgr_sync->animals().active_count() == mgr_pipe->animals().active_count());
    CHECK_TRUE(mgr_sync->plants().active_count() == mgr_pipe->plants().active_count());
    CHECK_NEAR(mgr_sync->total_biomass_energy(), mgr_pipe->total_biomass_energy(), 1e-4);

    for (std::uint32_t s = 0; s < mgr_sync->animals().high_water_mark(); ++s) {
        CHECK_TRUE(mgr_sync->animals().alive()[s] == mgr_pipe->animals().alive()[s]);
        if (mgr_sync->animals().alive()[s] != 0u) {
            CHECK_NEAR(mgr_sync->animals().pos_x()[s], mgr_pipe->animals().pos_x()[s], 1e-5f);
            CHECK_NEAR(mgr_sync->animals().pos_y()[s], mgr_pipe->animals().pos_y()[s], 1e-5f);
            CHECK_NEAR(mgr_sync->animals().reserve()[s], mgr_pipe->animals().reserve()[s], 1e-5f);
        }
    }

    std::printf("[PASS] 6/7 test_velocity_snapshot_and_cross_frame_prefetch_pipeline\n");
}

// -----------------------------------------------------------------------------
// 7. 多昼夜周期全闭环生态演替（Ruleset 驱动运动觅食狩猎）与双精度能量守恒测试
// -----------------------------------------------------------------------------
void test_multi_day_closed_loop_energy_conservation() {
    WorldConfig wcfg{};
    wcfg.width            = 1024.0f;
    wcfg.height           = 1024.0f;
    wcfg.cell_size        = 32.0f; // 32×32 空间网格
    wcfg.sdf_cell_size    = 4.0f;  // 256×256 SDF 网格
    wcfg.climate_cell_size = 32.0f;
    wcfg.day_period_ticks = 120;   // 240 步完整跨越 2 个昼夜周期

    EcosystemWorld world(wcfg);
    const ObstacleBox box_obs    = ObstacleBox::from_min_max(460.0f, 460.0f, 560.0f, 520.0f);
    const ObstacleCircle cir_obs = ObstacleCircle{240.0f, 760.0f, 45.0f};
    world.bake_obstacles(
        Span<const ObstacleBox>(&box_obs, 1u),
        Span<const ObstacleCircle>(&cir_obs, 1u),
        false);

    EcosystemAgentManager mgr(512, 1024, 512, make_ruleset_backend(512), 4);
    mgr.plant_params().growth_energy_rate = 0.32f;
    mgr.plant_params().spread_rate        = 0.04f;
    mgr.plant_params().wind_seed_rate     = 0.25f;

    // 初始投放不重叠树干的植物群落、食草猎物与食肉捕食者
    for (int i = 0; i < 80; ++i) {
        const float x = 40.0f + static_cast<float>((i % 10) * 95);
        const float y = 40.0f + static_cast<float>((i / 10) * 115);
        if (world.sdf_map().sample_distance(x, y) > 10.0f) {
            (void)mgr.spawn_plant(x, y, 36.0f, false);
        }
    }
    for (int i = 0; i < 48; ++i) {
        const SpeciesId sp = (i % 4 == 0) ? kSpeciesPredator : kSpeciesPrey;
        const float x      = 60.0f + static_cast<float>((i * 73) % 900);
        const float y      = 60.0f + static_cast<float>((i * 131) % 900);
        if (world.sdf_map().sample_distance(x, y) > 8.0f) {
            (void)mgr.spawn_animal(sp, x, y, 82.0f, 2026ULL + i, false);
        }
    }

    world.sync_static_grids(mgr);
    const double initial_stock = mgr.total_biomass_energy();
    mgr.reset_energy_ledger();

    for (int step = 0; step < 240; ++step) {
        world.step(mgr);

        // 每 40 步做一次动/静态网格全量结构不变量抽检
        if ((step + 1) % 40 == 0) {
            CHECK_TRUE(world.dynamic_grid().total_proxies() == mgr.animals().active_count());
            verify_static_grid_consistency(world.plant_grid(), mgr.plants());
            verify_static_grid_consistency(world.food_grid(), mgr.foods());
        }
    }

    const EnergyAuditLedger& led = mgr.energy_ledger();
    const double final_stock     = mgr.total_biomass_energy();
    const double residual        = led.conservation_residual(initial_stock, final_stock);
    const double ref_scale       = std::max(1.0, initial_stock + led.total_external_in());

    CHECK_NEAR(residual / ref_scale, 0.0, 1.0e-5);
    CHECK_TRUE(led.photosynthesis_in > 0.0);
    CHECK_TRUE(led.external_spawn_in > 0.0);
    CHECK_TRUE(led.plant_thermal_loss > 0.0);
    CHECK_TRUE(led.animal_basal_loss > 0.0);
    CHECK_TRUE(led.animal_move_loss > 0.0);

    std::printf("[PASS] 7/7 test_multi_day_closed_loop_energy_conservation\n");
}

} // namespace

int main() {
    test_spatial_sync_and_same_step_slot_recycling();
    test_perception_sdf_los_and_bush_hiding();
    test_dual_radius_physics_feeding_and_wall_collision();
    test_plant_root_overlap_competition_and_shoreline_pruning();
    test_world_density_smoothing_to_agent_mesoscopic_damping();
    test_velocity_snapshot_and_cross_frame_prefetch_pipeline();
    test_multi_day_closed_loop_energy_conservation();

    if (g_failures != 0) {
        std::fprintf(stderr, "testWorldAgent FAILED with %d error(s).\n", g_failures);
        return EXIT_FAILURE;
    }
    std::printf("All testWorldAgent functional & correctness integration checks PASSED.\n");
    return EXIT_SUCCESS;
}
