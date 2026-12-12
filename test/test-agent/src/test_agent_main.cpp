/**
 * @file test_agent_main.cpp
 * @brief ecoSim::agent 模块综合单元测试套件：
 * 1. 统一有机实体池基类（OrganicEntityPoolBase）、有序槽位变更流水（含同帧释放复用边界）与紧凑代理；
 * 2. ObservationEvent 编码（静态障碍 flag=1、捕食者对植物按真实物理体积编码、灌木丛挤出 Top-16 藏匿、块内桶排）；
 * 3. 植物昼夜呼吸消耗、根茎重叠双亡凋亡规则、损失通道（plant_env_limit_loss / plant_thermal_loss）与双向接触；
 * 4. 二维平滑网格密度场（ScalarGridView）驱动动/植/尸中观阻尼与 300 步全路径能量守恒校验；
 * 5. 统一实体检视结构体 EntityStats（含双半径与扩展 A2C/权重规约统计）及双模式固定内存所有权；
 * 6. Ruleset / FCN / AttnLSTM（CUDA）三套后端在逐块流式与两段式异步流水线下的端到端闭环验证。
 */

#include <agent.hpp>

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <vector>

using namespace ecosim::agent;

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
// 1. 统一有机实体池抽象、有序槽位生命周期流水（含同步释放复用迁移边界）与紧凑代理测试
// -----------------------------------------------------------------------------
struct MockWorldStaticGrid {
    std::uint32_t cols = 8;
    std::uint32_t rows = 8;
    float cell_size    = 32.f;
    std::vector<std::int32_t> heads;
    std::vector<std::uint32_t> counts;
    std::vector<std::int32_t> cell_id;
    std::vector<std::int32_t> prev;
    std::vector<std::int32_t> next;

    explicit MockWorldStaticGrid(std::uint32_t max_slots)
        : heads(64, kInvalidSlot),
          counts(64, 0u),
          cell_id(max_slots, kInvalidSlot),
          prev(max_slots, kInvalidSlot),
          next(max_slots, kInvalidSlot) {}

    void remove(std::uint32_t s) {
        const std::int32_t cid = cell_id[s];
        if (cid == kInvalidSlot) return;
        const std::int32_t p = prev[s];
        const std::int32_t n = next[s];
        if (p != kInvalidSlot) next[static_cast<std::size_t>(p)] = n;
        else heads[static_cast<std::size_t>(cid)] = n;
        if (n != kInvalidSlot) prev[static_cast<std::size_t>(n)] = p;
        cell_id[s] = prev[s] = next[s] = kInvalidSlot;
        --counts[static_cast<std::size_t>(cid)];
    }

    void insert(std::uint32_t s, float x, float y) {
        if (cell_id[s] != kInvalidSlot) remove(s);
        const int gx           = std::clamp(static_cast<int>(x / cell_size), 0, static_cast<int>(cols) - 1);
        const int gy           = std::clamp(static_cast<int>(y / cell_size), 0, static_cast<int>(rows) - 1);
        const std::int32_t cid = static_cast<std::int32_t>(static_cast<std::uint32_t>(gy) * cols +
                                                           static_cast<std::uint32_t>(gx));
        const std::int32_t h   = heads[static_cast<std::size_t>(cid)];
        cell_id[s]             = cid;
        prev[s]                = kInvalidSlot;
        next[s]                = h;
        if (h != kInvalidSlot) prev[static_cast<std::size_t>(h)] = static_cast<std::int32_t>(s);
        heads[static_cast<std::size_t>(cid)] = static_cast<std::int32_t>(s);
        ++counts[static_cast<std::size_t>(cid)];
    }

    void sync_from_pool(OrganicEntityPoolBase& pool) {
        for (const SlotLifecycleEvent& ev : pool.lifecycle_events()) {
            if (ev.op == LifecycleOp::Released) {
                remove(ev.slot);
            } else {
                insert(ev.slot, pool.pos_x()[ev.slot], pool.pos_y()[ev.slot]);
            }
        }
        pool.clear_lifecycle_events();
    }
};

void test_unified_pools_lifecycle_delta_and_proxies() {
    PlantPool plants(128, 2.0f);
    MockWorldStaticGrid world_plant_grid(128);

    const EntityHandle p0 = plants.spawn(10.f, 10.f, 5.f, 20.f, 0.8f); // cell (0,0) = 0
    const EntityHandle p1 = plants.spawn(12.f, 11.f, 5.f, 30.f, 0.8f); // cell (0,0) = 0
    const EntityHandle p2 = plants.spawn(14.f, 12.f, 5.f, 40.f, 0.8f); // cell (0,0) = 0
    world_plant_grid.sync_from_pool(plants);

    CHECK_TRUE(p0.slot == 0 && p1.slot == 1 && p2.slot == 2);
    CHECK_TRUE(world_plant_grid.counts[0] == 3u);
    CHECK_NEAR(plants.collision_radius(), 2.0f, 1e-6f);
    CHECK_NEAR(plants.radius()[p0.slot], 5.0f, 1e-6f);
    CHECK_NEAR(plants.total_reserve(), 90.0, 1e-6);

    // 同一时间步内：slot 1 先在 cell 0 死亡释放，紧接着立即被新苗复用并写入 cell 5 (180, 20)
    CHECK_TRUE(plants.release(p1.slot));
    CHECK_TRUE(!plants.is_valid(p1));
    CHECK_NEAR(plants.total_reserve(), 60.0, 1e-6);

    const EntityHandle p1_reborn = plants.spawn(180.f, 20.f, 4.f, 15.f, 0.5f); // cell (5,0) = 5
    CHECK_TRUE(p1_reborn.slot == 1 && p1_reborn.generation == p1.generation + 1);
    CHECK_TRUE(plants.lifecycle_events().size() == 2);

    // World 按序回放 {1, Released} -> {1, Spawned}，无需旧坐标即可精确将 slot 1 从 cell 0 迁至 cell 5
    world_plant_grid.sync_from_pool(plants);
    CHECK_TRUE(plants.lifecycle_events().empty());
    CHECK_TRUE(world_plant_grid.counts[0] == 2u);
    CHECK_TRUE(world_plant_grid.counts[5] == 1u);
    CHECK_TRUE(world_plant_grid.heads[5] == 1);
    CHECK_TRUE(world_plant_grid.cell_id[1] == 5);

    EcosystemAgentManager mgr(64, 64, 64, make_ruleset_backend(64), 2);
    (void)mgr.spawn_animal(kSpeciesPrey, 10.f, 20.f, 50.f, 11ULL);
    (void)mgr.spawn_plant(30.f, 40.f, 25.f);
    (void)mgr.spawn_food(50.f, 60.f, 15.f, kSpeciesPrey);

    CHECK_TRUE(mgr.entity_count(EntityKind::Animal) == 1);
    CHECK_TRUE(mgr.entity_count(EntityKind::Plant) == 1);
    CHECK_TRUE(mgr.entity_count(EntityKind::Food) == 1);
    CHECK_TRUE(mgr.lifecycle_events(EntityKind::Plant).size() == 1);
    CHECK_TRUE(mgr.lifecycle_events(EntityKind::Food).size() == 1);
    mgr.clear_lifecycle_events(EntityKind::Plant);
    CHECK_TRUE(mgr.lifecycle_events(EntityKind::Plant).empty());
    CHECK_NEAR(mgr.total_biomass_energy(), 90.0, 1e-5);

    EntityProxy px_buf[4]{};
    CHECK_TRUE(mgr.extract_proxies(EntityKind::Animal, {0, 4}, px_buf) == 1);
    CHECK_TRUE(mgr.extract_proxies(EntityKind::Plant,  {0, 4}, px_buf) == 1);
    CHECK_TRUE(mgr.extract_proxies(EntityKind::Food,   {0, 4}, px_buf) == 1);

    std::printf("[PASS] test_unified_pools_lifecycle_delta_and_proxies\n");
}

// -----------------------------------------------------------------------------
// 2. 捕食者对植物物理体积编码、障碍 flag=1 与茂密灌木挤出 Top-16 藏匿测试
// -----------------------------------------------------------------------------
void test_predator_plant_encoding_and_top16_hiding() {
    SpeciesCatalog catalog = SpeciesCatalog::make_default();
    AnimalPool animals(32);
    PlantPool plants(32, 2.0f); // 真实树干物理碰撞半径 r_{p,min} = 2.0
    FoodPool foods(16);

    const EntityHandle prey = animals.spawn(kSpeciesPrey, 100.f, 100.f, 4.f, 50.f, 1ULL);
    const EntityHandle pred = animals.spawn(kSpeciesPredator, 100.f, 100.f, 5.f, 70.f, 2ULL);

    // 种一株大冠幅灌木（观测冠幅 r_p = 7.5，真实物理碰撞半径仍为 2.0）
    const EntityHandle bush = plants.spawn(110.f, 100.f, 7.5f, 40.f, 1.0f);
    const EntityHandle fd   = foods.spawn(112.f, 100.f, 4.f, 60.f, kSpeciesPrey);

    std::vector<ObservationEvent> obs_events;
    // 对猎物：静态地理障碍(d=8) + 植物(d_center=10, r_p=7.5 -> d_edge=2.5) + 尸体(跳过)
    obs_events.push_back(ObservationEvent::make_obstacle(prey.slot, -8.f, 0.f));
    obs_events.push_back(ObservationEvent::make_entity(prey.slot, EntityKind::Plant, bush.slot, 10.f, 0.f, 7.5f));
    obs_events.push_back(ObservationEvent::make_entity(prey.slot, EntityKind::Food, fd.slot, 12.f, 0.f, 4.0f));

    // 对捕食者：植物(d_edge=2.5) + 静态障碍(d_edge=6.0) + 尸体(d_edge=8.0)
    obs_events.push_back(ObservationEvent::make_entity(pred.slot, EntityKind::Plant, bush.slot, 10.f, 0.f, 7.5f));
    obs_events.push_back(ObservationEvent::make_obstacle(pred.slot, 0.f, -6.f));
    obs_events.push_back(ObservationEvent::make_entity(pred.slot, EntityKind::Food, fd.slot, 12.f, 0.f, 4.0f));

    std::vector<AgentInput> inputs(2);
    PerceptionStage<> perception;
    perception.encode_events_range(
        {0, 2}, animals, plants, foods,
        Span<const ObservationEvent>(obs_events.data(), obs_events.size()),
        nullptr, 0.5f, catalog, inputs.data());

    // 猎物视角：植物排第 0 槽（d_edge=2.5 < 8.0），编码为 001；静态地理障碍排第 1 槽，编码为 000 且 flag == 1.0
    const float* prey_obs = inputs[0].observe;
    CHECK_NEAR(prey_obs[0 * 8 + 6], 1.0f, 1e-6f);
    CHECK_NEAR(prey_obs[0 * 8 + 7], 0.40f, 1e-5f);
    CHECK_NEAR(prey_obs[1 * 8 + 4], 0.0f, 1e-6f);
    CHECK_NEAR(prey_obs[1 * 8 + 6], 0.0f, 1e-6f);
    CHECK_NEAR(prey_obs[1 * 8 + 7], 1.0f, 1e-6f);

    // 捕食者视角：第 0 槽为植物，编码为 000，且 flag 严格按真实物理半径 (2.0 / 6.0)^2 = 1/9 计算（与疏冠半径 7.5 无关！）
    const float* pred_obs          = inputs[1].observe;
    const float expected_tree_flag = (2.0f / 6.0f) * (2.0f / 6.0f);
    CHECK_NEAR(pred_obs[0 * 8 + 4], 0.0f, 1e-6f);
    CHECK_NEAR(pred_obs[0 * 8 + 5], 0.0f, 1e-6f);
    CHECK_NEAR(pred_obs[0 * 8 + 6], 0.0f, 1e-6f);
    CHECK_NEAR(pred_obs[0 * 8 + 7], expected_tree_flag, 1e-5f);
    // 第 1 槽为静态地理障碍，flag == 1.0
    CHECK_NEAR(pred_obs[1 * 8 + 7], 1.0f, 1e-6f);
    // 第 2 槽为尸体，编码为 001
    CHECK_NEAR(pred_obs[2 * 8 + 6], 1.0f, 1e-6f);

    // 验证猎物藏匿于 16 株高冠幅灌木斑块中时，因大冠幅植物表面净距更近而将猎物自然挤出捕食者 Top-16
    PlantPool dense_patch(32, 2.0f);
    std::vector<ObservationEvent> patch_obs;
    // 猎物圆心距捕食者 20.0，躯体半径 4.0 -> d_edge = 16.0
    patch_obs.push_back(ObservationEvent::make_entity(pred.slot, EntityKind::Animal, prey.slot, 20.f, 0.f, 4.0f));
    // 周围 16 株茂密灌木圆心距捕食者 21.0（圆心甚至比猎物略远），但疏冠观测半径 r_p = 7.0 -> d_edge = 14.0 < 16.0！
    for (int i = 0; i < 16; ++i) {
        const EntityHandle bh = dense_patch.spawn(121.f, 100.f + float(i) * 0.2f, 7.0f, 45.f, 1.0f);
        patch_obs.push_back(ObservationEvent::make_entity(pred.slot, EntityKind::Plant, bh.slot, 21.f, 0.f, 7.0f));
    }
    perception.encode_events_range(
        {pred.slot, pred.slot + 1}, animals, dense_patch, foods,
        Span<const ObservationEvent>(patch_obs.data(), patch_obs.size()),
        nullptr, 0.5f, catalog, &inputs[1]);

    // 捕食者的全部 16 个观测槽均被灌木占据（type0 == 0），猎物（type0 == 1）成功被挤出 Top-16 实现隐蔽！
    for (std::size_t m = 0; m < kObsEntities; ++m) {
        CHECK_NEAR(inputs[1].observe[m * 8 + 4], 0.0f, 1e-6f);
        CHECK_NEAR(inputs[1].observe[m * 8 + 7], expected_tree_flag, 1e-5f);
    }

    std::printf("[PASS] test_predator_plant_encoding_and_top16_hiding\n");
}

// -----------------------------------------------------------------------------
// 3. 植物黑夜呼吸消耗、损失通道重组（plant_env_limit_loss vs plant_thermal_loss）与双向接触测试
// -----------------------------------------------------------------------------
void test_plant_night_respiration_and_loss_reorganization() {
    EcosystemAgentManager mgr(64, 128, 64, make_ruleset_backend(64), 2);
    mgr.plant_params().wind_seed_rate       = 0.f;
    mgr.plant_params().e_max                = 50.f;
    mgr.plant_params().light_threshold      = 0.20f;
    mgr.plant_params().respire_basal_rate   = 0.50f;
    mgr.plant_params().respire_mass_rate    = 0.50f;
    mgr.plant_params().obstacle_wither_rate = 3.00f;

    // 捕食者虽然能感知植物，但因 can_eat_plants == false 接触植物绝不扣减植物能量
    const EntityHandle pred     = mgr.spawn_animal(kSpeciesPredator, 10.f, 10.f, 60.f, 1ULL);
    const EntityHandle p_normal = mgr.spawn_plant(10.f, 10.f, 25.f); // e_hat = 0.5 -> 夜间呼吸 = 0.5 + 0.5*0.5 = 0.75
    const EntityHandle p_obs    = mgr.spawn_plant(40.f, 40.f, 10.f); // 障碍扣能 3.0 -> 剩 7.0 (e_hat=0.14) -> 呼吸 = 0.57

    const double init_stock = mgr.total_biomass_energy();
    mgr.reset_energy_ledger();

    std::vector<ContactEvent> contacts;
    ContactEvent::push_pair(contacts, EntityKind::Animal, pred.slot, EntityKind::Plant, p_normal.slot);
    ContactEvent::push_pair(contacts, EntityKind::Plant,  p_obs.slot, EntityKind::Obstacle);

    // 午夜 day_tick = 0.05 < light_threshold(0.20)：光合停止，仅发生障碍受迫扣能与夜间维持呼吸耗散
    EntityStepEnv night_env{};
    night_env.day_tick = 0.05f;
    mgr.step_entities(Span<const ContactEvent>(contacts.data(), contacts.size()), night_env);

    CHECK_NEAR(mgr.energy_ledger().photosynthesis_in, 0.0, 1e-7);
    CHECK_NEAR(mgr.energy_ledger().plant_eaten_raw, 0.0, 1e-7); // 捕食者未吃植物
    CHECK_NEAR(mgr.plants().reserve()[p_normal.slot], 24.25f, 1e-5f);
    // 障碍扣能 3.0 记入 plant_env_limit_loss；两株夜间呼吸 (0.75 + 0.57 = 1.32) 记入 plant_thermal_loss
    CHECK_NEAR(mgr.energy_ledger().plant_env_limit_loss, 3.0, 1e-5);
    CHECK_NEAR(mgr.energy_ledger().plant_thermal_loss, 1.32, 1e-5);
    CHECK_NEAR(mgr.energy_ledger().conservation_residual(init_stock, mgr.total_biomass_energy()), 0.0, 1e-5);

    // 验证两株植物根茎重叠（ContactEvent{Plant, Plant}）：
    // 1) 高储老株与低储幼苗重叠时，重叠期双方同步停产扣能；幼苗先行枯死摘除后，老株自然恢复光合生长；
    // 2) 两株低储幼苗重叠时，双方同步耗尽自然同归于尽；全过程能量严格守恒无泄漏。
    {
        EcosystemAgentManager overlap_mgr(16, 16, 16, make_ruleset_backend(16), 1);
        overlap_mgr.plant_params().wind_seed_rate       = 0.f;
        overlap_mgr.plant_params().spread_rate          = 0.f;
        overlap_mgr.plant_params().growth_energy_rate   = 1.5f;
        overlap_mgr.plant_params().obstacle_wither_rate = 3.0f;
        overlap_mgr.plant_params().respire_basal_rate   = 0.2f;
        overlap_mgr.plant_params().respire_mass_rate    = 0.0f;

        const EntityHandle p_mature = overlap_mgr.spawn_plant(50.f, 50.f, 30.f);
        const EntityHandle p_seed   = overlap_mgr.spawn_plant(51.f, 50.f, 5.f);
        const EntityHandle p_twin1  = overlap_mgr.spawn_plant(90.f, 90.f, 5.f);
        const EntityHandle p_twin2  = overlap_mgr.spawn_plant(91.f, 90.f, 5.f);
        const double ov_init        = overlap_mgr.total_biomass_energy();
        overlap_mgr.reset_energy_ledger();

        EntityStepEnv noon_env{};
        noon_env.day_tick = 1.0f;

        // 前 2 步：两对重叠植株均存活，产生对称 ContactEvent{Plant, Plant}，光合全停、双方同步受损
        for (int step = 0; step < 2; ++step) {
            std::vector<ContactEvent> step_c;
            if (overlap_mgr.plants().is_valid(p_mature) && overlap_mgr.plants().is_valid(p_seed)) {
                ContactEvent::push_pair(step_c, EntityKind::Plant, p_mature.slot, EntityKind::Plant, p_seed.slot);
            }
            if (overlap_mgr.plants().is_valid(p_twin1) && overlap_mgr.plants().is_valid(p_twin2)) {
                ContactEvent::push_pair(step_c, EntityKind::Plant, p_twin1.slot, EntityKind::Plant, p_twin2.slot);
            }
            overlap_mgr.step_entities(Span<const ContactEvent>(step_c.data(), step_c.size()), noon_env);
        }

        // 低储幼苗 p_seed 以及同储双苗 p_twin1/p_twin2 全部竞争耗尽枯死；老株 p_mature 受损但存活（30 - 2*(3.0+0.2) = 23.6）
        CHECK_TRUE(!overlap_mgr.plants().is_valid(p_seed));
        CHECK_TRUE(!overlap_mgr.plants().is_valid(p_twin1));
        CHECK_TRUE(!overlap_mgr.plants().is_valid(p_twin2));
        CHECK_TRUE(overlap_mgr.plants().is_valid(p_mature));
        const float damaged_reserve = overlap_mgr.plants().reserve()[p_mature.slot];
        CHECK_NEAR(damaged_reserve, 23.6f, 1e-4f);
        CHECK_NEAR(overlap_mgr.energy_ledger().photosynthesis_in, 0.0, 1e-7);

        // 第 3 步起：幼苗已摘除不再重叠，老株自动恢复光合作用，储备回升，且总能量严格零残差守恒
        overlap_mgr.step_entities({}, noon_env);
        CHECK_TRUE(overlap_mgr.plants().reserve()[p_mature.slot] > damaged_reserve);
        CHECK_TRUE(overlap_mgr.energy_ledger().photosynthesis_in > 0.0);
        CHECK_NEAR(overlap_mgr.energy_ledger().conservation_residual(ov_init, overlap_mgr.total_biomass_energy()),
                   0.0,
                   1e-5);
    }

    std::printf("[PASS] test_plant_night_respiration_and_loss_reorganization\n");
}

// -----------------------------------------------------------------------------
// 4. 二维平滑网格密度场中观阻尼与 300 步全路径能量守恒测试
// -----------------------------------------------------------------------------
void test_grid_density_mesoscopic_damping_and_conservation() {
    // 4.1 验证动物、植物、食物在低密度 vs 高密度网格下的中观负反馈阻尼
    {
        EcosystemAgentManager mgr(16, 16, 16, make_ruleset_backend(16), 1);
        mgr.plant_params().wind_seed_rate     = 0.f;
        mgr.plant_params().max_local_density  = 5.0f;
        mgr.plant_params().spread_threshold   = 0.5f;
        mgr.plant_params().spread_rate        = 0.20f;
        mgr.corpse_params().crowd_ref_density = 2.0f;
        mgr.corpse_params().crowd_decay_gain  = 1.0f;

        // 格子 (0,0) 为稀疏区（密度=1.0），格子 (1,0) 为高密拥挤区（密度=10.0）
        const float plant_dens[2]  = {0.0f, 6.0f}; // 第 1 格 >= max_local_density(5.0)，扩张应完全阻断为 0
        const float food_dens[2]   = {1.0f, 6.0f}; // 第 1 格超标，腐败显著更快
        const float animal_dens[4] = {
            2.0f, 24.0f, // layer 0 (Prey): 稀疏格=2 (<=8)，拥挤格=24 (超标 2 倍)
            1.0f, 1.0f   // layer 1 (Predator)
        };

        const EntityHandle a_sparse = mgr.spawn_animal(kSpeciesPrey, 10.f, 10.f, 68.f, 1ULL); // 归一化能量 0.68 > 0.60
        const EntityHandle a_crowd  = mgr.spawn_animal(kSpeciesPrey, 40.f, 10.f, 68.f, 2ULL); // 拥挤门槛上调至 0.60+0.30=0.90，禁止累积繁育

        const EntityHandle p_sparse = mgr.spawn_plant(10.f, 10.f, 45.f);
        const EntityHandle p_crowd  = mgr.spawn_plant(40.f, 10.f, 45.f);

        const EntityHandle f_sparse = mgr.foods().spawn(10.f, 10.f, 4.f, 30.f, kSpeciesPrey, 0.5f, 500);
        const EntityHandle f_crowd  = mgr.foods().spawn(40.f, 10.f, 4.f, 30.f, kSpeciesPrey, 0.5f, 500);

        EntityStepEnv env{};
        env.day_tick       = 0.8f;
        env.plant_density  = ScalarGridView{Span<const float>(plant_dens, 2), 2, 1, 1, 32.f};
        env.food_density   = ScalarGridView{Span<const float>(food_dens, 2), 2, 1, 1, 32.f};
        env.animal_density = ScalarGridView{Span<const float>(animal_dens, 4), 2, 1, 2, 32.f};

        mgr.step_entities({}, env);

        // 拥挤格动物：基础代谢更高（剩余 reserve 更低），且繁育进度被拥挤门槛压制为 0
        CHECK_TRUE(mgr.animals().reserve()[a_crowd.slot] < mgr.animals().reserve()[a_sparse.slot]);
        CHECK_TRUE(mgr.animals().breed()[a_sparse.slot] > 0.f);
        CHECK_NEAR(mgr.animals().breed()[a_crowd.slot], 0.f, 1e-6f);

        // 拥挤格植物：逻辑斯蒂因子 (1 - rho/rho_max) == 0，分株进度保持 0
        CHECK_TRUE(mgr.plants().spread_accum()[p_sparse.slot] > 0.f);
        CHECK_NEAR(mgr.plants().spread_accum()[p_crowd.slot], 0.f, 1e-6f);

        // 拥挤格尸体：腐败更快，剩余能量更低
        CHECK_TRUE(mgr.foods().reserve()[f_crowd.slot] < mgr.foods().reserve()[f_sparse.slot]);
    }

    // 4.2 300 步全生态运行（接入气候场与全部密度网格视图，验证全路径能量守恒）
    {
        EcosystemAgentManager mgr(512, 1024, 512, make_ruleset_backend(512), 4);
        mgr.plant_params().growth_energy_rate = 0.35f;
        mgr.plant_params().spread_rate        = 0.05f;
        mgr.plant_params().wind_seed_rate     = 0.30f;

        constexpr std::uint32_t kGridDim  = 32;
        constexpr std::size_t kTotalCells = kGridDim * kGridDim;
        std::vector<float> climate(kTotalCells, 0.85f);
        std::vector<float> plant_dens(kTotalCells, 1.5f);
        std::vector<float> food_dens(kTotalCells, 0.5f);
        std::vector<float> animal_dens(2 * kTotalCells, 4.0f);

        for (int i = 0; i < 48; ++i) {
            const float x = 20.f + static_cast<float>((i % 8) * 30);
            const float y = 20.f + static_cast<float>((i / 8) * 30);
            (void)mgr.spawn_plant(x, y, 38.f, false);
        }
        for (int i = 0; i < 32; ++i) {
            const SpeciesId sp = (i % 4 == 0) ? kSpeciesPredator : kSpeciesPrey;
            (void)mgr.spawn_animal(sp, 50.f + float(i * 6), 60.f, 85.f, 500ULL + i, false);
        }

        const double init_energy = mgr.total_biomass_energy();
        mgr.reset_energy_ledger();

        EntityStepEnv env{};
        env.world_width    = 1024.f;
        env.world_height   = 1024.f;
        env.climate_grid   = ScalarGridView{Span<const float>(climate.data(), climate.size()), kGridDim, kGridDim, 1, 32.f};
        env.plant_density  = ScalarGridView{Span<const float>(plant_dens.data(), plant_dens.size()), kGridDim, kGridDim, 1, 32.f};
        env.food_density   = ScalarGridView{Span<const float>(food_dens.data(), food_dens.size()), kGridDim, kGridDim, 1, 32.f};
        env.animal_density = ScalarGridView{Span<const float>(animal_dens.data(), animal_dens.size()), kGridDim, kGridDim, 2, 32.f};

        for (int step = 0; step < 300; ++step) {
            env.day_tick = 0.5f * (1.0f - std::cos(6.2831853f * static_cast<float>(step) / 120.0f));
            (void)mgr.step_perception_and_decision({}, {}, env.day_tick);
            mgr.commit_physics(nullptr, nullptr);

            std::vector<ContactEvent> contacts;
            const std::uint32_t a_hwm = mgr.animals().high_water_mark();
            const std::uint32_t p_hwm = mgr.plants().high_water_mark();
            const std::uint32_t f_hwm = mgr.foods().high_water_mark();

            if (p_hwm > 0 && mgr.plants().alive()[0]) {
                ContactEvent::push_pair(contacts, EntityKind::Plant, 0u, EntityKind::Obstacle);
            }
            for (std::uint32_t a = 0; a < a_hwm; ++a) {
                if (!mgr.animals().alive()[a]) continue;
                if (mgr.animals().species()[a] == kSpeciesPrey && p_hwm > 0) {
                    const std::uint32_t p = (a + static_cast<std::uint32_t>(step)) % p_hwm;
                    if (mgr.plants().alive()[p]) {
                        ContactEvent::push_pair(contacts, EntityKind::Animal, a, EntityKind::Plant, p);
                    }
                } else if (mgr.animals().species()[a] == kSpeciesPredator) {
                    for (std::uint32_t f = 0; f < f_hwm; ++f) {
                        if (mgr.foods().alive()[f]) {
                            ContactEvent::push_pair(contacts, EntityKind::Animal, a, EntityKind::Food, f);
                            break;
                        }
                    }
                    if (step % 15 == 5 && a + 1 < a_hwm && mgr.animals().alive()[a + 1] &&
                        mgr.animals().species()[a + 1] == kSpeciesPrey) {
                        ContactEvent::push_pair(contacts, EntityKind::Animal, a, EntityKind::Animal, a + 1);
                    }
                }
            }
            mgr.step_entities(Span<const ContactEvent>(contacts.data(), contacts.size()), env);
        }

        const EnergyAuditLedger& led = mgr.energy_ledger();
        const double end_energy      = mgr.total_biomass_energy();
        const double residual        = led.conservation_residual(init_energy, end_energy);
        const double ref_scale       = std::max(1.0, init_energy + led.total_external_in());

        CHECK_NEAR(residual / ref_scale, 0.0, 1.0e-5);
        CHECK_TRUE(led.photosynthesis_in > 0.0);
        CHECK_TRUE(led.external_spawn_in > 0.0);
        CHECK_TRUE(led.plant_env_limit_loss > 0.0);
        CHECK_TRUE(led.plant_thermal_loss > 0.0);
        CHECK_TRUE(led.corpse_decay_loss > 0.0);
    }

    std::printf("[PASS] test_grid_density_mesoscopic_damping_and_conservation\n");
}

// -----------------------------------------------------------------------------
// 5. 统一 EntityStats 检视接口（含植物双半径与智能体扩展统计）及双内存所有权测试
// -----------------------------------------------------------------------------
void test_unified_entity_stats_and_dual_memory_ownership() {
    EcosystemAgentManager mgr(32, 32, 32, make_fcn_backend(32), 2);
    mgr.plant_params().wind_seed_rate = 0.f;
    mgr.plant_params().min_radius     = 2.0f;
    mgr.plant_params().max_radius     = 6.5f;

    const EntityHandle ha = mgr.spawn_animal(kSpeciesPrey, 12.f, 34.f, 75.f, 777ULL);
    const EntityHandle hp = mgr.spawn_plant(56.f, 78.f, 40.f);
    const EntityHandle hf = mgr.foods().spawn(90.f, 91.f, 3.5f, 25.f, kSpeciesPrey, 0.1f, 200);

    for (int t = 0; t < 6; ++t) {
        const ObservationEvent ev = ObservationEvent::make_entity(
            ha.slot, EntityKind::Plant, hp.slot, 10.f, 0.f, mgr.plants().radius()[hp.slot]);
        (void)mgr.step_perception_and_decision(Span<const ObservationEvent>(&ev, 1), {}, 0.6f);
        mgr.commit_physics(nullptr, nullptr);
        std::vector<ContactEvent> c;
        ContactEvent::push_pair(c, EntityKind::Animal, ha.slot, EntityKind::Plant, hp.slot);
        mgr.step_entities(Span<const ContactEvent>(c.data(), c.size()));
    }

    const EntityStats sa = mgr.inspect_entity(EntityKind::Animal, ha);
    CHECK_TRUE(sa.kind == EntityKind::Animal && sa.alive);
    CHECK_TRUE(sa.agent.has_extended_metrics && sa.agent.weight_l2_norm > 0.f);

    const EntityStats sp = mgr.inspect_entity(EntityKind::Plant, hp);
    CHECK_TRUE(sp.kind == EntityKind::Plant && sp.alive);
    CHECK_NEAR(sp.collision_radius, 2.0f, 1e-6f);
    CHECK_TRUE(sp.radius > sp.collision_radius);

    const EntityStats sf = mgr.inspect_entity(EntityKind::Food, hf);
    CHECK_TRUE(sf.kind == EntityKind::Food && sf.alive && sf.ticks_left < 200u);

    std::printf("[PASS] test_unified_entity_stats_and_dual_memory_ownership\n");
}

// -----------------------------------------------------------------------------
// 6. 三套后端（Ruleset / FCN / AttnLSTM CUDA）端到端闭环验证
// -----------------------------------------------------------------------------
void run_end_to_end_manager_suite(PolicyBackendKind kind, bool expects_rl_updates) {
    const std::uint32_t max_animals = (kind == PolicyBackendKind::AttnLstm) ? 18000u : 5000u;
    EcosystemAgentManager mgr(max_animals, 256, 128, create_policy_backend(kind, static_cast<int>(max_animals)), 4);
    mgr.plant_params().wind_seed_rate     = 0.f;
    mgr.plant_params().e_max              = 500.f;
    mgr.plant_params().growth_energy_rate = 15.f;

    const EntityHandle p_food = mgr.spawn_plant(20.f, 10.f, 400.f);
    for (int i = 0; i < 6; ++i) {
        (void)mgr.spawn_animal(
            (i % 2 == 0) ? kSpeciesPrey : kSpeciesPredator,
            float(i) * 5.f, 10.f, 90.f, 7000ULL + i);
    }

    std::vector<float> env_grid(64, 0.85f);
    float day_tick = 0.5f;

    for (int tick = 0; tick < 22; ++tick) {
        mgr.begin_decision_step(day_tick);
        for (std::size_t blk = 0; blk < mgr.num_decision_blocks(); ++blk) {
            const SlotRange br = mgr.decision_block_range(blk);
            if (!mgr.has_block_work(br)) continue;

            std::vector<ObservationEvent> blk_obs;
            std::vector<float> blk_env(br.size(), 0.85f);
            const std::size_t lim = std::min<std::size_t>(br.end, mgr.animals().high_water_mark());
            for (std::size_t s = br.begin; s < lim; ++s) {
                if (!mgr.animals().alive()[s]) continue;
                blk_env[s - br.begin] = env_grid[s % env_grid.size()];
                blk_obs.push_back(ObservationEvent::make_obstacle(static_cast<std::uint32_t>(s), -8.f, 2.f));
                blk_obs.push_back(ObservationEvent::make_entity(
                    static_cast<std::uint32_t>(s), EntityKind::Plant, p_food.slot, 10.f, 0.f,
                    mgr.plants().radius()[p_food.slot]));
            }
            mgr.submit_decision_block(blk,
                                      Span<const ObservationEvent>(blk_obs.data(), blk_obs.size()),
                                      Span<const float>(blk_env.data(), blk_env.size()));
        }

        day_tick = 0.5f * (1.0f - std::cos(6.2831853f * static_cast<float>(tick + 1) / 400.0f));
        for (float& cell_env : env_grid) {
            cell_env = clampf(0.80f + 0.15f * day_tick, 0.f, 1.f);
        }

        mgr.finish_decision_step();
        mgr.commit_physics(nullptr, nullptr);

        std::vector<ContactEvent> contacts;
        const std::uint32_t hwm = mgr.animals().high_water_mark();
        for (std::uint32_t s = 0; s < hwm; ++s) {
            if (mgr.animals().alive()[s] && mgr.animals().species()[s] == kSpeciesPrey) {
                ContactEvent::push_pair(contacts, EntityKind::Animal, s, EntityKind::Plant, p_food.slot);
            }
        }

        EntityStepEnv step_env{};
        step_env.day_tick     = day_tick;
        step_env.climate_grid = ScalarGridView{Span<const float>(env_grid.data(), env_grid.size()), 8, 8, 1, 32.f};
        mgr.step_entities(Span<const ContactEvent>(contacts.data(), contacts.size()), step_env);

        if (tick == 5) {
            (void)mgr.animals().spawn(kSpeciesPrey, 12.f, 12.f, 4.f, 50.f, 8888ULL, 0);
        }
        if (tick == 12) {
            mgr.animals().mark_dead(1, -0.5f);
        }
    }

    (void)mgr.step_perception_and_decision({}, {}, day_tick);

    const EntityStats st0 = mgr.inspect_entity(EntityKind::Animal, 0u);
    const EntityStats st1 = mgr.inspect_entity(EntityKind::Animal, 1u);
    CHECK_TRUE(st0.alive && st0.agent.status == SlotStatus::Active && st0.agent.policy_age >= 22);
    CHECK_TRUE(!st1.alive && st1.agent.status == SlotStatus::Dead);
    if (expects_rl_updates) {
        CHECK_TRUE(st0.agent.value_updates >= 2 && st0.agent.policy_updates >= 1);
    }

    const std::size_t need_for_3_blocks = mgr.backend().spec().chunk_size * 2 + 16;
    while (mgr.animals().active_count() < need_for_3_blocks) {
        if (mgr.spawn_animal(kSpeciesPrey, 1.f, 1.f, 60.f, 99999ULL + mgr.animals().active_count()).is_null()) {
            break;
        }
    }
    std::size_t multi_sub       = 0;
    AsyncPipelineTicket pending = mgr.submit_decision_step({}, {}, day_tick, &multi_sub);
    mgr.finish_decision_step(pending);
    CHECK_TRUE(multi_sub == 3);
}

void test_end_to_end_all_backends() {
    run_end_to_end_manager_suite(PolicyBackendKind::Ruleset, false);
    std::printf("[PASS] end-to-end EcosystemAgentManager: RulesetBackend\n");

    run_end_to_end_manager_suite(PolicyBackendKind::Fcn, true);
    std::printf("[PASS] end-to-end EcosystemAgentManager: FcnBackend\n");

    if (AttnLstmBackend::is_cuda_available()) {
        run_end_to_end_manager_suite(PolicyBackendKind::AttnLstm, true);
        std::printf("[PASS] end-to-end EcosystemAgentManager: AttnLstmBackend (CUDA)\n");
    } else {
        std::printf("[SKIP] end-to-end AttnLstmBackend: no CUDA device detected\n");
    }
}

} // namespace

int main() {
    test_unified_pools_lifecycle_delta_and_proxies();
    test_predator_plant_encoding_and_top16_hiding();
    test_plant_night_respiration_and_loss_reorganization();
    test_grid_density_mesoscopic_damping_and_conservation();
    test_unified_entity_stats_and_dual_memory_ownership();
    test_end_to_end_all_backends();

    if (g_failures != 0) {
        std::fprintf(stderr, "testAgent FAILED with %d error(s).\n", g_failures);
        return EXIT_FAILURE;
    }
    std::printf("All testAgent checks PASSED.\n");
    return EXIT_SUCCESS;
}
