/**
 * @file agent_types.hpp
 * @brief 定义智能体模块与外部模块（World / UI）共享的基础值类型、二维网格视图、观测/接触事件、能量账本与统一实体检视结构。
 *
 * 顶层命名空间 ecosim::agent 仅保留跨模块交互契约；
 * 内部列组、索引缓冲与默认公式统一隔离在子命名空间 ecosim::agent::detail 中。
 */

#pragma once

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <stdexcept>
#include <type_traits>

namespace ecosim {
namespace agent {

/// 外部观测的最大邻近目标槽位数（16 个实体槽，每槽 8 维）。
inline constexpr std::size_t kObsEntities   = 16;
/// 单个观测槽位的特征维数：(dx', dy', dvx, dvy, type0, type1, type2, flag)。
inline constexpr std::size_t kObsEntityDim  = 8;
/// 外部观测展平后的总浮点数（16 * 8 = 128）。
inline constexpr std::size_t kObsFlatDim    = kObsEntities * kObsEntityDim;
/// 内部状态向量维数：(health, reserve, stamina, breed, vx, vy, env, tick)。
inline constexpr std::size_t kInnerStateDim = 8;
/// 动作输出维数：(vx, vy) ∈ [-1, 1]^2。
inline constexpr std::size_t kActionDim     = 2;

/// 侵入式链表与槽位索引的无效哨兵值。
inline constexpr std::int32_t kInvalidSlot  = -1;

/// 物种编号类型；猎物与捕食者共存于同一 AnimalPool，通过物种编号索引参数表。
using SpeciesId = std::uint16_t;
inline constexpr SpeciesId kSpeciesPrey     = 0;
inline constexpr SpeciesId kSpeciesPredator = 1;

/**
 * @brief 实体物理大类枚举。
 */
enum class EntityKind : std::uint8_t {
    Obstacle = 0, ///< 静态物理障碍（山脉、岩壁、水域边界等，无实体池槽位）
    Plant    = 1, ///< 静态植物生产者（存储于 PlantPool）
    Food     = 2, ///< 静态可食用尸体（存储于 FoodPool）
    Animal   = 3  ///< 动态自主决策动物（存储于 AnimalPool）
};

/**
 * @brief 智能体决策子模块槽位运行状态枚举。
 */
enum class SlotStatus : std::uint32_t {
    New    = 0,
    Active = 1,
    Dead   = 2
};

/**
 * @brief 带代数校验的轻量级安全实体句柄（8 字节，用于跨多帧 UI 选中跟踪或外部引用防 ABA 悬垂）。
 */
struct EntityHandle {
    std::uint32_t slot       = 0xffffffffu;
    std::uint32_t generation = 0;

    constexpr bool is_null() const noexcept { return slot == 0xffffffffu; }
    constexpr bool operator==(const EntityHandle& rhs) const noexcept {
        return slot == rhs.slot && generation == rhs.generation;
    }
    constexpr bool operator!=(const EntityHandle& rhs) const noexcept { return !(*this == rhs); }
};

static_assert(sizeof(EntityHandle) == 8 && std::is_trivially_copyable_v<EntityHandle>);

/**
 * @brief 二维连续向量。
 */
struct Vec2f {
    float x = 0.f;
    float y = 0.f;

    constexpr Vec2f() noexcept = default;
    constexpr Vec2f(float x_, float y_) noexcept : x(x_), y(y_) {}

    constexpr Vec2f operator+(const Vec2f& rhs) const noexcept { return {x + rhs.x, y + rhs.y}; }
    constexpr Vec2f operator-(const Vec2f& rhs) const noexcept { return {x - rhs.x, y - rhs.y}; }
    constexpr Vec2f operator*(float s) const noexcept { return {x * s, y * s}; }

    constexpr Vec2f& operator+=(const Vec2f& rhs) noexcept {
        x += rhs.x;
        y += rhs.y;
        return *this;
    }
    constexpr Vec2f& operator*=(float s) noexcept {
        x *= s;
        y *= s;
        return *this;
    }

    constexpr float dot(const Vec2f& rhs) const noexcept { return x * rhs.x + y * rhs.y; }
    constexpr float norm_sq() const noexcept { return x * x + y * y; }
    inline float norm() const noexcept { return std::sqrt(norm_sq()); }
    inline float norm_inv() const noexcept { return 1.0f / std::sqrt(norm_sq()); }
};

static_assert(sizeof(Vec2f) == 8 && std::is_standard_layout_v<Vec2f> && std::is_trivially_copyable_v<Vec2f>);

/**
 * @brief 半开槽位下标区间 [begin, end)。
 */
struct SlotRange {
    std::size_t begin = 0;
    std::size_t end   = 0;

    constexpr std::size_t size() const noexcept { return end >= begin ? (end - begin) : 0; }
    constexpr bool empty() const noexcept { return end <= begin; }
};

/**
 * @brief 轻量级 C++17 非拥有型连续内存视图。
 */
template <class T>
class Span {
public:
    using element_type = T;
    using value_type   = std::remove_cv_t<T>;
    using iterator     = T*;

    constexpr Span() noexcept = default;
    constexpr Span(T* ptr, std::size_t count) noexcept : ptr_(ptr), count_(count) {}

    template <std::size_t N>
    constexpr Span(T (&arr)[N]) noexcept : ptr_(arr), count_(N) {}

    template <class U,
              class = std::enable_if_t<std::is_convertible_v<U (*)[], T (*)[]>>>
    constexpr Span(const Span<U>& other) noexcept : ptr_(other.data()), count_(other.size()) {}

    constexpr T* data() const noexcept { return ptr_; }
    constexpr std::size_t size() const noexcept { return count_; }
    constexpr bool empty() const noexcept { return count_ == 0; }

    constexpr T& operator[](std::size_t idx) const noexcept { return ptr_[idx]; }
    constexpr iterator begin() const noexcept { return ptr_; }
    constexpr iterator end() const noexcept { return ptr_ + count_; }

    inline Span<T> subspan(std::size_t offset, std::size_t sub_count) const {
        if (offset > count_ || sub_count > count_ - offset) {
            throw std::out_of_range("Span::subspan out of bounds");
        }
        return Span<T>(ptr_ + offset, sub_count);
    }

private:
    T* ptr_            = nullptr;
    std::size_t count_ = 0;
};

/// 标量区间夹紧。
constexpr float clampf(float v, float lo, float hi) noexcept {
    return v < lo ? lo : (v > hi ? hi : v);
}

/**
 * @brief 统一的二维（或多层二维）标量网格只读视图（复用于气候场、动/植/尸局部密度场与地形 SDF 场）。
 *
 * 内存按 [layer][row * cols + col] 连续行主序排列：
 * - 单层网格（气候、植物密度、尸体密度、SDF）：layers == 1；
 * - 多物种密度网格（动物同类密度）：layers == 物种数，layer 传入 SpeciesId。
 */
struct ScalarGridView {
    Span<const float> data{};
    std::uint32_t cols   = 0;
    std::uint32_t rows   = 0;
    std::uint32_t layers = 1;
    float cell_size      = 32.f;

    constexpr bool empty() const noexcept {
        return data.empty() || cols == 0 || rows == 0 || layers == 0 || !(cell_size > 0.f);
    }

    constexpr std::size_t cells_per_layer() const noexcept {
        return static_cast<std::size_t>(cols) * static_cast<std::size_t>(rows);
    }

    inline std::int32_t cell_index(float x, float y) const noexcept {
        if (cols == 0 || rows == 0 || !(cell_size > 0.f)) {
            return kInvalidSlot;
        }
        const int gx = std::clamp(static_cast<int>(x / cell_size), 0, static_cast<int>(cols) - 1);
        const int gy = std::clamp(static_cast<int>(y / cell_size), 0, static_cast<int>(rows) - 1);
        return static_cast<std::int32_t>(static_cast<std::uint32_t>(gy) * cols +
                                         static_cast<std::uint32_t>(gx));
    }

    inline float sample(float x, float y, std::uint32_t layer = 0, float fallback = 0.f) const noexcept {
        if (empty() || layer >= layers) {
            return fallback;
        }
        const std::int32_t cid = cell_index(x, y);
        if (cid == kInvalidSlot) {
            return fallback;
        }
        const std::size_t idx = static_cast<std::size_t>(layer) * cells_per_layer() +
                                static_cast<std::size_t>(cid);
        return idx < data.size() ? data[idx] : fallback;
    }

    inline float sample_cell(std::int32_t cid, std::uint32_t layer = 0, float fallback = 0.f) const noexcept {
        if (empty() || cid < 0 || layer >= layers) {
            return fallback;
        }
        const std::size_t cpl = cells_per_layer();
        if (static_cast<std::size_t>(cid) >= cpl) {
            return fallback;
        }
        const std::size_t idx = static_cast<std::size_t>(layer) * cpl + static_cast<std::size_t>(cid);
        return idx < data.size() ? data[idx] : fallback;
    }
};

/**
 * @brief 面向动态扁平 CSR 空间网格的 16 字节紧凑几何代理。
 */
struct alignas(16) EntityProxy {
    float x                   = 0.f;
    float y                   = 0.f;
    std::uint32_t pool_id     = 0;
    std::uint32_t packed_meta = 0;

    static constexpr std::uint32_t pack_meta(EntityKind kind,
                                             SpeciesId species,
                                             float radius = 0.f) noexcept {
        const float scaled   = radius <= 0.f ? 0.f : (radius * 4.0f >= 255.f ? 255.f : radius * 4.0f + 0.5f);
        const auto q_rad     = static_cast<std::uint32_t>(scaled) & 0xffu;
        const auto sp_bits   = static_cast<std::uint32_t>(species) & 0xffffu;
        const auto kind_bits = static_cast<std::uint32_t>(kind) & 0xffu;
        return (q_rad << 24) | (sp_bits << 8) | kind_bits;
    }

    constexpr EntityKind kind() const noexcept { return static_cast<EntityKind>(packed_meta & 0xffu); }
    constexpr SpeciesId species() const noexcept { return static_cast<SpeciesId>((packed_meta >> 8) & 0xffffu); }
    constexpr float approx_radius() const noexcept { return static_cast<float>((packed_meta >> 24) & 0xffu) * 0.25f; }
};

static_assert(sizeof(EntityProxy) == 16 && alignof(EntityProxy) == 16);
static_assert(std::is_standard_layout_v<EntityProxy> && std::is_trivially_copyable_v<EntityProxy>);

/**
 * @brief 由 World 模块在空间邻域查询后传给 Agent 模块的观测事件记录（24 字节）。
 *
 * - dx, dy 保持圆心相对位移 (x_target - x_observer, y_target - y_observer) 以确保径向压缩方位角严格保真；
 * - sort_dist_sq 保存参与 Top-16 排序的有效表面距离平方 max(0, d_center - r_obs)^2（植物传入疏冠观测半径 r_p，
 *   使成片高冠幅灌木优先进入捕食者 Top-16，将深处猎物挤出视野实现自然藏匿）。
 */
struct ObservationEvent {
    std::uint32_t observer_slot = 0;                 ///< 发起观测的动物槽位下标 (AnimalPool)
    EntityKind target_kind      = EntityKind::Plant; ///< 被观测对象类型 (Animal / Plant / Food / Obstacle)
    std::uint8_t reserved[3]{0, 0, 0};
    std::uint32_t target_slot   = 0;   ///< 目标池槽位下标（Obstacle 时为 0）
    float dx                    = 0.f; ///< x_target - x_observer
    float dy                    = 0.f; ///< y_target - y_observer
    float sort_dist_sq          = 0.f; ///< 参与 Top-16 排序的表面边缘距离平方 max(0, d_center - r_obs)^2

    static inline ObservationEvent make_entity(std::uint32_t observer,
                                               EntityKind kind,
                                               std::uint32_t target_idx,
                                               float rel_x,
                                               float rel_y,
                                               float target_obs_radius = 0.f) noexcept {
        ObservationEvent e{};
        e.observer_slot   = observer;
        e.target_kind     = kind;
        e.target_slot     = target_idx;
        e.dx              = rel_x;
        e.dy              = rel_y;
        const float d_ctr = std::sqrt(rel_x * rel_x + rel_y * rel_y);
        const float d_edg = std::max(0.f, d_ctr - std::max(0.f, target_obs_radius));
        e.sort_dist_sq    = d_edg * d_edg;
        return e;
    }

    static inline ObservationEvent make_obstacle(std::uint32_t observer,
                                                 float rel_x,
                                                 float rel_y,
                                                 float obstacle_radius = 0.f) noexcept {
        return make_entity(observer, EntityKind::Obstacle, 0u, rel_x, rel_y, obstacle_radius);
    }
};

static_assert(sizeof(ObservationEvent) == 24 && std::is_standard_layout_v<ObservationEvent> &&
              std::is_trivially_copyable_v<ObservationEvent>);

/**
 * @brief 有机实体池槽位生命周期变更类型（不含任何空间索引概念，供 World 增量同步静态空间结构）。
 */
enum class LifecycleOp : std::uint8_t {
    Released = 0, ///< 槽位失活释放（World 按自身记录的该槽旧单元直接 O(1) 摘除，无需依赖当前坐标）
    Spawned  = 1  ///< 槽位分配生成（World 读取当前 pos_x/pos_y O(1) 插入新单元）
};

/**
 * @brief 按实际发生时序记录的槽位生命周期变更流水项（8 字节）。
 *
 * 按序回放可精确处理同一时间步内“槽位 s 先枯萎释放、随即被新实体复用并写入新坐标”的边界情形。
 */
struct SlotLifecycleEvent {
    std::uint32_t slot   = 0;
    LifecycleOp op       = LifecycleOp::Spawned;
    std::uint8_t pad_[3] = {0, 0, 0};
};

static_assert(sizeof(SlotLifecycleEvent) == 8 && std::is_standard_layout_v<SlotLifecycleEvent> &&
              std::is_trivially_copyable_v<SlotLifecycleEvent>);

/**
 * @brief 由 World 模块在碰撞与几何检测后传给 Agent 模块的接触事件记录（12 字节）。
 *
 * 只记录接触双方的实体类型与对应池下标，不含预设伤害或能量变化量：
 * - 两个生物实体接触（含动物进食/攻击接触，以及两株植物中心树干根茎距离 < 2*r_{p,min} 重叠接触）时同时投递给双方；
 * - 生物实体接触静态地理障碍（Obstacle）时仅投递给该生物实体，障碍自身不接收事件。
 */
struct ContactEvent {
    EntityKind self_kind   = EntityKind::Animal;
    EntityKind other_kind  = EntityKind::Obstacle;
    std::uint16_t reserved = 0;
    std::uint32_t self_slot  = 0;
    std::uint32_t other_slot = 0;

    static constexpr ContactEvent make_directed(EntityKind s_kind,
                                                std::uint32_t s_slot,
                                                EntityKind o_kind,
                                                std::uint32_t o_slot = 0) noexcept {
        return ContactEvent{s_kind, o_kind, 0, s_slot, o_slot};
    }

    template <class Container>
    static void push_pair(Container& out,
                          EntityKind kind_a,
                          std::uint32_t slot_a,
                          EntityKind kind_b,
                          std::uint32_t slot_b = 0) {
        if (kind_a != EntityKind::Obstacle) {
            out.push_back(make_directed(kind_a, slot_a, kind_b, kind_b == EntityKind::Obstacle ? 0u : slot_b));
        }
        if (kind_b != EntityKind::Obstacle && !(kind_a == kind_b && slot_a == slot_b)) {
            out.push_back(make_directed(kind_b, slot_b, kind_a, kind_a == EntityKind::Obstacle ? 0u : slot_a));
        }
    }
};

static_assert(sizeof(ContactEvent) == 12 && std::is_standard_layout_v<ContactEvent> &&
              std::is_trivially_copyable_v<ContactEvent>);

/**
 * @brief 单帧全体实体状态演化所需的只读外部环境与网格密度视图参数（由 World 计算并传入，零内存所有权）。
 */
struct EntityStepEnv {
    float day_tick     = 1.0f;   ///< 全局昼夜节律标量 tick ∈ [0, 1]（0=午夜，1=正午）
    float world_width  = 4096.f; ///< 世界宽度 W (> 0)
    float world_height = 4096.f; ///< 世界高度 H (> 0)

    /// 可选按槽位覆盖的局部气候宜居度（为空时自动按实体坐标采样 climate_grid，再缺省为 1.0）
    Span<const float> animal_env{};
    Span<const float> plant_env{};
    Span<const float> food_env{};

    /// 由 World 模块基于网格计数经 3×3 可分离平滑后传入的统一二维标量网格只读视图
    ScalarGridView climate_grid{};   ///< 二维气候/环境宜居度网格 env ∈ [0, 1]
    ScalarGridView animal_density{}; ///< 多物种局部同类密度网格（layers = 物种数，按 SpeciesId 分层）
    ScalarGridView plant_density{};  ///< 植物局部密度网格 ρ_p
    ScalarGridView food_density{};   ///< 食物/尸体局部密度网格 ρ_f
    ScalarGridView sdf_grid{};       ///< 静态地形有向距离场 SDF
};

/**
 * @brief 多路径分类生态能量审计账本（支持多线程分片归约 +=）。
 *
 * 守恒恒等式：(current_stock + total_dissipated()) - (initial_stock + total_external_in()) == 0
 */
struct EnergyAuditLedger {
    // 1. 外部能量流入（增加系统总生物能量）
    double photosynthesis_in = 0.0; ///< 植物光合作用吸收固定的总能量
    double external_spawn_in = 0.0; ///< 风媒种子成苗或外部显式投放注入的初始总能量

    // 2. 内部营养级与跨代传递通量（池间/母子内部转移，不改变系统总能量，供生态流分析）
    double plant_eaten_raw    = 0.0; ///< 植物被食草动物啃食扣除的原始总能量
    double food_eaten_raw     = 0.0; ///< 尸体被食肉/食腐动物进食扣除的原始总能量
    double animal_eat_net     = 0.0; ///< 动物进食净吸收进自身 reserve 的总能量
    double plant_spread_child = 0.0; ///< 植物无性分株成功落地子株获得的初始总能量
    double animal_breed_child = 0.0; ///< 动物克隆繁殖成功落地子代获得的初始总能量
    double death_to_corpse    = 0.0; ///< 动物死亡成功转化为尸体实体的初始总能量

    // 3. 分类损失与热耗散通道（离开生物储能池，各项之和等于 total_dissipated()）
    double plant_overflow_loss  = 0.0; ///< 植物抵达满储上限时的光合溢出损失
    double plant_env_limit_loss = 0.0; ///< 植物物理/环境限制损失（地理障碍与根茎重叠受迫扣能 + 越界/池满未落池子株能量）
    double plant_thermal_loss   = 0.0; ///< 植物生理热耗散损失（昼夜维持呼吸消耗 + 无性分株传递损耗 + 残株枯萎清零能量）
    double corpse_decay_loss    = 0.0; ///< 尸体自然微生物分解及寿命到期风化耗散
    double eat_digest_loss      = 0.0; ///< 动物进食传递热损耗 (1 - η_eat) 及满储饱和溢出
    double animal_basal_loss    = 0.0; ///< 动物基础生存代谢耗能（含同类拥挤加成）
    double animal_move_loss     = 0.0; ///< 动物运动驱动耗能
    double animal_heal_loss     = 0.0; ///< 动物生命值自愈修复耗能
    double animal_breed_loss    = 0.0; ///< 动物繁殖传递损耗 (1 - η_breed) 及池满未落池耗散
    double death_corpse_loss    = 0.0; ///< 动物死亡转尸损耗 (1 - η_corpse) 及微残值/池满耗散

    constexpr double total_external_in() const noexcept {
        return photosynthesis_in + external_spawn_in;
    }

    constexpr double plant_total_loss() const noexcept {
        return plant_overflow_loss + plant_env_limit_loss + plant_thermal_loss;
    }

    constexpr double animal_thermal_loss() const noexcept {
        return eat_digest_loss + animal_basal_loss + animal_move_loss +
               animal_heal_loss + animal_breed_loss + death_corpse_loss;
    }

    constexpr double total_dissipated() const noexcept {
        return plant_total_loss() + corpse_decay_loss + animal_thermal_loss();
    }

    constexpr double conservation_residual(double initial_stock, double current_stock) const noexcept {
        return (current_stock + total_dissipated()) - (initial_stock + total_external_in());
    }

    constexpr EnergyAuditLedger& operator+=(const EnergyAuditLedger& rhs) noexcept {
        photosynthesis_in += rhs.photosynthesis_in;
        external_spawn_in += rhs.external_spawn_in;

        plant_eaten_raw += rhs.plant_eaten_raw;
        food_eaten_raw += rhs.food_eaten_raw;
        animal_eat_net += rhs.animal_eat_net;
        plant_spread_child += rhs.plant_spread_child;
        animal_breed_child += rhs.animal_breed_child;
        death_to_corpse += rhs.death_to_corpse;

        plant_overflow_loss += rhs.plant_overflow_loss;
        plant_env_limit_loss += rhs.plant_env_limit_loss;
        plant_thermal_loss += rhs.plant_thermal_loss;
        corpse_decay_loss += rhs.corpse_decay_loss;
        eat_digest_loss += rhs.eat_digest_loss;
        animal_basal_loss += rhs.animal_basal_loss;
        animal_move_loss += rhs.animal_move_loss;
        animal_heal_loss += rhs.animal_heal_loss;
        animal_breed_loss += rhs.animal_breed_loss;
        death_corpse_loss += rhs.death_corpse_loss;
        return *this;
    }
};

/**
 * @brief 动物智能体子模块诊断与扩展统计信息（含训练计数及子模块返回的 A2C 调试与权重规约指标）。
 */
struct AgentDiagnostics {
    SlotStatus status            = SlotStatus::Dead;
    std::uint64_t value_updates  = 0;
    std::uint64_t policy_updates = 0;
    std::uint32_t policy_age     = 0;
    Vec2f raw_action             = {};

    bool has_extended_metrics = false;
    float value_estimate      = 0.f;
    float last_advantage      = 0.f;
    float action_log_prob     = 0.f;
    float policy_entropy      = 0.f;
    float weight_l2_norm      = 0.f;
    float weight_abs_max      = 0.f;
    float last_grad_norm      = 0.f;
};

/**
 * @brief 面向 UI 点选检视与外部监控的统一实体统计结构体（覆盖 Animal、Plant、Food 全部实体类型）。
 */
struct EntityStats {
    EntityKind kind        = EntityKind::Obstacle;
    EntityHandle handle    = {};
    bool alive             = false;
    Vec2f pos              = {};
    float radius           = 0.f; ///< 观测/接触外半径（植物为动态疏冠半径 r_p）
    float collision_radius = 0.f; ///< 动力学刚体碰撞半径（植物为真实树干半径 r_{p,min}）
    float reserve          = 0.f;

    SpeciesId species      = kSpeciesPrey;
    Vec2f vel              = {};
    Vec2f next_vel         = {};
    float drive_effort_sq  = 0.f;
    float health           = 0.f;
    float stamina          = 0.f;
    float breed            = 0.f;
    std::uint32_t age      = 0;
    float pending_reward   = 0.f;
    AgentDiagnostics agent = {};

    float plant_density      = 0.f;
    float plant_spread_accum = 0.f;

    SpeciesId origin_species = kSpeciesPrey;
    float decay_rate         = 0.f;
    std::uint32_t ticks_left = 0;
};

} // namespace agent
} // namespace ecosim
