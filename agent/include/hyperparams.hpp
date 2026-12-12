/**
 * @file hyperparams.hpp
 * @brief 模块化超参数集合、安全区间校验与物种预设表。
 */

#pragma once

#include "agent_types.hpp"
#include <cstdint>
#include <string>
#include <vector>

namespace ecosim {
namespace agent {

/**
 * @brief 外部感知与自我中心语义编码超参数。
 */
struct SensorParams {
    float vision_radius       = 96.0f;   ///< 感知半径 R (> 0)
    float radial_k            = 4.0f;    ///< 径向非线性压缩系数 k (>= 0)
    float eps                 = 1.0e-6f; ///< 防零除极小正数 (> 0)
    float obstacle_ref_radius = 6.0f;    ///< 非食用物理体积（如植物树干）归一化参考半径 r_ref (> 0)
    float food_ref_energy     = 100.0f;  ///< 食物能量归一化参考值 E_ref (> 0)
    float prey_hurt_bonus     = 0.5f;    ///< 捕食者评估残血猎物加成系数 ∈ [0, 1]

    bool perceive_obstacles     = true;  ///< 是否感知静态地理障碍 (type = 000, flag = 1.0)
    bool perceive_plants        = true;  ///< 是否感知植物（猎物与捕食者均开启，共同参与 Top-16 排序）
    bool perceive_corpses       = false; ///< 是否感知尸体
    bool perceive_allies        = true;  ///< 是否感知同类个体 (type = 110)
    bool perceive_other_species = true;  ///< 是否感知异种动物 (type = 100)
    bool other_species_is_prey  = false; ///< true：异种视作猎物计算狩猎价值；false：视作捕食者计算威胁度

    void validate() const;
};

/**
 * @brief 动作执行与一阶惯性运动学超参数。
 */
struct KinematicsParams {
    float v_max        = 4.0f;  ///< 物种最大物理速率 (> 0)
    float alpha        = 0.35f; ///< 一阶指数惯性滤波系数 α ∈ (0, 1]
    float cruise_ratio = 0.4f;  ///< 零体力消耗巡航速率比 v_cruise / v_max ∈ (0, 1]

    constexpr float v_cruise() const noexcept { return cruise_ratio * v_max; }
    void validate() const;
};

/**
 * @brief 以唯一能量标尺 reserve 为核心的动物生理动力学与中观拥挤阻尼超参数。
 */
struct MetabolismParams {
    float e_max                  = 100.0f; ///< 满储备能量上限 E_max (> 0)
    float stamina_drain          = 0.04f;  ///< 超巡航速度时体力平方消耗系数 (>= 0)
    float stamina_recover        = 0.015f; ///< 巡航或驻足时每步体力恢复量 (>= 0)

    float basal_cost             = 0.05f;  ///< 每步基础代谢耗能 (>= 0)
    float move_cost              = 0.15f;  ///< 满速平方运动耗能系数 (>= 0)
    float env_harshness_gain     = 0.5f;   ///< 环境恶劣度调制增益 (>= 0)

    /// 中观阻尼：局部同类密度过高时上调基础代谢与繁育能量门槛（抑制 Lotka-Volterra 震荡）
    float crowd_ref_density      = 6.0f;   ///< 同类舒适群居密度阈值 ρ_{kin,ref} (> 0)
    float crowd_metabolic_gain   = 0.25f;  ///< 过密基础代谢上调增益 κ_{crowd,met} (>= 0)
    float crowd_breed_shift      = 0.15f;  ///< 过密繁育能量门槛上调幅度 κ_{crowd,breed} (>= 0)

    float eat_transfer_eta       = 0.5f;   ///< 进食营养级能量传递系数 η_eat ∈ (0, 1)
    float heal_reserve_threshold = 0.3f;   ///< 触发自愈的归一化能量门槛 ∈ [0, 1]
    float heal_rate              = 0.01f;  ///< 每步最大生命恢复量 Δhealth (>= 0)
    float heal_energy_kappa      = 20.0f;  ///< 恢复单位 health 消耗的 reserve 能量 κ_heal (> 0)
    float starve_damage          = 0.02f;  ///< reserve == 0 时每步饥饿掉血量 (>= 0)

    float breed_reserve_threshold = 0.6f;  ///< 触发繁育累积的基础归一化能量门槛 ∈ [0, 1]
    float breed_min_health        = 0.7f;  ///< 触发繁育累积的最低生命值门槛 ∈ [0, 1]
    float breed_rate              = 0.01f; ///< 达标时每步繁育值线性增量 (>= 0)
    float breed_split_beta        = 0.5f;  ///< 克隆时从母体扣除的能量比例 β_split ∈ (0, 1)
    float breed_transfer_eta      = 0.5f;  ///< 母体扣除能量转化为子代初始 reserve 的比例 η_breed ∈ (0, 1)

    float corpse_transfer_eta     = 0.5f;  ///< 死亡瞬间剩余 reserve 转化为尸体能量的比例 η_corpse ∈ [0, 1)
    std::uint32_t age_max         = 4096;  ///< 自然寿命上限（步数，> 0）

    void validate() const;
};

/**
 * @brief 动物食谱权限与接触交互（进食与攻击）超参数。
 */
struct InteractionParams {
    bool can_eat_plants       = true;  ///< 是否可啃食植物（猎物 true，捕食者 false）
    bool can_eat_corpses      = false; ///< 是否可进食尸体（捕食者 true，猎物 false）
    float eat_bite_cap        = 4.0f;  ///< 单步单次接触最大可啃食的原始食物能量 (> 0)
    float attack_damage       = 0.0f;  ///< 单次有效攻击造成的基础生命值伤害 (>= 0)
    float attack_stamina_cost = 0.05f; ///< 发动一次有效攻击消耗的自身体力 (>= 0)
    float attack_min_stamina  = 0.10f; ///< 允许发动攻击的最低体力门槛 ∈ [0, 1]

    void validate() const;
};

/**
 * @brief 强化学习标量奖励塑形权重。
 */
struct RewardParams {
    float alive_bonus                  = 0.01f;
    float death_penalty                = 1.0f;
    float eat_energy_scale             = 0.05f;
    float metabolic_cost_scale         = 0.01f;
    float damage_dealt_scale           = 0.2f;
    float damage_taken_scale           = 0.3f;
    float kill_bonus                   = 0.5f;
    float breed_bonus                  = 1.0f;
    float wall_collision_penalty_scale = 0.02f;

    void validate() const;
};

/**
 * @brief 植物昼夜呼吸、光合启动阈值、双半径几何、逻辑斯蒂限密分株与风媒传播超参数。
 */
struct PlantParams {
    float e_max                     = 50.0f;   ///< 单株最大能量储备上限 (> 0)
    float growth_energy_rate        = 0.22f;   ///< 正午满宜居度下每步最大光合固碳速率 (>= 0)
    float light_threshold           = 0.10f;   ///< 光合作用开始生产的昼夜光照阈值 θ_light ∈ [0, 1)
    float growth_saturation         = 0.40f;   ///< 接近满储时的自遮蔽饱和系数 ∈ [0, 1)

    float respire_basal_rate        = 0.01f;   ///< 全天候（含黑夜）每步基础维持呼吸耗能 (>= 0)
    float respire_mass_rate         = 0.02f;   ///< 全天候随归一化生物量递增的维持呼吸耗能 (>= 0)

    float min_radius                = 2.0f;    ///< 真实物理碰撞半径 r_{p,min}（树干/根茎体积，> 0）
    float max_radius                = 6.5f;    ///< 成熟灌木最大疏冠观测半径 r_{p,max} (>= min_radius)
    float canopy_exponent           = 0.65f;   ///< 冠层密度异速生长幂指数 (> 0)
    float canopy_relax_rate         = 0.15f;   ///< 冠层密度一阶松弛滤波系数 ∈ (0, 1]
    float occlude_density_threshold = 0.55f;   ///< 茂密冠层参考密度阈值 ∈ (0, 1]

    float obstacle_wither_rate      = 0.25f;   ///< 接触地理障碍时每步受迫受损扣能量 (>= 0)
    float obstacle_spread_decay     = 0.02f;   ///< 接触地理障碍时分株进度回退率 (>= 0)

    float max_local_density         = 8.0f;    ///< 逻辑斯蒂扩张承载密度上限 ρ_{p,max} (> 0)
    float spread_threshold          = 0.75f;   ///< 触发无性扩张累积的归一化储备门槛 ∈ [0, 1]
    float spread_rate               = 0.01f;   ///< 满宜居度零拥挤下每步无性扩张进度增量 (>= 0)
    float spread_split_beta         = 0.40f;   ///< 分株时从母株扣除的储备比例 ∈ (0, 1)
    float spread_transfer_eta       = 0.50f;   ///< 母株分株能量传递至子株的效率 ∈ (0, 1)
    float spread_dist_min           = 6.0f;    ///< 子株相对母株环形播撒最小距离 (>= 0)
    float spread_dist_max           = 18.0f;   ///< 子株相对母株环形播撒最大距离 (>= spread_dist_min)

    float wind_seed_rate            = 0.02f;   ///< 全图每步风媒种子播撒期望试验次数 (>= 0)
    float wind_min_env              = 0.25f;   ///< 风媒种子萌发的最低环境宜居度 ∈ [0, 1]
    float wind_seed_energy          = 2.0f;    ///< 风媒幼苗初始能量储备 (> 0)
    float wither_eps                = 1.0e-5f; ///< 残余微量能量清零回收阈值 (> 0)

    void validate() const;
};

/**
 * @brief 食物/尸体混合自然腐败、气候与聚集调制及动态坍缩超参数。
 */
struct CorpseParams {
    float decay_energy_rate = 0.10f;   ///< 每步基础线性腐败能量 (>= 0)
    float decay_prop_rate   = 0.004f;  ///< 每步比例腐败系数 ∈ [0, 1)
    float env_decay_gain    = 0.50f;   ///< 气候宜居度对尸体腐败的加速增益 (>= 0)
    float crowd_ref_density = 4.0f;    ///< 尸体局部聚集参考密度 ρ_{f,ref} (> 0)
    float crowd_decay_gain  = 0.30f;   ///< 尸体过密时微生物富集加速分解增益 (>= 0)
    std::uint32_t max_ticks = 600;     ///< 最大存续步数（0 表示不限步数）
    float min_radius        = 1.5f;    ///< 残骸最小坍缩半径 (> 0)
    float max_radius        = 4.5f;    ///< 饱满尸体最大半径 (>= min_radius)
    float ref_energy        = 50.0f;   ///< 半径坍缩参考能量基准 (> 0)
    float expire_eps        = 1.0e-5f; ///< 残余微量能量清零回收阈值 (> 0)

    void validate() const;
};

/**
 * @brief 单个动物物种的完整参数档案。
 */
struct SpeciesProfile {
    SpeciesId id      = kSpeciesPrey;
    std::string name  = "Prey";
    float body_radius = 4.0f;
    SensorParams sensor{};
    KinematicsParams kinematics{};
    MetabolismParams metabolism{};
    InteractionParams interaction{};
    RewardParams reward{};

    void validate() const;

    static SpeciesProfile make_default_prey(SpeciesId id = kSpeciesPrey);
    static SpeciesProfile make_default_predator(SpeciesId id = kSpeciesPredator);
};

/**
 * @brief 按 SpeciesId O(1) 寻址的物种档案目录。
 */
class SpeciesCatalog {
public:
    SpeciesCatalog() = default;

    static SpeciesCatalog make_default();

    void upsert(SpeciesProfile profile);
    const SpeciesProfile& at(SpeciesId id) const;
    const SpeciesProfile& operator[](SpeciesId id) const noexcept { return profiles_[id]; }

    std::size_t size() const noexcept { return profiles_.size(); }
    bool contains(SpeciesId id) const noexcept {
        return id < present_.size() && present_[id] != 0;
    }

private:
    std::vector<SpeciesProfile> profiles_{};
    std::vector<std::uint8_t> present_{};
};

} // namespace agent
} // namespace ecosim
