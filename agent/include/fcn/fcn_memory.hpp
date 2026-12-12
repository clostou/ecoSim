/**
 * @file fcn_memory.hpp
 * @brief 前馈网络智能体（ecoSim::fcn）的列主序权重、单步激活缓存与块通信记录定义。
 */

#pragma once

#include "fcn_config.hpp"
#include <cstddef>
#include <cstdint>
#include <type_traits>

namespace agent_fcn {

enum class FcnStatus : std::uint32_t {
    NEW    = 0,
    ACTIVE = 1,
    DEAD   = 2
};

enum FcnCommand : std::uint32_t {
    none       = 0,
    initialize = 1,
    discard    = 2
};

#ifdef _MSC_VER
#pragma warning(push)
#pragma warning(disable : 4324) // alignas(32) 有意尾部对齐填充以适配 AVX2 / CUDA 向量化访存
#endif

/**
 * @brief Actor 权重集合（列主序：W[col * rows + row]，同一结构复用于权重、动量与梯度累加）。
 */
template <class C>
struct alignas(32) FcnActorWeights {
    float Wa1[C::POOL_DIM * C::OBS_DIM];        ///< L1 实体编码权重 [POOL_DIM, OBS_DIM]
    float ba1[C::POOL_DIM];
    float Wa2[C::HIDDEN_DIM * C::TRUNK_IN_DIM]; ///< L2 融合层权重 [HIDDEN_DIM, 2*POOL_DIM + INNER_DIM]
    float ba2[C::HIDDEN_DIM];
    float Wa3[C::HIDDEN_DIM * C::HIDDEN_DIM];   ///< L3 隐层权重 [HIDDEN_DIM, HIDDEN_DIM]
    float ba3[C::HIDDEN_DIM];
    float Wa4[C::ACT_DIM * C::HIDDEN_DIM];      ///< L4 动作头权重 [ACT_DIM, HIDDEN_DIM] -> tanh
    float ba4[C::ACT_DIM];
};

/**
 * @brief Critic 权重集合（列主序，供在线单步 TD(0) A2C 估计状态价值 V(s)）。
 */
template <class C>
struct alignas(32) FcnCriticWeights {
    float Wc1[C::CRITIC_DIM * C::OBS_DIM];      ///< L1 实体编码权重 [CRITIC_DIM, OBS_DIM]
    float bc1[C::CRITIC_DIM];
    float Wc2[C::CRITIC_DIM * C::CRITIC_L2_IN]; ///< L2 融合层权重 [CRITIC_DIM, CRITIC_DIM + INNER_DIM]
    float bc2[C::CRITIC_DIM];
    float Wc3[C::CRITIC_DIM];                   ///< L3 标量价值输出权重 [1, CRITIC_DIM]
    float bc3[1];
};

/**
 * @brief 在线单步 TD(0) A2C 所需的上一时刻前向激活快照。
 */
template <class C>
struct alignas(32) FcnStepCache {
    float observe[C::OBS_N * C::OBS_DIM];
    float entity_a1[C::OBS_N * C::POOL_DIM];    ///< Actor L1 每槽 tanh 激活（仅有效槽写入）
    std::uint8_t valid_mask[C::OBS_N];          ///< 槽位有效标志
    std::uint32_t valid_count = 0;
    std::uint32_t a1_argmax[C::POOL_DIM];       ///< Actor MaxPool 胜出槽下标（全空为 OBS_N）
    float trunk_in[C::TRUNK_IN_DIM];            ///< [max_pool || mean_pool || inner]
    float h2[C::HIDDEN_DIM];
    float h3[C::HIDDEN_DIM];
    float mu[C::ACT_DIM];                       ///< Actor 输出均值 ∈ [-1, 1]
    float score[C::ACT_DIM];                    ///< 策略对数似然对 mu 的导数因子 (act - mu) / sigma^2

    std::uint32_t c1_argmax[C::CRITIC_DIM];     ///< Critic MaxPool 胜出槽下标
    float c1[C::CRITIC_DIM];
    float c2_in[C::CRITIC_L2_IN];
    float c2[C::CRITIC_DIM];
    float value      = 0.f;                     ///< 上一步状态价值估计 V(s_{t-1})
    bool has_prev    = false;                   ///< 是否已缓存可参与 TD(0) 学习的前序步
};

#ifdef _MSC_VER
#pragma warning(pop)
#endif

template <class C>
struct FcnCtrl {
    float reward;
    std::uint32_t command;
    std::int32_t net_index;
    std::uint64_t seed;
};

template <class C>
struct FcnInput {
    float observe[C::OBS_DIM * C::OBS_N];
    float inner[C::INNER_DIM];
};

template <class C>
struct FcnOutput {
    float act[C::ACT_DIM];
};

static_assert(sizeof(FcnInput<DefaultFcnConfig>) == 544 && alignof(FcnInput<DefaultFcnConfig>) == 4);
static_assert(sizeof(FcnCtrl<DefaultFcnConfig>) == 24 && alignof(FcnCtrl<DefaultFcnConfig>) == 8);
static_assert(sizeof(FcnOutput<DefaultFcnConfig>) == 8 && alignof(FcnOutput<DefaultFcnConfig>) == 4);
static_assert(std::is_standard_layout_v<FcnInput<DefaultFcnConfig>> &&
              std::is_trivial_v<FcnInput<DefaultFcnConfig>>);
static_assert(std::is_standard_layout_v<FcnCtrl<DefaultFcnConfig>> &&
              std::is_trivial_v<FcnCtrl<DefaultFcnConfig>>);
static_assert(std::is_standard_layout_v<FcnOutput<DefaultFcnConfig>> &&
              std::is_trivial_v<FcnOutput<DefaultFcnConfig>>);

struct FcnStats {
    std::uint64_t critic_updates = 0;
    std::uint64_t actor_updates  = 0;
    std::uint32_t age            = 0;
    FcnStatus status             = FcnStatus::DEAD;

    float raw_act[2]{0.f, 0.f};
    float value_estimate  = 0.f;
    float last_advantage  = 0.f;
    float action_log_prob = 0.f;
    float policy_entropy  = 0.f;
    float weight_l2_norm  = 0.f;
    float weight_abs_max  = 0.f;
    float last_grad_norm  = 0.f;
};

} // namespace agent_fcn
