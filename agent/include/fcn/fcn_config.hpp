/**
 * @file fcn_config.hpp
 * @brief 简单前馈网络智能体（ecoSim::fcn）的编译期维度配置、优化器、采样与突变参数。
 *
 * 采用列主序权重布局与掩码双池化（Masked Max + Mean Pool），作为独立子项目构建。
 */

#pragma once

#include <cstddef>
#include <cstdint>

namespace agent_fcn {

/**
 * @brief 单个前馈 Actor-Critic 网络的编译期超参集合。
 *
 * @tparam M_          最大观测实体槽数（默认 16）
 * @tparam D_obs_      每实体观测特征维度（默认 8，最后一维为掩码/定量 flag）
 * @tparam D_inn_      内部状态维度（默认 8）
 * @tparam d_o_        连续动作输出维度（默认 2，tanh 输出 [-1, 1]）
 * @tparam d_pool_     Actor 观测实体编码通道数（默认 16，经 Max+Mean 池化后翻倍为 32）
 * @tparam d_h_        Actor 全连接隐层宽度（默认 24）
 * @tparam d_c_        Critic 观测池化及全连接隐层宽度（默认 16）
 * @tparam actor_lag_  每多少次 Critic 更新执行一次 Actor 更新（默认 1，即每步同步单步 A2C）
 * @tparam chunk_size_ 单个逻辑块（单条 IO 通道）容纳的网络槽数（默认 2048）
 * @tparam io_buffers_ IO 通道数量（默认 2）
 */
template <int M_ = 16,
          int D_obs_ = 8,
          int D_inn_ = 8,
          int d_o_ = 2,
          int d_pool_ = 16,
          int d_h_ = 24,
          int d_c_ = 16,
          int actor_lag_ = 1,
          int chunk_size_ = 2048,
          int io_buffers_ = 2>
struct FcnConfig {
    static_assert(M_ > 0 && D_obs_ > 0 && D_inn_ > 0 && d_o_ > 0, "Invalid FcnConfig IO dimensions");
    static_assert(d_pool_ > 0 && d_h_ > 0 && d_c_ > 0, "Invalid FcnConfig hidden dimensions");
    static_assert(actor_lag_ > 0 && chunk_size_ > 0 && io_buffers_ > 0, "Invalid FcnConfig schedule");

    static constexpr int OBS_N         = M_;
    static constexpr int OBS_DIM       = D_obs_;
    static constexpr int INNER_DIM     = D_inn_;
    static constexpr int ACT_DIM       = d_o_;
    static constexpr int POOL_DIM      = d_pool_;
    static constexpr int TRUNK_IN_DIM  = 2 * d_pool_ + D_inn_; ///< [max_pool || mean_pool || inner]
    static constexpr int HIDDEN_DIM    = d_h_;
    static constexpr int CRITIC_DIM    = d_c_;
    static constexpr int CRITIC_L2_IN  = d_c_ + D_inn_;
    static constexpr int ACTOR_LAG     = actor_lag_;
    static constexpr int CHUNK_SIZE    = chunk_size_;
    static constexpr int IO_BUFFERS    = io_buffers_;

    static constexpr long long ACTOR_PARAMS =
        1LL * d_pool_ * (D_obs_ + 1LL) +
        1LL * d_h_ * (TRUNK_IN_DIM + 1LL) +
        1LL * d_h_ * (d_h_ + 1LL) +
        1LL * d_o_ * (d_h_ + 1LL);

    static constexpr long long CRITIC_PARAMS =
        1LL * d_c_ * (D_obs_ + 1LL) +
        1LL * d_c_ * (CRITIC_L2_IN + 1LL) +
        1LL * (d_c_ + 1LL);

    static constexpr long long NET_SIZE = ACTOR_PARAMS + CRITIC_PARAMS;
};

using DefaultFcnConfig = FcnConfig<>;

struct SamplingParams {
    std::uint64_t seed = 42;
    float sigma0       = 0.20f; ///< 初始探索标准差 (> 0)
    float sigma_min    = 0.02f; ///< 最小探索标准差 (> 0)
    float decay        = 0.9995f; ///< 按年龄衰减系数 ∈ (0, 1]
};

struct OptimizerParams {
    float lr           = 1.0e-3f; ///< 学习率 (>= 0)
    float beta         = 0.9f;    ///< 动量系数 ∈ [0, 1)
    float weight_decay = 0.0f;    ///< L2 权重衰减 (>= 0)
    float clip_norm    = 1.0f;    ///< 全局梯度 L2 范数裁剪阈值（<= 0 关闭裁剪）
};

struct MutationParams {
    float probability = 0.05f; ///< 子代继承时每个标量权重的变异概率 ∈ [0, 1]
    float stddev      = 0.03f; ///< 高斯变异噪声标准差 (>= 0)
};

} // namespace agent_fcn
