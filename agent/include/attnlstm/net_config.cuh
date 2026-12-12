/**
 * @file net_config.cuh
 * @brief 定义 AttnLSTM v3 的编译期超参集合、派生维度与乘加次数估算工具。
 * @ingroup agent_gpu_attnlstm
 */

#pragma once

// Native implementation release, encoded as 0xMMmmpp (algorithm.implementation.fix/optimization/config).
// This is independent of the external DLL's ATTNLSTM_ABI_VERSION.
#define ATTNLSTM_IMPLEMENTATION_VERSION 0x000300u

namespace agent_gpu {

/**
 * @defgroup agent_gpu_attnlstm AttnLSTM v3
 * @brief 单个 AttnLSTM 网络的配置、内存布局、设备算子与主机句柄。
 *
 * 六个头文件共享同一套编译期数值：net_config 定义超参，net_memory 定义物理布局，
 * net_ops/net_utils/net_kernel 提供服务端实现，net_host 提供主机端提交接口。
 */

/**
 * @brief 单个 AttnLSTM 网络的编译期超参集合，并据此推导各层维度与参数规模。
 *
 * 所有成员都是编译期常量，类型本身不携带运行时状态，供设备 kernel、物理布局与
 * 主机接口共享同一组数值。
 *
 * @tparam M_            观测实体数，同时决定注意力序列长度与 Critic 池化宽度，须 > 0。
 * @tparam D_obs_        每个实体的观测维度，须 > 0。
 * @tparam D_inn         inner 向量维度，actor 与 critic 共用，须 > 0。
 * @tparam d_o_          动作维度，须 > 0。
 * @tparam d_e_          注意力嵌入维度，同时决定 softmax 的缩放因子，须 > 0。
 * @tparam h_kv_         KV 头数，须 > 0。
 * @tparam h_q_          Q 头数，须 > 0 且能被 @p h_kv_ 整除。
 * @tparam d_h_          LSTM 隐状态维度，须不小于 @p d_h1_ 与 @p d_h2_。
 * @tparam d_h1_         query 切片长度，取隐状态前段，须落在 (0, d_h_]。
 * @tparam d_h2_         输出切片长度，取隐状态后段，须落在 (0, d_h_]；与 @p d_h1_ 可重叠。
 * @tparam d_c_          Critic 隐层维度，须 > 0。
 * @tparam block_size_   每 block 线程数，须为 32 的整数倍且不超过 1024。
 * @tparam slot_length_  每 block 处理的网络槽数，也是长期数组的分块长度，须 > 0。
 * @tparam a2c_steps_    BPTT 与 GAE 的时间窗口长度（步），须 > 0。
 * @tparam actor_lag_    Actor 更新滞后周期，须 > 0；每 @p actor_lag_ 次 critic 更新才更新一次 actor。
 * @tparam io_buffers_   主机与设备之间的 IO lane 数（流水线深度），须 > 0。
 * @tparam slot_per_buf_ 每个 IO 缓冲容纳的网络槽位数，须 > 0。
 *
 * @par Thread Safety
 * 纯编译期类型，无共享可变状态；任意线程可并发读取其常量。
 *
 * @see AttnLstmHandle, SharedLayout, flops
 */
template<int M_ = 16, int D_obs_ = 8, int D_inn = 8, int d_o_ = 2,
         int d_e_ = 8, int h_kv_ = 2, int h_q_ = 4, int d_h_ = 16,
         int d_h1_ = 12, int d_h2_ = 8, int d_c_ = 16, int block_size_ = 128,
         int slot_length_ = 32, int a2c_steps_ = 10, int actor_lag_ = 2, int io_buffers_ = 2,
         int slot_per_buf_ = 256>
struct AttnLstmConfig {
    // 下面各条是调用方必须满足的前置约束，在编译期而非运行期拒绝非法组合。
    static_assert(M_ > 0 && D_obs_ > 0 && D_inn > 0 && d_o_ > 0 && d_e_ > 0 && d_c_ > 0);
    // 一个 KV 头固定服务多个 Q 头，故 Q 头数必须是 KV 头数的整数倍。
    static_assert(h_kv_ > 0 && h_q_ > 0 && h_q_ % h_kv_ == 0, "invalid GQA groups");
    // 两段切片分别取自隐状态的前段与后段，越界无法寻址。
    static_assert(d_h1_ > 0 && d_h1_ <= d_h_ && d_h2_ > 0 && d_h2_ <= d_h_, "invalid hidden slice");
    // block 以整 warp 为单位分工，且不能超过硬件线程上限。
    static_assert(block_size_ > 0 && block_size_ <= 1024 && block_size_ % 32 == 0, "invalid CUDA block");
    // 调度参数参与除法、取模与缓冲计数，非正数会破坏索引定义。
    static_assert(slot_length_ > 0 && a2c_steps_ > 0 && actor_lag_ > 0
                  && io_buffers_ > 0 && slot_per_buf_ > 0, "invalid schedule");

    // --- 派生维度 -----------------------------------------------------------
    static constexpr int OBS_N=M_,                       ///< 观测实体数，即注意力序列长度。
        OBS_DIM=D_obs_,                                   ///< 单个实体的观测维度。
        INNER_DIM=D_inn,                                  ///< inner 向量维度。
        ACT_DIM=d_o_;                                     ///< 动作维度。
    static constexpr int ATTN_EMBED_DIM=d_e_,              ///< 注意力嵌入维度。
        ATTN_KV_HEADS=h_kv_,                              ///< KV 头数。
        ATTN_Q_HEADS=h_q_,                                ///< Q 头数。
        ATTN_QUERY_N=h_q_/h_kv_;                          ///< 每个 KV 头服务的 Q 头数，恒 >= 1。
    static constexpr int LSTM_HIDDEN_DIM=d_h_,             ///< LSTM 隐状态维度。
        LSTM_QUERY_DIM=d_h1_,                             ///< 注意力 query 切片长度，取自隐状态前段。
        LSTM_OUTPUT_DIM=d_h2_;                            ///< 输出层输入切片长度，取自隐状态后段。
    static constexpr int LSTM_INPUT_DIM=d_h_ + D_inn + h_q_*d_e_, ///< LSTM 输入维：h_prev、inner 与注意力输出之和。
        CRITIC_HIDDEN_DIM=d_c_;                           ///< Critic 各隐层维度。
    static constexpr int BLOCK_DIM=block_size_,            ///< 每 block 线程数，也是 kernel 的 block 维。
        WARPS=block_size_/32,                             ///< 每 block 的 warp 数，决定并行任务数。
        SLOT_LENGTH=slot_length_,                         ///< 每 block 负责的网络槽数。
        SLOT_PER_BUF=slot_per_buf_;                       ///< 每个 IO 缓冲的槽数，决定单次提交的网络数上限。
    static constexpr int A2C_STEPS=a2c_steps_,             ///< 时间窗口长度（步），同时是环形缓存的行数。
        ACTOR_LAG=actor_lag_,                             ///< Actor 更新滞后周期（以 critic 更新次数计）。
        IO_BUFFERS=io_buffers_;                           ///< IO lane 数，即同时在途的提交数上限。
    static constexpr int SMEM_ALIGN_BYTES=128,             ///< 共享内存区间的对齐字节数。
        NETWORK_SMEM_BUDGET=32*1024;                      ///< 网络 kernel 的共享内存预算，单位字节。

    // --- 可训练标量数（含偏置，不含动量、填充与时间轴）----------------------
    static constexpr long long ACTOR_PARAMS = 2LL*h_kv_*d_e_*D_obs_ + 1LL*h_q_*d_e_*(d_h1_+1LL)
        + 3LL*d_h_*(LSTM_INPUT_DIM+1LL) + 1LL*d_o_*(d_h2_+1LL); ///< Actor 的标量参数个数，权重与偏置均计入。
    static constexpr long long CRITIC_PARAMS = 1LL*d_c_*(D_obs_+1LL)
        + 1LL*d_c_*(d_c_+D_inn+1LL) + 1LL*d_c_*(d_c_+1LL) + d_c_+1LL; ///< Critic 的标量参数个数，权重与偏置均计入。
    static constexpr long long NET_SIZE = ACTOR_PARAMS + CRITIC_PARAMS; ///< 单网络标量参数总数，也是基因编号的基数。
};

/// 默认超参组合；尺寸基线与主机接口的默认类型均以该特化为准。
using DefaultConfig = AttnLstmConfig<>;

/**
 * @namespace agent_gpu::flops
 * @brief 估订单网络各段的乘加次数，用于性能核算与回归基线。
 * @ingroup agent_gpu_attnlstm
 *
 * 计数口径：内积、外积与矩阵乘各计一次 MAC；逐元素运算、采样、GAE 与参数更新不计。
 * 计数对象是逻辑元素，不含物理填充与对齐。
 *
 * @par Thread Safety
 * 全部为 constexpr 函数，无共享状态。
 */
namespace flops {
/**
 * @brief 估算注意力前向的乘加次数。
 * @tparam C AttnLstmConfig 特化，提供全部维度。
 * @return MAC 次数，含 K/V 投影、Q 投影、打分与加权求和。
 */
template<class C> constexpr long long attn_forward_macs() {
    return 2LL*C::ATTN_KV_HEADS*C::ATTN_EMBED_DIM*C::OBS_DIM*C::OBS_N
        + 1LL*C::ATTN_Q_HEADS*C::ATTN_EMBED_DIM*(C::LSTM_QUERY_DIM + 2LL*C::OBS_N);
}
/**
 * @brief 估算注意力反向的乘加次数。
 *
 * 口径与实现一致：K/V 投影只累积权重梯度，不向观测回传，故不计观测侧的输入梯度。
 * @tparam C AttnLstmConfig 特化。
 * @return MAC 次数，含 dWkv、SDPA 的四条梯度路径与 softmax 内积。
 */
template<class C> constexpr long long attn_backward_macs() {
    return 2LL*C::ATTN_KV_HEADS*C::ATTN_EMBED_DIM*C::OBS_DIM*C::OBS_N
        + 1LL*C::ATTN_Q_HEADS*C::OBS_N*(4LL*C::ATTN_EMBED_DIM+1)
        + 2LL*C::ATTN_Q_HEADS*C::ATTN_EMBED_DIM*C::LSTM_QUERY_DIM;
}

/**
 * @brief 估算 LSTM 三门前向的乘加次数。
 * @tparam C AttnLstmConfig 特化。
 * @return MAC 次数，按三组门权重各乘一次输入计。
 */
template<class C> constexpr long long lstm_forward_macs() { return 3LL*C::LSTM_HIDDEN_DIM*C::LSTM_INPUT_DIM; }

/**
 * @brief 估算输出层前向的乘加次数。
 * @tparam C AttnLstmConfig 特化。
 * @return MAC 次数。
 */
template<class C> constexpr long long output_forward_macs() { return 1LL*C::ACT_DIM*C::LSTM_OUTPUT_DIM; }

/**
 * @brief 估算 LSTM 反向的乘加次数。
 * @tparam C AttnLstmConfig 特化。
 * @return MAC 次数；权重梯度与输入梯度各算一遍，故为前向的两倍。
 */
template<class C> constexpr long long lstm_backward_macs() { return 2*lstm_forward_macs<C>(); }

/**
 * @brief 估算输出层反向的乘加次数。
 * @tparam C AttnLstmConfig 特化。
 * @return MAC 次数；权重梯度与输入梯度各算一遍，故为前向的两倍。
 */
template<class C> constexpr long long output_backward_macs() { return 2*output_forward_macs<C>(); }

/**
 * @brief 估算 Actor 前向的乘加次数合计。
 * @tparam C AttnLstmConfig 特化。
 * @return 注意力、LSTM 与输出层之和，单位 MAC。
 */
template<class C> constexpr long long actor_forward_macs() {
    return attn_forward_macs<C>() + lstm_forward_macs<C>() + output_forward_macs<C>();
}

/**
 * @brief 估算 Actor 反向的乘加次数合计。
 * @tparam C AttnLstmConfig 特化。
 * @return 注意力、LSTM 与输出层之和，单位 MAC。
 */
template<class C> constexpr long long actor_backward_macs() {
    return attn_backward_macs<C>() + lstm_backward_macs<C>() + output_backward_macs<C>();
}

/**
 * @brief 估算 Critic 后三层（L2、L3、L4）合计的乘加次数。
 * @tparam C AttnLstmConfig 特化。
 * @return MAC 次数，只计前向一遍。
 */
template<class C> constexpr long long critic_tail_macs() {
    return 1LL*C::CRITIC_HIDDEN_DIM*(2LL*C::CRITIC_HIDDEN_DIM+C::INNER_DIM+1);
}

/**
 * @brief 估算 Critic 前向的乘加次数。
 * @tparam C AttnLstmConfig 特化。
 * @return MAC 次数，含 L1 与后三层。
 */
template<class C> constexpr long long critic_forward_macs() {
    return 1LL*C::CRITIC_HIDDEN_DIM*C::OBS_DIM*C::OBS_N + critic_tail_macs<C>();
}

/**
 * @brief 估算 Critic 反向的乘加次数。
 *
 * 保守口径：L1 按完整的输入梯度计，后三层权重与输入各算一遍。
 * @tparam C AttnLstmConfig 特化。
 * @return MAC 次数。
 */
template<class C> constexpr long long critic_backward_macs() {
    return 1LL*C::CRITIC_HIDDEN_DIM*C::OBS_DIM*C::OBS_N + 2*critic_tail_macs<C>();
}

/**
 * @brief 估算 Critic 反向在池化稀疏实现下的乘加次数。
 *
 * 与 critic_backward_macs() 的差别只在 L1：按池化 argmax 只处理一个观测列，
 * 因此更接近实际执行开销。
 * @tparam C AttnLstmConfig 特化。
 * @return MAC 次数。
 */
template<class C> constexpr long long critic_sparse_backward_macs() {
    return 1LL*C::CRITIC_HIDDEN_DIM*C::OBS_DIM + 2*critic_tail_macs<C>();
}

/**
 * @brief 估算单网络前向（Actor 与 Critic）的乘加次数。
 * @tparam C AttnLstmConfig 特化。
 * @return MAC 次数。
 */
template<class C> constexpr long long forward_macs() { return actor_forward_macs<C>() + critic_forward_macs<C>(); }

/**
 * @brief 估算单网络反向（Actor 与 Critic）的乘加次数。
 * @tparam C AttnLstmConfig 特化。
 * @return MAC 次数。
 */
template<class C> constexpr long long backward_macs() { return actor_backward_macs<C>() + critic_backward_macs<C>(); }

/**
 * @brief 把单网络前向的乘加次数换算为浮点运算次数。
 * @tparam C AttnLstmConfig 特化。
 * @return FLOPs，按每个 MAC 计两次浮点运算。
 */
template<class C> constexpr long long forward_flops() { return 2*forward_macs<C>(); }

/**
 * @brief 把单网络反向的乘加次数换算为浮点运算次数。
 * @tparam C AttnLstmConfig 特化。
 * @return FLOPs，按每个 MAC 计两次浮点运算。
 */
template<class C> constexpr long long backward_flops() { return 2*backward_macs<C>(); }

/**
 * @brief 估算一个 A2C 周期（若干步前向加一次固定窗口反向）的乘加次数。
 *
 * 口径：@p t 步前向按整网计；反向固定消费 @c C::A2C_STEPS 步，且不含更新前额外的
 * bootstrap 前向。
 *
 * @tparam C AttnLstmConfig 特化。
 * @param[in] t            周期内执行的前向步数，即实际环境步数，须 >= 0。
 * @param[in] update_actor 本周期是否更新 actor；受 @c C::ACTOR_LAG 控制时可为 false。
 * @return MAC 次数。
 */
template<class C> constexpr long long a2c_cycle_macs(long long t, bool update_actor) {
    return t*forward_macs<C>()
        + C::A2C_STEPS*(critic_backward_macs<C>() + (update_actor ? actor_backward_macs<C>() : 0));
}

/**
 * @brief 估算一个 A2C 周期的浮点运算次数。
 * @tparam C AttnLstmConfig 特化。
 * @param[in] t            周期内执行的前向步数，须 >= 0。
 * @param[in] update_actor 本周期是否更新 actor。
 * @return FLOPs，按 a2c_cycle_macs() 的两倍计。
 */
template<class C> constexpr long long a2c_cycle_flops(long long t, bool update_actor) {
    return 2*a2c_cycle_macs<C>(t,update_actor);
}
} // namespace flops

// 默认配置的参数量与乘加基线。改动权重划分或维度推导时这里会编译失败，
// 提醒同步更新基线数值，避免性能回归被静默接受。
static_assert(DefaultConfig::ACTOR_PARAMS == 3426 && DefaultConfig::CRITIC_PARAMS == 833
              && DefaultConfig::NET_SIZE == 4259,
              "DefaultConfig parameter count changed: verify Actor/Critic shapes and update the documented baseline if intentional");
static_assert(flops::actor_forward_macs<DefaultConfig>() == 8208
              && flops::critic_forward_macs<DefaultConfig>() == 2704,
              "DefaultConfig forward MAC count changed: verify projections and the documented baseline");
static_assert(flops::actor_backward_macs<DefaultConfig>() == 12384
              && flops::critic_backward_macs<DefaultConfig>() == 3360,
              "DefaultConfig backward MAC count changed: verify the dense formula-table baseline");
static_assert(flops::critic_sparse_backward_macs<DefaultConfig>() == 1440,
              "DefaultConfig sparse Critic backward MAC count changed: verify the pooling optimization baseline");
} // namespace agent_gpu
