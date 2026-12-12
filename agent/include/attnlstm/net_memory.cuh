/**
 * @file net_memory.cuh
 * @brief 定义 AttnLSTM v3 的权重记录、激活缓存、长期数组、IO 缓冲与共享内存的物理布局。
 * @ingroup agent_gpu_attnlstm
 *
 * 布局在编译期由 @ref agent_gpu::AttnLstmConfig 推导，三类使用者共享同一套定义：
 * 设备 kernel 按 @ref agent_gpu::SharedLayout 切分动态共享内存，主机按
 * @ref agent_gpu::IoLayout 打包通信缓冲，长期数组按 @ref agent_gpu::GlobalLayout 定位。
 *
 * 单位约定：缓冲区大小与偏移一律为字节；容量与索引一律为元素个数（记录数）。
 * 文件末尾的 static_assert 固定了默认配置下的尺寸，布局改动会在编译期暴露。
 */

#pragma once
#include "net_config.cuh"
#include <cstddef>
#include <cstdint>

namespace agent_gpu {

/**
 * @brief Actor 的权重集合。
 *
 * 同一类型既用于权重也用于动量，因此可按字节偏移把整个结构切成参数区间。
 * 全部矩阵列主序，头为最外轴（头内索引为 @c k*M+m）。
 *
 * @tparam C AttnLstmConfig 特化。
 *
 * @invariant 成员顺序与 AttnLstmConfig::ACTOR_PARAMS 的累加顺序一致；参数更新按字节
 * 偏移寻址，顺序变化会使优化器写错参数。
 *
 * @par Thread Safety
 * 位于设备内存。生命周期内只有属主 stream 写权重，其他 stream 仅通过
 * @c warp::util::load_weight 读取，不提供整网一致快照。
 */
template<class C> struct alignas(32) AttnLstmWeights {
    /// K 与 V 的投影权重，2 个 KV 头各一段，先 K 后 V。
    float Wkv[2*C::ATTN_KV_HEADS*C::ATTN_EMBED_DIM*C::OBS_DIM];
    /// Q 投影权重，每个 Q 头一段。
    float Wq[C::ATTN_Q_HEADS*C::ATTN_EMBED_DIM*C::LSTM_QUERY_DIM];
    /// 注意力输出偏置，长度 ATTN_Q_HEADS*ATTN_EMBED_DIM。
    float bcat[C::ATTN_Q_HEADS*C::ATTN_EMBED_DIM];
    /// LSTM 三门权重，每列依次存放输入门、候选单元、输出门三段。
    float Wico[3*C::LSTM_HIDDEN_DIM*C::LSTM_INPUT_DIM];
    float bico[3*C::LSTM_HIDDEN_DIM],      ///< 三门偏置，三段的排列顺序与 Wico 的列一致。
        Wf[C::ACT_DIM*C::LSTM_OUTPUT_DIM],  ///< 输出层权重，ACT_DIM 行、LSTM_OUTPUT_DIM 列。
        bf[C::ACT_DIM];                     ///< 输出层偏置。
};

/**
 * @brief Critic 的权重集合。
 *
 * 同一类型既用于权重也用于动量；四层全连接依次为：L1 池化观测、L2 拼接 inner、
 * L3 隐层、L4 输出标量。
 *
 * @tparam C AttnLstmConfig 特化。
 *
 * @invariant 成员顺序与 AttnLstmConfig::CRITIC_PARAMS 的累加顺序一致。
 *
 * @par Thread Safety
 * 与 AttnLstmWeights 相同：属主 stream 写，其他 stream 仅原子读单个 float。
 */
template<class C> struct alignas(32) AttnFcnWeights {
    float Wc1[C::CRITIC_HIDDEN_DIM*C::OBS_DIM],  ///< L1 权重，CRITIC_HIDDEN_DIM 行、OBS_DIM 列。
        bc1[C::CRITIC_HIDDEN_DIM];              ///< L1 偏置。
    float Wc2[C::CRITIC_HIDDEN_DIM*(C::CRITIC_HIDDEN_DIM+C::INNER_DIM)], ///< L2 权重，输入为 L1 激活与 inner 的拼接。
        bc2[C::CRITIC_HIDDEN_DIM];              ///< L2 偏置。
    float Wc3[C::CRITIC_HIDDEN_DIM*C::CRITIC_HIDDEN_DIM], ///< L3 权重，隐层到隐层。
        bc3[C::CRITIC_HIDDEN_DIM];              ///< L3 偏置。
    float Wc4[C::CRITIC_HIDDEN_DIM],            ///< L4 权重，隐层到单标量。
        bc4[1];                                 ///< L4 偏置。
};

/**
 * @brief LSTM 的递归状态，跨时间步原地推进。
 * @tparam C AttnLstmConfig 特化。
 * @par Thread Safety
 * 每个网络只被其所在 block 访问，不跨 block 共享。
 */
template<class C> struct AttnLstmPersistent {
    float h[C::LSTM_HIDDEN_DIM],  ///< 隐状态 h。
        c[C::LSTM_HIDDEN_DIM];    ///< 单元状态 c。
};

/**
 * @brief Actor 的长期记录，按网络存放在设备端。
 *
 * 由初始化写入、由前向就地推进、由反向读取权重并更新。
 * @tparam C AttnLstmConfig 特化。
 *
 * @par Thread Safety
 * 同一网络同一时刻只由一个 block 处理；跨 block 或跨 stream 访问须由调用方串行化。
 */
template<class C> struct ActorRecord {
    AttnLstmPersistent<C> state;  ///< 递归状态，跨 tick 保留。
    AttnLstmWeights<C> weight,    ///< 当前权重。
        momentum;                 ///< 动量，与 weight 同布局。
};

/**
 * @brief Critic 的长期记录，按网络存放在设备端（无递归状态）。
 * @tparam C AttnLstmConfig 特化。
 * @par Thread Safety
 * 与 ActorRecord 相同。
 */
template<class C> struct CriticRecord {
    AttnFcnWeights<C> weight,  ///< 当前权重。
        momentum;              ///< 动量，与 weight 同布局。
};

/**
 * @brief Actor 单个时间步的全部中间量，保存在时间环上供反向回读。
 *
 * 每个网络每步产生一份，按 @c C::A2C_STEPS 步滚动覆盖。反向只依赖本结构与权重，
 * 不回读其他缓冲。
 *
 * @tparam C AttnLstmConfig 特化。
 *
 * @par Thread Safety
 * 写入与回读都发生在处理同一网络的 block 内，不跨 block 共享。
 */
template<class C> struct alignas(32) AttnLstmCache {
    /// 本步观测，按实体优先排列（偏移 @c m*OBS_DIM+d）。
    float observe[C::OBS_DIM*C::OBS_N];
    float k[C::ATTN_KV_HEADS*C::OBS_N*C::ATTN_EMBED_DIM], ///< 每个 KV 头的 K，每个头一段 OBS_N×ATTN_EMBED_DIM。
        v[C::ATTN_KV_HEADS*C::OBS_N*C::ATTN_EMBED_DIM];  ///< 每个 KV 头的 V，布局与 k 相同。
    float q[C::ATTN_Q_HEADS*C::ATTN_EMBED_DIM],         ///< 每个 Q 头的 query 向量。
        p[C::ATTN_Q_HEADS*C::OBS_N];                     ///< 每个 Q 头的注意力概率，每头一行。
    float x[C::LSTM_INPUT_DIM];                         ///< LSTM 输入，依次为 h_prev、inner、注意力输出。
    float gate_i[C::LSTM_HIDDEN_DIM],                   ///< 输入门，Sigmoid 之后的值。
        c_alt[C::LSTM_HIDDEN_DIM],                       ///< 候选单元，tanh 之后的值。
        gate_o[C::LSTM_HIDDEN_DIM];                      ///< 输出门，Sigmoid 之后的值。
    float c_prev[C::LSTM_HIDDEN_DIM],                   ///< 上一步的单元状态。
        tanh_c[C::LSTM_HIDDEN_DIM],                      ///< 本步单元状态的 tanh。
        lstm_o[C::LSTM_OUTPUT_DIM];                      ///< 送入输出层的隐状态后段。
    float mu[C::ACT_DIM],                               ///< 动作均值，输出层 tanh 之后的值，范围 [-1,1]。
        score[C::ACT_DIM];                               ///< 采样噪声的标准化得分 eps/sigma，采样后补写。
};

/**
 * @brief Critic 单个时间步的中间量。
 * @tparam C AttnLstmConfig 特化。
 * @par Thread Safety
 * 仅在处理同一网络的 block 内读写。
 */
template<class C> struct alignas(32) AttnFcnCache {
    float observe[C::OBS_DIM*C::OBS_N],      ///< 本步观测。
        inner[C::INNER_DIM];                 ///< 本步 inner 向量。
    float c_h1[C::CRITIC_HIDDEN_DIM],        ///< L1 激活：池化后过 Sigmoid。
        c_h2[C::CRITIC_HIDDEN_DIM],          ///< L2 激活。
        c_h3[C::CRITIC_HIDDEN_DIM];          ///< L3 激活。
    /// L1 池化选中的实体下标；OBS_N 表示全无效，反向跳过该通道。
    std::uint32_t j_max[C::CRITIC_HIDDEN_DIM];
};

/**
 * @brief 网络的生命周期状态。
 *
 * 状态迁移：NEW 经初始化命令进入 ACTIVE；ACTIVE 收到丢弃命令后进入 DEAD；
 * DEAD 槽位保留但不再参与任何计算。
 */
enum class NetStatus : std::uint32_t {
    NEW,    ///< 已分配槽位、尚未初始化权重。
    ACTIVE, ///< 权重有效，参与前向与反向。
    DEAD    ///< 已丢弃，不再计算；若重新初始化则回到 ACTIVE。
};

/**
 * @brief 主机在单个 tick 内对网络下达的控制命令。
 *
 * 每个网络每个 tick 至多一条；命令与输入记录一并上传。
 */
enum NetCommand : std::uint32_t {
    none,       ///< 不改变当前状态。
    initialize, ///< 初始化权重：有父代则继承并变异，无父代则重新随机生成。
    discard     ///< 丢弃网络：状态置为 DEAD，槽位不再计算。
};

/**
 * @brief 每个网络的调度窗口。
 * @ingroup agent_gpu_attnlstm
 *
 * 设备端就地更新后写回；四个计数与 @c A2C_STEPS、@c ACTOR_LAG 共同决定某一步是否
 * 前向、是否缓存激活、是否反向。
 *
 * @par Thread Safety
 * 由处理该网络的 block 独占更新，主机只在同步后读取。
 */
struct AttnWindow {
    std::uint32_t T,       ///< 距上次反向积累的步数，达到窗口长度即可反向。
        W,                 ///< 已完成的反向次数，用于 actor 滞后判断。
        delta_r,           ///< 距最近一次非零奖励的步数，用于跳过无奖励窗口。
        age;               ///< 已存活的环境步数，同时是时间环的写入行。
    NetStatus status;      ///< 生命周期状态。
};

/// 主机上传的控制面记录，主机按值填充即可。
template<class C> struct AttnCtrl {
    float reward;            ///< 本步奖励。
    std::uint32_t command;   ///< NetCommand 的数值。
    std::int32_t net_index;  ///< 父代下标；-1 表示无父代。
    std::uint64_t seed;      ///< 初始化种子。
};

/**
 * @brief 单个网络在本步的输入记录。
 * @tparam C AttnLstmConfig 特化。
 */
template<class C> struct AttnInput {
    float observe[C::OBS_DIM*C::OBS_N],  ///< 按实体优先排列；每个实体的最后一个特征为零表示无效，非零时保留原值。
        inner[C::INNER_DIM];             ///< inner 向量。
};

/**
 * @brief 本步使用的输出记录，只包含动作向量。
 * @tparam C AttnLstmConfig 特化。
 */
template<class C> struct AttnOutput {
    float act[C::ACT_DIM];  ///< 加噪并截断后的执行动作，范围 [-1,1]。
};

/**
 * @brief 设备端长期数组与通信缓冲的逻辑编号。
 *
 * 编号 1..8 是独立分配的长期数组，9..11 是同一块通信缓冲内的三个记录数组。
 * 容量由 GlobalLayout::count() 给出，单位是元素个数。
 */
enum class Gmem {
    actor=1,      ///< ActorRecord 数组，每网络一条。
    actor_cache,  ///< AttnLstmCache 数组，每网络 @c SLOT_LENGTH*A2C_STEPS 条。
    critic,       ///< CriticRecord 数组，每网络一条。
    critic_cache, ///< AttnFcnCache 数组，每网络 @c SLOT_LENGTH*A2C_STEPS 条。
    window,       ///< AttnWindow 数组，每网络一条。
    reward,       ///< 每网络每步一条的奖励环。
    value,        ///< 每网络每步一条的价值环，比奖励环多一行用于 bootstrap。
    advantage,    ///< 每网络每步一条的优势环。
    ctrl,         ///< 通信缓冲中的控制记录。
    input,        ///< 通信缓冲中的输入记录。
    output        ///< 通信缓冲中的输出记录。
};

/**
 * @def ECO_NET_HD
 * @brief 让布局常量与尺寸计算同时可用于 host 与 device 编译单元。
 */
#ifdef __CUDACC__
#define ECO_NET_HD __host__ __device__
#else
#define ECO_NET_HD
#endif

/**
 * @brief 单条 IO lane 的通信缓冲布局：控制、输入、输出三段依次对齐排布。
 *
 * 每条 lane 申请一块容量为 IoLayout::TOTAL 的缓冲；尾块槽位更少时仍沿用同一块内存，
 * 只是末尾不使用。
 *
 * @tparam C AttnLstmConfig 特化。
 *
 * @invariant 三段互不重叠，且每段起点满足其记录类型的对齐要求。
 *
 * @par Thread Safety
 * constexpr 计算，无状态。
 */
template<class C> struct IoLayout {
    using size = std::size_t;  ///< 长度与偏移的类型。
    static constexpr size NETS = size(C::SLOT_PER_BUF)*C::SLOT_LENGTH,  ///< 单条 lane 满块时的网络数。
        CTRL_OFF = 0;                                                   ///< 控制区起始偏移（字节）。
    /**
     * @brief 把长度向上取整为 @p a 的整数倍。
     * @param[in] n 原始长度（字节）。
     * @param[in] a 对齐粒度，须为 2 的幂。
     * @return 不小于 @p n 的最小 @p a 的倍数。
     */
    ECO_NET_HD static constexpr size align_up(size n, size a) { return (n+a-1)/a*a; }
    /**
     * @brief 计算输入区在 lane 缓冲中的字节偏移。
     * @param[in] padded 本块的槽位数（含填充），须为 @c C::SLOT_LENGTH 的整数倍。
     * @return 输入区相对 lane 基址的字节偏移。
     */
    ECO_NET_HD static constexpr size input_offset(size padded) {
        return align_up(padded*sizeof(AttnCtrl<C>), alignof(AttnInput<C>));
    }
    /**
     * @brief 计算输出区在 lane 缓冲中的字节偏移。
     * @param[in] padded 本块的槽位数（含填充），须为 @c C::SLOT_LENGTH 的整数倍。
     * @return 输出区相对 lane 基址的字节偏移。
     */
    ECO_NET_HD static constexpr size output_offset(size padded) {
        return align_up(input_offset(padded)+padded*sizeof(AttnInput<C>), alignof(AttnOutput<C>));
    }
    /**
     * @brief 计算整条 lane 缓冲的字节数。
     * @param[in] padded 本块的槽位数（含填充）。
     * @return 所需字节数，覆盖控制、输入与输出三段。
     */
    ECO_NET_HD static constexpr size total(size padded) { return output_offset(padded)+padded*sizeof(AttnOutput<C>); }
    static constexpr size INPUT_OFF=input_offset(NETS),   ///< 满块时的输入区偏移（字节）。
        OUTPUT_OFF=output_offset(NETS),                    ///< 满块时的输出区偏移（字节）。
        TOTAL=total(NETS);                                 ///< 满块时的整条 lane 长度（字节）。
};

/**
 * @brief 设备端长期数组的索引与容量计算。
 *
 * 槽位按 @c SLOT_LENGTH 分组，每组对应一个 block；每组每种记录占一块连续区域。
 * 返回值一律是元素下标或元素个数，不是字节偏移。
 *
 * @tparam C AttnLstmConfig 特化。
 *
 * @par Thread Safety
 * constexpr 计算，无状态。
 */
template<class C> struct GlobalLayout {
    using size = std::size_t;  ///< 下标与容量的类型。
    static constexpr size N=C::A2C_STEPS,  ///< 时间环行数。
        S=C::SLOT_LENGTH;                  ///< 每 block 的槽位数。
    /**
     * @brief 计算缓存与优势环的元素下标。
     * @param[in] net  扁平的槽位下标，须小于已分配容量（含尾块 DEAD 槽位）。
     * @param[in] step 记录所属步号，按环长取模。
     * @return @c cache_a、@c cache_v、@c advantage 中对应元素的索引。
     */
    ECO_NET_HD static constexpr size history(size net, size step) { return net*N + step%N; }
    /**
     * @brief 计算奖励环的元素下标。
     * @param[in] net  扁平的槽位下标。
     * @param[in] step 记录所属步号，按环长取模。
     * @return @c reward 中对应元素的索引。
     */
    ECO_NET_HD static constexpr size reward(size net, size step) { return (net/S*N + step%N)*S + net%S; }
    /**
     * @brief 计算价值环的元素下标。
     *
     * 价值环比奖励环多一行，用于存放窗口之后的 bootstrap 价值。
     * @param[in] net  扁平的槽位下标。
     * @param[in] step 记录所属步号，按 @c N+1 取模。
     * @return @c value 中对应元素的索引。
     */
    ECO_NET_HD static constexpr size value(size net, size step) { return (net/S*(N+1) + step%(N+1))*S + net%S; }
    /**
     * @brief 计算某个长期数组需要分配的元素个数。
     * @param[in] block            数组编号。
     * @param[in] buffers          调用方实际使用的长期数组份数。
     * @param[in] slots_per_buffer 每份容纳的槽位数。
     * @return 元素个数；通信缓冲只按实际 lane 数计量，与 @p buffers 无关。
     */
    ECO_NET_HD static constexpr size count(Gmem block, size buffers, size slots_per_buffer) {
        const size capacity = slots_per_buffer*S*(block >= Gmem::ctrl ? C::IO_BUFFERS : buffers);
        switch (block) {
        case Gmem::actor_cache:
        case Gmem::critic_cache:
        case Gmem::reward:
        case Gmem::advantage: return capacity*N;
        case Gmem::value: return capacity*(N+1);
        default: return capacity;
        }
    }
};
#undef ECO_NET_HD

/**
 * @brief 共享内存中的一段区间。
 *
 * 偏移相对共享内存基址，单位字节；长度单位字节。
 */
struct SmemSpan {
    std::size_t offset,  ///< 相对共享内存基址的字节偏移。
        bytes;           ///< 区间长度（字节）。
    /// @brief 返回区间末尾的字节偏移。
    /// @return @c offset+bytes，可能未对齐。
    constexpr std::size_t end() const { return offset+bytes; }
};

/**
 * @brief 各 kernel 阶段的动态共享内存布局。
 * @ingroup agent_gpu_attnlstm
 *
 * 每个阶段独立计算自己的区间序列：从 @c window 起，按 @c SMEM_ALIGN_BYTES 对齐依次追加。
 * 启动 kernel 时把对应阶段的 @c total 作为动态共享内存字节数传入。
 *
 * @tparam C AttnLstmConfig 特化。
 *
 * @invariant 同一阶段内各区间互不重叠；共享内存基址满足 @c SMEM_ALIGN_BYTES 对齐。
 *
 * @par Thread Safety
 * constexpr 计算，无状态；各 block 的同一阶段使用独立的共享内存实例。
 */
template<class C> struct SharedLayout {
    using size = std::size_t;              ///< 偏移与长度的类型。
    using AW=AttnLstmWeights<C>;           ///< Actor 权重类型。
    using VW=AttnFcnWeights<C>;            ///< Critic 权重类型。
    static constexpr size F=sizeof(float),  ///< 单个 float 的字节数。
        S=C::SLOT_LENGTH,                   ///< 每 block 的槽位数。
        N=C::A2C_STEPS;                     ///< 时间环行数。
    static constexpr size H=C::LSTM_HIDDEN_DIM,  ///< LSTM 隐状态维度。
        D=C::CRITIC_HIDDEN_DIM,                  ///< Critic 隐层维度。
        M=C::OBS_N;                              ///< 观测实体数。
    static constexpr size E=C::ATTN_EMBED_DIM,   ///< 注意力嵌入维度。
        Q=C::ATTN_Q_HEADS,                       ///< Q 头数。
        K=C::ATTN_KV_HEADS;                      ///< KV 头数。
    /**
     * @brief 把字节数向上取整为 @c SMEM_ALIGN_BYTES 的整数倍。
     * @param[in] n 原始字节数。
     * @return 对齐后的字节数。
     */
    static constexpr size align(size n) { return (n+C::SMEM_ALIGN_BYTES-1)/C::SMEM_ALIGN_BYTES*C::SMEM_ALIGN_BYTES; }
    /**
     * @brief 在上一段末尾对齐后开始一段新区间。
     * @param[in] prev  上一段区间。
     * @param[in] bytes 新区间的字节数。
     * @return 新区间；起点不小于 @c prev.end() 且满足对齐。
     */
    static constexpr SmemSpan after(SmemSpan prev, size bytes) { return {align(prev.end()),bytes}; }
    /**
     * @brief 取两个尺寸中较大者，用于按峰值预留缓冲。
     * @param[in] a 第一个尺寸。
     * @param[in] b 第二个尺寸。
     * @return @p a 与 @p b 的较大值。
     */
    static constexpr size max2(size a,size b) { return a>b?a:b; }

    /// 所有阶段共用：每 block 各网络的调度窗口。
    static constexpr SmemSpan window{0,S*sizeof(AttnWindow)};
    /// 每 block 优势数组的字节数，反向与 GAE 阶段共用该尺寸。
    static constexpr size advantages=S*N*F;

    /**
     * @brief Actor 前向阶段的共享内存区间。
     */
    struct ActorFwd {
        static constexpr SmemSpan state=after(window,sizeof(AttnLstmPersistent<C>)),  ///< 递归状态。
            weight=after(state,sizeof(AW)),                                            ///< 权重。
            cache=after(weight,sizeof(AttnLstmCache<C>)),                              ///< 本步激活缓存。
            mu=after(cache,S*C::ACT_DIM*F),                                            ///< 每槽动作均值。
            output=after(mu,S*sizeof(AttnOutput<C>));                                  ///< 每槽输出记录。
        static constexpr size total=output.end();  ///< 阶段总字节数。
    };

    /**
     * @brief Critic 前向阶段的共享内存区间。
     */
    struct CriticFwd {
        static constexpr SmemSpan weight=after(window,sizeof(VW)),                    ///< 权重。
            cache=after(weight,sizeof(AttnFcnCache<C>)),                               ///< 本步激活缓存。
            value=after(cache,S*F),                                                    ///< 每槽价值。
            buf=after(value,F*max2(D*M,D+C::INNER_DIM));  ///< 每槽工作区，容得下较大的那一步中间量。
        static constexpr size total=buf.end();                                     ///< 阶段总字节数。
    };

    /**
     * @brief Actor 反向阶段的共享内存区间。
     *
     * 激活缓存使用两份缓冲交替，以便在计算当前步时预取更早一步。
     */
    struct ActorBwd {
        /// 工作区的峰值需求：输出层梯度、三门梯度与 d_x 共存、注意力四路梯度共存。
        static constexpr size scratch=max2(max2(C::ACT_DIM,3*H+C::LSTM_INPUT_DIM),2*Q*E+2*K*E*M+Q*M);
        static constexpr SmemSpan state=after(window,2*H*F),  ///< dh 与 dc 两个跨步梯度。
            weight=after(state,sizeof(AW::Wq)+sizeof(AW::Wico)+sizeof(AW::Wf)), ///< Wq、Wico、Wf 的暂存。
            cache0=after(weight,sizeof(AttnLstmCache<C>)),      ///< 激活缓存，双缓冲之一。
            cache1=after(cache0,cache0.bytes),                  ///< 激活缓存，双缓冲之二。
            a=after(cache1,advantages),                         ///< 每槽优势。
            buf=after(a,F*scratch);                             ///< 分段复用的工作区。
        static constexpr size total=buf.end();                  ///< 阶段总字节数。
    };

    /**
     * @brief Critic 反向阶段的共享内存区间。
     *
     * 只暂存 L2/L3/L4 的权重，L1 权重按池化 argmax 直接累加，不占共享内存。
     */
    struct CriticBwd {
        /// Wc2、Wc3、Wc4 三层权重的暂存区。
        static constexpr SmemSpan weight=after(window,sizeof(VW::Wc2)+sizeof(VW::Wc3)+sizeof(VW::Wc4)),
            cache0=after(weight,sizeof(AttnFcnCache<C>)),       ///< 激活缓存，双缓冲之一。
            cache1=after(cache0,cache0.bytes),                  ///< 激活缓存，双缓冲之二。
            a=after(cache1,advantages),                         ///< 每槽优势。
            buf=after(a,2*D*F);                                 ///< 两个隐层梯度向量。
        static constexpr size total=buf.end();                  ///< 阶段总字节数。
    };

    /**
     * @brief 窗口更新阶段的共享内存区间。
     */
    struct WindowStage {
        static constexpr SmemSpan ctrl=after(window,S*sizeof(AttnCtrl<C>)),  ///< 本块的控制记录。
            r=after(ctrl,S*F);                                            ///< 每槽奖励。
        static constexpr size total=r.end();                              ///< 阶段总字节数。
    };

    /**
     * @brief GAE 阶段的共享内存区间。
     */
    struct GaeStage {
        static constexpr SmemSpan r=after(window,advantages),  ///< 奖励环。
            v=after(r,S*(N+1)*F),                              ///< 价值环，比奖励环多一行。
            a=after(v,advantages);                             ///< 优势输出。
        static constexpr size total=a.end();                   ///< 阶段总字节数。
    };

    inline static constexpr ActorFwd actor_forward{};     ///< Actor 前向阶段布局。
    inline static constexpr ActorBwd actor_backward{};    ///< Actor 反向阶段布局。
    inline static constexpr CriticFwd critic_forward{};   ///< Critic 前向阶段布局。
    inline static constexpr CriticBwd critic_backward{};  ///< Critic 反向阶段布局。
    inline static constexpr WindowStage window_stage{};   ///< 窗口更新阶段布局。
    inline static constexpr GaeStage gae{};               ///< GAE 阶段布局。

    // 控制阶段不参与网络 kernel 的预算，但必须能跑在旧 GPU 的 48 KiB/block 限制内。
    static_assert(gae.total <= 48*1024 && window_stage.total <= 48*1024, "control stage exceeds 48 KiB");
    // 四个网络 kernel 的共享内存不得超过预算，否则启动会失败。
    static_assert(actor_forward.total<=C::NETWORK_SMEM_BUDGET && actor_backward.total<=C::NETWORK_SMEM_BUDGET);
    static_assert(critic_forward.total<=C::NETWORK_SMEM_BUDGET && critic_backward.total<=C::NETWORK_SMEM_BUDGET);
};

/// 默认配置的共享内存布局。
using DefaultSharedLayout=SharedLayout<DefaultConfig>;

// 默认配置的尺寸基线：与主机缓冲偏移和共享内存用量相互约束，
// 任何一处改动都会在这里失败，提醒同步更新消费方。
static_assert(sizeof(AttnWindow)==20 && sizeof(AttnCtrl<DefaultConfig>)==24 && sizeof(AttnOutput<DefaultConfig>)==8);
// 控制记录的字段偏移约束主机与设备之间的传输布局。
static_assert(offsetof(AttnCtrl<DefaultConfig>,reward)==0 && offsetof(AttnCtrl<DefaultConfig>,command)==4
              && offsetof(AttnCtrl<DefaultConfig>,net_index)==8 && offsetof(AttnCtrl<DefaultConfig>,seed)==16);

/// 默认配置的 IO 缓冲布局。
using DefaultIoLayout=IoLayout<DefaultConfig>;
static_assert(DefaultIoLayout::INPUT_OFF==24*DefaultIoLayout::NETS
              && DefaultIoLayout::OUTPUT_OFF==568*DefaultIoLayout::NETS
              && DefaultIoLayout::TOTAL==576*DefaultIoLayout::NETS);
static_assert(sizeof(AttnLstmWeights<DefaultConfig>)==13728 && sizeof(AttnFcnWeights<DefaultConfig>)==3360);
static_assert(sizeof(AttnLstmCache<DefaultConfig>)==3552 && sizeof(AttnFcnCache<DefaultConfig>)==800);
static_assert(DefaultSharedLayout::actor_forward.total==18688 && DefaultSharedLayout::actor_backward.total==24192);
static_assert(DefaultSharedLayout::critic_forward.total==6144 && DefaultSharedLayout::critic_backward.total==6528);
static_assert(DefaultSharedLayout::window_stage.total==1536 && DefaultSharedLayout::gae.total==4608);
} // namespace agent_gpu
