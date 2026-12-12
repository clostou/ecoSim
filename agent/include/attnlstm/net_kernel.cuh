/**
 * @file net_kernel.cuh
 * @brief 提供 AttnLSTM v3 的设备端 kernel：调度窗口、GAE、Critic 前后向与 Actor 前后向。
 * @ingroup agent_gpu_attnlstm
 *
 * 执行模型：grid 的每个 block 负责一个满槽组（@c SLOT_LENGTH 个网络），块内
 * @c C::BLOCK_DIM 个线程协作完成该组所有网络的同一种计算。不同 block 处理的槽位组互不重叠，
 * 因此 block 之间不需要同步。启动时必须传入对应 @c SharedLayout<C> 阶段的共享内存字节数；
 * 尾块中状态为 DEAD 的槽位一律跳过。
 *
 * 这些 kernel 不持有资源：全部指针由调用方提供，生命周期须覆盖 kernel 执行期间。
 */

#pragma once
#include "net_memory.cuh"
#include "net_utils.cuh"
#include "net_ops.cuh"
#include <curand_kernel.h>

namespace agent_gpu {

/**
 * @brief 一次 kernel 启动所需的全部设备指针与上下文。
 *
 * 所有指针均为借用，不转移所有权。
 *
 * @tparam C AttnLstmConfig 特化。
 *
 * @note 长期数组按全局网络下标访问；@p ctrl、@p input、@p output 已指向本次提交的通信缓冲，
 * 其下标是块内槽位偏移；@p first_net 是本 block 的首个全局网络下标，按槽位对齐。
 */
template<class C> struct NetBatch {
    ActorRecord<C>* actor;       ///< Actor 记录数组。
    CriticRecord<C>* critic;     ///< Critic 记录数组。
    AttnLstmCache<C>* cache_a;   ///< Actor 激活缓存环。
    AttnFcnCache<C>* cache_v;    ///< Critic 激活缓存环。
    AttnWindow* window;          ///< 调度窗口数组。
    const AttnCtrl<C>* ctrl;        ///< 本次提交的控制记录，按块内槽位偏移索引。
    float* reward;               ///< 奖励环。
    float* value;                ///< 价值环，比奖励环多一行。
    float* advantage;            ///< 优势环。
    const AttnInput<C>* input;   ///< 本次提交的输入记录。
    AttnOutput<C>* output;       ///< 本次提交的输出记录。
    std::uint64_t tick_base;     ///< 本 tick 预留的首个 Philox 四字块，对应全局网络 0。
    std::size_t first_net;       ///< 本 block 覆盖的首个全局网络下标。
};

/**
 * @brief 动作采样的参数。
 * @ingroup agent_gpu_attnlstm
 *
 * 噪声标准差随网络年龄按 @p decay 衰减，并以 @p sigma_min 为下限。
 */
struct SamplingParams {
    std::uint64_t seed;  ///< Philox 种子；相同种子与编号得到相同采样。
    float sigma0,        ///< 初始噪声标准差，须 > 0。
        sigma_min,       ///< 噪声标准差下限，须 > 0。
        decay;           ///< 每步衰减系数，取值 (0,1]。
};

/**
 * @brief 参数更新的优化器配置。
 * @ingroup agent_gpu_attnlstm
 *
 * 采用带动量与权重衰减的更新；可选按范数裁剪梯度。
 */
struct OptimizerParams {
    float lr,            ///< 学习率，须 >= 0。
        beta,            ///< 动量系数，取值 [0,1)。
        weight_decay,    ///< 权重衰减系数，须 >= 0。
        clip_norm;       ///< 全局梯度范数上限；@c <=0 表示不裁剪。
};

/// 调度判据：仅根据窗口计数判断某一步是否前向、缓存或反向。
namespace kernel_detail {
/**
 * @brief 判断本步是否对 Critic 做反向。
 * @param[in] w 网络调度窗口。
 * @retval true 状态为 ACTIVE、已积满 @c A2C_STEPS 步，且窗口内出现过非零奖励。
 * @retval false 其余情况。
 */
template<class C> __device__ inline bool train_v(const AttnWindow& w) {
    return w.status==NetStatus::ACTIVE && w.T>=C::A2C_STEPS && w.delta_r<C::A2C_STEPS;
}

/**
 * @brief 判断本步是否对 Actor 做反向。
 * @param[in] w 网络调度窗口。
 * @retval true 满足 train_v()，且已到 actor 更新周期（每 @c ACTOR_LAG 次 critic 更新一次）。
 * @retval false 其余情况。
 */
template<class C> __device__ inline bool train_a(const AttnWindow& w) {
    return train_v<C>(w) && w.W%C::ACTOR_LAG==C::ACTOR_LAG-1;
}

/**
 * @brief 判断本步是否需要为反向缓存激活。
 * @param[in] w 网络调度窗口。
 * @retval true 状态为 ACTIVE，且下一步将进入 actor 更新周期。
 * @retval false 其余情况。
 * @note 判定必须在前向之前完成，因为下一步的计数取决于本步是否结算窗口。
 */
template<class C> __device__ inline bool cache_actor(const AttnWindow& w) {
    const auto W_fwd=w.W+static_cast<unsigned>(train_v<C>(w));
    return w.status==NetStatus::ACTIVE && W_fwd%C::ACTOR_LAG==C::ACTOR_LAG-1;
}

/**
 * @brief 计算饱和的计数加一。
 * @param[in] n 当前计数。
 * @return 加一后的计数；@p n 已达 @c 0xffffffff 时原样返回。
 * @note 饱和而非回绕，避免计数回绕后破坏调度判据。
 */
__device__ inline unsigned increment_saturated(unsigned n) { return n==0xffffffffu?n:n+1; }
} // namespace kernel_detail

/**
 * @brief 阶段一：推进每个网络的调度窗口，并处理新生与丢弃命令。
 *
 * @tparam C AttnLstmConfig 特化。
 * @param[in,out] b        本 block 的设备指针集合。
 * @param[in]     mutation 新生网络的变异参数。
 * @pre 主机已在启动前校验命令、父子关系与跨块的父代下标。
 * @pre 必须以 grid = 槽位组数、block = @c C::BLOCK_DIM、共享内存 = @c SharedLayout<C>::window_stage.total 启动。
 * @post 窗口已写回；新生网络权重已初始化；存活网络的奖励已写入奖励环。
 * @note 窗口与新生只在本阶段更新，后续 kernel 只读取。
 */
template<class C> __global__ void window_kernel(NetBatch<C> b, MutationParams mutation={}) {
    using L=typename SharedLayout<C>::WindowStage;
    using G=GlobalLayout<C>;
    extern __shared__ __align__(128) unsigned char smem[];
    auto* win=reinterpret_cast<AttnWindow*>(smem);
    auto* ctrl=reinterpret_cast<AttnCtrl<C>*>(smem+L::ctrl.offset);
    auto* r=reinterpret_cast<float*>(smem+L::r.offset);
    const std::size_t base=std::size_t(blockIdx.x)*C::SLOT_LENGTH, net=b.first_net+base;
    warp::util::copy(win,b.window+net,C::SLOT_LENGTH);
    warp::util::copy(ctrl,b.ctrl+base,C::SLOT_LENGTH);
    // 新生网络逐个串行处理，块内线程共同分摊它的参数初始化。
    for(int i=0;i<C::SLOT_LENGTH;++i) {
        const auto& c=ctrl[i];
        if(c.command!=NetCommand::discard && (win[i].status==NetStatus::NEW || c.command==NetCommand::initialize)) {
            // net_index 为 -1 表示无父代，用自身下标触发 Xavier 初始化。
            const auto child=net+i, parent=c.net_index==-1?child:std::size_t(c.net_index);
            genetics::initialize<C>(b.actor,b.critic,child,parent,c.seed,mutation);
        }
    }
    __syncthreads(); // 后续步骤要改写共享窗口，必须等初始化读完旧值
    // 逐槽推进状态：先结算可训练网络的窗口，再处理命令，最后记录奖励与计数。
    for(int i=threadIdx.x;i<C::SLOT_LENGTH;i+=blockDim.x) {
        auto& w=win[i]; const auto command=ctrl[i].command;
        if(kernel_detail::train_v<C>(w)) { ++w.W; w.T=0; }
        if(command==NetCommand::discard) { w.status=NetStatus::DEAD; continue; }
        if(command==NetCommand::initialize || w.status==NetStatus::NEW) {
            w={0,0,0,0,NetStatus::ACTIVE}; continue;
        }
        if(w.status==NetStatus::DEAD) continue;
        ++w.age; w.T=kernel_detail::increment_saturated(w.T);
        r[i]=ctrl[i].reward;
        w.delta_r=r[i]!=0.f?0:kernel_detail::increment_saturated(w.delta_r);
        b.reward[G::reward(net+i,w.age-1u)]=r[i];
    }
    __syncthreads();
    warp::util::copy(b.window+net,win,C::SLOT_LENGTH);
}

/**
 * @brief 用固定窗口内的奖励与价值环计算 GAE 优势。
 *
 * @tparam C AttnLstmConfig 特化。
 * @param[in,out] b      本 block 的设备指针集合。
 * @param[in]     gamma  折扣因子，取值 [0,1]。
 * @param[in]     lambda GAE 的偏差-方差权衡系数，取值 [0,1]。
 * @pre 本步的 bootstrap 价值已由 Critic 前向写入价值环。
 * @pre 必须以 @c SharedLayout<C>::gae.total 的共享内存启动。
 * @post 可训练网络的优势已写入优势环；其余槽位保持原值。
 * @note 未训练槽位的环可能从未写入，读取时会先按 train_v() 过滤。
 */
template<class C> __global__ void gae_kernel(NetBatch<C> b,float gamma,float lambda) {
    using L=typename SharedLayout<C>::GaeStage;
    constexpr int S=C::SLOT_LENGTH,N=C::A2C_STEPS;
    extern __shared__ __align__(128) unsigned char smem[];
    auto* win=reinterpret_cast<AttnWindow*>(smem);
    auto* r=reinterpret_cast<float*>(smem+L::r.offset);
    auto* v=reinterpret_cast<float*>(smem+L::v.offset);
    auto* a=reinterpret_cast<float*>(smem+L::a.offset);
    const std::size_t net=b.first_net+std::size_t(blockIdx.x)*S;
    warp::util::copy(win,b.window+net,S);
    for(int j=threadIdx.x;j<S*N;j+=blockDim.x)
        if(kernel_detail::train_v<C>(win[j%S])) r[j]=b.reward[net*N+j];
    for(int j=threadIdx.x;j<S*(N+1);j+=blockDim.x)
        if(kernel_detail::train_v<C>(win[j%S])) v[j]=b.value[net*(N+1)+j];
    __syncthreads();
    // 每个网络一个线程，从最新一步往回递推 delta 与优势。
    for(int i=threadIdx.x;i<S;i+=blockDim.x) if(kernel_detail::train_v<C>(win[i])) {
        float next=0;
        for(int k=1;k<=N;++k) {
            const unsigned t=win[i].age-k;
            float delta=r[t%N*S+i]+gamma*v[(t+1u)%(N+1)*S+i]-v[t%(N+1)*S+i];
            next=fmaf(gamma*lambda,next,delta); a[i*N+t%N]=next;
        }
    }
    __syncthreads();
    for(int i=threadIdx.x;i<S*N;i+=blockDim.x)
        if(kernel_detail::train_v<C>(win[i/N])) b.advantage[net*N+i]=a[i];
}

/**
 * @brief 计算 Critic 前向价值，并按需缓存中间激活。
 *
 * @tparam C AttnLstmConfig 特化。
 * @param[in,out] b              本 block 的设备指针集合。
 * @param[in]     bootstrap_only true 时只处理可训练网络、只写本步价值，供 GAE 使用；
 *                               false 时处理全部 ACTIVE 网络，并缓存激活供反向回读。
 * @pre 必须以 @c SharedLayout<C>::critic_forward.total 的共享内存启动。
 * @post @p bootstrap_only 为 false 时可训练网络的价值环与缓存环已更新；
 *       为 true 时只刷新价值，不覆盖已有缓存。
 */
template<class C> __global__ void critic_forward_kernel(NetBatch<C> b, bool bootstrap_only) {
    using L=SharedLayout<C>; using F=typename L::CriticFwd; using G=GlobalLayout<C>;
    constexpr int D=C::CRITIC_HIDDEN_DIM, O=C::OBS_DIM, M=C::OBS_N, I=C::INNER_DIM, S=C::SLOT_LENGTH;
    extern __shared__ __align__(128) unsigned char smem[];
    auto* window=reinterpret_cast<AttnWindow*>(smem+L::window.offset);
    auto* w=reinterpret_cast<AttnFcnWeights<C>*>(smem+F::weight.offset);
    auto* ca=reinterpret_cast<AttnFcnCache<C>*>(smem+F::cache.offset);
    auto* value=reinterpret_cast<float*>(smem+F::value.offset);
    auto* buf=reinterpret_cast<float*>(smem+F::buf.offset);
    const std::size_t local=std::size_t(blockIdx.x)*S, base=b.first_net+local;
    warp::util::copy(window,b.window+base,S);
    // 逐槽串行：权重预取与观测搬入共享内存重叠，减少等待。
    for (int i=0; i<S; ++i) {
        const auto win=window[i];
        if (win.status!=NetStatus::ACTIVE || (bootstrap_only && !kernel_detail::train_v<C>(win))) continue;
        const auto net=base+i;
        warp::util::prefetch(w,&b.critic[net].weight);
        const auto& in=b.input[local+i];
        warp::util::copy(ca->observe,in.observe,O*M);
        warp::util::copy(ca->inner,in.inner,I);
        warp::util::wait_prefetch();

        // L1：观测投影后取实体轴最大值，得到池化激活。
        warp::gemm::mm<D,O,M>(w->Wc1,ca->observe,buf);
        for (int j=threadIdx.x; j<D*M; j+=blockDim.x) buf[j]+=w->bc1[j%D];
        __syncthreads();
        warp::pool::forward<D,M,O>(buf,ca->observe+(O-1),ca->c_h1,ca->j_max);
        for (int r=threadIdx.x; r<D; r+=blockDim.x) buf[r]=ca->c_h1[r]=warp::util::sigmoid(ca->c_h1[r]);
        for (int k=threadIdx.x; k<I; k+=blockDim.x) buf[D+k]=ca->inner[k];
        __syncthreads();

        warp::gemm::mv<D,D+I>(w->Wc2,buf,ca->c_h2);
        warp::util::bias_sigmoid<D>(ca->c_h2,w->bc2);
        warp::gemm::mv<D,D>(w->Wc3,ca->c_h2,ca->c_h3);
        warp::util::bias_sigmoid<D>(ca->c_h3,w->bc3);
        warp::gemm::dot<D>(w->Wc4,ca->c_h3,value+i);
        if (threadIdx.x==0) value[i]+=w->bc4[0];
        __syncthreads();
        if (!bootstrap_only) warp::util::copy(b.cache_v+G::history(net,win.age),ca,1);
    }
    // 各槽年龄不同，写回时落到价值环的不同行。
    for (int i=threadIdx.x; i<S; i+=blockDim.x) {
        const auto win=window[i];
        if (win.status==NetStatus::ACTIVE && (!bootstrap_only || kernel_detail::train_v<C>(win)))
            b.value[G::value(base+i,win.age)]=value[i];
    }
}

/**
 * @brief 反传 Critic：按窗口逆序回放缓存，并把梯度更新到权重与动量。
 *
 * @tparam C AttnLstmConfig 特化。
 * @param[in,out] b   本 block 的设备指针集合。
 * @param[in]     opt 优化器参数，取值约束见 OptimizerParams。
 * @pre 缓存环与优势环已由前序阶段写入。
 * @pre 必须以 @c SharedLayout<C>::critic_backward.total 的共享内存启动。
 * @post 每个可训练网络的权重与动量已更新一次。
 * @note 池化梯度不展开为 @c D*M，而是按前向记录的 argmax 只累加对应的一列观测；
 *       L1、L2 的输入梯度不再向上传递，因此不计算 d_inner 与 d_observe。
 */
template<class C> __global__ void critic_backward_kernel(NetBatch<C> b, OptimizerParams opt) {
    using L=SharedLayout<C>; using B=typename L::CriticBwd; using G=GlobalLayout<C>;
    constexpr int D=C::CRITIC_HIDDEN_DIM, O=C::OBS_DIM, I=C::INNER_DIM, S=C::SLOT_LENGTH;
    constexpr int N=C::A2C_STEPS, T=C::BLOCK_DIM, P=C::CRITIC_PARAMS, K=(P+T-1)/T;
    // 各权重段在参数序列中的起止下标，用于把线程负责的参数映射回所属段。
    constexpr int BC1=D*O, WC2=BC1+D, BC2=WC2+D*(D+I), WC3=BC2+D,
                  BC3=WC3+D*D, WC4=BC3+D, BC4=WC4+D;
    static_assert(BC4+1==P);
    extern __shared__ __align__(128) unsigned char smem[];
    auto* window=reinterpret_cast<AttnWindow*>(smem+L::window.offset);
    auto* Wc2=reinterpret_cast<float*>(smem+B::weight.offset);
    auto* Wc3=Wc2+D*(D+I); auto* Wc4=Wc3+D*D;
    auto* ca0=reinterpret_cast<AttnFcnCache<C>*>(smem+B::cache0.offset);
    auto* ca1=reinterpret_cast<AttnFcnCache<C>*>(smem+B::cache1.offset);
    auto* a=reinterpret_cast<float*>(smem+B::a.offset);
    auto* dz3=reinterpret_cast<float*>(smem+B::buf.offset); auto* dz2=dz3+D;
    const std::size_t base=b.first_net+std::size_t(blockIdx.x)*S;
    warp::util::copy(window,b.window+base,S);
    for (int q=threadIdx.x; q<S*N; q+=blockDim.x)
        if (kernel_detail::train_v<C>(window[q/N])) a[q]=b.advantage[G::history(base,0)+q];
    __syncthreads();
    // 逐槽回放：缓存按时间倒序消费，cur/next 两块轮换以支持预取。
    for (int i=0; i<S; ++i) {
        const auto win=window[i];
        if (!kernel_detail::train_v<C>(win)) continue;
        const auto net=base+i;
        auto& rec=b.critic[net];
        float grad[K]={};
        auto* cur=ca0; auto* next=ca1;
        // 只暂存反向用到的三层权重；L1 权重按 argmax 直接读设备内存，节省共享内存。
        warp::util::prefetch(cur,b.cache_v+G::history(net,win.age-1u));
        warp::util::copy(Wc2,rec.weight.Wc2,D*(D+I));
        warp::util::copy(Wc3,rec.weight.Wc3,D*D);
        warp::util::copy(Wc4,rec.weight.Wc4,D);
        for (int t=0; t<N; ++t) {
            const std::uint32_t step=win.age-1u-t;
            warp::util::wait_prefetch(); // 同时释放上一份已消费的缓存
            if (t+1<N) warp::util::prefetch(next,b.cache_v+G::history(net,step-1u));
            const float d_value=a[i*N+step%N];
            for (int r=threadIdx.x; r<D; r+=blockDim.x) dz3[r]=Wc4[r]*d_value;
            warp::util::sigmoid_backward<D>(dz3,cur->c_h3);
            #pragma unroll
            for (int k=0; k<K; ++k) {
                const int p=threadIdx.x+k*T;
                if (p>=WC3 && p<BC3) grad[k]=fmaf(dz3[(p-WC3)%D],cur->c_h2[(p-WC3)/D],grad[k]);
                else if (p>=BC3 && p<WC4) grad[k]+=dz3[p-BC3];
                else if (p>=WC4 && p<BC4) grad[k]=fmaf(d_value,cur->c_h3[p-WC4],grad[k]);
                else if (p==BC4) grad[k]+=d_value;
            }
            warp::gemm::mtv<D,D>(Wc3,dz3,dz2);
            warp::util::sigmoid_backward<D>(dz2,cur->c_h2);
            #pragma unroll
            for (int k=0; k<K; ++k) {
                const int p=threadIdx.x+k*T;
                if (p>=WC2 && p<BC2) {
                    const int col=(p-WC2)/D;
                    grad[k]=fmaf(dz2[(p-WC2)%D],col<D ? cur->c_h1[col] : cur->inner[col-D],grad[k]);
                } else if (p>=BC2 && p<WC3) grad[k]+=dz2[p-BC2];
            }
            // L1：dz3 复用作池化后梯度，每个权重只对应 argmax 那一列观测。
            warp::gemm::mtv<D,D>(Wc2,dz2,dz3);
            warp::util::sigmoid_backward<D>(dz3,cur->c_h1);
            #pragma unroll
            for (int k=0; k<K; ++k) {
                const int p=threadIdx.x+k*T;
                if (p<BC1) {
                    const int r=p%D;
                    const auto winner=cur->j_max[r];
                    if (winner!=C::OBS_N) grad[k]=fmaf(dz3[r],cur->observe[winner*O+p/D],grad[k]);
                } else if (p<WC2 && cur->j_max[p-BC1]!=C::OBS_N) grad[k]+=dz3[p-BC1];
            }
            auto* tmp=cur; cur=next; next=tmp;
        }
        __syncthreads(); // 优化器要在块内归约梯度，必须等 BUF 的读取结束
        warp::util::update<C,P>(grad,rec.weight,rec.momentum,dz3,opt.lr,opt.beta,opt.weight_decay,opt.clip_norm);
    }
}

/// Actor 的单步实现：注意力编码、耦合门 LSTM 与输出层。
namespace actor_stage {

/**
 * @brief 推进单个网络一个时间步，原地更新递归状态与激活缓存。
 *
 * @tparam C AttnLstmConfig 特化。
 * @param[in,out] st 递归状态，进入时为上一步的值，返回时为本步的值。
 * @param[in]     w  权重。
 * @param[out]    c  本步激活缓存，逐段填充。
 * @param[in]     in 本步观测输入。
 * @pre 必须由整个 block 共同调用。
 * @post @p st、@p c 已就绪，其中 @c c.mu 为本步动作均值。
 * @par Complexity
 * 时间 O(注意力与 LSTM 的矩阵乘之和)，空间由调用方提供的共享内存决定。
 */
template<class C> __device__ inline void forward_step(AttnLstmPersistent<C>& st,
        const AttnLstmWeights<C>& w, AttnLstmCache<C>& c, const AttnInput<C>& in) {
    constexpr int H=C::LSTM_HIDDEN_DIM, I=C::INNER_DIM, X=C::LSTM_INPUT_DIM;
    constexpr int O=C::LSTM_OUTPUT_DIM, A=C::ACT_DIM;
    constexpr int E=C::ATTN_EMBED_DIM, Q=C::ATTN_Q_HEADS;
    constexpr int D=C::OBS_DIM, M=C::OBS_N;
    using namespace warp::util;
    copy(c.observe,in.observe,D*M);
    copy(c.x,st.h,H);
    copy(c.x+H,in.inner,I);
    copy(c.c_prev,st.c,H);
    warp::attention::project<C>(w.Wkv,w.Wq,c.observe,c.x,c.k,c.v,c.q);
    float* enc=c.x+H+I;
    warp::attention::forward<C>(c.q,c.k,c.v,c.observe+(D-1),c.p,enc);
    bias_sigmoid<Q*E>(enc,w.bcat);
    // 三门共用一次收缩：行 r<H 为输入门，[H,2H) 为候选单元，其余为输出门。
    for (int r=threadIdx.x; r<3*H; r+=blockDim.x) {
        float z=w.bico[r];
        for (int k=0;k<X;++k) z=fmaf(w.Wico[k*3*H+r],c.x[k],z);
        if (r<H) c.gate_i[r]=sigmoid(z);
        else if (r<2*H) c.c_alt[r-H]=tanhf(z);
        else c.gate_o[r-2*H]=sigmoid(z);
    }
    __syncthreads();
    // 耦合门：输入门同时控制写入与遗忘；隐状态后 O 维直接作为输出层输入。
    for (int j=threadIdx.x;j<H;j+=blockDim.x) {
        const float i=c.gate_i[j];
        st.c[j]=fmaf(i,c.c_alt[j],(1.f-i)*c.c_prev[j]);
        c.tanh_c[j]=tanhf(st.c[j]);
        st.h[j]=c.gate_o[j]*c.tanh_c[j];
        if (j>=H-O) c.lstm_o[j-(H-O)]=st.h[j];
    }
    __syncthreads();
    warp::gemm::mv<A,O>(w.Wf,c.lstm_o,c.mu);
    for (int a=threadIdx.x;a<A;a+=blockDim.x) {
        c.mu[a]=tanhf(c.mu[a]+w.bf[a]);
        c.score[a]=0.f; // 采样发生在另一个循环里，这里先占位
    }
    __syncthreads();
}

/**
 * @brief 反传单个网络一个时间步，累加权重梯度并把状态梯度回传给上一步。
 *
 * @tparam C AttnLstmConfig 特化。
 * @tparam N 梯度累加器长度，等于参数数按 @c BLOCK_DIM 向上取整。
 * @param[in]     c    本步前向缓存。
 * @param[in]     adv  本步优势，作为策略梯度的权重。
 * @param[in]     wq   Q 投影权重。
 * @param[in]     wico 三门权重。
 * @param[in]     wf   输出层权重。
 * @param[in,out] dh   隐状态梯度：进入时含后续步的贡献，返回时为对前一步的梯度。
 * @param[in,out] dc   单元状态梯度，语义同 @p dh。
 * @param[in]     buf  共享内存工作区，长度不小于 @c SharedLayout<C>::ActorBwd::scratch 个 float。
 * @param[in,out] grad 线程私有的梯度累加器，按累加方式更新。
 * @pre 必须由整个 block 共同调用；@p dh、@p dc 的语义由调用方按时间倒序维护。
 * @post 本步对全部参数的梯度已累加到 @p grad；@p dh、@p dc 已推进到上一步。
 */
template<class C,int N> __device__ inline void backward_step(const AttnLstmCache<C>& c,
        float adv,const float* wq,const float* wico,const float* wf,float* dh,float* dc,
        float* buf,float (&grad)[N]) {
    constexpr int H=C::LSTM_HIDDEN_DIM, I=C::INNER_DIM, X=C::LSTM_INPUT_DIM;
    constexpr int O=C::LSTM_OUTPUT_DIM, J=C::LSTM_QUERY_DIM, A=C::ACT_DIM;
    constexpr int E=C::ATTN_EMBED_DIM, K=C::ATTN_KV_HEADS, Q=C::ATTN_Q_HEADS;
    constexpr int D=C::OBS_DIM, M=C::OBS_N;
    using W=AttnLstmWeights<C>;
    // 各权重段在 ACTOR_PARAMS 中的起始下标，供 accumulate 换算出全局参数下标。
    constexpr int WQ=offsetof(W,Wq)/sizeof(float), BC=offsetof(W,bcat)/sizeof(float);
    constexpr int WI=offsetof(W,Wico)/sizeof(float), BI=offsetof(W,bico)/sizeof(float);
    constexpr int WF=offsetof(W,Wf)/sizeof(float), BF=offsetof(W,bf)/sizeof(float);
    static_assert(BF+A==C::ACTOR_PARAMS);

    for (int a=threadIdx.x;a<A;a+=blockDim.x) buf[a]=adv*c.score[a]*(1.f-c.mu[a]*c.mu[a]);
    __syncthreads();
    warp::util::accumulate<WF,A*O,C>(grad,[&](int j){return buf[j%A]*c.lstm_o[j/A];});
    warp::util::accumulate<BF,A,C>(grad,[&](int j){return buf[j];});
    warp::gemm::mtv<A,O,true>(wf,buf,dh+H-O);

    // dz 放在工作区中部：三门的梯度先落在这里，之后被注意力梯度覆盖。
    float* dz=buf+Q*E;
    for (int j=threadIdx.x;j<H;j+=blockDim.x) {
        const float i=c.gate_i[j], alt=c.c_alt[j], o=c.gate_o[j], t=c.tanh_c[j];
        const float dcell=dc[j]+dh[j]*o*(1.f-t*t);
        dz[j]=dcell*(alt-c.c_prev[j])*i*(1.f-i);
        dz[H+j]=dcell*i*(1.f-alt*alt);
        dz[2*H+j]=dh[j]*t*o*(1.f-o);
        dc[j]=dcell*(1.f-i);
    }
    __syncthreads();
    warp::util::accumulate<WI,3*H*X,C>(grad,[&](int j){return dz[j%(3*H)]*c.x[j/(3*H)];});
    warp::util::accumulate<BI,3*H,C>(grad,[&](int j){return dz[j];});
    warp::gemm::mtv<3*H,H>(wico,dz,dh);
    warp::gemm::mtv<3*H,Q*E>(wico+(H+I)*3*H,dz,buf);
    for (int j=threadIdx.x;j<Q*E;j+=blockDim.x) {
        float enc=c.x[H+I+j]; buf[j]*=enc*(1.f-enc);
    }
    __syncthreads();
    warp::util::accumulate<BC,Q*E,C>(grad,[&](int j){return buf[j];});
    float* dq=buf+Q*E; float* dk=dq+Q*E; float* dv=dk+K*E*M; float* ds=dv+K*E*M;
    warp::attention::backward<C>(c.q,c.k,c.v,c.p,buf,dq,dk,dv,ds);
    // dWkv 由 dK、dV 沿实体轴收缩得到；dQ 再回传到 dh 的前 J 维。
    warp::util::accumulate<0,2*K*E*D,C>(grad,[&](int j){
        const int tile=j/(E*D), col=(j/E)%D, row=j%E;
        const float* d=(tile<K?dk:dv)+(tile%K)*M*E;
        float sum=0.f;
        for (int m=0;m<M;++m) sum=fmaf(d[m*E+row],c.observe[m*D+col],sum);
        return sum;
    });
    warp::util::accumulate<WQ,Q*E*J,C>(grad,[&](int j){return dq[(j/(E*J))*E+j%E]*c.x[(j/E)%J];});
    for (int h=0;h<Q;++h) warp::gemm::mtv<E,J,true>(wq+h*E*J,dq+h*E,dh);
}
} // namespace actor_stage

/**
 * @brief 推进 Actor 一个时间步并采样动作。
 *
 * @tparam C AttnLstmConfig 特化。
 * @param[in,out] b        本 block 的设备指针集合。
 * @param[in]     sampling 采样参数。
 * @pre 必须以 @c SharedLayout<C>::actor_forward.total 的共享内存启动。
 * @pre 每个 ACTIVE 网络的输入记录已就绪。
 * @post 递归状态已写回记录；需要反向的步已缓存激活；ACTIVE 槽位的动作已写入输出缓冲。
 * @note 执行动作被夹到 @c [-1,1]，缓存的高斯 score 不受截断影响；DEAD 槽位的输出保持主机清零后的值。
 */
template<class C> __global__ void actor_forward_kernel(NetBatch<C> b,SamplingParams sampling) {
    using L=SharedLayout<C>; using F=typename L::ActorFwd;
    using namespace warp::util;
    constexpr int S=C::SLOT_LENGTH, A=C::ACT_DIM;
    extern __shared__ __align__(128) unsigned char smem[];
    auto* wins=reinterpret_cast<AttnWindow*>(smem+L::window.offset);
    auto* st=reinterpret_cast<AttnLstmPersistent<C>*>(smem+F::state.offset);
    auto* w=reinterpret_cast<AttnLstmWeights<C>*>(smem+F::weight.offset);
    auto* c=reinterpret_cast<AttnLstmCache<C>*>(smem+F::cache.offset);
    auto* mu=reinterpret_cast<float*>(smem+F::mu.offset);
    auto* out=reinterpret_cast<AttnOutput<C>*>(smem+F::output.offset);
    const std::size_t io=std::size_t(blockIdx.x)*S, base=b.first_net+io;
    copy(wins,b.window+base,S);
    // 逐槽前向：状态借道共享内存，算完立即写回，避免占满整组。
    for (int i=0;i<S;++i) {
        if (wins[i].status!=NetStatus::ACTIVE) continue;
        const auto net=base+i;
        load_actor_prefix<C>(smem+F::state.offset,b.actor[net]);
        actor_stage::forward_step<C>(*st,*w,*c,b.input[io+i]);
        copy(mu+i*A,c->mu,A);
        copy(&b.actor[net].state,st,1);
        if (kernel_detail::cache_actor<C>(wins[i])) copy(b.cache_a+GlobalLayout<C>::history(net,wins[i].age),c,1);
    }
    // 采样单独成环：缓存搬运已结束，Philox 状态不会进入搬运的临界区。
    for (int j=threadIdx.x;j<S*A;j+=blockDim.x) {
        const int i=j/A,a=j%A; const auto win=wins[i];
        if (win.status!=NetStatus::ACTIVE) continue;
        const auto net=base+i;
        curandStatePhilox4_32_10_t rng;
        curand_init(sampling.seed,b.tick_base+std::uint64_t(net)*A+a,0,&rng);
        const float eps=curand_normal(&rng);
        const float sigma=fmaxf(sampling.sigma_min,sampling.sigma0*powf(sampling.decay,float(win.age)));
        out[i].act[a]=fminf(1.f,fmaxf(-1.f,fmaf(sigma,eps,mu[j])));
        if (kernel_detail::cache_actor<C>(win)) b.cache_a[GlobalLayout<C>::history(net,win.age)].score[a]=eps/sigma;
    }
    __syncthreads();
    for (int j=threadIdx.x;j<S*A;j+=blockDim.x)
        if (wins[j/A].status==NetStatus::ACTIVE) b.output[io+j/A].act[j%A]=out[j/A].act[j%A];
}

/**
 * @brief 反传 Actor：按时间倒序回放窗口缓存，并更新权重与动量。
 *
 * @tparam C AttnLstmConfig 特化。
 * @param[in,out] b   本 block 的设备指针集合。
 * @param[in]     opt 优化器参数，取值约束见 OptimizerParams。
 * @pre 缓存环与优势环已由前序阶段写入，且本步满足 train_a()。
 * @pre 必须以 @c SharedLayout<C>::actor_backward.total 的共享内存启动。
 * @post 每个满足条件的网络权重与动量已更新一次。
 * @note @c dh、@c dc 是跨步携带的梯度，回放顺序必须严格按时间倒序。
 */
template<class C> __global__ void actor_backward_kernel(NetBatch<C> b,OptimizerParams opt) {
    using L=SharedLayout<C>; using R=typename L::ActorBwd; using Cache=AttnLstmCache<C>;
    using namespace warp::util;
    constexpr int S=C::SLOT_LENGTH, Steps=C::A2C_STEPS, H=C::LSTM_HIDDEN_DIM, P=int(C::ACTOR_PARAMS);
    extern __shared__ __align__(128) unsigned char smem[];
    auto* wins=reinterpret_cast<AttnWindow*>(smem+L::window.offset);
    auto* dh=reinterpret_cast<float*>(smem+R::state.offset); auto* dc=dh+H;
    auto* wq=reinterpret_cast<float*>(smem+R::weight.offset);
    auto* wico=wq+C::ATTN_Q_HEADS*C::ATTN_EMBED_DIM*C::LSTM_QUERY_DIM;
    auto* wf=wico+3*H*C::LSTM_INPUT_DIM;
    auto* a=reinterpret_cast<float*>(smem+R::a.offset);
    auto* buf=reinterpret_cast<float*>(smem+R::buf.offset);
    const std::size_t base=b.first_net+std::size_t(blockIdx.x)*S;
    copy(wins,b.window+base,S);
    for(int j=threadIdx.x;j<S*Steps;j+=blockDim.x)
        if(kernel_detail::train_a<C>(wins[j/Steps])) a[j]=b.advantage[base*Steps+j];
    __syncthreads();
    // 逐槽回放：权重先进共享内存，dh/dc 清零后按时间倒序累积。
    for (int i=0;i<S;++i) {
        const auto win=wins[i];
        if (!kernel_detail::train_a<C>(win)) continue;
        const auto net=base+i; auto& record=b.actor[net];
        copy(wq,record.weight.Wq,sizeof(record.weight.Wq)/sizeof(float));
        copy(wico,record.weight.Wico,sizeof(record.weight.Wico)/sizeof(float));
        copy(wf,record.weight.Wf,sizeof(record.weight.Wf)/sizeof(float));
        float grad[(P+C::BLOCK_DIM-1)/C::BLOCK_DIM]={};
        for (int j=threadIdx.x;j<H;j+=blockDim.x) dh[j]=dc[j]=0.f;
        auto* cur=reinterpret_cast<Cache*>(smem+R::cache0.offset);
        auto* next=reinterpret_cast<Cache*>(smem+R::cache1.offset);
        auto step=win.age-1u;
        prefetch(cur,b.cache_a+GlobalLayout<C>::history(net,step));
        // 结算上一块缓存的同时预取更早一步，使反向回放与拷贝重叠。
        for (int t=0;t<Steps;++t,--step) {
            wait_prefetch();
            if (t+1<Steps) prefetch(next,b.cache_a+GlobalLayout<C>::history(net,step-1u));
            actor_stage::backward_step<C>(*cur,a[i*Steps+step%Steps],wq,wico,wf,dh,dc,buf,grad);
            auto* tmp=cur; cur=next; next=tmp;
        }
        update<C,P>(grad,record.weight,record.momentum,buf,
                    opt.lr,opt.beta,opt.weight_decay,opt.clip_norm);
        __syncthreads();
    }
}

} // namespace agent_gpu
