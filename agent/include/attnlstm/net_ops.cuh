/**
 * @file net_ops.cuh
 * @brief 提供 AttnLSTM v3 的 block 协作矩阵算子、注意力算子与池化算子。
 * @ingroup agent_gpu_attnlstm
 *
 * 所有算子遵循同一约定：
 * - 一个一维 block 处理一个网络，@b 必须由整个 block 共同调用，返回时结果对 block 可见；
 * - 矩阵列主序，头为最外轴，头内索引为 @c k*M+m；
 * - 输出区不得与任何输入区重叠，除非文档明确说明可原位更新。
 */

#pragma once
#include "net_utils.cuh"
#include <math_constants.h>
#include <cstdint>

namespace agent_gpu::warp {
namespace detail {
inline constexpr float masked_score = -1e9f; ///< 无效实体的注意力 logit 与池化输入。

/**
 * @brief 按 @p Add 把 @p x 写入 @p dst：累加或覆盖。
 * @tparam Add 为 true 时累加，否则覆盖。
 * @param[in,out] dst 目标元素。
 * @param[in]     x   写入值。
 */
template<bool Add> __device__ __forceinline__ void store(float& dst, float x) {
    if constexpr (Add) dst += x; else dst = x;
}

/// 一个输出由多少个 lane 共同归约：覆盖 @p K 的最小 2 的幂，上限为一个 warp。
///
/// 即使最后一个分片未用满，所有 lane 仍参与归约，因此调用方无需处理边界分支。
template<int K> inline constexpr int group_width =
    K<=1 ? 1 : K<=2 ? 2 : K<=4 ? 4 : K<=8 ? 8 : K<=16 ? 16 : 32;

/**
 * @brief 在固定宽度的 lane 组内求和。
 * @tparam Width 组宽，须为 2 的幂且不超过 32。
 * @param[in] x 本 lane 贡献的值。
 * @return 组内和；只有组首 lane（@c lane%Width==0）持有有效结果。
 * @pre 组内所有 lane 共同调用。
 */
template<int Width> __device__ __forceinline__ float group_sum(float x) {
    #pragma unroll
    for (int d=Width/2; d; d/=2) x+=__shfl_down_sync(0xffffffffu,x,d,Width);
    return x; // 只有组首 lane 持有和
}

/// 每个输出占用的 lane 数：小矩阵让组内并行，否则一个 lane 独占一个输出。
template<int M,int K> inline constexpr int product_width = M<8 ? group_width<K> : 1;

/**
 * @brief 计算一个分片内由本 lane 负责的输出元素。
 *
 * 分片覆盖 32/W 个输出，lane 组再按 K 分摊收缩；@p TransposeB 决定 B 的两种存放方式。
 *
 * @tparam M          A 的行数。
 * @tparam K          收缩维长度。
 * @tparam N          输出个数。
 * @tparam TransposeB 为 true 时 B 以 [N][K] 存放，否则以 [K][N] 存放。
 * @tparam Add        为 true 时累加到 @p y，否则覆盖。
 * @param[in]  tile 分片编号，范围由调用方保证。
 * @param[in]  a    A[M,K]，列主序。
 * @param[in]  b    B[K,N] 或 B[N,K]。
 * @param[out] y    输出 [M*N]。
 */
template<int M,int K,int N,bool TransposeB,bool Add>
__device__ __forceinline__ void product_tile(int tile,const float* a,const float* b,float* y) {
    constexpr int W=product_width<M,K>;
    const int lane=threadIdx.x%32, t=lane%W, i=tile*(32/W)+lane/W;
    float sum=0;
    if (i<M*N) {
        const int m=i%M, n=i/M;
        for (int k=t; k<K; k+=W) sum=fmaf(a[k*M+m],b[TransposeB ? k*N+n : n*K+k],sum);
    }
    sum=group_sum<W>(sum);
    if (t==0 && i<M*N) store<Add>(y[i],sum);
}
} // namespace detail

/// 矩阵乘算子；输出元素固定分工，可覆盖或累加。
namespace gemm {
/**
 * @brief 计算 A × B，或 B 转置存放时的 A × Bᵀ。
 *
 * 每个 warp 领取若干分片，分片之间互不依赖。
 *
 * @tparam M          A 的行数，须 > 0。
 * @tparam K          收缩维长度，须 > 0。
 * @tparam N          输出个数，须 > 0；矩阵乘向量时取 1。
 * @tparam TransposeB 为 true 时 @p b 以 [N][K] 存放。
 * @tparam Add        为 true 时累加到 @p y，否则覆盖。
 * @param[in]  a A[M,K]，列主序。
 * @param[in]  b B[K,N] 或 B[N,K]，不得与 @p y 重叠。
 * @param[out] y 结果 [M*N]，列主序。
 * @pre 必须由整个 block 共同调用。
 * @post 返回时结果对 block 内所有线程可见。
 */
template<int M,int K,int N,bool TransposeB,bool Add>
__device__ inline void product(const float* a,const float* b,float* y) {
    static_assert(M>0 && K>0 && N>0);
    constexpr int outputs=32/detail::product_width<M,K>;
    for (int tile=threadIdx.x/32; tile<(M*N+outputs-1)/outputs; tile+=blockDim.x/32)
        detail::product_tile<M,K,N,TransposeB,Add>(tile,a,b,y);
    __syncthreads();
}

/**
 * @brief 计算 A × B，两侧均为列主序。
 * @tparam M   A 的行数。
 * @tparam K   收缩维长度。
 * @tparam N   输出个数。
 * @tparam Add 为 true 时累加，否则覆盖。
 * @param[in]  a A[M,K]。
 * @param[in]  b B[K,N]。
 * @param[out] y 结果 [M*N]。
 * @pre 必须由整个 block 共同调用，且 @p y 不与输入重叠。
 * @post 返回时结果对 block 内所有线程可见。
 */
template<int M,int K,int N,bool Add=false>
__device__ inline void mm(const float* a,const float* b,float* y) { product<M,K,N,false,Add>(a,b,y); }

/**
 * @brief 计算 A × Bᵀ，B 以 [N,K] 存放（适合权重矩阵）。
 * @tparam M   A 的行数。
 * @tparam K   收缩维长度。
 * @tparam N   输出个数。
 * @tparam Add 为 true 时累加，否则覆盖。
 * @param[in]  a A[M,K]。
 * @param[in]  b B[N,K]。
 * @param[out] y 结果 [M*N]。
 * @pre 必须由整个 block 共同调用，且 @p y 不与输入重叠。
 * @post 返回时结果对 block 内所有线程可见。
 */
template<int M,int K,int N,bool Add=false>
__device__ inline void mm_bt(const float* a,const float* b,float* y) { product<M,K,N,true,Add>(a,b,y); }

/**
 * @brief 计算矩阵乘向量：y = A·x。
 * @tparam M   A 的行数，也是输出长度。
 * @tparam K   收缩维长度。
 * @tparam Add 为 true 时累加，否则覆盖。
 * @param[in]  a A[M,K]。
 * @param[in]  x 向量 [K]。
 * @param[out] y 结果 [M]。
 * @pre 必须由整个 block 共同调用，且 @p y 不与输入重叠。
 * @post 返回时结果对 block 内所有线程可见。
 */
template<int M,int K,bool Add=false>
__device__ inline void mv(const float* a,const float* x,float* y) { mm<M,K,1,Add>(a,x,y); }

/**
 * @brief 计算转置矩阵乘向量：y[k] = Σ_m A[k*M+m]·x[m]。
 *
 * 每个 lane 组负责一个输出，组内按收缩维分摊。
 *
 * @tparam M   A 的第二维长度，即收缩维。
 * @tparam K   输出个数，也是 A 的第一维长度。
 * @tparam Add 为 true 时累加，否则覆盖。
 * @param[in]  a A[K,M]，列主序。
 * @param[in]  x 输入向量 [M]。
 * @param[out] y 结果 [K]。
 * @pre 必须由整个 block 共同调用，且 @p y 不与输入重叠。
 * @post 返回时结果对 block 内所有线程可见。
 */
template<int M,int K,bool Add=false>
__device__ inline void mtv(const float* a,const float* x,float* y) {
    static_assert(M>0 && K>0);
    constexpr int W=detail::group_width<M>, outputs=32/W;
    const int lane=threadIdx.x%32, t=lane%W;
    for (int tile=threadIdx.x/32; tile<(K+outputs-1)/outputs; tile+=blockDim.x/32) {
        const int k=tile*outputs+lane/W;
        float sum=0;
        if (k<K) for (int m=t; m<M; m+=W) sum=fmaf(a[k*M+m],x[m],sum);
        sum=detail::group_sum<W>(sum);
        if (t==0 && k<K) detail::store<Add>(y[k],sum);
    }
    __syncthreads();
}

/**
 * @brief 计算两个向量的内积。
 * @tparam K   向量长度。
 * @tparam Add 为 true 时累加到 @p out，否则覆盖。
 * @param[in]  u 左向量 [K]。
 * @param[in]  v 右向量 [K]。
 * @param[out] out 结果 [1]。
 * @pre 必须由整个 block 共同调用。
 * @post 返回时结果对 block 内所有线程可见。
 */
template<int K,bool Add=false>
__device__ inline void dot(const float* u,const float* v,float* out) { mtv<K,1,Add>(u,v,out); }

/**
 * @brief 计算外积：y[m + k*M] = u[m]·v[k]。
 *
 * 没有收缩维，每个输出只需一次乘法，故无需归约。
 *
 * @tparam M   输出行数，也是 @p u 的长度。
 * @tparam K   输出列数，也是 @p v 的长度。
 * @tparam Add 为 true 时累加，否则覆盖。
 * @param[in]  u 左向量 [M]。
 * @param[in]  v 右向量 [K]。
 * @param[out] y 结果 [M*K]，列主序，不得与输入重叠。
 * @pre 必须由整个 block 共同调用。
 * @post 返回时结果对 block 内所有线程可见。
 */
template<int M,int K,bool Add=false>
__device__ inline void outer(const float* u,const float* v,float* y) {
    static_assert(M>0 && K>0);
    for (int i=threadIdx.x; i<M*K; i+=blockDim.x) detail::store<Add>(y[i],u[i%M]*v[i/M]);
    __syncthreads();
}
} // namespace gemm

/// 分组查询注意力：K/V/Q 投影、SDPA 前向与反向。
namespace attention {
/**
 * @brief 计算 K、V 与 Q 投影。
 *
 * K/V 由观测投影，Q 由上一步隐状态的前 @c LSTM_QUERY_DIM 维投影；K/V 每个 KV 头
 * 各得到一块矩阵，Q 每个 Q 头得到一个向量。
 *
 * @tparam C AttnLstmConfig 特化。
 * @param[in]  Wkv     K/V 投影权重，先 K 头后 V 头。
 * @param[in]  Wq      Q 投影权重。
 * @param[in]  observe 观测，作为 K/V 的输入。
 * @param[in]  h_prev  上一步隐状态，作为 Q 的输入。
 * @param[out] k       输出 K，[ATTN_KV_HEADS][OBS_N][ATTN_EMBED_DIM]。
 * @param[out] v       输出 V，布局与 @p k 相同。
 * @param[out] q       输出 Q，[ATTN_Q_HEADS][ATTN_EMBED_DIM]。
 * @pre 必须由整个 block 共同调用；三个输出缓冲互不重叠，且不与输入重叠。
 * @post 返回时三个投影结果对 block 内所有线程可见。
 */
template<class C> __device__ inline void project(const float* Wkv,const float* Wq,
        const float* observe,const float* h_prev,float* k,float* v,float* q) {
    constexpr int E=C::ATTN_EMBED_DIM,D=C::OBS_DIM,M=C::OBS_N,J=C::LSTM_QUERY_DIM;
    constexpr int G=C::ATTN_KV_HEADS,Q=C::ATTN_Q_HEADS;
    // 按 warp 分配任务：K/V 共 2*G 个头，Q 共 Q 个头；头交错排布便于并行投影。
    constexpr int kv_outputs=32/detail::product_width<E,D>, q_outputs=32/detail::product_width<E,J>;
    constexpr int kv_tasks=2*G*((E*M+kv_outputs-1)/kv_outputs), q_tasks=Q*((E+q_outputs-1)/q_outputs);
    for (int task=threadIdx.x/32; task<kv_tasks+q_tasks; task+=blockDim.x/32) {
        if (task<kv_tasks) {
            // 前 G 个任务写 K，后 G 个写 V。
            const int h=task%(2*G);
            float* out=h<G ? k+h*E*M : v+(h-G)*E*M;
            detail::product_tile<E,D,M,false,false>(task/(2*G),Wkv+h*E*D,observe,out);
        } else {
            const int t=task-kv_tasks, h=t%Q;
            detail::product_tile<E,J,1,false,false>(t/Q,Wq+h*E*J,h_prev,q+h*E);
        }
    }
    __syncthreads();
}

/**
 * @brief 计算单个注意力头的 SDPA 前向：softmax(q·kᵀ/√E)·v。
 *
 * 一个 warp 负责一个 Q 头；softmax 先减行最大值再求指数，避免上溢。
 * 只对有效实体归一化；全无效时概率与加权输出均为零。
 *
 * @tparam C AttnLstmConfig 特化。
 * @param[in]  q Q，[ATTN_Q_HEADS][ATTN_EMBED_DIM]。
 * @param[in]  k 每个 KV 头一块 E×OBS_N 的列主序矩阵。
 * @param[in]  v 与 @p k 同布局。
 * @param[in]  mask 首个实体的最后一个特征，步长为 OBS_DIM；零表示无效。
 * @param[out] p 每个 Q 头缓存的概率行，[ATTN_Q_HEADS][OBS_N]；无效位置恒为零。
 * @param[out] o 输出，[ATTN_Q_HEADS][ATTN_EMBED_DIM]，不得与输入重叠。
 * @pre Q/K/V 投影已完成；必须由整个 block 共同调用。
 * @post 返回时概率与输出对 block 内所有线程可见。
 */
template<class C> __device__ inline void forward(const float* q,const float* k,const float* v,const float* mask,float* p,float* o) {
    constexpr int M=C::OBS_N,E=C::ATTN_EMBED_DIM,Q=C::ATTN_Q_HEADS;
    const int lane=threadIdx.x%32;
    const float scale=rsqrtf(float(E));
    for (int h=threadIdx.x/32; h<Q; h+=blockDim.x/32) {
        const int base=(h/C::ATTN_QUERY_N)*M*E;
        float* ph=p+h*M;
        float peak=-CUDART_INF_F;
        for (int j=lane; j<M; j+=32) {
            if (mask[j*C::OBS_DIM]==0.f) { ph[j]=detail::masked_score; continue; }
            float score=0;
            for (int e=0; e<E; ++e) score=fmaf(k[base+j*E+e],q[h*E+e],score);
            ph[j]=score*scale; peak=fmaxf(peak,ph[j]);
        }
        peak=detail::warp_max(peak);
        float sum=0;
        for (int j=lane; j<M; j+=32) {
            ph[j]=mask[j*C::OBS_DIM]!=0.f ? expf(ph[j]-peak) : 0.f;
            sum+=ph[j];
        }
        sum=detail::warp_sum(sum);
        const float inv=sum!=0.f ? 1.f/sum : 0.f;
        for (int j=lane; j<M; j+=32) ph[j]*=inv;
        __syncwarp(); // 下面要跨 lane 读取整行概率，必须先让本 warp 的概率写完
        for (int e=lane; e<E; e+=32) {
            float value=0;
            for (int j=0; j<M; ++j) value=fmaf(v[base+j*E+e],ph[j],value);
            o[h*E+e]=value;
        }
    }
    __syncthreads();
}

/**
 * @brief 计算 SDPA 的反向，输出 dQ、dK、dV。
 *
 * @tparam C AttnLstmConfig 特化。
 * @param[in]  q   前向保存的 Q。
 * @param[in]  k   前向保存的 K。
 * @param[in]  v   前向保存的 V。
 * @param[in]  p   前向保存的概率行。
 * @param[in]  d_o 输出梯度，[ATTN_Q_HEADS][ATTN_EMBED_DIM]。
 * @param[out] dq  输出 dQ，覆盖写，[ATTN_Q_HEADS][ATTN_EMBED_DIM]。
 * @param[out] dk  输出 dK，覆盖写，[ATTN_KV_HEADS][OBS_N][ATTN_EMBED_DIM]。
 * @param[out] dv  输出 dV，布局与 @p dk 相同。
 * @param[out] ds  工作区 [ATTN_Q_HEADS*OBS_N]；进入时内容任意，返回时被覆盖。
 * @pre 必须由整个 block 共同调用；@p ds 与三个输出区互不重叠。
 * @post 返回时三个梯度对 block 内所有线程可见。
 */
template<class C> __device__ inline void backward(const float* q,const float* k,const float* v,const float* p,
        const float* d_o,float* dq,float* dk,float* dv,float* ds) {
    constexpr int M=C::OBS_N,E=C::ATTN_EMBED_DIM,Q=C::ATTN_Q_HEADS,G=C::ATTN_KV_HEADS,R=C::ATTN_QUERY_N;
    const int lane=threadIdx.x%32;
    const float scale=rsqrtf(float(E));
    for (int h=threadIdx.x/32; h<Q; h+=blockDim.x/32) {
        const int base=(h/R)*M*E;
        float dot=0;
        // 先求 dP 与 softmax 反向所需的 Σ dP·P，再由 dP 归一化为 dS。
        for (int j=lane; j<M; j+=32) {
            float dp=0;
            for (int e=0; e<E; ++e) dp=fmaf(v[base+j*E+e],d_o[h*E+e],dp);
            ds[h*M+j]=dp; dot=fmaf(dp,p[h*M+j],dot);
        }
        dot=detail::warp_sum(dot);
        for (int j=lane; j<M; j+=32) ds[h*M+j]=(ds[h*M+j]-dot)*p[h*M+j]*scale;
        __syncwarp();
        for (int e=lane; e<E; e+=32) {
            float sum=0;
            for (int j=0; j<M; ++j) sum=fmaf(k[base+j*E+e],ds[h*M+j],sum);
            dq[h*E+e]=sum;
        }
    }
    __syncthreads(); // 第二段要读其他 warp 写好的 dQ 与 dS
    // 按 KV 元素分工：把同一 KV 头下所有查询头的贡献累加起来。
    for (int i=threadIdx.x; i<G*M*E; i+=blockDim.x) {
        const int g=i/(M*E), j=(i/E)%M, e=i%E;
        float sk=0,sv=0;
        for (int h=g*R; h<(g+1)*R; ++h) {
            sk=fmaf(q[h*E+e],ds[h*M+j],sk);
            sv=fmaf(d_o[h*E+e],p[h*M+j],sv);
        }
        dk[i]=sk; dv[i]=sv; // 每个 KV 元素只有一个写者，无需原子累加
    }
    __syncthreads();
}
} // namespace attention

/// Critic 第一层的池化算子：前向取最大值，反向按 argmax 稀疏累加。
namespace pool {
/**
 * @brief 沿实体轴做最大值池化，并记录获胜实体的下标。
 *
 * 严格大于才替换，因此并列最大时保留下标较小的实体。
 *
 * @tparam R 每个实体的特征数，也是输出长度。
 * @tparam N 实体数，也是池化轴长度。
 * @tparam K 单实体观测维数（掩码步长）。
 * @param[in]  z      投影加偏置后的输入 [N*R]，列主序。
 * @param[in]  mask   首个实体的最后一个观测特征，零表示无效。
 * @param[out] pooled 有效实体的通道最大值 [R]；全无效时为 -1e9f。
 * @param[out] idx    首个获胜实体的下标 [R]；全无效时为 N。
 * @pre 必须由整个 block 共同调用；@p pooled、@p idx 不与 @p z 重叠。
 * @post 返回时结果对 block 内所有线程可见。
 */
template<int R,int N,int K> __device__ inline void forward(const float* z,const float* mask,float* pooled,std::uint32_t* idx) {
    static_assert(R>0 && N>0 && K>0);
    for (int r=threadIdx.x; r<R; r+=blockDim.x) {
        float best=detail::masked_score; int which=N;
        for (int j=0; j<N; ++j) {
            if (mask[j*K]==0.f) continue;
            const float value=z[j*R+r];
            if (which==N || value>best) { best=value; which=j; }
        }
        pooled[r]=best; idx[r]=which;
    }
    __syncthreads();
}

/**
 * @brief 池化反向：按 argmax 把梯度直接累加到权重与偏置。
 *
 * 不展开逐实体的中间梯度：每个权重只被一个观测列贡献，因此可以原地累加。
 *
 * @tparam R 特征数。
 * @tparam K 输入观测的单实体维数。
 * @tparam N 实体数。
 * @param[in]     observe  本步观测 [N*K]。
 * @param[in]     idx      前向记录的 argmax 下标 [R]。
 * @param[in]     d_pooled 池化输出梯度 [R]，须已乘上 Sigmoid 导数。
 * @param[in,out] grad_w   权重梯度 [R*K]，累加而非覆盖。
 * @param[in,out] grad_b   偏置梯度 [R]，累加而非覆盖。
 * @pre 必须由整个 block 共同调用；@p grad_w、@p grad_b 由调用方预先置零。
 * @post 返回时梯度已累加，结果对 block 内所有线程可见。
 */
template<int R,int K,int N> __device__ inline void backward(const float* observe,const std::uint32_t* idx,
        const float* d_pooled,float* grad_w,float* grad_b) {
    static_assert(R>0 && K>0 && N>0);
    for (int i=threadIdx.x; i<R*K; i+=blockDim.x) {
        const int r=i%R;
        if (idx[r]==N) continue; // 全无效：无观测列可读，也不累加偏置。
        grad_w[i]=fmaf(d_pooled[r],observe[idx[r]*K+i/R],grad_w[i]);
        if (i<R) grad_b[r]+=d_pooled[r];
    }
    __syncthreads();
}
} // namespace pool

} // namespace agent_gpu::warp
