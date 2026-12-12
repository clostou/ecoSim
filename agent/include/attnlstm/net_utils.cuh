/**
 * @file net_utils.cuh
 * @brief 提供 AttnLSTM v3 的设备端基础算子与主机端 CUDA 资源封装。
 * @ingroup agent_gpu_attnlstm
 *
 * 设备端部分位于 @c agent_gpu::warp：@c warp::detail 是 warp 归约原语，
 * @c warp::util 是逐元素算子、块内搬运与参数更新，@c warp::genetics 是权重初始化与变异。
 * 主机端部分位于 @c agent_gpu::host_detail，只负责资源获取、传输与随机数编号分配。
 *
 * 设备端函数都按 block 协作实现：@b 必须由整个 block 共同调用，返回时结果对 block 可见。
 */

#pragma once
#include "net_memory.cuh"
#include <cuda_runtime.h>
#include <cuda/atomic>
#include <curand_kernel.h>
#include <atomic>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <limits>
#include <stdexcept>
#include <string>

namespace agent_gpu::warp {
namespace detail {
/// 全掩码，表示 warp 内 32 个 lane 全部参与归约。
constexpr unsigned full = 0xffffffffu;

/**
 * @brief 求整个 warp 内各 lane 的和。
 * @param[in] x 本 lane 贡献的值。
 * @return 全部 32 个 lane 的和，所有 lane 得到相同结果。
 * @pre 只能由同一 warp 内的所有 lane 共同调用。
 */
__device__ __forceinline__ float warp_sum(float x) {
    for (int d=16; d; d/=2) x += __shfl_xor_sync(full,x,d);
    return x;
}

/**
 * @brief 求整个 warp 内各 lane 的最大值。
 * @param[in] x 本 lane 贡献的值。
 * @return 全部 32 个 lane 的最大值，所有 lane 得到相同结果。
 * @pre 只能由同一 warp 内的所有 lane 共同调用。
 */
__device__ __forceinline__ float warp_max(float x) {
    for (int d=16; d; d/=2) x = fmaxf(x,__shfl_xor_sync(full,x,d));
    return x;
}
} // namespace detail

/// 逐元素算子、块内数据搬运与参数更新。
namespace util {
/**
 * @brief 计算 Sigmoid 激活。
 * @param[in] x 任意实数。
 * @return 取值在 (0,1) 区间的激活值。
 */
__device__ __forceinline__ float sigmoid(float x) { return 1.f/(1.f+expf(-x)); }

/**
 * @brief 逐元素加上偏置并做 Sigmoid，结果覆盖写回输入缓冲。
 *
 * @tparam D 元素个数，编译期常量。
 * @param[in,out] h    输入输出缓冲，长度至少 @p D。
 * @param[in]     bias 偏置，长度至少 @p D，与 @p h 不得重叠。
 * @pre 必须由整个 block 共同调用。
 * @post 返回时结果对 block 内所有线程可见。
 */
template<int D> __device__ inline void bias_sigmoid(float* h, const float* bias) {
    for (int r=threadIdx.x; r<D; r+=blockDim.x) h[r]=sigmoid(h[r]+bias[r]);
    __syncthreads();
}

/**
 * @brief 用 Sigmoid 的导数把上游梯度就地缩放。
 *
 * @tparam D 元素个数，编译期常量。
 * @param[in,out] dz 输入输出梯度，长度至少 @p D。
 * @param[in]     h  前向输出（Sigmoid 之后的值），长度至少 @p D。
 * @pre 必须由整个 block 共同调用。
 * @post 返回时结果对 block 内所有线程可见。
 */
template<int D> __device__ inline void sigmoid_backward(float* dz, const float* h) {
    for (int r=threadIdx.x; r<D; r+=blockDim.x) dz[r]*=h[r]*(1.0f-h[r]);
    __syncthreads();
}

/**
 * @brief 整 block 拷贝若干条 POD 记录。
 *
 * 支持含混合成员的记录（如 float 与 @c std::uint32_t）。之所以能按字整体复制，是因为
 * 本模块的记录都由自然对齐的 32 位字组成，尾部填充也算在内。
 *
 * @tparam T 记录类型；大小须为 4 的倍数且对齐不低于 4。
 * @param[out] dst 目标缓冲，可为共享内存或全局内存，长度至少 @p n 条。
 * @param[in]  src 源缓冲，长度至少 @p n 条。
 * @param[in]  n   记录条数。
 * @pre @p dst 与 @p src 不重叠；必须由整个 block 共同调用。
 * @post 返回时拷贝结果对 block 内所有线程可见。
 */
template<class T> __device__ inline void copy(T* dst,const T* src,std::size_t n) {
    static_assert(sizeof(T)%4==0 && alignof(T)>=4);
    auto* d=reinterpret_cast<unsigned char*>(dst);
    const auto* s=reinterpret_cast<const unsigned char*>(src);
    for (std::size_t i=threadIdx.x;i<n*(sizeof(T)/4);i+=blockDim.x) memcpy(d+4*i,s+4*i,4);
    __syncthreads();
}

/**
 * @brief 把一条 Actor 记录的 state 与 weight 搬入共享内存，跳过动量。
 *
 * 共享内存侧可能因对齐在 weight 之前留出比记录侧更大的间隙，搬运时按两侧偏移差平移。
 *
 * @tparam C AttnLstmConfig 特化。
 * @param[out] dst 共享内存基址，对应 @c SharedLayout<C>::ActorFwd 的起点。
 * @param[in]  src 设备端的 Actor 记录。
 * @pre @p dst 与 @p src 来自同一种布局，且起始要求 16 字节对齐。
 * @post 返回时搬运结果对 block 内所有线程可见。
 */
template<class C> __device__ inline void load_actor_prefix(unsigned char* dst,const ActorRecord<C>& src) {
    using R=ActorRecord<C>; using F=typename SharedLayout<C>::ActorFwd;
    constexpr auto src_w=offsetof(R,weight), dst_w=F::weight.offset-F::state.offset;
    constexpr auto bytes=src_w+sizeof(AttnLstmWeights<C>);
    static_assert(offsetof(R,state)==0 && bytes==offsetof(R,momentum) && dst_w>=src_w);
    static_assert(src_w%16==0 && dst_w%16==0 && bytes%16==0);
    const auto* from=reinterpret_cast<const unsigned char*>(&src);
    // 进入 weight 段之后整体平移偏移差，跳过共享内存侧的额外填充。
    for(unsigned off=threadIdx.x*16;off<bytes;off+=blockDim.x*16){
        const auto target=(dst_w==src_w || off<src_w)?off:off+(dst_w-src_w);
        memcpy(dst+target,from+off,16);
    }
    __syncthreads();
}

/**
 * @brief 异步预取一条设备端记录到共享内存。
 *
 * sm_80 及以上使用 @c cp.async，更早的架构退化为同步拷贝。
 *
 * @tparam T 记录类型；sm_80 及以上要求 16 字节对齐且大小为 16 的整数倍。
 * @param[out] dst 共享内存目标。
 * @param[in]  src 全局内存源。
 * @pre 调用方提供两块互不相同的对齐缓冲；必须由整个 block 共同调用。
 * @post 拷贝已提交，但未必完成。
 * @warning 在 wait_prefetch() 返回前读取 @p dst、或复用仍在使用的缓冲，都属于数据竞争。
 */
template<class T> __device__ inline void prefetch(T* dst,const T* src) {
#if __CUDA_ARCH__ >= 800
    static_assert(alignof(T)>=16 && sizeof(T)%16==0);
    auto* d=reinterpret_cast<unsigned char*>(dst);
    const auto* s=reinterpret_cast<const unsigned char*>(src);
    for (int i=threadIdx.x;i<int(sizeof(T)/16);i+=blockDim.x) {
        unsigned addr=static_cast<unsigned>(__cvta_generic_to_shared(d+16*i));
        asm volatile("cp.async.cg.shared.global [%0], [%1], 16;" :: "r"(addr),"l"(s+16*i) : "memory");
    }
    asm volatile("cp.async.commit_group;" ::: "memory");
#else
    copy(dst,src,1);
#endif
}

/**
 * @brief 等待此前提交的预取完成，并同步整个 block。
 * @pre 必须由整个 block 共同调用。
 * @post 预取目标可读，且 block 内所有线程已越过该点。
 */
__device__ inline void wait_prefetch() {
#if __CUDA_ARCH__ >= 800
    asm volatile("cp.async.wait_group 0;" ::: "memory");
#endif
    __syncthreads();
}

/**
 * @brief 把一段参数的梯度累加到线程私有的累加器上。
 *
 * 参数按 @c C::BLOCK_DIM 分片，每个分片内由各线程分头累加；展开分片下标后，
 * 每个累加器都能被静态寻址。
 *
 * @tparam Start 这段参数在整网参数序列中的起始下标。
 * @tparam Count 这段参数的长度。
 * @tparam C     AttnLstmConfig 特化，提供 BLOCK_DIM。
 * @tparam N     累加器数组长度。
 * @tparam F     可调用类型，接收参数下标并返回该参数的梯度贡献。
 * @param[in,out] grad 线程私有的梯度累加器。
 * @param[in]     term 单项梯度。
 * @pre @p grad 的分片方式与 update() 完全一致；只在 block 内单线程视角使用，无需同步。
 */
template<int Start,int Count,class C,int N,class F>
__device__ __forceinline__ void accumulate(float (&grad)[N], F term) {
    constexpr int B=C::BLOCK_DIM;
    #pragma unroll
    for (int k=Start/B;k<=(Start+Count-1)/B;++k) {
        const int j=int(threadIdx.x)+k*B-Start;
        if (unsigned(j)<unsigned(Count)) grad[k]+=term(j);
    }
}

/// 单个权重的设备范围原子引用，用于跨 stream 发布单个 float。
using WeightRef=cuda::atomic_ref<float,cuda::thread_scope_device>;
static_assert(alignof(float)>=WeightRef::required_alignment);

/**
 * @brief 以 relaxed 语义读取一个权重。
 * @param[in] w 设备端权重；调用方须保证其生命周期覆盖本次读取。
 * @return 权重当前值。
 * @note 只保证单个 float 的可见性，不提供整网一致快照。
 */
__device__ inline float load_weight(float& w) { return WeightRef(w).load(cuda::memory_order_relaxed); }

/**
 * @brief 以 relaxed 语义写入一个权重。
 * @param[out] w 设备端权重。
 * @param[in]  x 新值。
 * @pre 同一时刻只有一个属主 stream 写同一个权重；其他 stream 只读。
 * @note 不提供整网一致快照，读取方可能看到新旧混合的值。
 */
__device__ inline void store_weight(float& w,float x) { WeightRef(w).store(x,cuda::memory_order_relaxed); }

/**
 * @brief 对一个网络的全部参数做一次更新，并写回权重与动量。
 *
 * 梯度先按时间窗口折算成均值，再按需做范数裁剪，最后按动量与权重衰减更新。
 * 每个逻辑参数只有一个属主线程，因此写权重无需同步。
 *
 * @tparam C       AttnLstmConfig 特化，提供 @c BLOCK_DIM 与 @c A2C_STEPS。
 * @tparam P       参数总数，编译期常量。
 * @tparam Weights 权重记录类型；权重与动量必须同型。
 * @param[in]     grad     线程私有的梯度累加器，长度覆盖全部参数。
 * @param[in,out] weight   权重记录。
 * @param[in,out] momentum 动量记录，与 @p weight 同布局。
 * @param[in]     scratch  共享内存中的一个 float，用作范数归约的累加器。
 * @param[in]     lr       学习率，须 >= 0。
 * @param[in]     beta     动量系数，取值 [0,1)。
 * @param[in]     decay    权重衰减系数，须 >= 0。
 * @param[in]     clip     梯度范数上限；@c <=0 表示不裁剪。
 * @pre 必须由整个 block 共同调用，且 @p grad 的分片方式与 accumulate() 一致。
 * @post 权重与动量已写回，返回时对 block 内所有线程可见。
 * @note 填充字节既不读也不写；记录内的浮点数组按字节偏移寻址，不做跨数组指针运算。
 * @par Complexity
 * 时间 O(P / BLOCK_DIM)，空间 O(1)（不计传入缓冲）。
 */
template<class C,int P,class Weights> __device__ inline void update(
        float (&grad)[(P+C::BLOCK_DIM-1)/C::BLOCK_DIM],Weights& weight,Weights& momentum,
        float* scratch,float lr,float beta,float decay,float clip) {
    // 把窗口内各步梯度折算成均值，同时累积范数平方（裁剪开启时才有用）。
    float sq=0;
#pragma unroll
    for(int j=0;j<(P+C::BLOCK_DIM-1)/C::BLOCK_DIM;++j) {
        grad[j]*=1.f/C::A2C_STEPS;
        if (clip>0 && int(threadIdx.x)+j*C::BLOCK_DIM<P) sq=fmaf(grad[j],grad[j],sq);
    }
    // 范数在 block 内归约；超过上限时等比缩小，避免更新步长失控。
    float scale=1.f;
    if (clip>0) {
        if (!threadIdx.x) *scratch=0;
        __syncthreads();
        sq=detail::warp_sum(sq);
        if (!(threadIdx.x%32)) atomicAdd(scratch,sq);
        __syncthreads();
        if (*scratch>clip*clip) scale=clip*rsqrtf(*scratch);
    }
    auto* w=reinterpret_cast<unsigned char*>(&weight);
    auto* m=reinterpret_cast<unsigned char*>(&momentum);
#pragma unroll
    for(int j=0;j<(P+C::BLOCK_DIM-1)/C::BLOCK_DIM;++j) {
        int i=int(threadIdx.x)+j*C::BLOCK_DIM;
        if(i<P) {
            auto& param=*reinterpret_cast<float*>(w+i*sizeof(float));
            float vel; memcpy(&vel,m+4*i,4);
            vel=fmaf(beta,vel,scale*grad[j]);
            store_weight(param,fmaf(lr,vel,load_weight(param)*(1.f-lr*decay)));
            memcpy(m+4*i,&vel,4);
        }
    }
    __syncthreads();
}
} // namespace util
} // namespace agent_gpu::warp

namespace agent_gpu {
/// 主机侧实现辅助：错误检查、RAII 资源、同步传输与随机数编号分配。
namespace host_detail {
/**
 * @brief 检查 CUDA 调用结果，失败时抛出异常。
 * @param[in] e  被检查的返回值。
 * @param[in] op 出错时写入异常消息的操作名，不得为空。
 * @throws std::runtime_error 当 @p e 不是 @c cudaSuccess 时抛出，消息含操作名与错误串。
 */
inline void check(cudaError_t e,const char* op) {
    if(e!=cudaSuccess) throw std::runtime_error(std::string(op)+": "+cudaGetErrorString(e));
}

/**
 * @brief 设备内存或锁页主机内存的 RAII 持有者，不可拷贝。
 * @tparam T      元素类型。
 * @tparam Pinned 为 true 时申请锁页主机内存，否则申请设备内存。
 * @par Thread Safety
 * 非线程安全；每个实例只能由其所有者访问，跨线程转移所有权由调用方负责。
 */
template<class T,bool Pinned=false> struct Storage {
    T* p=nullptr;  ///< 缓冲首地址；alloc() 之前为 nullptr。
    Storage()=default; Storage(const Storage&)=delete; Storage& operator=(const Storage&)=delete;
    /**
     * @brief 申请可容纳 @p n 个元素的缓冲。
     * @param[in] n 元素个数；为 0 时仍会发起一次长度为 0 的申请。
     * @throws std::length_error  当 @p n 乘以元素大小会溢出时抛出。
     * @throws std::runtime_error 当 CUDA 申请失败时抛出。
     * @post 成功时 @c p 指向新缓冲，析构时自动释放。
     */
    void alloc(std::size_t n) {
        if(n>std::numeric_limits<std::size_t>::max()/sizeof(T)) throw std::length_error("allocation overflow");
        if constexpr(Pinned) check(cudaMallocHost(&p,n*sizeof(T)),"allocate pinned staging");
        else check(cudaMalloc(&p,n*sizeof(T)),"allocate device storage");
    }
    /// 释放缓冲；@c p 为空时不做任何事。
    ~Storage(){ if(p){ if constexpr(Pinned) cudaFreeHost(p); else cudaFree(p); } }
};

/**
 * @brief 非阻塞 CUDA stream 的 RAII 持有者，不可拷贝。
 * @par Thread Safety
 * 句柄创建与销毁必须在同一线程；stream 上的并发提交由 CUDA 自身保证有序。
 */
struct Stream {
    cudaStream_t s=nullptr;  ///< 非阻塞 stream 句柄。
    Stream(){check(cudaStreamCreateWithFlags(&s,cudaStreamNonBlocking),"create stream");}
    ~Stream(){if(s) cudaStreamDestroy(s);}
    Stream(const Stream&)=delete; Stream& operator=(const Stream&)=delete;
};

/**
 * @brief 从进程级随机数编号空间中预留一段连续编号。
 *
 * 所有句柄、配置与 tick 共享同一个计数器，因此任意两次采样都不会落到同一地址，
 * 结果与提交顺序无关。
 *
 * @param[in] n 需要的编号个数。
 * @return 这段编号的首个编号。
 * @throws std::overflow_error 当剩余编号不足时抛出；此时计数器保持不变。
 * @par Thread Safety
 * 线程安全，可在任意线程并发调用。
 */
inline std::uint64_t reserve_draws(std::uint64_t n) {
    static std::atomic<std::uint64_t> next{0};
    auto first=next.load(std::memory_order_relaxed);
    do {if(n>UINT64_MAX-first) throw std::overflow_error("Philox draw range exhausted");}
    while(!next.compare_exchange_weak(first,first+n,std::memory_order_relaxed));
    return first;
}

/**
 * @brief 同步上传若干对象到设备，返回时数据已对任意 stream 可见。
 *
 * 可分页内存的 H2D 拷贝可能在暂存后、DMA 完成前就返回，因此这里额外同步默认 stream。
 *
 * @tparam T 对象类型。
 * @param[out] dst 设备目标，长度至少 @p n 个对象。
 * @param[in]  src 主机源，长度至少 @p n 个对象。
 * @param[in]  n   对象个数。
 * @throws std::runtime_error 当拷贝或同步失败时抛出。
 */
template<class T> void write(T* dst,const T* src,std::size_t n=1){
    check(cudaMemcpy(dst,src,n*sizeof(T),cudaMemcpyHostToDevice),"upload records");
    check(cudaStreamSynchronize(nullptr),"finish record upload");
}

/**
 * @brief 同步读取若干对象到主机。
 * @tparam T 对象类型。
 * @param[out] dst 主机目标，长度至少 @p n 个对象。
 * @param[in]  src 设备源，长度至少 @p n 个对象。
 * @param[in]  n   对象个数。
 * @throws std::runtime_error 当拷贝失败时抛出。
 * @note 返回即表示数据已到达主机，无需额外同步。
 */
template<class T> void read(T* dst,const T* src,std::size_t n=1){
    check(cudaMemcpy(dst,src,n*sizeof(T),cudaMemcpyDeviceToHost),"read records");
}
} // namespace host_detail

/**
 * @brief 权重变异的参数。
 * @ingroup agent_gpu_attnlstm
 *
 * 每个逻辑标量独立做一次伯努利选择，命中后再叠加高斯噪声；概率或标准差为 0 时
 * 变异完全不生效，表现为直接继承父代。
 */
struct MutationParams {
    float probability=0.f,  ///< 变异概率，取值 [0,1]；默认 0 表示不变异。
        stddev=.01f;        ///< 高斯扰动标准差，须 >= 0。
};

/// 权重初始化与变异。
namespace genetics {
/**
 * @brief 按概率给单个参数叠加高斯扰动。
 *
 * @param[in] x    原始值。
 * @param[in] seed 本次初始化的随机种子。
 * @param[in] key  该参数在随机序列中的下标。
 * @param[in] m    变异参数。
 * @return 变异后的值；未命中变异时原样返回 @p x。
 * @note Xavier 初始化用偏移 0 的四字块，变异从偏移 4 开始，两段随机数不会重叠。
 */
__device__ inline float mutate(float x,std::uint64_t seed,std::uint64_t key,MutationParams m) {
    if(m.probability==0.f || m.stddev==0.f) return x;
    curandStatePhilox4_32_10_t rng;
    curand_init(seed,key,4,&rng);
    if(curand_uniform(&rng)<=m.probability) x=fmaf(m.stddev,curand_normal(&rng),x);
    return x;
}

/**
 * @brief 初始化或继承一段参数，并施加变异。
 *
 * @p fan_in 与 @p fan_out 都非零时用 Xavier-normal 生成初值；偏置段把 @p fan_in 传 0
 * 时默认取零；耦合输入门的偏置段使用下述例外。@p parent 为空表示无父代，否则按原子语义读取父代参数，
 * 即使关闭变异也如此。
 *
 * @tparam ForgetUnits 无父代时，段首需要初始化等效遗忘门偏置的细胞数；其他字段取 0。
 * @tparam Count 参数个数，编译期常量。
 * @param[out] dst         目标参数段，长度 @p Count。
 * @param[in]  parent      父代对应参数段；为空表示不继承。
 * @param[in]  fan_in      输入扇入。
 * @param[in]  fan_out     输出扇出。
 * @param[in]  key         这段参数在本网络中的逻辑起始下标。
 * @param[in]  parent_base 父代在本进程参数空间中的起始下标。
 * @param[in]  seed        随机种子。
 * @param[in]  m           变异参数。
 * @pre 必须由整个 block 共同调用；@p parent 非空时其生命周期须覆盖本次调用。
 */
template<int ForgetUnits=0,int Count> __device__ inline void field(float (&dst)[Count],float* parent,
        int fan_in,int fan_out,std::uint64_t key,std::uint64_t parent_base,std::uint64_t seed,MutationParams m) {
    for(int j=threadIdx.x;j<Count;j+=blockDim.x) {
        float x=0.f;
        if(parent) x=warp::util::load_weight(parent[j]);
        else if(fan_in) {
            curandStatePhilox4_32_10_t rng;curand_init(seed,key+j,0,&rng);
            x=curand_normal(&rng)*sqrtf(2.f/(fan_in+fan_out));
        } else if constexpr (ForgetUnits>0) {
            static_assert(ForgetUnits<=Count);
            if(j<ForgetUnits) {
                // f=1-i：输入门写 -b_f，使 c_t 默认倾向跨窗口缓慢衰减，而非立即清零。
                // 每个细胞沿用出生 seed 和参数序号，不消耗其他字段的随机流。
                curandStatePhilox4_32_10_t rng;curand_init(seed,key+j,0,&rng);
                x=-(1.f+curand_uniform(&rng)); // 等效 b_f 均匀取自 [1,2]
            }
        }
        warp::util::store_weight(dst[j],mutate(x,seed,parent_base+key+j,m));
    }
}

/**
 * @def ECO_INIT_FIELD
 * @brief 展开为一次 field() 调用，完成一个权重段的初始化与变异。
 *
 * 宏在 initialize() 内部定义并在同处使用；文档集中于此，便于查找各参数含义。
 *
 * @param record      目标记录引用（a 或 v）。
 * @param type        记录内的权重类型（AW 或 VW）。
 * @param member      权重段名。
 * @param offset      该记录在 NET_SIZE 中的起始参数下标。
 * @param parent_kind 父代记录数组（actor 或 critic）。
 * @param fanin       输入扇入。
 * @param fanout      输出扇出。
 */

/**
 * @brief 初始化一个新生网络的权重，全部线程共同完成。
 *
 * 递归状态与动量一律清零，不继承父代；权重段按字段逐个初始化或继承并施加变异。
 *
 * @tparam C AttnLstmConfig 特化。
 * @param[out] actor  Actor 记录数组，须覆盖 @p net。
 * @param[out] critic Critic 记录数组，须覆盖 @p net。
 * @param[in]  net    新生网络的扁平槽位下标。
 * @param[in]  parent 父代下标；与 @p net 相同表示无父代，改用 Xavier 初始化。
 * @param[in]  seed   随机种子。
 * @param[in]  m      变异参数。
 * @pre @p net 与 @p parent 均小于容量，且 @p parent 对应记录的权重已初始化。
 * @pre 必须由整个 block 共同调用。
 * @post 权重已就绪，且对 block 内所有线程可见，可进入后续 kernel 阶段。
 */
template<class C> __device__ inline void initialize(ActorRecord<C>* actor,CriticRecord<C>* critic,
        std::size_t net,std::size_t parent,std::uint64_t seed,MutationParams m) {
    auto& a=actor[net]; auto& v=critic[net];
    using AW=AttnLstmWeights<C>; using VW=AttnFcnWeights<C>;
    auto clear=[](auto& obj){
        auto* p=reinterpret_cast<unsigned char*>(&obj);
        for(unsigned j=threadIdx.x;j<sizeof(obj);j+=blockDim.x)p[j]=0;
    };
    clear(a.state);clear(a.momentum);clear(v.momentum);
    constexpr int D=C::CRITIC_HIDDEN_DIM,H=C::LSTM_HIDDEN_DIM,E=C::ATTN_EMBED_DIM;
    // 父代参数空间的起点，作为变异随机子序列的基址，使每个参数有独立且可复现的噪声。
    const auto parent_base=std::uint64_t(parent)*C::NET_SIZE;
    // 逐字段展开：offset 是该字段相对 NET_SIZE 起点的下标，fanin/fanout 决定初值来源。
#define ECO_INIT_FIELD(record,type,member,offset,parent_kind,fanin,fanout) \
    field(record.weight.member,net==parent?nullptr:parent_kind[parent].weight.member,fanin,fanout, \
        offset+offsetof(type,member)/sizeof(float),parent_base,seed,m)
    ECO_INIT_FIELD(a,AW,Wkv,0,actor,C::OBS_DIM,E);
    ECO_INIT_FIELD(a,AW,Wq,0,actor,C::LSTM_QUERY_DIM,E);
    ECO_INIT_FIELD(a,AW,bcat,0,actor,0,0);
    ECO_INIT_FIELD(a,AW,Wico,0,actor,C::LSTM_INPUT_DIM,H); // 三门各自独立初始化
    field<H>(a.weight.bico,net==parent?nullptr:actor[parent].weight.bico,0,0,
             offsetof(AW,bico)/sizeof(float),parent_base,seed,m);
    ECO_INIT_FIELD(a,AW,Wf,0,actor,C::LSTM_OUTPUT_DIM,C::ACT_DIM);
    ECO_INIT_FIELD(a,AW,bf,0,actor,0,0);
    ECO_INIT_FIELD(v,VW,Wc1,C::ACTOR_PARAMS,critic,C::OBS_DIM,D);
    ECO_INIT_FIELD(v,VW,bc1,C::ACTOR_PARAMS,critic,0,0);
    ECO_INIT_FIELD(v,VW,Wc2,C::ACTOR_PARAMS,critic,D+C::INNER_DIM,D);
    ECO_INIT_FIELD(v,VW,bc2,C::ACTOR_PARAMS,critic,0,0);
    ECO_INIT_FIELD(v,VW,Wc3,C::ACTOR_PARAMS,critic,D,D);
    ECO_INIT_FIELD(v,VW,bc3,C::ACTOR_PARAMS,critic,0,0);
    ECO_INIT_FIELD(v,VW,Wc4,C::ACTOR_PARAMS,critic,D,1);
    ECO_INIT_FIELD(v,VW,bc4,C::ACTOR_PARAMS,critic,0,0);
#undef ECO_INIT_FIELD
}
} // namespace genetics
} // namespace agent_gpu
