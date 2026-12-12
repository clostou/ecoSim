/**
 * @file net_host.cuh
 * @brief 提供 AttnLSTM v3 的主机端句柄 AttnLstmHandle 及其提交、租约与调试接口。
 * @ingroup agent_gpu_attnlstm
 *
 * 一个 tick 的调用顺序固定为：begin_step() → acquire_input()/InputLease::submit()
 * → acquire_output()/OutputLease::release() → end_step()（或 cancel_step()）。
 * 每个 IO lane 持有独立的非阻塞 stream 与事件，因此前一个 tick 的结果可以与下一个 tick 的
 * 提交重叠。设备端权重与计数不镜像到主机，主机只维护生命周期与提交状态。
 */

#pragma once
#include "net_kernel.cuh"
#include <algorithm>
#include <array>
#include <cmath>
#include <cstring>
#include <limits>
#include <new>
#include <type_traits>
#include <stdexcept>
#include <vector>

namespace agent_gpu {

/**
 * @brief 表示车道或输出暂时不可用：调用方先回收已借出的资源再重试。
 * @ingroup agent_gpu_attnlstm
 *
 * 继承 std::logic_error，重试同一个调用不会成功：必须先释放输出，或提交/放弃输入。
 */
class NeedCollect : public std::logic_error {
public:
    using std::logic_error::logic_error;
};

/**
 * @brief 一组 AttnLSTM 网络的 GPU 句柄，负责按块提交、异步取回与状态查询。
 * @ingroup agent_gpu_attnlstm
 *
 * 句柄拥有全部设备端存储（权重、动量、缓存环、调度窗口与 IO 缓冲），析构时释放。
 * 借出的 InputLease、OutputLease 与 Debug 只是临时视图：生命周期不得超过句柄，
 * 且必须在同一 CPU 线程内使用。
 *
 * @tparam Config AttnLstmConfig 特化，决定维度、布局与 IO 大小。
 * @tparam HostInput 锁页输入记录，字段类型和偏移须与本配置的原生输入一致。
 * @tparam HostCtrl 锁页控制记录，字段类型和偏移须与本配置的原生控制记录一致。
 * @tparam HostOutput 锁页输出记录，字段类型和偏移须与本配置的原生输出一致。
 *
 * @invariant 任一时刻最多有一个进行中的 tick；同一车道上输入租约与输出租约互斥。
 *
 * @par Thread Safety
 * 非线程安全。只允许单个 CPU 线程提交，同一句柄不得被多个线程并发调用，
 * 也不得在借出租约期间由其他线程改变 CUDA 设备上下文。
 *
 * @warning CUDA 调用失败后句柄进入不可用状态，此后只能析构。
 */
template<class Config=DefaultConfig, class HostInput=AttnInput<Config>,
         class HostCtrl=AttnCtrl<Config>, class HostOutput=AttnOutput<Config>>
class AttnLstmHandle {
    // 常用类型的短别名：配置、布局、IO 布局与各类记录。
    using C=Config; using Layout=SharedLayout<C>; using IO=IoLayout<C>;
    using NativeInput=AttnInput<C>; using NativeCtrl=AttnCtrl<C>; using NativeOutput=AttnOutput<C>;
    using Win=AttnWindow;
    template<class H,class D> static constexpr bool wire_record=
        std::is_standard_layout_v<H> && std::is_trivial_v<H> && sizeof(H)==sizeof(D) && alignof(H)==alignof(D);
    static_assert(wire_record<HostInput,NativeInput> && wire_record<HostCtrl,NativeCtrl> &&
                  wire_record<HostOutput,NativeOutput>, "incompatible pinned record layout");
#define ECO_NET_WIRE_FIELD(H,D,f) static_assert(offsetof(H,f)==offsetof(D,f) && \
    std::is_same_v<decltype(H::f),decltype(D::f)>, "incompatible pinned field: " #f)
    ECO_NET_WIRE_FIELD(HostCtrl,NativeCtrl,reward);
    ECO_NET_WIRE_FIELD(HostCtrl,NativeCtrl,command);
    ECO_NET_WIRE_FIELD(HostCtrl,NativeCtrl,net_index);
    ECO_NET_WIRE_FIELD(HostCtrl,NativeCtrl,seed);
    ECO_NET_WIRE_FIELD(HostInput,NativeInput,observe);
    ECO_NET_WIRE_FIELD(HostInput,NativeInput,inner);
    ECO_NET_WIRE_FIELD(HostOutput,NativeOutput,act);
#undef ECO_NET_WIRE_FIELD
    using AW=AttnLstmWeights<C>; using VW=AttnFcnWeights<C>;
    using AR=ActorRecord<C>; using VR=CriticRecord<C>;
    using AC=AttnLstmCache<C>; using VC=AttnFcnCache<C>;
    template<class T> using Device=host_detail::Storage<T>;
    static constexpr int S=C::SLOT_LENGTH,B=C::BLOCK_DIM,N=C::A2C_STEPS;
    /// 一个输入块（一条满 lane）容纳的网络数。
    static constexpr std::size_t chunk=IO::NETS;
public:
    /**
     * @brief 句柄的初始参数集合。
     *
     * 默认值适用于常规训练；构造时会由 configure() 校验，越界抛出 std::invalid_argument。
     */
    struct Params {
        SamplingParams sampling{42,.1f,.01f,1.f};  ///< 动作采样参数。
        OptimizerParams actor{1e-5f,.9f,0,0},      ///< Actor 优化器参数。
            critic{1e-5f,.9f,0,0};                 ///< Critic 优化器参数。
        float gamma=.99f,                          ///< 折扣因子。
            lambda=.95f;                           ///< GAE 的偏差-方差权衡系数。
        MutationParams mutation{};                 ///< 新生网络的变异参数。
    };
    /**
     * @brief 一次提交的凭证，用于换回同一次提交的输出。
     *
     * 票据只在签发它的 tick 内有效：acquire_output(Ticket t) 会核对句柄与纪元，
     * 过期或来自其他句柄的票据一律被拒绝。
     */
    struct Ticket {
        const AttnLstmHandle* owner=nullptr;  ///< 签发票据的句柄。
        std::uint64_t tick=0;                 ///< 签发时的 tick 纪元。
        std::size_t lane=0,                   ///< 承载本次提交的 lane。
            first=0;                          ///< 本块首个网络的全局下标。
    };
    /**
     * @brief 某个网络在某一时刻的完整状态拷贝。
     *
     * 各字段都是值拷贝，读出后与设备端状态不再关联。
     */
    struct Snapshot {
        AR actor;    ///< Actor 记录（权重、动量与递归状态）。
        VR critic;   ///< Critic 记录（权重与动量）。
        Win window;  ///< 调度窗口。
    };
private:
    // 车道级事件的 RAII 持有者。关闭计时：只用于判断流进度，不读取耗时。
    struct Event {
        cudaEvent_t e{};
        Event(){host_detail::check(cudaEventCreateWithFlags(&e,cudaEventDisableTiming),"create lane event");}
        ~Event(){cudaEventDestroy(e);}
        Event(const Event&)=delete;
    };
    // 一次提交的范围：first 为全局首槽，n 为本批网络数，np 为补齐到槽位后的数量。
    struct Result {std::size_t first=0,n=0,np=0;};
    // 一条提交车道：设备缓冲 + 锁页主机缓冲 + 一个 stream + 两个事件。
    // reading_input：H2D 未完成，主机缓冲暂不可重写；input_held：主机持有输入租约；
    // front_valid/out_held：输出已就绪或已借出；next_valid：后继提交在该车道排队。
    struct Lane {
        Device<unsigned char> dev; host_detail::Storage<unsigned char,true> host;
        host_detail::Stream stream; Event h2d,done;
        bool reading_input=false,input_held=false,front_valid=false,out_held=false,next_valid=false;
        Result front{},next{};
        std::size_t first=0,n=0,padded=0; // 本次输入/启动的范围，与 front 无关
        HostCtrl* controls=nullptr;
        HostInput* inputs=nullptr;
        HostOutput* outputs=nullptr;
        Lane(){
            dev.alloc(IO::TOTAL);host.alloc(IO::TOTAL);
            host.p=::new (host.p) unsigned char[IO::TOTAL];
            outputs=::new (host.p+IO::OUTPUT_OFF) HostOutput[chunk];
        }
        // 输入偏移随尾块长度变化。仅在前一次 H2D 完成后重建两个无初始化的数组。
        void bind_inputs(std::size_t np){
            controls=::new (host.p) HostCtrl[np];
            inputs=::new (host.p+IO::input_offset(np)) HostInput[np];
        }
    };
    // 网络总数，以及按槽位数向上取整后的分配容量。
    std::size_t num_networks,capacity;
    // 设备端长期数组：记录、缓存环、窗口与三个观测环。
    Device<AR> actors; Device<VR> critics; Device<AC> cache_a; Device<VC> cache_v;
    Device<Win> windows; Device<float> rewards,values,advantages;
    // 提交车道组，每车道独立 stream 与事件。
    std::array<Lane,C::IO_BUFFERS> lanes;
    // 当前参数，以及本 tick 预留的 Philox 起始编号。
    Params params{}; std::uint64_t tick_base=0;
    // active：tick 已开始未结束；resident：调试用的常驻批次已上传。
    bool active=false,resident=false;
    // 启动哪些阶段：prepare 含窗口、bootstrap 与 GAE；forwards/backwards 为组合；
    // all 为全部；其余 *_only 只跑单个阶段，供调试接口逐段驱动。
    enum Stage {prepare,forwards,backwards,all,window_only,bootstrap_only,gae_only,cf_only,af_only,cb_only,ab_only};
    // 生命周期镜像，与设备端窗口的 status 保持一致；命令只从 CPU 下发。
    std::vector<NetStatus> status;
    // 纪元标记：登记本 tick 内已新生、被引用为父代与已认领的块，避免每个稀疏 tick 做 O(max_nets) 扫描。
    std::vector<std::uint64_t> newborn,parent,claimed;
    // 当前 tick 纪元，以及句柄是否因 CUDA 失败而不可用。
    std::uint64_t epoch=0; bool broken=false;

    // 纪元号用作“本 tick 已处理”的标记，因此溢出直接报错而不是回绕。
    void advance_epoch(){
        if(epoch==UINT64_MAX)throw std::overflow_error("step epoch exhausted");
        ++epoch;
    }

    // 网络数必须为正；零或负数属于调用方错误。
    static std::size_t valid_size(int n){
        if(n<=0)throw std::invalid_argument("invalid population");
        return std::size_t(n);
    }
    // 尾块补齐到槽位长度；补出的槽位保持 DEAD，不参与计算。
    static std::size_t round_slot(std::size_t n){return (n+S-1)/S*S;}
    // 下标越界属于调用方错误，抛出 std::out_of_range。
    void index(int i)const{
        if(i<0||std::size_t(i)>=num_networks)throw std::out_of_range("net index");
    }
    // 要求句柄可用且没有进行中的 tick；同步类操作都先经过这里。
    void idle()const{
        if(broken)throw std::runtime_error("unusable CUDA handle");
        if(active)throw std::logic_error("finish or cancel the current tick first");
    }
    // 同步所有车道，使设备端状态对主机可见。
    void sync(){
        for(auto& l:lanes)host_detail::check(cudaStreamSynchronize(l.stream.s),"finish network stream");
    }
    // 优化器参数越界会破坏训练过程，因此统一在应用前拒绝。
    static void check_opt(OptimizerParams p){
        if(!(p.lr>=0 && p.beta>=0 && p.beta<1 && p.weight_decay>=0) ||
           !std::isfinite(p.lr)||!std::isfinite(p.weight_decay)||!std::isfinite(p.clip_norm))
            throw std::invalid_argument("invalid optimizer");
    }
    // 每个网络每个动作维各需一个独立编号，因此按 num_networks*ACT_DIM 预留。
    void reserve_tick(){tick_base=host_detail::reserve_draws(std::uint64_t(num_networks)*C::ACT_DIM);}
    // 本 tick 该槽位是否按新生处理：未被丢弃，且已是 NEW 或被显式初始化。
    static bool birth(NetStatus s,const HostCtrl& c){
        return c.command!=NetCommand::discard && (s==NetStatus::NEW||c.command==NetCommand::initialize);
    }

    // 提交前的纯校验：只读状态、不记账，因此失败后可以改正并重新提交（命令尚未下发）。
    // 覆盖同一块内部以及本 tick 先前已接受块之间的父子冲突，两种到达顺序都能发现。
    void validate(std::size_t first,std::size_t n,const HostCtrl* ctrl) const {
        for(std::size_t i=0;i<n;++i){
            auto net=first+i;const auto& c=ctrl[i];
            if(c.command!=NetCommand::none && c.command!=NetCommand::initialize && c.command!=NetCommand::discard)
                throw std::invalid_argument("unknown net command");
            if(!birth(status[net],c))continue;
            if(parent[net]==epoch)throw std::invalid_argument("a referenced parent cannot be born this tick");
            if(c.net_index==-1 || c.net_index==int(net))continue;
            index(c.net_index); const auto p=std::size_t(c.net_index);
            if(newborn[p]==epoch || (p>=first && p<first+n && birth(status[p],ctrl[p-first])))
                throw std::invalid_argument("parent and offspring cannot both initialize this tick");
        }
    }
    // 通过校验后才记账：登记新生与父代引用，并同步生命周期镜像。
    void mark(std::size_t first,std::size_t n,const HostCtrl* ctrl){
        for(std::size_t i=0;i<n;++i){
            auto net=first+i;const auto& c=ctrl[i];
            if(birth(status[net],c)){
                newborn[net]=epoch;
                // 父代引用记在本 tick 的 parent 标记上，供同 tick 内的冲突检测使用。
                if(c.net_index>=0 && c.net_index!=int(net))parent[c.net_index]=epoch;
                status[net]=NetStatus::ACTIVE;
            }
            else if(c.command==NetCommand::discard)status[net]=NetStatus::DEAD;
        }
    }
    // 推进纪元即可让上一轮标记全部失效，无需逐项清除。
    void clear_marks(){advance_epoch();}

    // 把控制与输入记录打包进车道的锁页缓冲并异步上传。
    // 尾部填充槽位写入 discard 命令与全零输入，使设备端按 DEAD 处理。
    void pack(Lane& l,const HostInput* in,const HostCtrl* ctrl){
        auto* buf=l.host.p;const auto np=l.padded,n=l.n;
        std::memcpy(l.controls,ctrl,n*sizeof(HostCtrl));
        auto* controls=l.controls;
        for(auto i=n;i<np;++i)controls[i]={0,NetCommand::discard,-1,0};
        std::memcpy(l.inputs,in,n*sizeof(HostInput));
        std::memset(l.inputs+n,0,(np-n)*sizeof(HostInput));
        host_detail::check(cudaMemcpyAsync(l.dev.p,buf,IO::output_offset(np),cudaMemcpyHostToDevice,l.stream.s),
                           "packed H2D ctrl + inputs");
    }

    // 在车道的 stream 上按阶段启动 kernel：grid 由补齐后的槽位数决定，
    // 每个 block 使用对应阶段的共享内存大小。阶段顺序保证 GAE 消费的是更新前的价值。
    void launch(Lane& l,Stage phase,OptimizerParams ap,OptimizerParams vp){
        auto* dev=l.dev.p; auto np=l.padded;
        NetBatch<C> b{actors.p,critics.p,cache_a.p,cache_v.p,windows.p,reinterpret_cast<const NativeCtrl*>(dev),
            rewards.p,values.p,advantages.p,reinterpret_cast<const NativeInput*>(dev+IO::input_offset(np)),
            reinterpret_cast<NativeOutput*>(dev+IO::output_offset(np)),tick_base,l.first};
        auto s=l.stream.s;unsigned grid=unsigned(np/S);
        const bool prep=phase==all||phase==prepare, bwd=phase==all||phase==backwards, fwd=phase==all||phase==forwards;
        // 准备阶段：推进窗口与计数、算 bootstrap 价值、算 GAE。
        if(prep||phase==window_only) window_kernel<Config><<<grid,B,Layout::window_stage.total,s>>>(b,params.mutation);
        if(prep||phase==bootstrap_only)
            critic_forward_kernel<Config><<<grid,B,Layout::critic_forward.total,s>>>(b,true);
        if(prep||phase==gae_only) gae_kernel<Config><<<grid,B,Layout::gae.total,s>>>(b,params.gamma,params.lambda);
        // 反向后于前向：先消费窗口内的旧缓存与旧价值，再刷新价值环。
        if(bwd||phase==cb_only) critic_backward_kernel<Config><<<grid,B,Layout::critic_backward.total,s>>>(b,vp);
        if(bwd||phase==ab_only) actor_backward_kernel<Config><<<grid,B,Layout::actor_backward.total,s>>>(b,ap);
        // 前向阶段：先算 critic 价值，再推进 actor 状态并采样动作。
        if(fwd||phase==cf_only) critic_forward_kernel<Config><<<grid,B,Layout::critic_forward.total,s>>>(b,false);
        if(fwd||phase==af_only)
            actor_forward_kernel<Config><<<grid,B,Layout::actor_forward.total,s>>>(b,params.sampling);
        host_detail::check(cudaGetLastError(),"launch v3 stages");
    }

    // 排入一次结果拷回，并把它设为本车道的 front。
    // 设备侧按本批补齐长度定位输出区，主机侧固定用满块偏移，因此与后继满块提交不重叠。
    void enqueue_output(Lane& l,Result r){
        host_detail::check(cudaMemcpyAsync(l.outputs,l.dev.p+IO::output_offset(r.np),
            r.n*sizeof(HostOutput),cudaMemcpyDeviceToHost,l.stream.s),"return actions");
        host_detail::check(cudaEventRecord(l.done.e,l.stream.s),"record output ready");
        l.front=r;l.front_valid=true;
    }

    // 释放车道 front；若已有排队的后继提交，立即补排它的拷回。
    void release_front(std::size_t j){
        auto& l=lanes[j];
        l.out_held=false;l.front_valid=false;
        // 后继提交已就绪：立即补排它的拷回；失败则句柄作废。
        if(l.next_valid){try{enqueue_output(l,l.next);l.next_valid=false;}catch(...){broken=true;throw;}}
    }

    // 要求句柄可用且处于进行中的 tick；过期租约与重复结束都依赖这条检查。
    void usable()const{
        if(broken)throw std::runtime_error("destroy handle after CUDA failure");
        if(!active)throw std::logic_error("begin a step first");
    }

    // 输入租约的有效性：纪元未变、输入仍被持有、块首下标一致。
    void check_input(std::uint64_t e,std::size_t j,std::size_t first)const{
        usable();
        auto& l=lanes[j];
        if(e!=epoch||!l.input_held||l.first!=first)throw std::logic_error("expired input lease");
    }

    /**
     * @brief 提交一条 lane 上的输入：校验、下发命令、启动全部阶段并登记提交。
     *
     * 顺序很重要：先校验（无副作用），再补填充槽位，然后 H2D 与清零异步下发，
     * 最后启动 kernel。若该 lane 已有未取的输出，本次结果转为排队状态。
     * @param e     提交时的 tick 纪元。
     * @param j     lane 下标。
     * @param first 本块首个网络的全局下标。
     * @return 提交票据。
     */
    Ticket commit(std::uint64_t e,std::size_t j,std::size_t first){
        check_input(e,j,first);
        auto& l=lanes[j];
        auto* c=l.controls;
        validate(first,l.n,c);
        // 填充槽位下达 discard，并清零其输入，避免读到上一 tick 的残值。
        for(auto i=l.n;i<l.padded;++i)c[i]={0,NetCommand::discard,-1,0};
        auto outoff=IO::output_offset(l.padded);
        std::memset(l.inputs+l.n,0,(l.padded-l.n)*sizeof(HostInput));
        try{
            host_detail::check(cudaMemcpyAsync(l.dev.p,l.host.p,outoff,cudaMemcpyHostToDevice,l.stream.s),
                               "submit pinned records");
            // h2d 事件标记主机缓冲何时可被下一次提交重写。
            host_detail::check(cudaEventRecord(l.h2d.e,l.stream.s),"record input reusable");l.reading_input=true;
            host_detail::check(cudaMemsetAsync(l.dev.p+outoff,0,l.n*sizeof(HostOutput),l.stream.s),
                               "clear inactive actions");
            launch(l,all,params.actor,params.critic);
            Result r{first,l.n,l.padded};
            if(l.front_valid){l.next=r;l.next_valid=true;}else enqueue_output(l,r);
        }catch(...){broken=true;throw;}
        mark(first,l.n,c);l.input_held=false;
        return {this,epoch,j,first};
    }

    /**
     * @brief 校验并应用一组运行参数。
     *
     * 采样标准差下限与衰减、变异概率与标准差、折扣与 GAE 系数都必须在有效区间内；
     * 优化器参数另外检查。校验通过后整体覆盖当前参数。
     * @param p 新的参数。
     */
    void configure(const Params& p){
        idle();
        auto s=p.sampling;auto m=p.mutation;
        // 采样：标准差初值、下限必须为正，衰减系数落在 (0,1]；变异：概率落在 [0,1]、
        // 标准差非负；折扣与 GAE 系数都落在 [0,1]。
        if(!std::isfinite(s.sigma0)||s.sigma0<=0||!std::isfinite(s.sigma_min)||s.sigma_min<=0
           ||!(s.decay>0&&s.decay<=1)
           ||!(m.probability>=0&&m.probability<=1)||!std::isfinite(m.stddev)||m.stddev<0
           ||!(p.gamma>=0&&p.gamma<=1&&p.lambda>=0&&p.lambda<=1))
            throw std::invalid_argument("invalid simulation parameters");
        check_opt(p.actor);
        check_opt(p.critic);
        params=p;
    }
public:
    /**
     * @brief 分配设备端存储，并把全部网络置为 DEAD。
     *
     * @param[in] max_nets 网络数上限，只决定容量，与存活实体数无关。
     * @param[in] options  初始参数，构造时立即校验。
     * @throws std::invalid_argument 当 @p max_nets 非正或参数越界时抛出。
     * @throws std::runtime_error 当 CUDA 资源申请或同步失败时抛出。
     * @post 句柄可直接 begin_step()；所有网络状态为 DEAD、窗口为零。
     * @par Complexity
     * 时间 O(max_nets)，一次性分配与清零。
     */
    explicit AttnLstmHandle(int max_nets,const Params& options=Params{}):
        num_networks(valid_size(max_nets)),capacity(round_slot(num_networks)),
        status(max_nets,NetStatus::DEAD),newborn(max_nets),parent(max_nets),claimed((num_networks+chunk-1)/chunk){
        configure(options);
        // 长期数组：记录、缓存环、窗口与三个观测环。
        actors.alloc(capacity);critics.alloc(capacity);
        cache_a.alloc(capacity*N);cache_v.alloc(capacity*N);
        rewards.alloc(capacity*N);values.alloc(capacity*(N+1));
        advantages.alloc(capacity*N);windows.alloc(capacity);
        // 权重与记录清零，窗口显式写成 DEAD，保证未提交的网络也不会被计算。
        auto s=lanes[0].stream.s;
        host_detail::check(cudaMemsetAsync(actors.p,0,capacity*sizeof(AR),s),"zero actor");
        host_detail::check(cudaMemsetAsync(critics.p,0,capacity*sizeof(VR),s),"zero critic");
        std::vector<Win> w(capacity,Win{0,0,0,0,NetStatus::DEAD});
        host_detail::write(windows.p,w.data(),capacity);
        host_detail::check(cudaStreamSynchronize(s),"reserve net storage");
    }
    AttnLstmHandle(const AttnLstmHandle&)=delete;
    AttnLstmHandle& operator=(const AttnLstmHandle&)=delete;
    /// @brief 等待所有车道结束后释放设备端存储。
    /// @warning 必须保证所有租约与 Debug 视图先于句柄销毁；析构不抛异常。
    ~AttnLstmHandle(){for(auto& l:lanes)cudaStreamSynchronize(l.stream.s);}

    /**
     * @brief 对一条车道锁页缓冲的借用权，用于填写本块的控制与输入记录。
     *
     * 租约期间该车道不会被再次分配。submit() 之后租约失效；若未提交就析构，
     * 等价于调用 abandon()，不会产生任何设备访问。
     *
     * @invariant 任一时刻最多持有一个有效租约；移动到另一对象后源对象失效。
     *
     * @par Thread Safety
     * 非线程安全，只能在取得它的线程内使用。
     *
     * @warning submit() 之后主机缓冲随时可能被后续提交覆盖，不应继续持有裸指针。
     */
    class InputLease {
        friend class AttnLstmHandle;
        AttnLstmHandle* h; std::uint64_t e;
        std::size_t j,first,n;
        // 取得租约时的纪元与块范围，之后由 valid() 反复核对。
        InputLease(AttnLstmHandle& owner,std::size_t lane):
            h(&owner),e(h->epoch),j(lane),first(h->lanes[j].first),n(h->lanes[j].n){}
        // 要求租约仍被持有且对应的 tick 仍然有效。
        void valid()const{
            if(!h)throw std::logic_error("consumed input lease");
            h->check_input(e,j,first);
        }
    public:
        InputLease(const InputLease&)=delete;
        /// @brief 转移租约所有权。
        /// @param[in,out] x 源租约；返回后不再持有任何资源。
        InputLease(InputLease&& x)noexcept:h(x.h),e(x.e),j(x.j),first(x.first),n(x.n){x.h=nullptr;}
        /// @brief 未提交则自动放弃本块，不产生设备访问。
        ~InputLease(){abandon();}
        /// @brief 取得输入记录区。
        /// @return 指向长度 count() 的输入数组；写入后必须在 submit() 前完成。
        /// @pre 租约仍有效。
        HostInput* inputs()const{
            valid();
            return h->lanes[j].inputs;
        }
        /// @brief 取得控制记录区。
        /// @return 指向长度 count() 的控制数组，字段语义见 AttnCtrl。
        /// @pre 租约仍有效。
        HostCtrl* controls()const{
            valid();
            return h->lanes[j].controls;
        }
        /// @brief 返回本块实际提交的网络数。
        /// @return 网络数，不含尾部填充槽位。
        std::size_t count()const{return n;}
        /// @brief 返回本块的块编号。
        /// @return 全局块下标，等于首个网络下标除以块容量。
        std::size_t block_id()const{return first/chunk;}
        /// @brief 提交本块：校验命令、下发数据并启动全部阶段。
        /// @return 用于 acquire_output(Ticket) 的票据。
        /// @pre 租约有效，且本块在本 tick 内未被提交过。
        /// @throws std::invalid_argument 当控制记录非法或父子关系冲突时抛出。
        /// @throws std::runtime_error 当 CUDA 拷贝或启动失败时抛出；此后句柄不可用。
        /// @post 租约失效，@p h 变为空。
        Ticket submit(){
            valid();
            auto t=h->commit(e,j,first);
            h=nullptr;
            return t;
        }
        /// @brief 放弃本块：归还车道并释放块占用标记，不产生设备访问。
        /// @post 租约失效；本块可在同一 tick 内重新认领。
        void abandon()noexcept{
            if(h && h->active && h->epoch==e && h->lanes[j].input_held){
                h->lanes[j].input_held=false;
                h->claimed[first/chunk]=0;
            }
            h=nullptr;
        }
    };

    /**
     * @brief 对一条车道已就绪输出的借用权，数据已拷回锁页缓冲。
     *
     * 析构或 release() 会归还车道，使排队中的后继结果得以继续拷回。
     *
     * @par Thread Safety
     * 非线程安全，只能在取得它的线程内使用。
     *
     * @warning 租约过期（tick 结束或纪元改变）后 data() 会抛异常，不要缓存其指针。
     */
    class OutputLease {
        friend class AttnLstmHandle;
        AttnLstmHandle* h; std::uint64_t e;
        std::size_t j,first,n;
        // 记录输出所属的纪元与范围；data() 读取固定满块偏移处的拷回结果。
        OutputLease(AttnLstmHandle& owner,std::size_t lane):
            h(&owner),e(h->epoch),j(lane),first(h->lanes[j].front.first),n(h->lanes[j].front.n){}
    public:
        OutputLease(const OutputLease&)=delete;
        /// @brief 转移租约所有权。
        /// @param[in,out] x 源租约；返回后不再持有任何资源。
        OutputLease(OutputLease&& x)noexcept:h(x.h),e(x.e),j(x.j),first(x.first),n(x.n){x.h=nullptr;}
        // release() 可能因继续拷回失败而弄坏句柄，析构时不再向外抛。
        ~OutputLease(){try{release();}catch(...){/* release_front poisoned the handle */}}
        /// @brief 取得输出记录区。
        /// @return 指向长度 count() 的动作数组，只在租约有效期内可读。
        /// @throws std::logic_error 当租约已过期或句柄已结束 tick 时抛出。
        const HostOutput* data()const{
            if(!h||!h->active||h->epoch!=e)throw std::logic_error("expired output lease");
            return h->lanes[j].outputs;
        }
        /// @brief 返回本块实际提交的网络数。
        /// @return 网络数，不含尾部填充槽位。
        std::size_t count()const{return n;}
        /// @brief 返回本块的块编号。
        /// @return 全局块下标。
        std::size_t block_id()const{return first/chunk;}
        /// @brief 归还车道，并补排排队中的后继结果。
        /// @post 本对象不再可用；重复调用无副作用。
        void release(){
            auto* owner=h;
            h=nullptr;
            if(owner&&owner->active&&owner->epoch==e)owner->release_front(j);
        }
    };

    /// @brief 开始一个 tick：结束上一个常驻批次、预留采样编号并推进纪元。
    /// @pre 没有进行中的 tick，句柄仍可用。
    /// @throws std::logic_error 当已有 tick 未结束时抛出。
    /// @throws std::runtime_error 当句柄已因 CUDA 失败而不可用时抛出。
    /// @post 本 tick 内可以认领输入块，且采样编号已唯一预留。
    void begin_step(){
        idle();
        if(resident)sync();
        resident=false;
        reserve_tick();
        advance_epoch();
        active=true;
    }

    /**
     * @brief 取得某一块的输入租约。
     *
     * 优先分配完全空闲的车道；无空闲时才把本块排到未读输出之后形成流水线。
     * 车道若仍有 H2D 在途，会先等待其完成，避免覆盖主机缓冲。
     *
     * @param[in] block_id 块编号，取值 [0, ceil(num_networks/chunk))。
     * @return 输入租约；未提交就析构等价于放弃本块。
     * @pre 已调用 begin_step()，且本块在本 tick 内未被认领。
     * @throws std::out_of_range   当 @p block_id 越界时抛出。
     * @throws std::invalid_argument 当本块在本 tick 内重复认领时抛出。
     * @throws NeedCollect 当所有车道都被占用时抛出；先回收租约再重试。
     */
    InputLease acquire_input(int block_id){
        usable();
        if(block_id<0||std::size_t(block_id)>=claimed.size())throw std::out_of_range("block id");
        if(claimed[block_id]==epoch)throw std::invalid_argument("duplicate block in step");
        // 先找完全空闲的 lane，再考虑把后继提交排到未读输出之后。
        for(int pass=0;pass<2;++pass)
        for(std::size_t j=0;j<lanes.size();++j){
            auto& l=lanes[j];
            if(l.input_held||l.next_valid||(!pass&&l.front_valid))continue;
            // 主机缓冲可能仍被上一次 H2D 读取，必须等 h2d 事件才能重写。
            if(l.reading_input){
                host_detail::check(cudaEventSynchronize(l.h2d.e),"wait for pinned input");
                l.reading_input=false;
            }
            l.first=std::size_t(block_id)*chunk;
            l.n=std::min(chunk,num_networks-l.first);
            l.padded=round_slot(l.n);
            l.bind_inputs(l.padded);
            l.input_held=true;claimed[block_id]=epoch;
            return InputLease(*this,j);
        }
        throw NeedCollect("release an output or submit/abandon an input before requesting another");
    }

    /**
     * @brief 用提交票据取回对应提交的输出。
     *
     * 同一车道上更早的输出必须先释放，否则拷回区会被覆盖。
     *
     * @param[in] t 由 submit() 返回的票据。
     * @return 输出租约，数据已拷回锁页缓冲。
     * @pre 票据属于本句柄、本 tick，且对应车道的输出已就绪。
     * @throws std::invalid_argument 当票据来自其他句柄或已过期时抛出。
     * @throws NeedCollect 当本车道还有更早的输出未释放时抛出。
     * @throws std::logic_error 当输出不可用或已被借出时抛出。
     */
    OutputLease acquire_output(Ticket t){
        usable();
        if(t.owner!=this||t.tick!=epoch||t.lane>=lanes.size())throw std::invalid_argument("foreign/expired ticket");
        auto& l=lanes[t.lane];
        // 本 lane 还有更早的输出没被取走时，必须先释放它，否则拷回区会被覆盖。
        if(l.next_valid && l.next.first==t.first)throw NeedCollect("release the preceding output on this lane first");
        if(!l.front_valid||l.front.first!=t.first||l.out_held)
            throw std::logic_error("output unavailable or already borrowed");
        // done 事件就绪后主机缓冲中的动作才可读。
        host_detail::check(cudaEventSynchronize(l.done.e),"wait for actions");
        l.out_held=true;
        return OutputLease(*this,t.lane);
    }

    /**
     * @brief 取任意一条已就绪的输出，无需票据。
     *
     * 优先返回已完成拷回的边缘输出；若都未就绪则取第一份未被借出的输出并等待其完成。
     *
     * @return 输出租约。
     * @throws std::logic_error 当没有任何未被借出的输出时抛出。
     * @throws std::runtime_error 当事件查询返回意外错误时抛出。
     */
    OutputLease acquire_output(){
        usable();
        // 第一轮先记下第一份未被借出的输出作为兜底，第二轮按事件查询挑已就绪者。
        std::size_t wait=lanes.size();
        for(std::size_t j=0;j<lanes.size();++j){
            auto& l=lanes[j];
            if(!l.front_valid||l.out_held)continue;
            if(wait==lanes.size())wait=j;
            auto r=cudaEventQuery(l.done.e);
            if(r==cudaSuccess){wait=j;break;}
            if(r!=cudaErrorNotReady)host_detail::check(r,"query output");
        }
        if(wait==lanes.size())throw std::logic_error("no unborrowed output front");
        return acquire_output({this,epoch,wait,lanes[wait].front.first});
    }

    /// @brief 结束 tick。
    /// @pre 所有输入已提交或放弃，所有输出已释放。
    /// @throws std::logic_error 当仍有未归还的输入或输出租约时抛出。
    void end_step(){
        usable();
        // 漏提交的输入或未释放的输出都会破坏 lane 状态，直接拒绝结束。
        for(auto& l:lanes)
            if(l.input_held||l.front_valid)throw std::logic_error("submit or abandon inputs and release all outputs");
        active=false;
    }

    /// @brief 取消 tick：同步所有车道并清空租约标记。
    /// @post 句柄回到空闲状态；已提交的计算仍在设备端完成，但不保证结果被读取。
    void cancel_step(){
        if(active){
            sync();
            for(auto& l:lanes)l.input_held=l.front_valid=l.next_valid=l.out_held=l.reading_input=false;
            active=false;
        }
    }

    /**
     * @brief 单个网络的运行统计快照。
     *
     * 计数来自设备端窗口：未结算但已满足窗口条件的更新也计入待完成的更新。
     */
    struct NetStats {
        std::uint64_t critic_updates,  ///< 已完成的 critic 更新次数。
            actor_updates;             ///< 已完成的 actor 更新次数。
        std::uint32_t age;             ///< 存活过的环境步数。
        NetStatus status;              ///< 生命周期状态。
    };

    /**
     * @brief 读取单个网络的运行统计。
     *
     * 会先同步所有车道，因此返回的是查询时刻的确定值；代价是一次全设备同步。
     *
     * @param[in] i 网络下标。
     * @return 统计快照。
     * @pre 没有进行中的 tick。
     * @throws std::out_of_range 当 @p i 越界时抛出。
     * @throws std::logic_error 当 tick 未结束时抛出。
     */
    NetStats net_stats(int i){
        idle();
        index(i);
        sync();
        Win w;
        host_detail::read(&w,windows.p+i);
        // 本步已经可以反传但尚未结算的窗口，也算作一次待完成的更新。
        auto total=std::uint64_t(w.W)+(w.status==NetStatus::ACTIVE&&w.T>=N&&w.delta_r<N);
        return {total,total/C::ACTOR_LAG,w.age,w.status};
    }

    /**
     * @brief 同步调试接口：读写单个网络的权重、状态、缓存与环，并可单独驱动某个阶段。
     *
     * 所有访问都会先同步设备，返回的是值的拷贝，不暴露裸指针。
     *
     * @par Thread Safety
     * 非线程安全，与句柄同属一个提交线程；不得在 tick 进行中使用。
     *
     * @note 所有方法都先做入口检查：tick 进行中抛 std::logic_error，
     *       网络下标越界抛 std::out_of_range。
     */
    class Debug {
        AttnLstmHandle& h;  // 被调试的句柄，生命周期由调用方保证。
        // 统一入口检查：句柄空闲、下标合法、所有车道已同步。
        void guard(int i){
            h.idle();
            h.index(i);
            h.sync();
        }
        // 在常驻批次上执行一组阶段。prepare 类阶段先按常驻控制记录重放窗口，
        // 使状态与本次计算一致；含 actor 前向的阶段还需要新的采样编号。
        void prof(Stage p,OptimizerParams ap,OptimizerParams vp){
            h.idle();
            if(!h.resident)throw std::logic_error("upload debug batch first");
            // 准备类阶段要先按常驻的控制记录重放一遍窗口，使状态与本次计算一致。
            if(p==prepare||p==all||p==window_only){
                auto* c=h.lanes[0].controls;
                h.clear_marks();
                h.validate(0,h.num_networks,c);
                h.mark(0,h.num_networks,c);
            }
            // 含 actor 前向的阶段需要新的采样编号。
            if(p==forwards||p==all||p==af_only)h.reserve_tick();
            h.launch(h.lanes[0],p,ap,vp);
        }
    public:
        /// @brief 绑定到句柄；构造不做同步，首次访问时才等待。
        /// @param[in,out] owner 被调试的句柄，生命周期须覆盖本对象。
        explicit Debug(AttnLstmHandle& owner):h(owner){}
        /// @brief 一次读出 Actor 记录、Critic 记录与窗口。
        /// @param[in] i 网络下标。
        /// @return 三份状态的拷贝。
        Snapshot read_snapshot(int i){
            guard(i);
            Snapshot x;
            host_detail::read(&x.actor,h.actors.p+i);
            host_detail::read(&x.critic,h.critics.p+i);
            host_detail::read(&x.window,h.windows.p+i);
            return x;
        }
        /// @brief 修改运行参数，校验通过后整体覆盖。
        /// @param[in] p 新参数。
        /// @throws std::invalid_argument 当任一参数越界时抛出。
        void set_params(const Params& p){h.configure(p);}
        /// @brief 读取整个 Actor 记录。
        /// @param[in] i 网络下标。
        /// @return 记录副本，含权重、动量与递归状态。
        AR read_actor(int i){
            guard(i);
            AR x;
            host_detail::read(&x,h.actors.p+i);
            return x;
        }
        /// @brief 读取整个 Critic 记录。
        /// @param[in] i 网络下标。
        /// @return 记录副本，含权重与动量。
        VR read_critic(int i){
            guard(i);
            VR x;
            host_detail::read(&x,h.critics.p+i);
            return x;
        }
        /// @brief 覆盖整个 Actor 记录。
        /// @param[in] i 网络下标。
        /// @param[in] x 新记录，含权重、动量与递归状态。
        void write_actor(int i,const AR& x){guard(i);host_detail::write(h.actors.p+i,&x);}
        /// @brief 覆盖整个 Critic 记录。
        /// @param[in] i 网络下标。
        /// @param[in] x 新记录，含权重与动量。
        void write_critic(int i,const VR& x){guard(i);host_detail::write(h.critics.p+i,&x);}
        /// @brief 读取 LSTM 递归状态。
        /// @param[in] i 网络下标。
        /// @return 隐状态与单元状态的副本。
        AttnLstmPersistent<C> read_state(int i){
            guard(i);
            AttnLstmPersistent<C> x;
            host_detail::read(&x,&h.actors.p[i].state);
            return x;
        }
        /// @brief 覆盖 LSTM 递归状态。
        /// @param[in] i 网络下标。
        /// @param[in] x 新的隐状态与单元状态。
        void write_state(int i,const AttnLstmPersistent<C>& x){
            guard(i);
            host_detail::write(&h.actors.p[i].state,&x);
        }
        /// @brief 可读写的环形数组种类。
        enum class Ring {
            reward,     ///< 奖励环。
            value,      ///< 价值环，比奖励环多一行。
            advantage   ///< 优势环。
        };
    private:
        // 定位某个网络、某个时间步在指定环中的元素地址。
        float* entry(Ring r,int i,unsigned t){
            guard(i);
            using G=GlobalLayout<C>;
            switch(r){
            case Ring::reward:return h.rewards.p+G::reward(i,t);
            case Ring::value:return h.values.p+G::value(i,t);
            case Ring::advantage:return h.advantages.p+G::history(i,t);
            }
            throw std::invalid_argument("ring id");
        }
    public:
        /// @brief 读取环中一个元素。
        /// @param[in] r 环的种类。
        /// @param[in] i 网络下标。
        /// @param[in] t 时间步；超出环长时按环长取模。
        /// @return 元素值。
        float read_ring(Ring r,int i,unsigned t){
            float x;
            host_detail::read(&x,entry(r,i,t));
            return x;
        }
        /// @brief 覆盖环中一个元素。
        /// @param[in] r 环的种类。
        /// @param[in] i 网络下标。
        /// @param[in] t 时间步；超出环长时按环长取模。
        /// @param[in] x 写入值。
        void write_ring(Ring r,int i,unsigned t,float x){
            host_detail::write(entry(r,i,t),&x);
        }
        /// @brief 读取调度窗口。
        /// @param[in] i 网络下标。
        /// @return 窗口副本。
        Win read_window(int i){
            guard(i);
            Win w;
            host_detail::read(&w,h.windows.p+i);
            return w;
        }
        /// @brief 覆盖调度窗口，并同步主机的生命周期镜像。
        /// @param[in] i 网络下标。
        /// @param[in] w 新窗口。
        /// @post 常驻批次失效，需重新 upload_batch()。
        void write_window(int i,Win w){
            guard(i);
            host_detail::write(h.windows.p+i,&w);
            h.status[i]=w.status;
            h.resident=false;
        }
        /// @brief 覆盖权重，保持动量与递归状态不变。
        /// @param[in] i  网络下标。
        /// @param[in] a  Actor 权重。
        /// @param[in] v  Critic 权重。
        void write_weights(int i,const AW& a,const VW& v){
            guard(i);
            host_detail::write(&h.actors.p[i].weight,&a);
            host_detail::write(&h.critics.p[i].weight,&v);
        }
        /// @brief 置入权重并把该网络激活为一个全新的窗口。
        /// @param[in] i  网络下标。
        /// @param[in] aw Actor 权重。
        /// @param[in] vw Critic 权重。
        /// @post 该网络的动量与递归状态被清零，窗口计数归零。
        void load_active(int i,const AW& aw,const VW& vw){
            guard(i);
            AR a{};VR v{};
            a.weight=aw;
            v.weight=vw;
            host_detail::write(h.actors.p+i,&a);
            host_detail::write(h.critics.p+i,&v);
            write_window(i,{0,0,0,0,NetStatus::ACTIVE});
        }
        /// @brief 读取某个时间步的 Actor 激活缓存。
        /// @param[in] i 网络下标。
        /// @param[in] t 时间步；超出环长时取模。
        /// @return 缓存副本。
        AC actor_cache(int i,unsigned t){
            guard(i);
            AC x;
            host_detail::read(&x,h.cache_a.p+GlobalLayout<C>::history(i,t));
            return x;
        }
        /// @brief 读取某个时间步的 Critic 激活缓存。
        /// @param[in] i 网络下标。
        /// @param[in] t 时间步；超出环长时取模。
        /// @return 缓存副本。
        VC critic_cache(int i,unsigned t){
            guard(i);
            VC x;
            host_detail::read(&x,h.cache_v.p+GlobalLayout<C>::history(i,t));
            return x;
        }
        /// @brief 覆盖某个时间步的 Actor 激活缓存。
        /// @param[in] i 网络下标。
        /// @param[in] t 时间步；超出环长时取模。
        /// @param[in] x 缓存内容。
        void set_actor_cache(int i,unsigned t,const AC& x){
            guard(i);
            host_detail::write(h.cache_a.p+GlobalLayout<C>::history(i,t),&x);
        }
        /// @brief 覆盖某个时间步的 Critic 激活缓存。
        /// @param[in] i 网络下标。
        /// @param[in] t 时间步；超出环长时取模。
        /// @param[in] x 缓存内容。
        void set_critic_cache(int i,unsigned t,const VC& x){
            guard(i);
            host_detail::write(h.cache_v.p+GlobalLayout<C>::history(i,t),&x);
        }
        /// @brief 等待所有车道结束。
        /// @post 设备端状态对主机可见，可安全读取任意拷贝。
        void wait(){
            h.idle();
            h.sync();
        }
        /// @brief 批量读出全部网络的递归状态。
        /// @param[out] p 主机目标数组，长度至少 num_networks。
        /// @pre @p p 非空，且容量覆盖全部网络。
        /// @throws std::invalid_argument 当 @p p 为空时抛出。
        /// @throws std::runtime_error 当 CUDA 拷贝失败时抛出。
        void copy_persistent_to_host(AttnLstmPersistent<C>* p){
            wait();
            if(!p)throw std::invalid_argument("null states");
            // 源是 ActorRecord 数组，按行步长 sizeof(AR) 抽取其中的 state 字段。
            host_detail::check(
                cudaMemcpy2D(p,sizeof(*p),h.actors.p,sizeof(AR),sizeof(*p),h.num_networks,cudaMemcpyDeviceToHost),
                "read recurrent states");
        }
        /**
         * @brief 把整批网络作为常驻批次上传，供后续单阶段驱动。
         *
         * 上传后各阶段可反复执行，无需重新打包。
         *
         * @param[in] in 输入记录，长度至少 num_networks。
         * @param[in] c  控制记录，长度至少 num_networks；先校验后记账。
         * @pre 句柄容量不超过一个块（@c IoLayout::NETS），否则无法常驻。
         * @throws std::invalid_argument 当指针为空或容量超过一个块时抛出。
         * @throws std::invalid_argument 当控制记录非法或父子关系冲突时抛出。
         * @post 常驻批次就绪，可调用各单阶段接口或 step_resident()。
         */
        void upload_batch(const HostInput* in,const HostCtrl* c){
            h.idle();
            if(!in||!c||h.capacity>chunk)throw std::invalid_argument("invalid resident debug batch");
            h.sync();
            h.clear_marks();
            h.validate(0,h.num_networks,c);
            // 整批占满 0 号 lane，并按容量补齐填充槽位。
            auto& l=h.lanes[0];
            l.first=0;l.n=h.num_networks;l.padded=h.capacity;
            l.bind_inputs(l.padded);
            h.pack(l,in,c);
            h.resident=true;
        }
        /// @brief 在常驻批次的计算 stream 上记录一个事件，供外部计时。
        /// @param[in] e 已创建的事件；不会在句柄内销毁。
        /// @pre 已调用 upload_batch()。
        /// @throws std::logic_error 当常驻批次尚未上传时抛出。
        void record_event(cudaEvent_t e){
            h.idle();
            if(!h.resident)throw std::logic_error("upload debug batch first");
            host_detail::check(cudaEventRecord(e,h.lanes[0].stream.s),"record resident timing event");
        }
        // ---- 单阶段驱动：不检查算法上的先后次序，窗口、环与输入都由调用方准备。 ----
        /// @brief 只执行窗口更新阶段。
        void update_window(){prof(window_only,h.params.actor,h.params.critic);}
        /// @brief 只执行 bootstrap 价值前向。
        void bootstrap(){prof(bootstrap_only,h.params.actor,h.params.critic);}
        /// @brief 只执行 GAE 优势计算。
        void compute_advantage(){prof(gae_only,h.params.actor,h.params.critic);}
        /// @brief 只执行 Actor 前向。
        void actor_forward(){prof(af_only,h.params.actor,h.params.critic);}
        /// @brief 只执行 Critic 前向。
        void critic_forward(){prof(cf_only,h.params.actor,h.params.critic);}
        /// @brief 只执行 Actor 反向，使用当前 actor 优化器参数。
        void actor_backward(){prof(ab_only,h.params.actor,h.params.critic);}
        /// @brief 只执行 Critic 反向，使用当前 critic 优化器参数。
        void critic_backward(){prof(cb_only,h.params.actor,h.params.critic);}
        /// @brief 读取 Actor 与 Critic 的权重。
        /// @param[in]  i 网络下标。
        /// @param[out] a Actor 权重输出。
        /// @param[out] v Critic 权重输出。
        void read_weights(int i,AW& a,VW& v){
            guard(i);
            host_detail::read(&a,&h.actors.p[i].weight);
            host_detail::read(&v,&h.critics.p[i].weight);
        }
        /// @brief 执行准备阶段：窗口、bootstrap 价值与 GAE。
        void prepare_window(){prof(prepare,h.params.actor,h.params.critic);}
        /// @brief 执行前向阶段：Critic 与 Actor 前向。
        void forward_networks(){prof(forwards,h.params.actor,h.params.critic);}
        /// @brief 用给定优化器参数执行反向阶段。
        /// @param[in] opt 同时用于 Actor 与 Critic 的优化器参数。
        /// @throws std::invalid_argument 当参数越界时抛出。
        void backward_networks(OptimizerParams opt){check_opt(opt);prof(backwards,opt,opt);}
        /// @brief 一次执行全部阶段，等价于常规 tick 的设备侧工作。
        void step_resident(){prof(all,h.params.actor,h.params.critic);}
    };
    /// @brief 取得调试接口。
    /// @return 绑定到本句柄的 Debug 视图。
    /// @pre 没有进行中的 tick。
    Debug debug(){idle();return Debug(*this);}
};
} // namespace agent_gpu
