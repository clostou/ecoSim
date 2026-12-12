#ifndef ATTNLSTM_BUILD_DLL
#define ATTNLSTM_BUILD_DLL
#endif
#include "attnlstm_api.h"
#include <attnlstm/net_host.cuh>
#include <array>
#include <cstddef>
#include <atomic>
#include <cstdio>
#include <memory>
#include <new>
#include <optional>
#include <stdexcept>
#include <type_traits>
#include <utility>

namespace {
using C = agent_gpu::DefaultConfig;
using Host = agent_gpu::AttnLstmHandle<C, attnlstm_input, attnlstm_ctrl, attnlstm_output>;
using DeviceInput = agent_gpu::AttnInput<C>;
using DeviceCtrl = agent_gpu::AttnCtrl<C>;
using DeviceOutput = agent_gpu::AttnOutput<C>;
using InputLease = decltype(std::declval<Host&>().acquire_input(0));
using OutputLease = decltype(std::declval<Host&>().acquire_output());
using Ticket = decltype(std::declval<InputLease&>().submit());
using Status = agent_gpu::NetStatus;
using Command = agent_gpu::NetCommand;
constexpr uint32_t chunk = C::SLOT_LENGTH * C::SLOT_PER_BUF;
template<class Pinned, class Device>
constexpr bool compatible_record =
    std::is_standard_layout_v<Pinned> && std::is_standard_layout_v<Device> &&
    std::is_trivially_copyable_v<Pinned> && std::is_trivially_copyable_v<Device> &&
    alignof(Pinned) == alignof(Device);
#define ATTNLSTM_CHECK_RECORD(Pinned, Device) \
    static_assert(sizeof(Pinned) == sizeof(Device), #Pinned " size differs from native " #Device ": check attnlstm_api.h vs net_memory.cuh and ABI version"); \
    static_assert(compatible_record<Pinned, Device>, #Pinned " must match native alignment and be standard-layout and trivially copyable")
ATTNLSTM_CHECK_RECORD(attnlstm_input, DeviceInput);
ATTNLSTM_CHECK_RECORD(attnlstm_ctrl, DeviceCtrl);
ATTNLSTM_CHECK_RECORD(attnlstm_output, DeviceOutput);
#undef ATTNLSTM_CHECK_RECORD

// Comparing declared field types checks element type, rank and every array extent.
#define ATTNLSTM_CHECK_FIELD(Pinned, Device, field) \
    static_assert(offsetof(Pinned, field) == offsetof(Device, field) && \
                  std::is_same_v<decltype(Pinned::field), decltype(Device::field)>, #field " layout mismatch")
ATTNLSTM_CHECK_FIELD(attnlstm_input, DeviceInput, observe);
ATTNLSTM_CHECK_FIELD(attnlstm_input, DeviceInput, inner);
ATTNLSTM_CHECK_FIELD(attnlstm_ctrl, DeviceCtrl, reward);
ATTNLSTM_CHECK_FIELD(attnlstm_ctrl, DeviceCtrl, command);
ATTNLSTM_CHECK_FIELD(attnlstm_ctrl, DeviceCtrl, net_index);
ATTNLSTM_CHECK_FIELD(attnlstm_ctrl, DeviceCtrl, seed);
ATTNLSTM_CHECK_FIELD(attnlstm_output, DeviceOutput, act);
#undef ATTNLSTM_CHECK_FIELD
static_assert(sizeof(float)==4 && C::OBS_N==ATTNLSTM_OBS_N && C::OBS_DIM==ATTNLSTM_OBS_DIM &&
              C::ACT_DIM==ATTNLSTM_ACT_DIM && C::INNER_DIM==ATTNLSTM_INNER_DIM);
static_assert(uint32_t(Status::NEW)==ATTNLSTM_NEW && uint32_t(Status::ACTIVE)==ATTNLSTM_ACTIVE && uint32_t(Status::DEAD)==ATTNLSTM_DEAD);
static_assert(uint32_t(Command::none)==ATTNLSTM_NONE && uint32_t(Command::initialize)==ATTNLSTM_INITIALIZE && uint32_t(Command::discard)==ATTNLSTM_DISCARD);
thread_local char diagnostic[512]{};
int32_t fail(int32_t code, const char* text) noexcept {
    std::snprintf(diagnostic,sizeof(diagnostic),"%s",text); return code;
}
void require(bool condition,const char* message){if(!condition) throw std::invalid_argument(message);}
// A fresh ID for every ownership transfer, including across handles/address reuse.
uint64_t issue_token(){
    static std::atomic<uint64_t> next{1}; auto id=next.load(std::memory_order_relaxed);
    do { if(id==UINT64_MAX) throw std::overflow_error("token space exhausted"); }
    while(!next.compare_exchange_weak(id,id+1,std::memory_order_relaxed)); return id;
}
agent_gpu::OptimizerParams native_opt(attnlstm_optimizer p){return {p.lr,p.beta,p.weight_decay,p.clip_norm};}
attnlstm_optimizer public_opt(agent_gpu::OptimizerParams p){return {p.lr,p.beta,p.weight_decay,p.clip_norm};}
Host::Params native_params(const attnlstm_params* p){
    Host::Params n{};
    if(p){
        n.sampling={p->seed,p->sigma0,p->sigma_min,p->decay}; n.gamma=p->gamma; n.lambda=p->lambda_;
        n.actor=native_opt(p->actor); n.critic=native_opt(p->critic);
        n.mutation={p->mutation_probability,p->mutation_stddev};
    }
    return n;
}
// Each fixed entry follows the native ownership chain: input -> ticket -> output -> free.
// No C descriptor or caller pointer is ever trusted to identify a native lease.
struct Entry {
    uint64_t id=0; int32_t block=-1;
    std::optional<InputLease> input;
    std::optional<Ticket> ticket;
    std::optional<OutputLease> output;
    void clear(){input.reset(); ticket.reset(); output.reset(); id=0; block=-1;}
};
}

struct attnlstm_handle {
    Host host; bool poisoned=false;
    std::array<Entry,2*C::IO_BUFFERS> entries{};  // two outstanding banks per lane
    attnlstm_handle(int32_t n, const Host::Params& p):host(n,p){}
    Entry& find(uint64_t id){
        if(id) for(auto& e:entries) if(e.id==id) return e;
        throw std::invalid_argument("foreign, expired or invalid token");
    }
    void cancel(){
        host.cancel_step();
        for(auto& e:entries) e.clear();
    }
};
namespace {
template<class F> int32_t boundary(attnlstm_handle* h,F f) noexcept {
    try { f(); return ATTNLSTM_OK; }
    catch(const agent_gpu::NeedCollect& e){return fail(ATTNLSTM_NEED_COLLECT,e.what());}
    catch(const std::invalid_argument& e){return fail(ATTNLSTM_INVALID_ARGUMENT,e.what());}
    catch(const std::out_of_range& e){return fail(ATTNLSTM_INVALID_ARGUMENT,e.what());}
    catch(const std::length_error& e){return fail(ATTNLSTM_OUT_OF_MEMORY,e.what());}
    catch(const std::logic_error& e){return fail(ATTNLSTM_INVALID_STATE,e.what());}
    catch(const std::bad_alloc& e){return fail(ATTNLSTM_OUT_OF_MEMORY,e.what());}
    catch(const std::overflow_error& e){return fail(ATTNLSTM_INTERNAL_ERROR,e.what());}
    catch(const std::runtime_error& e){if(h) h->poisoned=true; return fail(ATTNLSTM_CUDA_ERROR,e.what());}
    catch(...){if(h) h->poisoned=true; return fail(ATTNLSTM_INTERNAL_ERROR,"unexpected AttnLSTM error");}
}
template<class F> int32_t with_handle(attnlstm_handle* h,F f) noexcept {
    return boundary(h,[&]{require(h!=nullptr,"null handle");
        if(h->poisoned) throw std::logic_error("handle unusable after a native failure; destroy it");
        f();});
}
}

extern "C" {
uint32_t ATTNLSTM_CALL attnlstm_abi_version(void){return ATTNLSTM_ABI_VERSION;}
const char* ATTNLSTM_CALL attnlstm_last_error(void){return diagnostic;}
int32_t ATTNLSTM_CALL attnlstm_query_info(attnlstm_info* out,uint32_t bytes){
    return boundary(nullptr,[&]{static_assert(sizeof(attnlstm_info)==92,"ABI v2 attnlstm_info layout changed");
        require(out && bytes==sizeof(*out),"ABI v2 requires full attnlstm_info including implementation_version");
        attnlstm_info info{ATTNLSTM_ABI_VERSION,bytes,sizeof(attnlstm_input),sizeof(attnlstm_ctrl),sizeof(attnlstm_output),
            sizeof(attnlstm_optimizer),sizeof(attnlstm_params),sizeof(attnlstm_stats),sizeof(attnlstm_ticket),
            C::OBS_N,C::OBS_DIM,C::INNER_DIM,C::ACT_DIM,C::A2C_STEPS,C::ACTOR_LAG,chunk,C::IO_BUFFERS,
            0,0,0,sizeof(attnlstm_input_lease),sizeof(attnlstm_output_lease),ATTNLSTM_IMPLEMENTATION_VERSION};
        agent_gpu::host_detail::check(cudaRuntimeGetVersion(&info.cuda_runtime_version),"query CUDA runtime version");
        agent_gpu::host_detail::check(cudaDriverGetVersion(&info.cuda_driver_version),"query CUDA driver version");
        agent_gpu::host_detail::check(cudaGetDeviceCount(&info.cuda_device_count),"enumerate CUDA devices");
        if(info.cuda_device_count<=0) throw std::runtime_error("no CUDA device available");
        *out=info;
    });
}
int32_t ATTNLSTM_CALL attnlstm_default_params(attnlstm_params* out){
    return boundary(nullptr,[&]{require(out!=nullptr,"null parameters"); Host::Params p{};
        *out={p.sampling.seed,p.sampling.sigma0,p.sampling.sigma_min,p.sampling.decay,p.gamma,p.lambda,
              public_opt(p.actor),public_opt(p.critic),p.mutation.probability,p.mutation.stddev};});
}
int32_t ATTNLSTM_CALL attnlstm_create(int32_t networks,const attnlstm_params* params,attnlstm_handle** out){
    return boundary(nullptr,[&]{require(out!=nullptr,"null handle destination"); *out=nullptr;
        require(networks>0,"network count must be positive"); *out=new attnlstm_handle(networks,native_params(params));});
}
int32_t ATTNLSTM_CALL attnlstm_destroy(attnlstm_handle* h){
    return boundary(nullptr,[&]{require(h!=nullptr,"null handle"); std::unique_ptr<attnlstm_handle> owner(h); h->cancel();});
}
int32_t ATTNLSTM_CALL attnlstm_begin_step(attnlstm_handle* h){return with_handle(h,[&]{h->host.begin_step();});}
int32_t ATTNLSTM_CALL attnlstm_acquire_input(attnlstm_handle* h,int32_t block_id,attnlstm_input_lease* out){
    return with_handle(h,[&]{require(out!=nullptr,"null input lease destination"); require(block_id>=0,"negative block id");
        auto lease=h->host.acquire_input(block_id);
        for(auto& e:h->entries) if(!e.id){
            const auto id=issue_token(); auto& l=e.input.emplace(std::move(lease)); e.id=id; e.block=block_id;
            *out={id,l.inputs(),l.controls(),uint32_t(l.count()),block_id}; return;
        }
        throw std::logic_error("internal lease table exhausted");
    });
}
int32_t ATTNLSTM_CALL attnlstm_submit_input(attnlstm_handle* h,uint64_t token,attnlstm_ticket* out){
    return with_handle(h,[&]{require(out!=nullptr,"null ticket destination"); auto& e=h->find(token);
        require(e.input.has_value(),"not an input lease token"); const auto id=issue_token();
        e.ticket.emplace(e.input->submit()); e.input.reset(); e.id=id; *out=id;
    });
}
int32_t ATTNLSTM_CALL attnlstm_abandon_input(attnlstm_handle* h,uint64_t token){
    return with_handle(h,[&]{auto& e=h->find(token); require(e.input.has_value(),"not an input lease token");
        e.input->abandon(); e.clear();});
}
int32_t ATTNLSTM_CALL attnlstm_acquire_output(attnlstm_handle* h,attnlstm_ticket ticket,attnlstm_output_lease* out){
    return with_handle(h,[&]{require(out!=nullptr,"null output lease destination");
        Entry* e=ticket ? &h->find(ticket) : nullptr;
        if(e) require(e->ticket.has_value(),"not a pending ticket");
        const auto id=issue_token();
        auto lease=e ? h->host.acquire_output(*e->ticket) : h->host.acquire_output();
        if(!e){
            for(auto& slot:h->entries) if(slot.ticket && slot.block==int32_t(lease.block_id())){e=&slot; break;}
            if(!e) throw std::logic_error("native result has no pending ticket");
        }
        auto& l=e->output.emplace(std::move(lease)); e->ticket.reset(); e->id=id;
        *out={id,l.data(),uint32_t(l.count()),int32_t(l.block_id())};
    });
}
int32_t ATTNLSTM_CALL attnlstm_release_output(attnlstm_handle* h,uint64_t token){
    return with_handle(h,[&]{auto& e=h->find(token); require(e.output.has_value(),"not an output lease token");
        e.output->release(); e.clear();});
}
int32_t ATTNLSTM_CALL attnlstm_end_step(attnlstm_handle* h){return with_handle(h,[&]{h->host.end_step();});}
int32_t ATTNLSTM_CALL attnlstm_cancel_step(attnlstm_handle* h){return with_handle(h,[&]{h->cancel();});}
int32_t ATTNLSTM_CALL attnlstm_net_stats(attnlstm_handle* h,int32_t net,attnlstm_stats* out){
    return with_handle(h,[&]{require(out!=nullptr,"null stats destination"); auto s=h->host.net_stats(net);
        *out={s.critic_updates,s.actor_updates,s.age,uint32_t(s.status)};});
}
}
