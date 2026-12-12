/**
 * @file attnlstm_backend.cu
 * @brief AttnLstmBackend 的 CUDA 翻译单元实现（唯一包含 <attnlstm/net_host.cuh> 的模块文件）。
 *
 * 通过模板参数直接将 PolicyInput / PolicyCtrl / PolicyOutput 绑定为 AttnLstmHandle 的锁页主机记录，
 * 编译期由 net_host.cuh 内部的 wire_record 与 ECO_NET_WIRE_FIELD 静态断言核验布局一致性，全程零拷贝。
 */

#include "attnlstm_backend.hpp"
#include <attnlstm/net_host.cuh>
#include <cuda_runtime.h>
#include <array>
#include <optional>
#include <stdexcept>
#include <vector>

namespace ecosim {
namespace agent {

namespace {
using NativeConfig = agent_gpu::DefaultConfig;
using NativeIo     = agent_gpu::IoLayout<NativeConfig>;
using NativeHandle = agent_gpu::AttnLstmHandle<NativeConfig, PolicyInput, PolicyCtrl, PolicyOutput>;

NativeHandle::Params to_native_params(const AttnLstmBackendConfig& cfg) {
    NativeHandle::Params p{};
    p.sampling = {cfg.sampling.seed, cfg.sampling.sigma0, cfg.sampling.sigma_min, cfg.sampling.decay};
    p.actor    = {cfg.actor.lr, cfg.actor.beta, cfg.actor.weight_decay, cfg.actor.clip_norm};
    p.critic   = {cfg.critic.lr, cfg.critic.beta, cfg.critic.weight_decay, cfg.critic.clip_norm};
    p.gamma    = cfg.gamma;
    p.lambda   = cfg.lambda;
    p.mutation = {cfg.mutation.probability, cfg.mutation.stddev};
    return p;
}
} // namespace

bool AttnLstmBackend::is_cuda_available() noexcept {
    int device_count = 0;
    const cudaError_t err = cudaGetDeviceCount(&device_count);
    if (err != cudaSuccess) {
        (void)cudaGetLastError(); // 清除 sticky error，避免影响后续探测
        return false;
    }
    return device_count > 0;
}

struct AttnLstmBackend::Impl {
    static constexpr std::size_t kChunk    = NativeIo::NETS;
    static constexpr std::size_t kLanes    = static_cast<std::size_t>(NativeConfig::IO_BUFFERS);
    static constexpr std::size_t kSlotCap  = kLanes * 2;

    struct InSlot {
        std::uint64_t token = 0;
        std::optional<NativeHandle::InputLease> lease{};

        void reset() noexcept {
            lease.reset();
            token = 0;
        }
    };

    struct OutSlot {
        std::uint64_t token = 0;
        std::optional<NativeHandle::OutputLease> lease{};

        void reset() noexcept {
            lease.reset();
            token = 0;
        }
    };

    struct TicketRecord {
        std::uint64_t id = 0;
        NativeHandle::Ticket ticket{};
    };

    std::size_t max_agents = 0;
    // 严格顺序：handle 先构造、最后析构，确保所有 optional 租约先于句柄销毁
    NativeHandle handle;
    std::array<InSlot, kSlotCap> in_slots{};
    std::array<OutSlot, kSlotCap> out_slots{};
    std::vector<TicketRecord> tickets{};
    std::vector<Vec2f> last_actions{};
    std::uint64_t next_token = 1;

    Impl(int n, const AttnLstmBackendConfig& cfg)
        : max_agents(n > 0 ? static_cast<std::size_t>(n) : 0),
          handle(n, to_native_params(cfg)),
          last_actions(max_agents) {
        const std::size_t n_blocks = (max_agents + kChunk - 1) / kChunk;
        tickets.reserve(n_blocks);
    }

    ~Impl() {
        clear_all_leases() ;
    }

    void clear_all_leases() noexcept {
        for (auto& s : in_slots) {
            s.reset();
        }
        for (auto& s : out_slots) {
            s.reset();
        }
        tickets.clear();
    }

    std::uint64_t alloc_token() {
        if (next_token == UINT64_MAX) {
            throw std::overflow_error("AttnLstmBackend token exhausted");
        }
        return next_token++;
    }

    InSlot& find_free_in_slot() {
        for (auto& s : in_slots) {
            if (!s.lease.has_value()) {
                return s;
            }
        }
        throw BackendNeedCollect("AttnLstmBackend: input lease table full; submit or abandon existing leases");
    }

    OutSlot& find_free_out_slot() {
        for (auto& s : out_slots) {
            if (!s.lease.has_value()) {
                return s;
            }
        }
        throw BackendNeedCollect("AttnLstmBackend: output lease table full; release held outputs first");
    }

    bool has_active_leases() const noexcept {
        for (const auto& s : in_slots) {
            if (s.lease.has_value()) return true;
        }
        for (const auto& s : out_slots) {
            if (s.lease.has_value()) return true;
        }
        return !tickets.empty();
    }
};

AttnLstmBackend::AttnLstmBackend(int max_agents, const AttnLstmBackendConfig& config)
    : impl_(std::make_unique<Impl>(max_agents, config)) {}

AttnLstmBackend::~AttnLstmBackend() = default;

BackendSpec AttnLstmBackend::spec() const noexcept {
    BackendSpec s{};
    s.name         = "attnlstm";
    s.max_agents   = impl_->max_agents;
    s.chunk_size   = Impl::kChunk;
    s.num_lanes    = Impl::kLanes;
    s.memory_owner = MemoryOwner::Submodule;
    s.uses_gpu     = true;
    return s;
}

void AttnLstmBackend::begin_step() {
    impl_->tickets.clear();
    impl_->handle.begin_step();
}

AcquireStatus AttnLstmBackend::try_acquire_input(std::size_t block_id, BlockInputLease& out_lease) {
    out_lease.abandon();
    try {
        auto native_in          = impl_->handle.acquire_input(static_cast<int>(block_id));
        const std::size_t blk   = native_in.block_id();
        const std::size_t first = blk * Impl::kChunk;
        const std::size_t cnt   = native_in.count();
        PolicyInput* in_ptr     = native_in.inputs();
        PolicyCtrl* ctrl_ptr    = native_in.controls();

        Impl::InSlot& slot      = impl_->find_free_in_slot();
        const std::uint64_t tok = impl_->alloc_token();
        slot.token              = tok;
        slot.lease.emplace(std::move(native_in));

        out_lease = BlockInputLease(this, tok, blk, first, cnt, in_ptr, ctrl_ptr);
        return AcquireStatus::Ok;
    } catch (const agent_gpu::NeedCollect&) {
        return AcquireStatus::NeedCollect;
    }
}

detail::SubmitTicket AttnLstmBackend::do_submit(std::uint64_t input_token) {
    for (auto& slot : impl_->in_slots) {
        if (slot.token == input_token && slot.lease.has_value()) {
            const std::size_t blk   = slot.lease->block_id();
            auto native_t           = slot.lease->submit();
            slot.reset();
            const std::uint64_t tid = impl_->alloc_token();
            impl_->tickets.push_back(Impl::TicketRecord{tid, native_t});
            return detail::SubmitTicket{this, tid, blk};
        }
    }
    throw std::invalid_argument("AttnLstmBackend::do_submit invalid input_token");
}

void AttnLstmBackend::do_abandon(std::uint64_t input_token) noexcept {
    for (auto& slot : impl_->in_slots) {
        if (slot.token == input_token && slot.lease.has_value()) {
            slot.lease->abandon();
            slot.reset();
            return;
        }
    }
}

BlockOutputLease AttnLstmBackend::acquire_output(detail::SubmitTicket ticket) {
    try {
        std::optional<NativeHandle::OutputLease> native_out{};
        if (ticket.id == 0) {
            native_out.emplace(impl_->handle.acquire_output());
            const std::size_t first = native_out->block_id() * Impl::kChunk;
            for (auto it = impl_->tickets.begin(); it != impl_->tickets.end(); ++it) {
                if (it->ticket.first == first) {
                    impl_->tickets.erase(it);
                    break;
                }
            }
        } else {
            if (ticket.owner != this) {
                throw std::invalid_argument("AttnLstmBackend::acquire_output foreign ticket");
            }
            auto it = impl_->tickets.end();
            for (auto cur = impl_->tickets.begin(); cur != impl_->tickets.end(); ++cur) {
                if (cur->id == ticket.id) {
                    it = cur;
                    break;
                }
            }
            if (it == impl_->tickets.end()) {
                throw std::invalid_argument("AttnLstmBackend::acquire_output unknown or already collected ticket");
            }
            // 若同通道存在未释放前序输出而抛出 NeedCollect，不擦除票据，允许调用方先释放前序输出再重试
            native_out.emplace(impl_->handle.acquire_output(it->ticket));
            impl_->tickets.erase(it);
        }

        const std::size_t blk       = native_out->block_id();
        const std::size_t first     = blk * Impl::kChunk;
        const std::size_t cnt       = native_out->count();
        const PolicyOutput* out_ptr = native_out->data();

        for (std::size_t i = 0; i < cnt && (first + i) < impl_->last_actions.size(); ++i) {
            impl_->last_actions[first + i] = out_ptr[i].as_vec();
        }

        Impl::OutSlot& slot     = impl_->find_free_out_slot();
        const std::uint64_t tok = impl_->alloc_token();
        slot.token              = tok;
        slot.lease.emplace(std::move(*native_out));

        return BlockOutputLease(this, tok, blk, first, cnt, out_ptr);
    } catch (const agent_gpu::NeedCollect& e) {
        throw BackendNeedCollect(e.what());
    }
}

void AttnLstmBackend::do_release_output(std::uint64_t output_token) noexcept {
    for (auto& slot : impl_->out_slots) {
        if (slot.token == output_token && slot.lease.has_value()) {
            try {
                slot.lease->release();
            } catch (...) {
            }
            slot.reset();
            return;
        }
    }
}

void AttnLstmBackend::end_step() {
    if (impl_->has_active_leases()) {
        throw std::logic_error("AttnLstmBackend::end_step with active leases or uncollected tickets");
    }
    impl_->handle.end_step();
}

void AttnLstmBackend::cancel_step() noexcept {
    impl_->clear_all_leases();
    try {
        impl_->handle.cancel_step();
    } catch (...) {
    }
}

AgentDiagnostics AttnLstmBackend::agent_diagnostics(std::size_t slot) const {
    if (slot >= impl_->max_agents) {
        throw std::out_of_range("AttnLstmBackend::agent_diagnostics slot out of range");
    }
    const auto st = impl_->handle.net_stats(static_cast<int>(slot));
    AgentDiagnostics d{};
    d.status         = static_cast<SlotStatus>(st.status);
    d.value_updates  = st.critic_updates;
    d.policy_updates = st.actor_updates;
    d.policy_age     = st.age;
    if (d.status == SlotStatus::Active && slot < impl_->last_actions.size()) {
        d.raw_action = impl_->last_actions[slot];
    }
    return d;
}

std::unique_ptr<IPolicyBackend> make_attnlstm_backend(int max_agents, const AttnLstmBackendConfig& config) {
    return std::make_unique<AttnLstmBackend>(max_agents, config);
}

} // namespace agent
} // namespace ecosim
