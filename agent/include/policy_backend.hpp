/**
 * @file policy_backend.hpp
 * @brief 定义统一的智能体 I/O 记录（8×16 观测 + 8 维内部状态 -> vx, vy）与双模式固定内存所有权接口。
 */

#pragma once

#include "agent_types.hpp"
#include "soa_columns.hpp"
#include <cstddef>
#include <cstdint>
#include <memory>
#include <stdexcept>
#include <type_traits>
#include <vector>

namespace ecosim {
namespace agent {

enum class PolicyCommand : std::uint32_t {
    None       = 0,
    Initialize = 1,
    Discard    = 2
};

/**
 * @brief 通信缓冲区的固定内存所有权归属模式。
 */
enum class MemoryOwner : std::uint8_t {
    Submodule   = 0, ///< 智能体子模块持有固定内存（如 GPU AttnLSTM 持有 cudaHostAlloc 锁页通道）
    AgentModule = 1  ///< agent 模块持有固定内存（AgentIoArena），向 CPU 子模块直接传递数据裸指针
};

/**
 * @brief 统一输入记录（544 B，平凡标准布局，与 attnlstm::AttnInput / fcn::FcnInput / ruleset::RuleInput 一致）。
 */
struct AgentInput {
    float observe[kObsFlatDim];  ///< 16×8 外部观测，每实体最后一维 flag==0 表示空槽
    float inner[kInnerStateDim]; ///< 8 维内部状态 (health, reserve, stamina, breed, vx, vy, env, tick)
};

/**
 * @brief 统一控制面记录（24 B，平凡标准布局，保持无默认成员初始化器以满足 std::is_trivial_v）。
 */
struct AgentCtrl {
    float reward;
    std::uint32_t command;
    std::int32_t net_index;
    std::uint64_t seed;

    static constexpr AgentCtrl none(float r = 0.f) noexcept {
        return AgentCtrl{r, static_cast<std::uint32_t>(PolicyCommand::None), -1, 0ULL};
    }
    static constexpr AgentCtrl initialize(std::int32_t parent_slot,
                                          std::uint64_t birth_seed,
                                          float r = 0.f) noexcept {
        return AgentCtrl{r, static_cast<std::uint32_t>(PolicyCommand::Initialize), parent_slot, birth_seed};
    }
    static constexpr AgentCtrl discard(float r = 0.f) noexcept {
        return AgentCtrl{r, static_cast<std::uint32_t>(PolicyCommand::Discard), -1, 0ULL};
    }
};

/**
 * @brief 统一输出记录（8 B，平凡标准布局，act[0]=vx, act[1]=vy ∈ [-1, 1]^2）。
 */
struct AgentOutput {
    float act[kActionDim];

    constexpr float vx() const noexcept { return act[0]; }
    constexpr float vy() const noexcept { return act[1]; }
    constexpr Vec2f as_vec() const noexcept { return {act[0], act[1]}; }
};

using PolicyInput  = AgentInput;
using PolicyCtrl   = AgentCtrl;
using PolicyOutput = AgentOutput;

static_assert(std::is_standard_layout_v<AgentInput> && std::is_trivial_v<AgentInput>);
static_assert(std::is_standard_layout_v<AgentCtrl> && std::is_trivial_v<AgentCtrl>);
static_assert(std::is_standard_layout_v<AgentOutput> && std::is_trivial_v<AgentOutput>);
static_assert(sizeof(AgentInput) == 544 && alignof(AgentInput) == 4);
static_assert(sizeof(AgentCtrl) == 24 && alignof(AgentCtrl) == 8);
static_assert(sizeof(AgentOutput) == 8 && alignof(AgentOutput) == 4);
static_assert(offsetof(AgentInput, observe) == 0 && offsetof(AgentInput, inner) == 512);
static_assert(offsetof(AgentCtrl, reward) == 0 && offsetof(AgentCtrl, command) == 4 &&
              offsetof(AgentCtrl, net_index) == 8 && offsetof(AgentCtrl, seed) == 16);
static_assert(offsetof(AgentOutput, act) == 0);

/**
 * @brief 由 agent 模块持有的固定连续通信内存区（仅当挂载 MemoryOwner::AgentModule 的 CPU 智能体时分配）。
 */
class AgentIoArena {
public:
    AgentIoArena() noexcept = default;
    explicit AgentIoArena(std::size_t max_agents) { allocate(max_agents); }

    void allocate(std::size_t max_agents) {
        if (max_agents == 0) {
            release();
            return;
        }
        inputs_.resize_and_fill(max_agents, AgentInput{});
        ctrls_.resize_and_fill(max_agents, AgentCtrl::none(0.f));
        outputs_.resize_and_fill(max_agents, AgentOutput{{0.f, 0.f}});
    }

    void release() noexcept {
        inputs_.reset();
        ctrls_.reset();
        outputs_.reset();
    }

    constexpr std::size_t capacity() const noexcept { return inputs_.size(); }
    constexpr bool empty() const noexcept { return inputs_.empty(); }

    AgentInput* inputs() noexcept { return inputs_.data(); }
    const AgentInput* inputs() const noexcept { return inputs_.data(); }

    AgentCtrl* controls() noexcept { return ctrls_.data(); }
    const AgentCtrl* controls() const noexcept { return ctrls_.data(); }

    AgentOutput* outputs() noexcept { return outputs_.data(); }
    const AgentOutput* outputs() const noexcept { return outputs_.data(); }

private:
    detail::AlignedColumn<AgentInput> inputs_{};
    detail::AlignedColumn<AgentCtrl> ctrls_{};
    detail::AlignedColumn<AgentOutput> outputs_{};
};

class BackendNeedCollect : public std::logic_error {
public:
    using std::logic_error::logic_error;
};

enum class AcquireStatus : std::uint8_t {
    Ok          = 0,
    NeedCollect = 1
};

struct BackendSpec {
    const char* name         = "unknown";
    std::size_t max_agents   = 0;
    std::size_t chunk_size   = 0;
    std::size_t num_lanes    = 1;
    MemoryOwner memory_owner = MemoryOwner::AgentModule;
    bool uses_gpu            = false;

    constexpr std::size_t num_blocks() const noexcept {
        return chunk_size > 0 ? ((max_agents + chunk_size - 1) / chunk_size) : 0;
    }
    constexpr SlotRange block_range(std::size_t block_id) const noexcept {
        const std::size_t first = block_id * chunk_size;
        if (first >= max_agents) {
            return {max_agents, max_agents};
        }
        const std::size_t rest = max_agents - first;
        return {first, first + (rest < chunk_size ? rest : chunk_size)};
    }
};

class IPolicyBackend;

namespace detail {
struct SubmitTicket {
    IPolicyBackend* owner = nullptr;
    std::uint64_t id      = 0;
    std::size_t block_id  = 0;

    constexpr bool valid() const noexcept { return owner != nullptr && id != 0; }
};
} // namespace detail

/**
 * @brief 子模块所有权模式（MemoryOwner::Submodule）下的可写锁页块租约。
 */
class BlockInputLease {
public:
    BlockInputLease() noexcept = default;
    BlockInputLease(IPolicyBackend* owner,
                    std::uint64_t token,
                    std::size_t block_id,
                    std::size_t first_slot,
                    std::size_t count,
                    AgentInput* inputs,
                    AgentCtrl* controls) noexcept
        : owner_(owner), token_(token), block_id_(block_id),
          first_slot_(first_slot), count_(count),
          inputs_(inputs), controls_(controls) {}

    BlockInputLease(const BlockInputLease&)            = delete;
    BlockInputLease& operator=(const BlockInputLease&) = delete;

    BlockInputLease(BlockInputLease&& other) noexcept { move_from(other); }
    BlockInputLease& operator=(BlockInputLease&& other) noexcept {
        if (this != &other) {
            abandon();
            move_from(other);
        }
        return *this;
    }

    ~BlockInputLease() noexcept { abandon(); }

    constexpr bool valid() const noexcept { return owner_ != nullptr && token_ != 0; }
    explicit constexpr operator bool() const noexcept { return valid(); }

    constexpr std::uint64_t token() const noexcept { return token_; }
    constexpr std::size_t block_id() const noexcept { return block_id_; }
    constexpr std::size_t first_slot() const noexcept { return first_slot_; }
    constexpr std::size_t count() const noexcept { return count_; }
    constexpr SlotRange slot_range() const noexcept { return {first_slot_, first_slot_ + count_}; }

    AgentInput* inputs() const noexcept { return inputs_; }
    AgentCtrl* controls() const noexcept { return controls_; }
    Span<AgentInput> input_span() const noexcept { return {inputs_, count_}; }
    Span<AgentCtrl> control_span() const noexcept { return {controls_, count_}; }

    inline detail::SubmitTicket submit();
    inline void abandon() noexcept;

private:
    friend class IPolicyBackend;

    void clear() noexcept {
        owner_      = nullptr;
        token_      = 0;
        block_id_   = 0;
        first_slot_ = 0;
        count_      = 0;
        inputs_     = nullptr;
        controls_   = nullptr;
    }

    void move_from(BlockInputLease& other) noexcept {
        owner_      = other.owner_;
        token_      = other.token_;
        block_id_   = other.block_id_;
        first_slot_ = other.first_slot_;
        count_      = other.count_;
        inputs_     = other.inputs_;
        controls_   = other.controls_;
        other.clear();
    }

    IPolicyBackend* owner_  = nullptr;
    std::uint64_t token_    = 0;
    std::size_t block_id_   = 0;
    std::size_t first_slot_ = 0;
    std::size_t count_      = 0;
    AgentInput* inputs_     = nullptr;
    AgentCtrl* controls_    = nullptr;
};

/**
 * @brief 子模块所有权模式（MemoryOwner::Submodule）下的只读锁页输出租约。
 */
class BlockOutputLease {
public:
    BlockOutputLease() noexcept = default;
    BlockOutputLease(IPolicyBackend* owner,
                     std::uint64_t token,
                     std::size_t block_id,
                     std::size_t first_slot,
                     std::size_t count,
                     const AgentOutput* outputs) noexcept
        : owner_(owner), token_(token), block_id_(block_id),
          first_slot_(first_slot), count_(count), outputs_(outputs) {}

    BlockOutputLease(const BlockOutputLease&)            = delete;
    BlockOutputLease& operator=(const BlockOutputLease&) = delete;

    BlockOutputLease(BlockOutputLease&& other) noexcept { move_from(other); }
    BlockOutputLease& operator=(BlockOutputLease&& other) noexcept {
        if (this != &other) {
            release();
            move_from(other);
        }
        return *this;
    }

    ~BlockOutputLease() noexcept { release(); }

    constexpr bool valid() const noexcept { return owner_ != nullptr && token_ != 0; }
    explicit constexpr operator bool() const noexcept { return valid(); }

    constexpr std::uint64_t token() const noexcept { return token_; }
    constexpr std::size_t block_id() const noexcept { return block_id_; }
    constexpr std::size_t first_slot() const noexcept { return first_slot_; }
    constexpr std::size_t count() const noexcept { return count_; }
    constexpr SlotRange slot_range() const noexcept { return {first_slot_, first_slot_ + count_}; }

    const AgentOutput* data() const noexcept { return outputs_; }
    Span<const AgentOutput> output_span() const noexcept { return {outputs_, count_}; }

    inline void release() noexcept;

private:
    friend class IPolicyBackend;

    void clear() noexcept {
        owner_      = nullptr;
        token_      = 0;
        block_id_   = 0;
        first_slot_ = 0;
        count_      = 0;
        outputs_    = nullptr;
    }

    void move_from(BlockOutputLease& other) noexcept {
        owner_      = other.owner_;
        token_      = other.token_;
        block_id_   = other.block_id_;
        first_slot_ = other.first_slot_;
        count_      = other.count_;
        outputs_    = other.outputs_;
        other.clear();
    }

    IPolicyBackend* owner_      = nullptr;
    std::uint64_t token_        = 0;
    std::size_t block_id_       = 0;
    std::size_t first_slot_     = 0;
    std::size_t count_          = 0;
    const AgentOutput* outputs_ = nullptr;
};

/**
 * @brief 支持双内存所有权模式的统一策略后端接口。
 */
class IPolicyBackend {
public:
    virtual ~IPolicyBackend() = default;

    virtual BackendSpec spec() const noexcept = 0;

    virtual void begin_step() = 0;
    virtual void end_step() = 0;
    virtual void cancel_step() noexcept = 0;
    virtual AgentDiagnostics agent_diagnostics(std::size_t slot) const = 0;

    // --- 模式 A：agent 模块持有固定内存（MemoryOwner::AgentModule，直接传指针） ---
    virtual void prepare_external_lifecycles(SlotRange range, const AgentCtrl* ctrls) {
        (void)range;
        (void)ctrls;
        throw std::logic_error("IPolicyBackend::prepare_external_lifecycles only valid on AgentModule-owned backends");
    }

    virtual void evaluate_external_range(SlotRange range,
                                         const AgentInput* inputs,
                                         const AgentCtrl* optional_ctrls,
                                         AgentOutput* outputs) {
        (void)range;
        (void)inputs;
        (void)optional_ctrls;
        (void)outputs;
        throw std::logic_error("IPolicyBackend::evaluate_external_range only valid on AgentModule-owned backends");
    }

    // --- 模式 B：智能体子模块持有固定内存（MemoryOwner::Submodule，块租约借出锁页指针） ---
    virtual AcquireStatus try_acquire_input(std::size_t block_id, BlockInputLease& out_lease) {
        (void)block_id;
        (void)out_lease;
        throw std::logic_error("IPolicyBackend::try_acquire_input only valid on Submodule-owned backends");
    }

    BlockInputLease acquire_input(std::size_t block_id) {
        BlockInputLease lease;
        if (try_acquire_input(block_id, lease) == AcquireStatus::NeedCollect) {
            throw BackendNeedCollect("IPolicyBackend::acquire_input requires collecting ready outputs first");
        }
        return lease;
    }

    virtual BlockOutputLease acquire_output(detail::SubmitTicket ticket = {}) {
        (void)ticket;
        throw std::logic_error("IPolicyBackend::acquire_output only valid on Submodule-owned backends");
    }

protected:
    friend class BlockInputLease;
    friend class BlockOutputLease;

    virtual detail::SubmitTicket do_submit(std::uint64_t input_token) {
        (void)input_token;
        throw std::logic_error("IPolicyBackend::do_submit unsupported");
    }
    virtual void do_abandon(std::uint64_t input_token) noexcept { (void)input_token; }
    virtual void do_release_output(std::uint64_t output_token) noexcept { (void)output_token; }
};

inline detail::SubmitTicket BlockInputLease::submit() {
    if (!valid()) {
        throw std::logic_error("BlockInputLease::submit on empty or already consumed lease");
    }
    detail::SubmitTicket t = owner_->do_submit(token_);
    clear();
    return t;
}

inline void BlockInputLease::abandon() noexcept {
    if (valid()) {
        owner_->do_abandon(token_);
        clear();
    }
}

inline void BlockOutputLease::release() noexcept {
    if (valid()) {
        owner_->do_release_output(token_);
        clear();
    }
}

/**
 * @brief 同场异构多后端路由器。
 */
class MultiBackendRouter {
public:
    MultiBackendRouter() = default;

    std::uint16_t register_backend(std::unique_ptr<IPolicyBackend> backend) {
        if (!backend) {
            throw std::invalid_argument("MultiBackendRouter::register_backend null backend");
        }
        if (backends_.size() >= 0xffffu) {
            throw std::length_error("MultiBackendRouter::register_backend capacity exceeded");
        }
        const auto id = static_cast<std::uint16_t>(backends_.size());
        backends_.push_back(std::move(backend));
        return id;
    }

    std::size_t size() const noexcept { return backends_.size(); }

    IPolicyBackend& at(std::uint16_t id) {
        if (id >= backends_.size()) throw std::out_of_range("MultiBackendRouter::at invalid id");
        return *backends_[id];
    }
    const IPolicyBackend& at(std::uint16_t id) const {
        if (id >= backends_.size()) throw std::out_of_range("MultiBackendRouter::at invalid id");
        return *backends_[id];
    }

private:
    std::vector<std::unique_ptr<IPolicyBackend>> backends_{};
};

} // namespace agent
} // namespace ecosim
