/**
 * @file attnlstm_backend.hpp
 * @brief 将原生 CUDA AttnLSTM 适配至统一接口 IPolicyBackend（Pimpl 隔离 CUDA 头文件）。
 *
 * 底层 agent_gpu::AttnLstmHandle 的实例化与 kernel 启动隔离在 src/attnlstm_backend.cu 中，
 * 普通 C++ 翻译单元可直接包含本头文件。
 */

#pragma once

#include "policy_backend.hpp"
#include <cstddef>
#include <cstdint>
#include <memory>

namespace ecosim {
namespace agent {

/**
 * @brief AttnLSTM GPU 后端超参数配置（一一对应 agent_gpu::AttnLstmHandle::Params）。
 */
struct AttnLstmBackendConfig {
    struct Sampling {
        std::uint64_t seed = 42;
        float sigma0       = 0.1f;
        float sigma_min    = 0.01f;
        float decay        = 1.0f;
    } sampling{};

    struct Optimizer {
        float lr           = 1.0e-5f;
        float beta         = 0.9f;
        float weight_decay = 0.0f;
        float clip_norm    = 0.0f;
    };
    Optimizer actor{1.0e-5f, 0.9f, 0.0f, 0.0f};
    Optimizer critic{1.0e-5f, 0.9f, 0.0f, 0.0f};

    float gamma  = 0.99f;
    float lambda = 0.95f;

    struct Mutation {
        float probability = 0.0f;
        float stddev      = 0.01f;
    } mutation{};
};

/**
 * @brief 原生 CUDA AttnLSTM 策略后端适配器（锁页内存零拷贝传输，动作直接位于 [-1, 1]^2）。
 */
class AttnLstmBackend final : public IPolicyBackend {
public:
    /// 检测当前运行机器是否存在至少一块可用 CUDA 设备。
    static bool is_cuda_available() noexcept;

    explicit AttnLstmBackend(int max_agents, const AttnLstmBackendConfig& config = {});
    ~AttnLstmBackend() override;

    AttnLstmBackend(const AttnLstmBackend&)            = delete;
    AttnLstmBackend& operator=(const AttnLstmBackend&) = delete;

    BackendSpec spec() const noexcept override;
    void begin_step() override;
    AcquireStatus try_acquire_input(std::size_t block_id, BlockInputLease& out_lease) override;
    BlockOutputLease acquire_output(detail::SubmitTicket ticket = {}) override;
    void end_step() override;
    void cancel_step() noexcept override;
    AgentDiagnostics agent_diagnostics(std::size_t slot) const override;

protected:
    detail::SubmitTicket do_submit(std::uint64_t input_token) override;
    void do_abandon(std::uint64_t input_token) noexcept override;
    void do_release_output(std::uint64_t output_token) noexcept override;

private:
    struct Impl;
    std::unique_ptr<Impl> impl_;
};

std::unique_ptr<IPolicyBackend> make_attnlstm_backend(int max_agents, const AttnLstmBackendConfig& config = {});

} // namespace agent
} // namespace ecosim
