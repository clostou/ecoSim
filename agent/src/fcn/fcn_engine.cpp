/**
 * @file fcn_engine.cpp
 * @brief 前馈网络智能体参数校验、Xavier 初始化与遗传高斯变异算子实现。
 */

#include "fcn/fcn_engine.hpp"
#include <cmath>
#include <cstring>
#include <stdexcept>

namespace agent_fcn {
namespace detail {

void validate_fcn_opt(const OptimizerParams& p) {
    if (!std::isfinite(p.lr) || p.lr < 0.f ||
        !std::isfinite(p.beta) || p.beta < 0.f || p.beta >= 1.f ||
        !std::isfinite(p.weight_decay) || p.weight_decay < 0.f ||
        !std::isfinite(p.clip_norm)) {
        throw std::invalid_argument("FcnHandle: invalid OptimizerParams");
    }
}

void validate_fcn_sampling(const SamplingParams& s) {
    if (!std::isfinite(s.sigma0) || s.sigma0 <= 0.f ||
        !std::isfinite(s.sigma_min) || s.sigma_min <= 0.f ||
        !std::isfinite(s.decay) || s.decay <= 0.f || s.decay > 1.f) {
        throw std::invalid_argument("FcnHandle: invalid SamplingParams");
    }
}

void validate_fcn_mutation(const MutationParams& m) {
    if (!std::isfinite(m.probability) || m.probability < 0.f || m.probability > 1.f ||
        !std::isfinite(m.stddev) || m.stddev < 0.f) {
        throw std::invalid_argument("FcnHandle: invalid MutationParams");
    }
}

void init_xavier_layer(float* W, float* b, int rows, int cols, std::uint64_t& rng_state) noexcept {
    std::memset(b, 0, sizeof(float) * static_cast<std::size_t>(rows));
    const float limit       = std::sqrt(6.0f / static_cast<float>(rows + cols));
    const std::size_t total = static_cast<std::size_t>(rows) * static_cast<std::size_t>(cols);
    for (std::size_t i = 0; i < total; ++i) {
        rng_state      = splitmix64(rng_state);
        const float u  = 2.0f * uniform01(rng_state) - 1.0f;
        W[i]           = u * limit;
    }
}

void mutate_or_copy_array(float* dst,
                          const float* src,
                          std::size_t count,
                          const MutationParams& mut,
                          std::uint64_t& rng_state) noexcept {
    std::memcpy(dst, src, sizeof(float) * count);
    if (mut.probability <= 0.f || mut.stddev <= 0.f) {
        return;
    }
    for (std::size_t i = 0; i < count; ++i) {
        rng_state = splitmix64(rng_state);
        if (uniform01(rng_state) < mut.probability) {
            const std::uint64_t b0 = splitmix64(rng_state ^ 0x517cc1b727220a95ULL);
            const std::uint64_t b1 = splitmix64(b0 ^ 0x94d049bb133111ebULL);
            float z0 = 0.f, z1 = 0.f;
            box_muller(b0, b1, z0, z1);
            dst[i] += mut.stddev * z0;
        }
    }
}

} // namespace detail
} // namespace agent_fcn
