/**
 * @file agent_rng.hpp
 * @brief 无锁、无全局可变状态的确定性随机数工具（基于 SplitMix64 混洗）。
 *
 * 供多线程并发环境中按 (world_seed, tick, slot_id, channel) 纯函数式派生随机数与出生种子，
 * 保证任意线程调度顺序下结果比特级可复现。
 */

#pragma once

#include "agent_types.hpp"
#include <cmath>
#include <cstdint>

namespace ecosim {
namespace agent {

/**
 * @brief 纯函数式确定性哈希与随机数生成器。
 * @par Thread Safety
 * 无任何静态或共享可变状态，任意线程可完全并发调用。
 */
struct StatelessRng {
    /// SplitMix64 双射混洗步。
    static constexpr std::uint64_t splitmix64(std::uint64_t x) noexcept {
        x += 0x9e3779b97f4a7c15ULL;
        x = (x ^ (x >> 30)) * 0xbf58476d1ce4e5b9ULL;
        x = (x ^ (x >> 27)) * 0x94d049bb133111ebULL;
        return x ^ (x >> 31);
    }

    /**
     * @brief 由四元组派生独立的 64 位随机键。
     */
    static constexpr std::uint64_t key(std::uint64_t base_seed,
                                       std::uint64_t tick,
                                       std::uint64_t slot,
                                       std::uint64_t channel = 0) noexcept {
        std::uint64_t h = splitmix64(base_seed ^ (tick * 0xd6e8feb86659fd93ULL));
        h = splitmix64(h ^ (slot * 0xa0761d6478bd642fULL));
        return splitmix64(h ^ (channel * 0xe7037ed1a0b428dbULL));
    }

    /// 将 64 位整数映射至 [0, 1) 均匀分布单精度浮点数（保留 24 位尾数精度）。
    static constexpr float uniform01(std::uint64_t bits) noexcept {
        return static_cast<float>(bits >> 40) * (1.0f / 16777216.0f);
    }

    /// 将 64 位整数映射至 [-1, 1) 均匀分布单精度浮点数。
    static constexpr float uniform_sym(std::uint64_t bits) noexcept {
        return 2.0f * uniform01(bits) - 1.0f;
    }

    /**
     * @brief 使用 Box-Muller 变换生成一对独立的标准正态分布 N(0, 1) 样本。
     */
    static inline Vec2f normal_pair(std::uint64_t bits_u1, std::uint64_t bits_u2) noexcept {
        constexpr float kTwoPi = 6.28318530717958647692f;
        // 避免 u1 == 0 导致 log(0) 产生无穷大
        const float u1 = clampf(uniform01(bits_u1), 1.0e-7f, 1.0f - 1.0e-7f);
        const float u2 = uniform01(bits_u2) * kTwoPi;
        const float r  = std::sqrt(-2.0f * std::log(u1));
        return {r * std::cos(u2), r * std::sin(u2)};
    }
};

namespace detail {

/// 轻量级局部随机数游标（基于 StatelessRng，供分株与克隆采样连续抽取随机数）。
struct AgentRng {
    std::uint64_t state = 0;

    static constexpr AgentRng from_step_slot(std::uint64_t base_seed,
                                             std::uint64_t step,
                                             std::uint64_t slot,
                                             std::uint64_t channel = 0) noexcept {
        return AgentRng{StatelessRng::key(base_seed, step, slot, channel)};
    }

    constexpr std::uint64_t next_u64() noexcept {
        state = StatelessRng::splitmix64(state);
        return state;
    }

    constexpr float uniform01() noexcept {
        return StatelessRng::uniform01(next_u64());
    }
};

} // namespace detail

} // namespace agent
} // namespace ecosim
