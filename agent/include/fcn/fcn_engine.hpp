/**
 * @file fcn_engine.hpp
 * @brief 简单前馈网络智能体引擎 FcnEngine（外部固定内存指针直传，无内部通信缓冲，支持无锁范围并行）。
 *
 * 输入为 8×16 外部观测与 8 维内部状态，输出为期望速度 (vx, vy) ∈ [-1, 1]^2；
 * 支持纯遗传突变与在线单步 TD(0) A2C 两种运行模式。
 */

#pragma once

#include "fcn_memory.hpp"
#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <stdexcept>
#include <type_traits>
#include <vector>

namespace agent_fcn {

namespace detail {

constexpr float clamp_sym(float v) noexcept {
    return v < -1.0f ? -1.0f : (v > 1.0f ? 1.0f : v);
}

constexpr std::uint64_t splitmix64(std::uint64_t x) noexcept {
    x += 0x9e3779b97f4a7c15ULL;
    x = (x ^ (x >> 30)) * 0xbf58476d1ce4e5b9ULL;
    x = (x ^ (x >> 27)) * 0x94d049bb133111ebULL;
    return x ^ (x >> 31);
}

constexpr float uniform01(std::uint64_t bits) noexcept {
    return static_cast<float>(bits >> 40) * (1.0f / 16777216.0f);
}

inline void box_muller(std::uint64_t b0, std::uint64_t b1, float& z0, float& z1) noexcept {
    constexpr float kTwoPi = 6.28318530717958647692f;
    float u1               = uniform01(b0);
    if (u1 < 1.0e-7f) u1 = 1.0e-7f;
    if (u1 > 1.0f - 1.0e-7f) u1 = 1.0f - 1.0e-7f;
    const float u2 = uniform01(b1) * kTwoPi;
    const float r  = std::sqrt(-2.0f * std::log(u1));
    z0             = r * std::cos(u2);
    z1             = r * std::sin(u2);
}

inline void colmajor_gemv(int rows, int cols, const float* W, const float* x, const float* b, float* y) noexcept {
    std::memcpy(y, b, sizeof(float) * static_cast<std::size_t>(rows));
    for (int k = 0; k < cols; ++k) {
        const float xk    = x[k];
        const float* colW = W + static_cast<std::size_t>(k) * rows;
        for (int m = 0; m < rows; ++m) {
            y[m] += colW[m] * xk;
        }
    }
}

inline void colmajor_gemv_t(int rows, int cols, const float* W, const float* dy, float* dx) noexcept {
    for (int k = 0; k < cols; ++k) {
        const float* colW = W + static_cast<std::size_t>(k) * rows;
        float acc         = 0.f;
        for (int m = 0; m < rows; ++m) {
            acc += colW[m] * dy[m];
        }
        dx[k] = acc;
    }
}

inline void colmajor_ger_add(int rows, int cols, const float* dy, const float* x, float* dW, float* db) noexcept {
    for (int m = 0; m < rows; ++m) {
        db[m] += dy[m];
    }
    for (int k = 0; k < cols; ++k) {
        const float xk = x[k];
        float* col_dW  = dW + static_cast<std::size_t>(k) * rows;
        for (int m = 0; m < rows; ++m) {
            col_dW[m] += dy[m] * xk;
        }
    }
}

inline float apply_ascent_sgd(float* weights,
                              float* momentum,
                              float* grads,
                              std::size_t count,
                              const OptimizerParams& opt) noexcept {
    double norm2 = 0.0;
    for (std::size_t i = 0; i < count; ++i) {
        norm2 += static_cast<double>(grads[i]) * static_cast<double>(grads[i]);
    }
    const float raw_norm = static_cast<float>(std::sqrt(norm2));
    if (opt.lr <= 0.f) {
        return raw_norm;
    }
    float scale = 1.0f;
    if (opt.clip_norm > 0.f && raw_norm > opt.clip_norm && raw_norm > 1.0e-12f) {
        scale = opt.clip_norm / raw_norm;
    }
    for (std::size_t i = 0; i < count; ++i) {
        const float g = grads[i] * scale - opt.weight_decay * weights[i];
        const float v = opt.beta * momentum[i] + g;
        momentum[i]   = v;
        weights[i] += opt.lr * v;
    }
    return raw_norm;
}

void validate_fcn_opt(const OptimizerParams& p);
void validate_fcn_sampling(const SamplingParams& s);
void validate_fcn_mutation(const MutationParams& m);

void init_xavier_layer(float* W, float* b, int rows, int cols, std::uint64_t& rng_state) noexcept;
void mutate_or_copy_array(float* dst,
                          const float* src,
                          std::size_t count,
                          const MutationParams& mut,
                          std::uint64_t& rng_state) noexcept;

} // namespace detail

template <class Config = DefaultFcnConfig>
class FcnEngine {
    using C            = Config;
    using NativeInput  = FcnInput<C>;
    using NativeCtrl   = FcnCtrl<C>;
    using NativeOutput = FcnOutput<C>;
    using AW           = FcnActorWeights<C>;
    using VW           = FcnCriticWeights<C>;
    using Cache        = FcnStepCache<C>;

    template <class H, class D>
    static constexpr bool compatible_wire =
        std::is_standard_layout_v<H> && std::is_trivial_v<H> &&
        sizeof(H) == sizeof(D) && alignof(H) == alignof(D);

public:
    struct Params {
        SamplingParams sampling{};
        OptimizerParams actor{1.0e-3f, 0.9f, 0.0f, 1.0f};
        OptimizerParams critic{2.0e-3f, 0.9f, 0.0f, 1.0f};
        float gamma            = 0.98f;
        MutationParams mutation{};
        bool enable_online_a2c = true;
    };

    explicit FcnEngine(int max_nets, const Params& options = Params{})
        : num_nets_(validate_size(max_nets)),
          params_(options),
          slots_(num_nets_),
          newborn_epoch_(num_nets_, 0),
          parent_epoch_(num_nets_, 0) {
        validate_params(params_);
    }

    int max_nets() const noexcept { return static_cast<int>(num_nets_); }

    /// 推进全局步纪元（每步开始时由协调线程调用一次）。
    void begin_step() {
        if (epoch_ == UINT64_MAX) {
            throw std::overflow_error("FcnEngine epoch overflow");
        }
        ++epoch_;
        ++step_counter_;
    }

    /**
     * @brief 第一阶段：校验命令并完成本步所有新生槽位的权重初始化（Xavier 或克隆父代并高斯突变）与死槽弃用。
     *
     * 将克隆初始化集中在此阶段完成后，后续多线程并发调用 evaluate_range() 执行在线 A2C 更新父代权重时，
     * 绝不会发生父子槽位的读写数据竞争。
     */
    template <class CtrlT>
    void prepare_lifecycles(std::size_t slot_offset, std::size_t count, const CtrlT* ctrls) {
        static_assert(compatible_wire<CtrlT, NativeCtrl> &&
                          offsetof(CtrlT, reward) == offsetof(NativeCtrl, reward) &&
                          offsetof(CtrlT, command) == offsetof(NativeCtrl, command) &&
                          offsetof(CtrlT, net_index) == offsetof(NativeCtrl, net_index) &&
                          offsetof(CtrlT, seed) == offsetof(NativeCtrl, seed),
                      "Incompatible FcnEngine CtrlT layout");

        if (count == 0 || !ctrls) {
            return;
        }
        if (slot_offset > num_nets_ || count > num_nets_ - slot_offset) {
            throw std::out_of_range("FcnEngine::prepare_lifecycles range out of bounds");
        }

        // 1. 纯校验（失败时不改变任何槽状态）
        for (std::size_t i = 0; i < count; ++i) {
            const std::size_t net = slot_offset + i;
            const auto& c         = ctrls[i];
            if (c.command != FcnCommand::none &&
                c.command != FcnCommand::initialize &&
                c.command != FcnCommand::discard) {
                throw std::invalid_argument("FcnEngine unknown command");
            }
            if (!is_birth(slots_[net].status, c.command)) {
                continue;
            }
            if (parent_epoch_[net] == epoch_) {
                throw std::invalid_argument("FcnEngine: referenced parent cannot initialize in same step");
            }
            if (c.net_index == -1 || c.net_index == static_cast<std::int32_t>(net)) {
                continue;
            }
            if (c.net_index < 0 || static_cast<std::size_t>(c.net_index) >= num_nets_) {
                throw std::out_of_range("FcnEngine parent slot index out of range");
            }
            const auto p = static_cast<std::size_t>(c.net_index);
            if (newborn_epoch_[p] == epoch_ ||
                (p >= slot_offset && p < slot_offset + count &&
                 is_birth(slots_[p].status, ctrls[p - slot_offset].command))) {
                throw std::invalid_argument("FcnEngine: parent and offspring cannot both initialize in same step");
            }
        }

        // 2. 应用出生权重初始化与弃用标记
        for (std::size_t i = 0; i < count; ++i) {
            const std::size_t net = slot_offset + i;
            const auto& c         = ctrls[i];
            SlotRecord& s         = slots_[net];

            if (is_birth(s.status, c.command)) {
                newborn_epoch_[net] = epoch_;
                if (c.net_index >= 0 && c.net_index != static_cast<std::int32_t>(net)) {
                    parent_epoch_[static_cast<std::size_t>(c.net_index)] = epoch_;
                }
                init_slot_weights(net, c.net_index, c.seed);
            } else if (c.command == FcnCommand::discard) {
                s.status         = FcnStatus::DEAD;
                s.cache.has_prev = false;
            }
        }
    }

    /**
     * @brief 第二阶段：无锁范围并行推理与在线单步 TD(0) A2C 更新。
     *
     * 直接读取调用方固定内存指针 inputs 与 optional_ctrls（读取 reward），并将动作 (vx, vy) 写入 outputs。
     */
    template <class InT, class CtrlT, class OutT>
    void evaluate_range(std::size_t slot_offset,
                        std::size_t count,
                        const InT* inputs,
                        const CtrlT* optional_ctrls,
                        OutT* outputs) noexcept {
        static_assert(compatible_wire<InT, NativeInput> &&
                          offsetof(InT, observe) == offsetof(NativeInput, observe) &&
                          offsetof(InT, inner) == offsetof(NativeInput, inner),
                      "Incompatible FcnEngine InT layout");
        static_assert(compatible_wire<CtrlT, NativeCtrl> &&
                          offsetof(CtrlT, reward) == offsetof(NativeCtrl, reward),
                      "Incompatible FcnEngine CtrlT layout");
        static_assert(compatible_wire<OutT, NativeOutput> &&
                          offsetof(OutT, act) == offsetof(NativeOutput, act),
                      "Incompatible FcnEngine OutT layout");

        if (count == 0 || !inputs || !outputs) {
            return;
        }
        const std::size_t end       = (slot_offset + count <= num_nets_) ? (slot_offset + count) : num_nets_;
        const std::uint64_t step_no = step_counter_;

        for (std::size_t net = slot_offset; net < end; ++net) {
            const std::size_t i = net - slot_offset;
            SlotRecord& s       = slots_[net];
            OutT& out           = outputs[i];

            if (s.status != FcnStatus::ACTIVE) {
                out.act[0] = 0.f;
                out.act[1] = 0.f;
                continue;
            }

            const bool born_now = (newborn_epoch_[net] == epoch_);
            Cache next_cache{};
            const float sigma = std::max(params_.sampling.sigma_min,
                                         params_.sampling.sigma0 *
                                             std::pow(params_.sampling.decay, static_cast<float>(s.age)));
            forward_slot(s, inputs[i], net, step_no, sigma, next_cache, out);

            s.last_act[0] = out.act[0];
            s.last_act[1] = out.act[1];
            {
                constexpr float kLogSqrt2Pi = 0.9189385332f;
                const float ls              = std::log(std::max(sigma, 1.0e-6f));
                float lp                    = 0.f;
                for (int d = 0; d < C::ACT_DIM; ++d) {
                    const float z = (out.act[d] - next_cache.mu[d]) / std::max(sigma, 1.0e-6f);
                    lp += -0.5f * z * z - ls - kLogSqrt2Pi;
                }
                s.last_log_prob = lp;
                s.last_entropy  = static_cast<float>(C::ACT_DIM) * (0.5f + kLogSqrt2Pi + ls);
            }

            if (params_.enable_online_a2c && !born_now && s.cache.has_prev && optional_ctrls) {
                const float r_prev = optional_ctrls[i].reward;
                const float td_err = r_prev + params_.gamma * next_cache.value - s.cache.value;
                s.last_advantage   = td_err;
                if (r_prev != 0.f || std::fabs(td_err) > 1.0e-7f) {
                    const float cg = backward_critic(s, s.cache, td_err);
                    float ag       = 0.f;
                    ++s.critic_updates;
                    if (s.critic_updates % static_cast<std::uint64_t>(C::ACTOR_LAG) == 0) {
                        ag = backward_actor(s, s.cache, td_err);
                        ++s.actor_updates;
                    }
                    s.last_grad_norm = std::sqrt(cg * cg + ag * ag);
                }
            }

            if (!born_now && s.age < 0xffffffffu) {
                ++s.age;
            }
            next_cache.has_prev = params_.enable_online_a2c;
            s.cache             = next_cache;
        }
    }

    FcnStats net_stats(std::size_t slot) const {
        if (slot >= num_nets_) {
            throw std::out_of_range("FcnEngine::net_stats slot out of range");
        }
        const auto& s = slots_[slot];
        FcnStats st{};
        st.critic_updates = s.critic_updates;
        st.actor_updates  = s.actor_updates;
        st.age            = s.age;
        st.status         = s.status;
        if (s.status == FcnStatus::ACTIVE) {
            st.raw_act[0]      = s.last_act[0];
            st.raw_act[1]      = s.last_act[1];
            st.value_estimate  = s.cache.value;
            st.last_advantage  = s.last_advantage;
            st.action_log_prob = s.last_log_prob;
            st.policy_entropy  = s.last_entropy;
            st.last_grad_norm  = s.last_grad_norm;

            double l2 = 0.0;
            float am  = 0.f;
            const auto* aw = reinterpret_cast<const float*>(&s.actor_w);
            for (std::size_t i = 0; i < static_cast<std::size_t>(C::ACTOR_PARAMS); ++i) {
                const float v = aw[i];
                l2 += static_cast<double>(v) * static_cast<double>(v);
                const float av = std::fabs(v);
                if (av > am) am = av;
            }
            const auto* cw = reinterpret_cast<const float*>(&s.critic_w);
            for (std::size_t i = 0; i < static_cast<std::size_t>(C::CRITIC_PARAMS); ++i) {
                const float v = cw[i];
                l2 += static_cast<double>(v) * static_cast<double>(v);
                const float av = std::fabs(v);
                if (av > am) am = av;
            }
            st.weight_l2_norm = static_cast<float>(std::sqrt(l2));
            st.weight_abs_max = am;
        }
        return st;
    }

    void read_weights(std::size_t slot, AW& out_actor, VW& out_critic) const {
        if (slot >= num_nets_) {
            throw std::out_of_range("FcnEngine::read_weights slot out of range");
        }
        out_actor  = slots_[slot].actor_w;
        out_critic = slots_[slot].critic_w;
    }

private:
    struct SlotRecord {
        AW actor_w{};
        AW actor_m{};
        VW critic_w{};
        VW critic_m{};
        Cache cache{};
        std::uint64_t critic_updates = 0;
        std::uint64_t actor_updates  = 0;
        std::uint32_t age            = 0;
        FcnStatus status             = FcnStatus::DEAD;
        float last_act[2]{0.f, 0.f};
        float last_advantage         = 0.f;
        float last_log_prob          = 0.f;
        float last_entropy           = 0.f;
        float last_grad_norm         = 0.f;
    };

    static std::size_t validate_size(int n) {
        if (n <= 0) {
            throw std::invalid_argument("FcnEngine max_nets must be > 0");
        }
        return static_cast<std::size_t>(n);
    }

    static void validate_params(const Params& p) {
        detail::validate_fcn_sampling(p.sampling);
        detail::validate_fcn_opt(p.actor);
        detail::validate_fcn_opt(p.critic);
        detail::validate_fcn_mutation(p.mutation);
        if (!std::isfinite(p.gamma) || p.gamma < 0.f || p.gamma > 1.f) {
            throw std::invalid_argument("FcnEngine::Params::gamma must be in [0, 1]");
        }
    }

    static constexpr bool is_birth(FcnStatus st, std::uint32_t cmd) noexcept {
        return cmd != FcnCommand::discard &&
               (st == FcnStatus::NEW || cmd == FcnCommand::initialize);
    }

    void init_slot_weights(std::size_t net, std::int32_t parent_idx, std::uint64_t birth_seed) noexcept {
        SlotRecord& s = slots_[net];
        std::memset(&s.actor_m, 0, sizeof(AW));
        std::memset(&s.critic_m, 0, sizeof(VW));
        s.cache.has_prev = false;
        s.critic_updates = 0;
        s.actor_updates  = 0;
        s.age            = 0;
        s.status         = FcnStatus::ACTIVE;

        std::uint64_t rng = detail::splitmix64(birth_seed ^ (net * 0x9e3779b97f4a7c15ULL));
        if (parent_idx < 0 || parent_idx == static_cast<std::int32_t>(net)) {
            detail::init_xavier_layer(s.actor_w.Wa1, s.actor_w.ba1, C::POOL_DIM, C::OBS_DIM, rng);
            detail::init_xavier_layer(s.actor_w.Wa2, s.actor_w.ba2, C::HIDDEN_DIM, C::TRUNK_IN_DIM, rng);
            detail::init_xavier_layer(s.actor_w.Wa3, s.actor_w.ba3, C::HIDDEN_DIM, C::HIDDEN_DIM, rng);
            detail::init_xavier_layer(s.actor_w.Wa4, s.actor_w.ba4, C::ACT_DIM, C::HIDDEN_DIM, rng);

            detail::init_xavier_layer(s.critic_w.Wc1, s.critic_w.bc1, C::CRITIC_DIM, C::OBS_DIM, rng);
            detail::init_xavier_layer(s.critic_w.Wc2, s.critic_w.bc2, C::CRITIC_DIM, C::CRITIC_L2_IN, rng);
            detail::init_xavier_layer(s.critic_w.Wc3, s.critic_w.bc3, 1, C::CRITIC_DIM, rng);
        } else {
            const SlotRecord& parent = slots_[static_cast<std::size_t>(parent_idx)];
            detail::mutate_or_copy_array(reinterpret_cast<float*>(&s.actor_w),
                                         reinterpret_cast<const float*>(&parent.actor_w),
                                         static_cast<std::size_t>(C::ACTOR_PARAMS),
                                         params_.mutation,
                                         rng);
            detail::mutate_or_copy_array(reinterpret_cast<float*>(&s.critic_w),
                                         reinterpret_cast<const float*>(&parent.critic_w),
                                         static_cast<std::size_t>(C::CRITIC_PARAMS),
                                         params_.mutation,
                                         rng);
        }
    }

    /// 单槽位前向推理：Actor 掩码 Max+Mean 池化 -> MLP -> tanh 采样；开启 A2C 时同步计算 Critic V(s)。
    template <class InT, class OutT>
    void forward_slot(const SlotRecord& s,
                      const InT& in,
                      std::size_t net_idx,
                      std::uint64_t step_no,
                      float sigma,
                      Cache& cache,
                      OutT& out) const noexcept {
        std::memcpy(cache.observe, in.observe, sizeof(cache.observe));

        float max_pool[C::POOL_DIM];
        float mean_pool[C::POOL_DIM];
        for (int d = 0; d < C::POOL_DIM; ++d) {
            max_pool[d]        = -1.0e9f;
            mean_pool[d]       = 0.f;
            cache.a1_argmax[d] = static_cast<std::uint32_t>(C::OBS_N);
        }

        std::uint32_t valid_cnt = 0;
        for (int m = 0; m < C::OBS_N; ++m) {
            const float* obs_m = in.observe + m * C::OBS_DIM;
            if (obs_m[C::OBS_DIM - 1] == 0.f) {
                cache.valid_mask[m] = 0;
                continue;
            }
            cache.valid_mask[m] = 1;
            ++valid_cnt;
            float z[C::POOL_DIM];
            detail::colmajor_gemv(C::POOL_DIM, C::OBS_DIM, s.actor_w.Wa1, obs_m, s.actor_w.ba1, z);
            float* a1_m = cache.entity_a1 + m * C::POOL_DIM;
            for (int d = 0; d < C::POOL_DIM; ++d) {
                const float act_v = std::tanh(z[d]);
                a1_m[d]           = act_v;
                mean_pool[d] += act_v;
                if (act_v > max_pool[d]) {
                    max_pool[d]        = act_v;
                    cache.a1_argmax[d] = static_cast<std::uint32_t>(m);
                }
            }
        }
        cache.valid_count = valid_cnt;

        if (valid_cnt == 0) {
            std::memset(cache.trunk_in, 0, sizeof(float) * 2 * C::POOL_DIM);
        } else {
            const float inv_cnt = 1.0f / static_cast<float>(valid_cnt);
            for (int d = 0; d < C::POOL_DIM; ++d) {
                cache.trunk_in[d]               = max_pool[d];
                cache.trunk_in[C::POOL_DIM + d] = mean_pool[d] * inv_cnt;
            }
        }
        std::memcpy(cache.trunk_in + 2 * C::POOL_DIM, in.inner, sizeof(float) * C::INNER_DIM);

        float z2[C::HIDDEN_DIM];
        detail::colmajor_gemv(C::HIDDEN_DIM, C::TRUNK_IN_DIM, s.actor_w.Wa2, cache.trunk_in, s.actor_w.ba2, z2);
        for (int i = 0; i < C::HIDDEN_DIM; ++i) cache.h2[i] = std::tanh(z2[i]);

        float z3[C::HIDDEN_DIM];
        detail::colmajor_gemv(C::HIDDEN_DIM, C::HIDDEN_DIM, s.actor_w.Wa3, cache.h2, s.actor_w.ba3, z3);
        for (int i = 0; i < C::HIDDEN_DIM; ++i) cache.h3[i] = std::tanh(z3[i]);

        float z4[C::ACT_DIM];
        detail::colmajor_gemv(C::ACT_DIM, C::HIDDEN_DIM, s.actor_w.Wa4, cache.h3, s.actor_w.ba4, z4);
        for (int i = 0; i < C::ACT_DIM; ++i) cache.mu[i] = std::tanh(z4[i]);

        const float inv_sigma2 = 1.0f / std::max(sigma * sigma, 1.0e-8f);
        for (int i = 0; i < C::ACT_DIM; i += 2) {
            const std::uint64_t k0 = detail::splitmix64(
                params_.sampling.seed ^ (step_no * 0xd6e8feb86659fd93ULL) ^
                (net_idx * 31ULL + static_cast<std::size_t>(i)));
            const std::uint64_t k1 = detail::splitmix64(k0 ^ 0xa0761d6478bd642fULL);
            float n0 = 0.f, n1 = 0.f;
            detail::box_muller(k0, k1, n0, n1);

            const float a0 = detail::clamp_sym(cache.mu[i] + sigma * n0);
            out.act[i]     = a0;
            cache.score[i] = (a0 - cache.mu[i]) * inv_sigma2;
            if (i + 1 < C::ACT_DIM) {
                const float a1     = detail::clamp_sym(cache.mu[i + 1] + sigma * n1);
                out.act[i + 1]     = a1;
                cache.score[i + 1] = (a1 - cache.mu[i + 1]) * inv_sigma2;
            }
        }

        if (!params_.enable_online_a2c) {
            cache.value = 0.f;
            return;
        }

        float c1_max[C::CRITIC_DIM];
        for (int d = 0; d < C::CRITIC_DIM; ++d) {
            c1_max[d]          = -1.0e9f;
            cache.c1_argmax[d] = static_cast<std::uint32_t>(C::OBS_N);
        }
        for (int m = 0; m < C::OBS_N; ++m) {
            if (!cache.valid_mask[m]) continue;
            const float* obs_m = in.observe + m * C::OBS_DIM;
            float zc1[C::CRITIC_DIM];
            detail::colmajor_gemv(C::CRITIC_DIM, C::OBS_DIM, s.critic_w.Wc1, obs_m, s.critic_w.bc1, zc1);
            for (int d = 0; d < C::CRITIC_DIM; ++d) {
                if (zc1[d] > c1_max[d]) {
                    c1_max[d]          = zc1[d];
                    cache.c1_argmax[d] = static_cast<std::uint32_t>(m);
                }
            }
        }
        if (valid_cnt == 0) {
            std::memset(cache.c1, 0, sizeof(cache.c1));
        } else {
            for (int d = 0; d < C::CRITIC_DIM; ++d) cache.c1[d] = std::tanh(c1_max[d]);
        }
        std::memcpy(cache.c2_in, cache.c1, sizeof(cache.c1));
        std::memcpy(cache.c2_in + C::CRITIC_DIM, in.inner, sizeof(float) * C::INNER_DIM);

        float zc2[C::CRITIC_DIM];
        detail::colmajor_gemv(C::CRITIC_DIM, C::CRITIC_L2_IN, s.critic_w.Wc2, cache.c2_in, s.critic_w.bc2, zc2);
        for (int d = 0; d < C::CRITIC_DIM; ++d) cache.c2[d] = std::tanh(zc2[d]);

        float val = s.critic_w.bc3[0];
        for (int d = 0; d < C::CRITIC_DIM; ++d) val += s.critic_w.Wc3[d] * cache.c2[d];
        cache.value = val;
    }

    /// Critic 单步反向传播：沿 TD 误差优势方向更新价值网络权重，返回更新前梯度范数。
    float backward_critic(SlotRecord& s, const Cache& c, float advantage) noexcept {
        VW grad{};
        const float dv = advantage;
        grad.bc3[0]    = dv;
        float dc2[C::CRITIC_DIM];
        for (int d = 0; d < C::CRITIC_DIM; ++d) {
            grad.Wc3[d] = dv * c.c2[d];
            dc2[d]      = (dv * s.critic_w.Wc3[d]) * (1.0f - c.c2[d] * c.c2[d]);
        }
        detail::colmajor_ger_add(C::CRITIC_DIM, C::CRITIC_L2_IN, dc2, c.c2_in, grad.Wc2, grad.bc2);

        if (c.valid_count > 0) {
            float dc2_in[C::CRITIC_L2_IN];
            detail::colmajor_gemv_t(C::CRITIC_DIM, C::CRITIC_L2_IN, s.critic_w.Wc2, dc2, dc2_in);
            for (int d = 0; d < C::CRITIC_DIM; ++d) {
                const std::uint32_t jm = c.c1_argmax[d];
                if (jm >= static_cast<std::uint32_t>(C::OBS_N)) continue;
                const float dz1    = dc2_in[d] * (1.0f - c.c1[d] * c.c1[d]);
                grad.bc1[d] += dz1;
                const float* obs_j = c.observe + jm * C::OBS_DIM;
                for (int k = 0; k < C::OBS_DIM; ++k) {
                    grad.Wc1[k * C::CRITIC_DIM + d] += dz1 * obs_j[k];
                }
            }
        }
        return detail::apply_ascent_sgd(reinterpret_cast<float*>(&s.critic_w),
                                        reinterpret_cast<float*>(&s.critic_m),
                                        reinterpret_cast<float*>(&grad),
                                        static_cast<std::size_t>(C::CRITIC_PARAMS),
                                        params_.critic);
    }

    float backward_actor(SlotRecord& s, const Cache& c, float advantage) noexcept {
        AW grad{};
        float dz4[C::ACT_DIM];
        for (int i = 0; i < C::ACT_DIM; ++i) {
            dz4[i] = advantage * c.score[i] * (1.0f - c.mu[i] * c.mu[i]);
        }
        detail::colmajor_ger_add(C::ACT_DIM, C::HIDDEN_DIM, dz4, c.h3, grad.Wa4, grad.ba4);

        float dh3[C::HIDDEN_DIM], dz3[C::HIDDEN_DIM];
        detail::colmajor_gemv_t(C::ACT_DIM, C::HIDDEN_DIM, s.actor_w.Wa4, dz4, dh3);
        for (int i = 0; i < C::HIDDEN_DIM; ++i) dz3[i] = dh3[i] * (1.0f - c.h3[i] * c.h3[i]);
        detail::colmajor_ger_add(C::HIDDEN_DIM, C::HIDDEN_DIM, dz3, c.h2, grad.Wa3, grad.ba3);

        float dh2[C::HIDDEN_DIM], dz2[C::HIDDEN_DIM];
        detail::colmajor_gemv_t(C::HIDDEN_DIM, C::HIDDEN_DIM, s.actor_w.Wa3, dz3, dh2);
        for (int i = 0; i < C::HIDDEN_DIM; ++i) dz2[i] = dh2[i] * (1.0f - c.h2[i] * c.h2[i]);
        detail::colmajor_ger_add(C::HIDDEN_DIM, C::TRUNK_IN_DIM, dz2, c.trunk_in, grad.Wa2, grad.ba2);

        if (c.valid_count > 0) {
            float dtrunk[C::TRUNK_IN_DIM];
            detail::colmajor_gemv_t(C::HIDDEN_DIM, C::TRUNK_IN_DIM, s.actor_w.Wa2, dz2, dtrunk);
            const float inv_cnt = 1.0f / static_cast<float>(c.valid_count);

            for (int m = 0; m < C::OBS_N; ++m) {
                if (!c.valid_mask[m]) continue;
                const float* a1_m  = c.entity_a1 + m * C::POOL_DIM;
                const float* obs_m = c.observe + m * C::OBS_DIM;
                float dz1[C::POOL_DIM];
                for (int d = 0; d < C::POOL_DIM; ++d) {
                    float da1 = dtrunk[C::POOL_DIM + d] * inv_cnt;
                    if (c.a1_argmax[d] == static_cast<std::uint32_t>(m)) da1 += dtrunk[d];
                    dz1[d] = da1 * (1.0f - a1_m[d] * a1_m[d]);
                }
                detail::colmajor_ger_add(C::POOL_DIM, C::OBS_DIM, dz1, obs_m, grad.Wa1, grad.ba1);
            }
        }
        return detail::apply_ascent_sgd(reinterpret_cast<float*>(&s.actor_w),
                                        reinterpret_cast<float*>(&s.actor_m),
                                        reinterpret_cast<float*>(&grad),
                                        static_cast<std::size_t>(C::ACTOR_PARAMS),
                                        params_.actor);
    }

    std::size_t num_nets_ = 0;
    Params params_{};
    std::vector<SlotRecord> slots_{};
    std::vector<std::uint64_t> newborn_epoch_{};
    std::vector<std::uint64_t> parent_epoch_{};
    std::uint64_t epoch_        = 0;
    std::uint64_t step_counter_ = 0;
};

} // namespace agent_fcn
