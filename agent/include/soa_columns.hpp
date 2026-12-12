/**
 * @file soa_columns.hpp
 * @brief 智能体模块内部 32 字节对齐连续列容器与正交 SoA 列组（隔离于 ecosim::agent::detail）。
 */

#pragma once

#include "agent_types.hpp"
#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <new>
#include <stdexcept>
#include <type_traits>
#include <vector>

#if defined(_MSC_VER) && (defined(_M_X64) || defined(_M_ARM64))
#include <intrin.h>
#endif

namespace ecosim {
namespace agent {
namespace detail {

/// 计算非零 64 位无符号整数末尾连续 0 的个数（找到最低有效位 1 的下标 [0, 63]）。
inline std::uint32_t countr_zero64(std::uint64_t mask) noexcept {
#if defined(_MSC_VER) && (defined(_M_X64) || defined(_M_ARM64))
    unsigned long idx = 0;
    _BitScanForward64(&idx, mask);
    return static_cast<std::uint32_t>(idx);
#elif defined(__GNUC__) || defined(__clang__)
    return static_cast<std::uint32_t>(__builtin_ctzll(mask));
#else
    std::uint32_t c = 0;
    while ((mask & 1ULL) == 0ULL) {
        mask >>= 1;
        ++c;
    }
    return c;
#endif
}

/**
 * @brief 32 字节对齐的固定容量连续列数组（启动时一次性分配，运行期零扩容搬移）。
 */
template <class T>
class AlignedColumn {
    static_assert(std::is_trivially_copyable_v<T>, "AlignedColumn requires trivially copyable element type");

public:
    static constexpr std::size_t kAlignment = 32;

    AlignedColumn() noexcept = default;
    explicit AlignedColumn(std::size_t count, T init_val = T{}) { resize_and_fill(count, init_val); }

    ~AlignedColumn() noexcept { reset(); }

    AlignedColumn(const AlignedColumn&)            = delete;
    AlignedColumn& operator=(const AlignedColumn&) = delete;

    AlignedColumn(AlignedColumn&& other) noexcept
        : data_(other.data_), size_(other.size_) {
        other.data_ = nullptr;
        other.size_ = 0;
    }

    AlignedColumn& operator=(AlignedColumn&& other) noexcept {
        if (this != &other) {
            reset();
            data_       = other.data_;
            size_       = other.size_;
            other.data_ = nullptr;
            other.size_ = 0;
        }
        return *this;
    }

    void resize_and_fill(std::size_t count, T init_val = T{}) {
        reset();
        if (count == 0) {
            return;
        }
        const std::size_t raw_bytes    = count * sizeof(T);
        const std::size_t padded_bytes = ((raw_bytes + 63) / 64) * 64;
#if defined(_MSC_VER)
        void* p = _aligned_malloc(padded_bytes, kAlignment);
#else
        void* p = nullptr;
        if (posix_memalign(&p, kAlignment, padded_bytes) != 0) {
            p = nullptr;
        }
#endif
        if (!p) {
            throw std::bad_alloc();
        }
        data_ = static_cast<T*>(p);
        size_ = count;
        const std::size_t padded_elems = padded_bytes / sizeof(T);
        std::fill(data_, data_ + padded_elems, init_val);
    }

    void reset() noexcept {
        if (data_) {
#if defined(_MSC_VER)
            _aligned_free(data_);
#else
            std::free(data_);
#endif
            data_ = nullptr;
            size_ = 0;
        }
    }

    constexpr T* data() noexcept { return data_; }
    constexpr const T* data() const noexcept { return data_; }
    constexpr std::size_t size() const noexcept { return size_; }
    constexpr bool empty() const noexcept { return size_ == 0; }

    constexpr T& operator[](std::size_t idx) noexcept { return data_[idx]; }
    constexpr const T& operator[](std::size_t idx) const noexcept { return data_[idx]; }

    constexpr Span<T> span() noexcept { return {data_, size_}; }
    constexpr Span<const T> span() const noexcept { return {data_, size_}; }

private:
    T* data_          = nullptr;
    std::size_t size_ = 0;
};

/**
 * @brief 槽位生命周期管理列组（固定索引终身不变 + 64-bit 占空位图 + 代数校验）。
 */
struct SlotColumns {
    std::uint32_t capacity        = 0;
    std::uint32_t active_count    = 0;
    std::uint32_t high_water_mark = 0;
    std::uint32_t word_count      = 0;

    AlignedColumn<std::uint8_t> alive{};
    AlignedColumn<std::uint64_t> alive_bits{};
    AlignedColumn<std::uint32_t> generation{};
    std::vector<std::uint32_t> free_slots{};

    void init(std::uint32_t cap) {
        if (cap == 0) {
            throw std::invalid_argument("SlotColumns::init capacity must be > 0");
        }
        capacity        = cap;
        active_count    = 0;
        high_water_mark = 0;
        word_count      = (cap + 63u) / 64u;

        alive.resize_and_fill(cap, 0u);
        alive_bits.resize_and_fill(word_count, 0ULL);
        generation.resize_and_fill(cap, 1u);

        free_slots.resize(cap);
        for (std::uint32_t i = 0; i < cap; ++i) {
            free_slots[i] = cap - 1u - i;
        }
    }

    bool full() const noexcept { return free_slots.empty(); }

    std::uint32_t allocate_slot() noexcept {
        if (free_slots.empty()) {
            return 0xffffffffu;
        }
        const std::uint32_t s = free_slots.back();
        free_slots.pop_back();
        alive[s] = 1u;
        alive_bits[s >> 6] |= (1ULL << (s & 63u));
        ++active_count;
        if (s + 1u > high_water_mark) {
            high_water_mark = s + 1u;
        }
        return s;
    }

    bool deactivate_only(std::uint32_t s) noexcept {
        if (s >= capacity || alive[s] == 0u) {
            return false;
        }
        alive[s] = 0u;
        alive_bits[s >> 6] &= ~(1ULL << (s & 63u));
        --active_count;
        return true;
    }

    void recycle_deactivated(std::uint32_t s) {
        ++generation[s];
        free_slots.push_back(s);
    }

    bool release_slot(std::uint32_t s) {
        if (!deactivate_only(s)) {
            return false;
        }
        recycle_deactivated(s);
        return true;
    }

    constexpr EntityHandle make_handle(std::uint32_t s) const noexcept {
        return s < capacity ? EntityHandle{s, generation[s]} : EntityHandle{};
    }

    constexpr bool is_valid(EntityHandle h) const noexcept {
        return h.slot < capacity && alive[h.slot] != 0u && generation[h.slot] == h.generation;
    }

    template <class Fn>
    void for_each_alive(SlotRange range, Fn&& fn) const {
        const std::size_t limit = std::min<std::size_t>(range.end, high_water_mark);
        if (range.begin >= limit) {
            return;
        }
        const std::size_t first_word = range.begin >> 6;
        const std::size_t last_word  = (limit - 1) >> 6;

        for (std::size_t w = first_word; w <= last_word; ++w) {
            std::uint64_t bits = alive_bits[w];
            if (w == first_word) {
                const unsigned shift = static_cast<unsigned>(range.begin & 63u);
                bits &= (~0ULL << shift);
            }
            if (w == last_word) {
                const unsigned end_mod = static_cast<unsigned>(limit & 63u);
                if (end_mod != 0u) {
                    bits &= ((1ULL << end_mod) - 1ULL);
                }
            }
            while (bits != 0ULL) {
                const std::uint32_t tz   = countr_zero64(bits);
                const std::uint32_t slot = static_cast<std::uint32_t>((w << 6) + tz);
                fn(slot);
                bits &= (bits - 1ULL);
            }
        }
    }
};

struct SpatialColumns {
    AlignedColumn<float> pos_x{};
    AlignedColumn<float> pos_y{};
    AlignedColumn<float> radius{};

    void init(std::uint32_t cap, float default_radius = 4.0f) {
        pos_x.resize_and_fill(cap, 0.f);
        pos_y.resize_and_fill(cap, 0.f);
        radius.resize_and_fill(cap, default_radius);
    }
};

struct KinematicsColumns {
    AlignedColumn<float> vel_x{};
    AlignedColumn<float> vel_y{};
    AlignedColumn<float> next_vel_x{};
    AlignedColumn<float> next_vel_y{};
    AlignedColumn<float> drive_effort_sq{};

    void init(std::uint32_t cap) {
        vel_x.resize_and_fill(cap, 0.f);
        vel_y.resize_and_fill(cap, 0.f);
        next_vel_x.resize_and_fill(cap, 0.f);
        next_vel_y.resize_and_fill(cap, 0.f);
        drive_effort_sq.resize_and_fill(cap, 0.f);
    }
};

struct VitalityColumns {
    AlignedColumn<float> health{};
    AlignedColumn<float> stamina{};
    AlignedColumn<float> breed{};
    AlignedColumn<std::uint32_t> age{};

    void init(std::uint32_t cap) {
        health.resize_and_fill(cap, 0.f);
        stamina.resize_and_fill(cap, 0.f);
        breed.resize_and_fill(cap, 0.f);
        age.resize_and_fill(cap, 0u);
    }
};

} // namespace detail
} // namespace agent
} // namespace ecosim
