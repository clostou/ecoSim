/**
 * @file climate_env.cpp
 * @brief 二维气候宜居度场行块原位并行更新与昼夜节律步进实现。
 */

#include "climate_env.hpp"
#include <algorithm>
#include <cmath>
#include <cstring>

namespace ecosim {
namespace world {

namespace {
constexpr float kTwoPi = 6.28318530717958647692f;
} // namespace

EnvironmentField::EnvironmentField(const WorldConfig& cfg) {
    reset(cfg);
}

float EnvironmentField::compute_day_tick(std::uint64_t step_tick, std::uint32_t day_period_ticks) noexcept {
    if (day_period_ticks == 0u) {
        return 1.0f;
    }
    const std::uint64_t phase_ticks = step_tick % static_cast<std::uint64_t>(day_period_ticks);
    const float angle = kTwoPi * (static_cast<float>(phase_ticks) / static_cast<float>(day_period_ticks));
    return ecosim::agent::clampf(0.5f * (1.0f - std::cos(angle)), 0.0f, 1.0f);
}

void EnvironmentField::reset(const WorldConfig& cfg) {
    cfg.validate();
    spec_             = cfg.climate_grid_spec();
    day_period_ticks_ = cfg.day_period_ticks;
    season_period_    = cfg.climate_season_period;
    tile_rows_        = std::max<std::uint32_t>(1u, cfg.climate_tile_rows);
    relax_rate_       = cfg.climate_relax_rate;
    diffusion_rate_   = cfg.climate_diffusion_rate;
    wave_amplitude_   = cfg.climate_wave_amplitude;
    day_tick_         = compute_day_tick(cfg.initial_tick, day_period_ticks_);

    const std::size_t total = spec_.num_cells();
    climate_grid_.resize(total, cfg.base_climate);
    baseline_grid_.resize(total, cfg.base_climate);

    const float inv_cols = 1.0f / static_cast<float>(std::max<std::uint32_t>(1u, spec_.cols));
    const float inv_rows = 1.0f / static_cast<float>(std::max<std::uint32_t>(1u, spec_.rows));

    for (std::uint32_t r = 0; r < spec_.rows; ++r) {
        const float ny          = (static_cast<float>(r) + 0.5f) * inv_rows;
        const float wy          = std::cos(kTwoPi * ny);
        const std::size_t r_off = static_cast<std::size_t>(r) * spec_.cols;
        for (std::uint32_t c = 0; c < spec_.cols; ++c) {
            const float nx  = (static_cast<float>(c) + 0.5f) * inv_cols;
            const float wx  = std::sin(kTwoPi * nx);
            const float val = ecosim::agent::clampf(
                cfg.base_climate + cfg.climate_spatial_amplitude * 0.5f * (wx + wy),
                0.0f,
                1.0f);
            baseline_grid_[r_off + c] = val;
            climate_grid_[r_off + c]  = val;
        }
    }

    const std::size_t num_tiles = (spec_.rows + tile_rows_ - 1u) / tile_rows_;
    tile_north_halos_.assign(num_tiles * spec_.cols, 0.0f);
    tile_south_halos_.assign(num_tiles * spec_.cols, 0.0f);
    tile_row_scratch_.assign(num_tiles * 2u * spec_.cols, 0.0f);
}

void EnvironmentField::fill_uniform(float habitability) noexcept {
    const float clamped = ecosim::agent::clampf(habitability, 0.0f, 1.0f);
    std::fill(climate_grid_.begin(), climate_grid_.end(), clamped);
    std::fill(baseline_grid_.begin(), baseline_grid_.end(), clamped);
}

void EnvironmentField::set_cell(std::uint32_t col, std::uint32_t row, float habitability) noexcept {
    if (col < spec_.cols && row < spec_.rows) {
        climate_grid_[static_cast<std::size_t>(row) * spec_.cols + col] =
            ecosim::agent::clampf(habitability, 0.0f, 1.0f);
    }
}

void EnvironmentField::set_baseline_cell(std::uint32_t col, std::uint32_t row, float baseline_habitability) noexcept {
    if (col < spec_.cols && row < spec_.rows) {
        baseline_grid_[static_cast<std::size_t>(row) * spec_.cols + col] =
            ecosim::agent::clampf(baseline_habitability, 0.0f, 1.0f);
    }
}

void EnvironmentField::step_in_place(ecosim::agent::IParallelFor& executor, std::uint64_t step_index) {
    day_tick_ = compute_day_tick(step_index, day_period_ticks_);
    if (climate_grid_.empty() || spec_.cols == 0u || spec_.rows == 0u) {
        return;
    }

    const std::uint32_t cols    = spec_.cols;
    const std::uint32_t rows    = spec_.rows;
    const std::size_t num_tiles = (rows + tile_rows_ - 1u) / tile_rows_;

    if (tile_north_halos_.size() < num_tiles * cols) {
        tile_north_halos_.resize(num_tiles * cols);
        tile_south_halos_.resize(num_tiles * cols);
        tile_row_scratch_.resize(num_tiles * 2u * cols);
    }

    // 协调线程预先拷贝各行块上下邻行快照（仅 2 * num_tiles 行），彻底消除并发读写边界行的数据竞争
    const std::size_t row_bytes = static_cast<std::size_t>(cols) * sizeof(float);
    for (std::size_t t = 0; t < num_tiles; ++t) {
        const std::uint32_t r_beg  = static_cast<std::uint32_t>(t) * tile_rows_;
        const std::uint32_t r_end  = std::min<std::uint32_t>(rows, r_beg + tile_rows_);
        const std::uint32_t r_up   = (r_beg > 0u) ? (r_beg - 1u) : 0u;
        const std::uint32_t r_down = (r_end < rows) ? r_end : (rows - 1u);

        std::memcpy(tile_north_halos_.data() + t * cols,
                    climate_grid_.data() + static_cast<std::size_t>(r_up) * cols,
                    row_bytes);
        std::memcpy(tile_south_halos_.data() + t * cols,
                    climate_grid_.data() + static_cast<std::size_t>(r_down) * cols,
                    row_bytes);
    }

    const std::uint64_t s_mod = season_period_ > 0u ? (step_index % season_period_) : 0u;
    const float season_phase  = season_period_ > 0u
                                    ? (kTwoPi * static_cast<float>(s_mod) / static_cast<float>(season_period_))
                                    : 0.0f;
    const float inv_cols      = 1.0f / static_cast<float>(cols);
    const float inv_rows      = 1.0f / static_cast<float>(rows);

    executor.parallel_for(num_tiles, 1u, [&](ecosim::agent::SlotRange tr) {
        for (std::size_t t = tr.begin; t < tr.end; ++t) {
            const std::uint32_t r_beg = static_cast<std::uint32_t>(t) * tile_rows_;
            const std::uint32_t r_end = std::min<std::uint32_t>(rows, r_beg + tile_rows_);

            float* prev_row = tile_row_scratch_.data() + (t * 2u) * cols;
            float* curr_row = tile_row_scratch_.data() + (t * 2u + 1u) * cols;
            std::memcpy(prev_row, tile_north_halos_.data() + t * cols, row_bytes);

            const float* south_halo = tile_south_halos_.data() + t * cols;

            for (std::uint32_t r = r_beg; r < r_end; ++r) {
                float* dst_row = climate_grid_.data() + static_cast<std::size_t>(r) * cols;
                std::memcpy(curr_row, dst_row, row_bytes);

                const float* next_row = (r + 1u < r_end)
                                            ? (climate_grid_.data() + static_cast<std::size_t>(r + 1u) * cols)
                                            : south_halo;
                const float* base_row = baseline_grid_.data() + static_cast<std::size_t>(r) * cols;
                const float ny        = (static_cast<float>(r) + 0.5f) * inv_rows;

                for (std::uint32_t c = 0; c < cols; ++c) {
                    const std::uint32_t c_left  = (c > 0u) ? (c - 1u) : 0u;
                    const std::uint32_t c_right = (c + 1u < cols) ? (c + 1u) : (cols - 1u);

                    const float center       = curr_row[c];
                    const float neighbor_avg = 0.25f * (curr_row[c_left] + curr_row[c_right] +
                                                        prev_row[c] + next_row[c]);
                    const float diffused     = center + diffusion_rate_ * (neighbor_avg - center);

                    const float nx     = (static_cast<float>(c) + 0.5f) * inv_cols;
                    const float wave   = wave_amplitude_ * std::sin(season_phase + kTwoPi * (nx + 0.5f * ny));
                    const float target = ecosim::agent::clampf(base_row[c] + wave, 0.0f, 1.0f);
                    const float next_v = diffused + relax_rate_ * (target - diffused);

                    dst_row[c] = ecosim::agent::clampf(next_v, 0.0f, 1.0f);
                }

                std::swap(prev_row, curr_row);
            }
        }
    });
}

} // namespace world
} // namespace ecosim
