/**
 * @file climate_env.hpp
 * @brief 二维非生物气候宜居度场与全局昼夜节律状态管理（EnvironmentField）。
 *
 * 线程并发与内存约定：
 * - climate_grid_ 按 [row * cols + col] 连续存储，取值严格位于 [0, 1]；
 * - step_in_place 先在协调线程保存行块（Row-Tile）上下边界 Halo 行快照，随后交由 IParallelFor 按互不重叠的行块并发原位更新，
 *   无需整表双缓冲即可保证零数据竞争、跨线程数位级确定性以及输出视图指针恒定。
 */

#pragma once

#include "world_types.hpp"
#include <agent_types.hpp>
#include <parallel_executor.hpp>
#include <cstdint>
#include <vector>

namespace ecosim {
namespace world {

/**
 * @brief 非生物气候宜居度场与昼夜节律控制器。
 */
class EnvironmentField {
public:
    EnvironmentField() = default;
    explicit EnvironmentField(const WorldConfig& cfg);

    void reset(const WorldConfig& cfg);

    /**
     * @brief 计算给定全局步数下的昼夜节律标量：(1 - cos(2*pi * t / T_day)) / 2 ∈ [0, 1]。
     */
    static float compute_day_tick(std::uint64_t step_tick, std::uint32_t day_period_ticks) noexcept;

    /**
     * @brief 将整张气候场与空间基准场同时重置为指定常数宜居度（自动夹紧至 [0, 1]）。
     */
    void fill_uniform(float habitability) noexcept;

    /**
     * @brief 设置单格当前气候宜居度（自动夹紧至 [0, 1]）。
     */
    void set_cell(std::uint32_t col, std::uint32_t row, float habitability) noexcept;

    /**
     * @brief 设置单格空间基准气候宜居度（自动夹紧至 [0, 1]）。
     */
    void set_baseline_cell(std::uint32_t col, std::uint32_t row, float baseline_habitability) noexcept;

    /**
     * @brief 显式覆盖当前昼夜标量（自动夹紧至 [0, 1]）。
     */
    void set_day_tick(float tick_value) noexcept {
        day_tick_ = ecosim::agent::clampf(tick_value, 0.0f, 1.0f);
    }

    /**
     * @brief 按二维网格行块并行原位推进单步气候扩散/源汇恢复，并更新 step_index 对应的 day_tick。
     */
    void step_in_place(ecosim::agent::IParallelFor& executor, std::uint64_t step_index);

    std::uint32_t cols() const noexcept { return spec_.cols; }
    std::uint32_t rows() const noexcept { return spec_.rows; }
    float cell_size() const noexcept { return spec_.cell_size; }
    float day_tick() const noexcept { return day_tick_; }

    ecosim::agent::Span<const float> raw_climate() const noexcept {
        return {climate_grid_.data(), climate_grid_.size()};
    }

    ecosim::agent::Span<const float> baseline_climate() const noexcept {
        return {baseline_grid_.data(), baseline_grid_.size()};
    }

    /// 导出只读二维标量网格视图。
    ecosim::agent::ScalarGridView as_grid_view() const noexcept {
        return ecosim::agent::ScalarGridView{
            ecosim::agent::Span<const float>(climate_grid_.data(), climate_grid_.size()),
            spec_.cols,
            spec_.rows,
            1u,
            spec_.cell_size
        };
    }

private:
    GridSpec spec_{};
    std::uint32_t day_period_ticks_ = 600;
    std::uint32_t season_period_    = 2400;
    std::uint32_t tile_rows_        = 16;

    float relax_rate_     = 0.02f;
    float diffusion_rate_ = 0.08f;
    float wave_amplitude_ = 0.03f;
    float day_tick_       = 0.0f;

    std::vector<float> climate_grid_{};
    std::vector<float> baseline_grid_{};

    // 轻量级行块边界缓冲：每个行块保存上边界邻行、下边界邻行与单行滚动暂存，免除全表双缓冲
    std::vector<float> tile_north_halos_{};
    std::vector<float> tile_south_halos_{};
    std::vector<float> tile_row_scratch_{};
};

} // namespace world
} // namespace ecosim
