/**
 * @file world_types.hpp
 * @brief 世界模块基础配置、二维网格坐标映射与静态地形障碍几何原语定义。
 */

#pragma once

#include <agent_types.hpp>
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <stdexcept>

namespace ecosim {
namespace world {

/**
 * @brief 判断正浮点单元边长是否为精确的 2 的整数次幂（位于 [1, 2^20] 内），若是则输出对应位移量。
 */
inline bool try_compute_pow2_shift(float cell_size, std::uint32_t& out_shift) noexcept {
    if (!(cell_size >= 1.0f) || !std::isfinite(cell_size)) {
        return false;
    }
    for (std::uint32_t s = 0; s <= 20u; ++s) {
        if (cell_size == static_cast<float>(1u << s)) {
            out_shift = s;
            return true;
        }
    }
    return false;
}

/**
 * @brief 二维均匀网格坐标转换器（自动在 2 幂位移快速路径与通用浮点除法路径间切换）。
 */
struct GridSpec {
    std::uint32_t cols      = 128;
    std::uint32_t rows      = 128;
    float cell_size         = 32.0f;
    float inv_cell_size     = 1.0f / 32.0f;
    std::uint32_t pow2_shift = 5;
    bool use_pow2_shift     = true;

    static inline GridSpec make(float world_width, float world_height, float unit_cell_size) {
        if (!(world_width > 0.f) || !(world_height > 0.f) || !(unit_cell_size > 0.f) ||
            !std::isfinite(world_width) || !std::isfinite(world_height) || !std::isfinite(unit_cell_size)) {
            throw std::invalid_argument("GridSpec::make: invalid dimensions or cell_size");
        }
        GridSpec gs{};
        gs.cols          = std::max<std::uint32_t>(1u, static_cast<std::uint32_t>(std::ceil(world_width / unit_cell_size)));
        gs.rows          = std::max<std::uint32_t>(1u, static_cast<std::uint32_t>(std::ceil(world_height / unit_cell_size)));
        gs.cell_size     = unit_cell_size;
        gs.inv_cell_size = 1.0f / unit_cell_size;

        std::uint32_t sh = 0;
        if (try_compute_pow2_shift(unit_cell_size, sh)) {
            gs.pow2_shift     = sh;
            gs.use_pow2_shift = true;
        } else {
            const float lg    = unit_cell_size >= 1.0f ? std::floor(std::log2(unit_cell_size)) : 0.0f;
            gs.pow2_shift     = static_cast<std::uint32_t>(std::max(0.0f, lg));
            gs.use_pow2_shift = false;
        }
        return gs;
    }

    static inline GridSpec from_dims(std::uint32_t grid_cols, std::uint32_t grid_rows, float unit_cell_size) {
        if (grid_cols == 0 || grid_rows == 0 || !(unit_cell_size > 0.f) || !std::isfinite(unit_cell_size)) {
            throw std::invalid_argument("GridSpec::from_dims: invalid grid dimensions or cell_size");
        }
        GridSpec gs{};
        gs.cols          = grid_cols;
        gs.rows          = grid_rows;
        gs.cell_size     = unit_cell_size;
        gs.inv_cell_size = 1.0f / unit_cell_size;

        std::uint32_t sh = 0;
        if (try_compute_pow2_shift(unit_cell_size, sh)) {
            gs.pow2_shift     = sh;
            gs.use_pow2_shift = true;
        } else {
            const float lg    = unit_cell_size >= 1.0f ? std::floor(std::log2(unit_cell_size)) : 0.0f;
            gs.pow2_shift     = static_cast<std::uint32_t>(std::max(0.0f, lg));
            gs.use_pow2_shift = false;
        }
        return gs;
    }

    constexpr std::uint32_t num_cells() const noexcept { return cols * rows; }

    inline std::int32_t clamp_col(float x) const noexcept {
        if (!(x > 0.0f)) {
            return 0;
        }
        const int raw = use_pow2_shift
                            ? (static_cast<int>(x) >> static_cast<int>(pow2_shift))
                            : static_cast<int>(x * inv_cell_size);
        const int hi  = static_cast<int>(cols) - 1;
        return raw < 0 ? 0 : (raw > hi ? hi : raw);
    }

    inline std::int32_t clamp_row(float y) const noexcept {
        if (!(y > 0.0f)) {
            return 0;
        }
        const int raw = use_pow2_shift
                            ? (static_cast<int>(y) >> static_cast<int>(pow2_shift))
                            : static_cast<int>(y * inv_cell_size);
        const int hi  = static_cast<int>(rows) - 1;
        return raw < 0 ? 0 : (raw > hi ? hi : raw);
    }

    inline std::uint32_t cell_index(float x, float y) const noexcept {
        const auto gx = static_cast<std::uint32_t>(clamp_col(x));
        const auto gy = static_cast<std::uint32_t>(clamp_row(y));
        return gy * cols + gx;
    }
};

/**
 * @brief 轴对齐矩形静态地形障碍原语（闭区间 [min_x, max_x] × [min_y, max_y] 为不可通行区域）。
 */
struct ObstacleBox {
    float min_x = 0.0f;
    float min_y = 0.0f;
    float max_x = 0.0f;
    float max_y = 0.0f;

    static constexpr ObstacleBox from_min_max(float x0, float y0, float x1, float y1) noexcept {
        return ObstacleBox{
            x0 < x1 ? x0 : x1,
            y0 < y1 ? y0 : y1,
            x0 < x1 ? x1 : x0,
            y0 < y1 ? y1 : y0
        };
    }

    static constexpr ObstacleBox from_center(float cx, float cy, float half_w, float half_h) noexcept {
        const float hw = half_w > 0.f ? half_w : 0.f;
        const float hh = half_h > 0.f ? half_h : 0.f;
        return ObstacleBox{cx - hw, cy - hh, cx + hw, cy + hh};
    }

    constexpr bool contains(float x, float y) const noexcept {
        return x >= min_x && x <= max_x && y >= min_y && y <= max_y;
    }
};

/**
 * @brief 圆形静态地形障碍原语（到圆心距离 <= radius 的区域为不可通行区域）。
 */
struct ObstacleCircle {
    float cx     = 0.0f;
    float cy     = 0.0f;
    float radius = 0.0f;

    constexpr bool contains(float x, float y) const noexcept {
        if (!(radius > 0.0f)) {
            return false;
        }
        const float dx = x - cx;
        const float dy = y - cy;
        return (dx * dx + dy * dy) <= (radius * radius);
    }
};

/**
 * @brief 世界仿真空间几何、碰撞物理与非生物气候演化参数配置。
 */
struct WorldConfig {
    // --- 空间尺度与多分辨率网格 ---
    float width             = 4096.0f; ///< 世界连续平面宽度 (> 0)
    float height            = 4096.0f; ///< 世界连续平面高度 (> 0)
    float cell_size         = 32.0f;   ///< 动/静态空间加速网格与局部密度场单元边长（默认 128×128, shift=5）
    float sdf_cell_size     = 4.0f;    ///< 预计算地形有向距离场单元边长（默认 1024×1024）
    float climate_cell_size = 32.0f;   ///< 二维气候宜居度场单元边长（默认 128×128）

    // --- 时间步进与昼夜周期 ---
    float dt                       = 1.0f; ///< 物理运动积分时间步长 (> 0)
    std::uint32_t day_period_ticks = 600;  ///< 单个昼夜循环的总步数 (> 0)
    std::uint64_t initial_tick     = 0;    ///< 起始全局相位步数（0 对应午夜，day_period_ticks/2 对应正午）
    std::uint32_t num_species      = 2;    ///< 动物密度场初始分层物种容量 (>= 1，运行期自动兼容更大物种目录)

    // --- 感知视线与刚体碰撞解算参数 ---
    bool enable_terrain_los            = true;  ///< 感知阶段是否启用地形 SDF 视线阻挡过滤
    bool enable_multi_dir_obstacle_obs = true;  ///< 最近障碍进入视野时是否启用 8 方向（上下左右与对角线）球追踪观测；false 则仅取单最近垂足
    float animal_repulsion_stiffness   = 0.50f; ///< 动物间雅可比对称位置排斥松弛系数 ∈ (0, 1]
    float plant_repulsion_stiffness  = 1.00f; ///< 静态植物中心树干对动物的刚体排斥系数 ∈ (0, 1]
    float contact_slop               = 0.25f; ///< 几何接触事件判定的表面距离容差 (>= 0)

    // --- 二维气候宜居度场演化参数 ---
    float base_climate              = 0.75f; ///< 空间基准气候宜居度均值 ∈ [0, 1]
    float climate_spatial_amplitude = 0.15f; ///< 空间基准宜居度异质性振幅 ∈ [0, 1]
    float climate_relax_rate        = 0.02f; ///< 每步朝空间基准宜居度恢复的松弛率 ∈ [0, 1]
    float climate_diffusion_rate    = 0.08f; ///< 邻域四连通扩散平滑权重 ∈ [0, 0.5]
    float climate_wave_amplitude    = 0.03f; ///< 季节/天气慢变微扰振幅 ∈ [0, 1]
    std::uint32_t climate_season_period = 2400; ///< 气候慢变周期步数 (> 0)
    std::uint32_t climate_tile_rows     = 16;   ///< 多线程原位更新的行块高度 (>= 1)

    inline GridSpec spatial_grid_spec() const {
        return GridSpec::make(width, height, cell_size);
    }

    inline GridSpec sdf_grid_spec() const {
        return GridSpec::make(width, height, sdf_cell_size);
    }

    inline GridSpec climate_grid_spec() const {
        return GridSpec::make(width, height, climate_cell_size);
    }

    inline std::uint32_t grid_cols() const { return spatial_grid_spec().cols; }
    inline std::uint32_t grid_rows() const { return spatial_grid_spec().rows; }
    inline std::uint32_t sdf_cols() const { return sdf_grid_spec().cols; }
    inline std::uint32_t sdf_rows() const { return sdf_grid_spec().rows; }
    inline std::uint32_t climate_cols() const { return climate_grid_spec().cols; }
    inline std::uint32_t climate_rows() const { return climate_grid_spec().rows; }
    inline std::uint32_t cell_shift() const { return spatial_grid_spec().pow2_shift; }
    inline bool is_cell_size_pow2() const noexcept {
        std::uint32_t sh = 0;
        return try_compute_pow2_shift(cell_size, sh);
    }

    inline void validate() const {
        if (!(width > 0.f) || !std::isfinite(width) || !(height > 0.f) || !std::isfinite(height)) {
            throw std::invalid_argument("WorldConfig::validate: width and height must be finite and > 0");
        }
        if (!(cell_size > 0.f) || !std::isfinite(cell_size)) {
            throw std::invalid_argument("WorldConfig::validate: cell_size must be finite and > 0");
        }
        if (!(sdf_cell_size > 0.f) || !std::isfinite(sdf_cell_size)) {
            throw std::invalid_argument("WorldConfig::validate: sdf_cell_size must be finite and > 0");
        }
        if (!(climate_cell_size > 0.f) || !std::isfinite(climate_cell_size)) {
            throw std::invalid_argument("WorldConfig::validate: climate_cell_size must be finite and > 0");
        }
        if (!(dt > 0.f) || !std::isfinite(dt)) {
            throw std::invalid_argument("WorldConfig::validate: dt must be finite and > 0");
        }
        if (day_period_ticks == 0u) {
            throw std::invalid_argument("WorldConfig::validate: day_period_ticks must be > 0");
        }
        if (num_species == 0u) {
            throw std::invalid_argument("WorldConfig::validate: num_species must be >= 1");
        }
        if (!(animal_repulsion_stiffness > 0.f) || animal_repulsion_stiffness > 1.0f ||
            !std::isfinite(animal_repulsion_stiffness)) {
            throw std::invalid_argument("WorldConfig::validate: animal_repulsion_stiffness must be in (0, 1]");
        }
        if (!(plant_repulsion_stiffness > 0.f) || plant_repulsion_stiffness > 1.0f ||
            !std::isfinite(plant_repulsion_stiffness)) {
            throw std::invalid_argument("WorldConfig::validate: plant_repulsion_stiffness must be in (0, 1]");
        }
        if (contact_slop < 0.f || !std::isfinite(contact_slop)) {
            throw std::invalid_argument("WorldConfig::validate: contact_slop must be finite and >= 0");
        }
        if (base_climate < 0.f || base_climate > 1.f || !std::isfinite(base_climate)) {
            throw std::invalid_argument("WorldConfig::validate: base_climate must be in [0, 1]");
        }
        if (climate_spatial_amplitude < 0.f || climate_spatial_amplitude > 1.f ||
            !std::isfinite(climate_spatial_amplitude)) {
            throw std::invalid_argument("WorldConfig::validate: climate_spatial_amplitude must be in [0, 1]");
        }
        if (climate_relax_rate < 0.f || climate_relax_rate > 1.f || !std::isfinite(climate_relax_rate)) {
            throw std::invalid_argument("WorldConfig::validate: climate_relax_rate must be in [0, 1]");
        }
        if (climate_diffusion_rate < 0.f || climate_diffusion_rate > 0.5f ||
            !std::isfinite(climate_diffusion_rate)) {
            throw std::invalid_argument("WorldConfig::validate: climate_diffusion_rate must be in [0, 0.5]");
        }
        if (climate_wave_amplitude < 0.f || climate_wave_amplitude > 1.f ||
            !std::isfinite(climate_wave_amplitude)) {
            throw std::invalid_argument("WorldConfig::validate: climate_wave_amplitude must be in [0, 1]");
        }
        if (climate_season_period == 0u || climate_tile_rows == 0u) {
            throw std::invalid_argument("WorldConfig::validate: climate_season_period and climate_tile_rows must be > 0");
        }
    }
};

} // namespace world
} // namespace ecosim
