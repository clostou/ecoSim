/**
 * @file sdf_map.hpp
 * @brief 基于线性时间可分离欧氏距离变换的二维预计算有向距离场（SdfMap）。
 *
 * 数据布局与约定：
 * - 栅格按 [row * cols + col] 连续行主序存储，格心世界坐标为 ((col + 0.5) * cell_size, (row + 0.5) * cell_size)；
 * - 可通行区域取值为到最近障碍表面的正欧氏距离（> 0），障碍内部取值为负嵌入深度（< 0）；
 * - 烘焙完成后整表保持只读，所有距离采样、梯度计算与视线检测均可由多线程无锁并发调用。
 */

#pragma once

#include "world_types.hpp"
#include <agent_types.hpp>
#include <cstdint>
#include <vector>

namespace ecosim {
namespace world {

/**
 * @brief 预计算二维欧氏有向距离场。
 */
class SdfMap {
public:
    static constexpr float kFarDistance              = 1.0e6f;
    static constexpr std::size_t kNumObstacleDirs    = 8;

    SdfMap() = default;
    SdfMap(std::uint32_t cols, std::uint32_t rows, float cell_size);

    /// 重置为空旷无障碍距离场（全表填充 +kFarDistance）。
    void reset_empty(std::uint32_t cols, std::uint32_t rows, float cell_size);

    /**
     * @brief 从二值障碍栅格（非 0 表示障碍，0 表示可通行）通过 O(W·H) 可分离抛物线下包络 EDT 烘焙有向距离场。
     * @param occupied_mask 长度必须等于 cols() * rows() 的行主序掩码。
     */
    void bake_from_mask(ecosim::agent::Span<const std::uint8_t> occupied_mask);

    /**
     * @brief 从矩形与圆形障碍原语集合光栅化二值掩码并烘焙有向距离场。
     * @param boxes        轴对齐矩形障碍列表。
     * @param circles      圆形障碍列表。
     * @param solid_border 若为 true，则将最外圈 1 格边界标记为实体围墙障碍。
     */
    void bake_from_primitives(ecosim::agent::Span<const ObstacleBox> boxes,
                              ecosim::agent::Span<const ObstacleCircle> circles,
                              bool solid_border = false);

    std::uint32_t cols() const noexcept { return cols_; }
    std::uint32_t rows() const noexcept { return rows_; }
    float cell_size() const noexcept { return cell_size_; }
    bool empty() const noexcept { return sdf_.empty(); }
    bool has_obstacles() const noexcept { return has_obstacles_; }

    ecosim::agent::Span<const float> raw_data() const noexcept {
        return {sdf_.data(), sdf_.size()};
    }

    /// O(1) 双线性插值采样世界坐标 (x, y) 处的有向欧氏距离（边界外夹紧到最近格心）。
    float sample_distance(float x, float y) const noexcept;

    /// O(1) 中心差分计算世界坐标 (x, y) 处指向可通行区域的单位外法线向量。
    ecosim::agent::Vec2f sample_gradient(float x, float y) const noexcept;

    /// 沿线段步进采样 sdf > 0 判定两点间地形视线是否通畅。
    bool has_line_of_sight(float x0, float y0, float x1, float y1) const noexcept;

    /**
     * @brief 查询观测者视野半径 max_radius 内的最近静态地形障碍表面相对位移（-grad * d_sdf）。
     * @return 若存在距离 <= max_radius 的静态障碍则返回 true，并写出相对位移与非负表面距离。
     */
    bool query_nearest_obstacle(float x,
                                float y,
                                float max_radius,
                                ecosim::agent::Vec2f& out_rel_offset,
                                float* out_surface_dist = nullptr) const noexcept;

    /// 生成观测者的最近静态障碍 ObservationEvent（视野内无障碍时返回 false）。
    bool make_obstacle_observation(std::uint32_t observer_slot,
                                   float x,
                                   float y,
                                   float max_radius,
                                   ecosim::agent::ObservationEvent& out_event) const noexcept;

    /**
     * @brief 带距离早停的 8 方向（上下左右及四条对角线）SDF 球追踪障碍检测：
     *        先读取 (x, y) 处 SDF 判断最近障碍是否位于 max_radius 内，若不在则立即返回 0；
     *        若在则沿 8 个固定单位方向执行球追踪，将命中的障碍观测写入 out_events（供送入 Top-16 排序）。
     * @return 命中的方向观测数量（范围 [0, 8]）。
     */
    std::size_t collect_directional_obstacles(
        std::uint32_t observer_slot,
        float x,
        float y,
        float max_radius,
        ecosim::agent::ObservationEvent out_events[kNumObstacleDirs]) const noexcept;

    /// 导出只读二维标量场视图供智能体模块采样。
    ecosim::agent::ScalarGridView as_grid_view() const noexcept {
        return ecosim::agent::ScalarGridView{
            ecosim::agent::Span<const float>(sdf_.data(), sdf_.size()),
            cols_,
            rows_,
            1u,
            cell_size_
        };
    }

private:
    std::uint32_t cols_ = 0;
    std::uint32_t rows_ = 0;
    float cell_size_    = 4.0f;
    float inv_cell_     = 0.25f;
    bool has_obstacles_ = false;
    std::vector<float> sdf_{};
};

} // namespace world
} // namespace ecosim
