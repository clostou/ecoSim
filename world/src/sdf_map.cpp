/**
 * @file sdf_map.cpp
 * @brief 线性时间可分离欧氏距离变换与二维有向距离场采样实现。
 */

#include "sdf_map.hpp"
#include <algorithm>
#include <cmath>
#include <limits>
#include <stdexcept>

namespace ecosim {
namespace world {

namespace {

constexpr double kEdtInf = 1.0e18;

/**
 * @brief Felzenszwalb-Huttenlocher 一维抛物线下包络平方距离变换。
 *
 * 仅对 f[q] < kEdtInf 的有限源点构建下包络，避免大常数相减导致浮点精度损失。
 * 若整条一维切片无任何有限源点，输出全为 kEdtInf。
 */
void edt_1d_finite(const double* f,
                   std::uint32_t n,
                   double* out_d,
                   int* scratch_v,
                   double* scratch_z) noexcept {
    int k = -1;
    for (std::uint32_t q_u = 0; q_u < n; ++q_u) {
        const double fq = f[q_u];
        if (fq >= kEdtInf) {
            continue;
        }
        const int q     = static_cast<int>(q_u);
        const double q2 = static_cast<double>(q) * static_cast<double>(q);

        if (k < 0) {
            k             = 0;
            scratch_v[0]  = q;
            scratch_z[0]  = -std::numeric_limits<double>::infinity();
            scratch_z[1]  = std::numeric_limits<double>::infinity();
            continue;
        }

        double s = 0.0;
        for (;;) {
            const int vk     = scratch_v[k];
            const double vk2 = static_cast<double>(vk) * static_cast<double>(vk);
            s                = ((fq + q2) - (f[vk] + vk2)) / (2.0 * static_cast<double>(q - vk));
            if (s > scratch_z[k]) {
                break;
            }
            --k;
            if (k < 0) {
                s = -std::numeric_limits<double>::infinity();
                break;
            }
        }
        ++k;
        scratch_v[k]     = q;
        scratch_z[k]     = s;
        scratch_z[k + 1] = std::numeric_limits<double>::infinity();
    }

    if (k < 0) {
        std::fill(out_d, out_d + n, kEdtInf);
        return;
    }

    int cur = 0;
    for (std::uint32_t q_u = 0; q_u < n; ++q_u) {
        const double qd = static_cast<double>(q_u);
        while (scratch_z[cur + 1] < qd) {
            ++cur;
        }
        const double diff = qd - static_cast<double>(scratch_v[cur]);
        out_d[q_u]        = diff * diff + f[scratch_v[cur]];
    }
}

/**
 * @brief 计算从每个栅格中心到最近目标栅格（occupied_mask[i] != 0 == target_nonzero）中心的平方栅格距离。
 */
void compute_edt_2d_sq(const std::uint8_t* occupied_mask,
                       std::uint32_t cols,
                       std::uint32_t rows,
                       bool target_nonzero,
                       std::vector<double>& out_dist_sq) {
    const std::size_t total = static_cast<std::size_t>(cols) * static_cast<std::size_t>(rows);
    out_dist_sq.assign(total, kEdtInf);

    const std::uint32_t max_dim = std::max(cols, rows);
    std::vector<double> f_in(max_dim, kEdtInf);
    std::vector<double> d_out(max_dim, kEdtInf);
    std::vector<int> v_buf(max_dim, 0);
    std::vector<double> z_buf(static_cast<std::size_t>(max_dim) + 1u, 0.0);

    // 第一趟：按行执行一维平方欧氏变换
    for (std::uint32_t r = 0; r < rows; ++r) {
        const std::size_t row_off = static_cast<std::size_t>(r) * cols;
        for (std::uint32_t c = 0; c < cols; ++c) {
            const bool is_src = (occupied_mask[row_off + c] != 0u) == target_nonzero;
            f_in[c]           = is_src ? 0.0 : kEdtInf;
        }
        edt_1d_finite(f_in.data(), cols, out_dist_sq.data() + row_off, v_buf.data(), z_buf.data());
    }

    // 第二趟：按列执行一维平方欧氏变换
    for (std::uint32_t c = 0; c < cols; ++c) {
        for (std::uint32_t r = 0; r < rows; ++r) {
            f_in[r] = out_dist_sq[static_cast<std::size_t>(r) * cols + c];
        }
        edt_1d_finite(f_in.data(), rows, d_out.data(), v_buf.data(), z_buf.data());
        for (std::uint32_t r = 0; r < rows; ++r) {
            out_dist_sq[static_cast<std::size_t>(r) * cols + c] = d_out[r];
        }
    }
}

} // namespace

SdfMap::SdfMap(std::uint32_t cols, std::uint32_t rows, float cell_size) {
    reset_empty(cols, rows, cell_size);
}

void SdfMap::reset_empty(std::uint32_t cols, std::uint32_t rows, float cell_size) {
    if (cols == 0u || rows == 0u || !(cell_size > 0.0f) || !std::isfinite(cell_size)) {
        throw std::invalid_argument("SdfMap::reset_empty: invalid dimensions or cell_size");
    }
    cols_          = cols;
    rows_          = rows;
    cell_size_     = cell_size;
    inv_cell_      = 1.0f / cell_size;
    has_obstacles_ = false;
    sdf_.assign(static_cast<std::size_t>(cols) * static_cast<std::size_t>(rows), kFarDistance);
}

void SdfMap::bake_from_mask(ecosim::agent::Span<const std::uint8_t> occupied_mask) {
    const std::size_t total = static_cast<std::size_t>(cols_) * static_cast<std::size_t>(rows_);
    if (total == 0u || occupied_mask.size() != total) {
        throw std::invalid_argument("SdfMap::bake_from_mask: mask size mismatch with grid dimensions");
    }

    std::size_t occ_count = 0;
    for (std::size_t i = 0; i < total; ++i) {
        if (occupied_mask[i] != 0u) {
            ++occ_count;
        }
    }

    sdf_.resize(total);
    if (occ_count == 0u) {
        has_obstacles_ = false;
        std::fill(sdf_.begin(), sdf_.end(), kFarDistance);
        return;
    }
    has_obstacles_ = true;
    if (occ_count == total) {
        std::fill(sdf_.begin(), sdf_.end(), -kFarDistance);
        return;
    }

    std::vector<double> dist_to_occ_sq;
    std::vector<double> dist_to_free_sq;
    compute_edt_2d_sq(occupied_mask.data(), cols_, rows_, true, dist_to_occ_sq);
    compute_edt_2d_sq(occupied_mask.data(), cols_, rows_, false, dist_to_free_sq);

    const double scale = static_cast<double>(cell_size_);
    for (std::size_t i = 0; i < total; ++i) {
        if (occupied_mask[i] == 0u) {
            const double d_cells = std::sqrt(std::max(0.0, dist_to_occ_sq[i]));
            sdf_[i]              = static_cast<float>((d_cells - 0.5) * scale);
        } else {
            const double d_cells = std::sqrt(std::max(0.0, dist_to_free_sq[i]));
            sdf_[i]              = static_cast<float>(-(d_cells - 0.5) * scale);
        }
    }
}

void SdfMap::bake_from_primitives(ecosim::agent::Span<const ObstacleBox> boxes,
                                  ecosim::agent::Span<const ObstacleCircle> circles,
                                  bool solid_border) {
    const std::size_t total = static_cast<std::size_t>(cols_) * static_cast<std::size_t>(rows_);
    if (total == 0u) {
        throw std::invalid_argument("SdfMap::bake_from_primitives: uninitialized SdfMap");
    }

    std::vector<std::uint8_t> mask(total, 0u);
    if (solid_border) {
        for (std::uint32_t c = 0; c < cols_; ++c) {
            mask[c]                                              = 1u;
            mask[static_cast<std::size_t>(rows_ - 1u) * cols_ + c] = 1u;
        }
        for (std::uint32_t r = 0; r < rows_; ++r) {
            mask[static_cast<std::size_t>(r) * cols_]                 = 1u;
            mask[static_cast<std::size_t>(r) * cols_ + (cols_ - 1u)] = 1u;
        }
    }

    if (!boxes.empty() || !circles.empty()) {
        for (std::uint32_t r = 0; r < rows_; ++r) {
            const float cy          = (static_cast<float>(r) + 0.5f) * cell_size_;
            const std::size_t r_off = static_cast<std::size_t>(r) * cols_;
            for (std::uint32_t c = 0; c < cols_; ++c) {
                if (mask[r_off + c] != 0u) {
                    continue;
                }
                const float cx = (static_cast<float>(c) + 0.5f) * cell_size_;
                bool hit       = false;
                for (const ObstacleBox& b : boxes) {
                    if (b.contains(cx, cy)) {
                        hit = true;
                        break;
                    }
                }
                if (!hit) {
                    for (const ObstacleCircle& cir : circles) {
                        if (cir.contains(cx, cy)) {
                            hit = true;
                            break;
                        }
                    }
                }
                if (hit) {
                    mask[r_off + c] = 1u;
                }
            }
        }
    }

    bake_from_mask(ecosim::agent::Span<const std::uint8_t>(mask.data(), mask.size()));
}

float SdfMap::sample_distance(float x, float y) const noexcept {
    if (sdf_.empty()) {
        return kFarDistance;
    }
    const float max_u = static_cast<float>(cols_ > 0u ? (cols_ - 1u) : 0u);
    const float max_v = static_cast<float>(rows_ > 0u ? (rows_ - 1u) : 0u);

    const float u = ecosim::agent::clampf(x * inv_cell_ - 0.5f, 0.0f, max_u);
    const float v = ecosim::agent::clampf(y * inv_cell_ - 0.5f, 0.0f, max_v);

    const auto x0 = static_cast<std::uint32_t>(u);
    const auto y0 = static_cast<std::uint32_t>(v);
    const std::uint32_t x1 = (x0 + 1u < cols_) ? (x0 + 1u) : x0;
    const std::uint32_t y1 = (y0 + 1u < rows_) ? (y0 + 1u) : y0;

    const float tx = u - static_cast<float>(x0);
    const float ty = v - static_cast<float>(y0);

    const std::size_t row0 = static_cast<std::size_t>(y0) * cols_;
    const std::size_t row1 = static_cast<std::size_t>(y1) * cols_;

    const float d00 = sdf_[row0 + x0];
    const float d10 = sdf_[row0 + x1];
    const float d01 = sdf_[row1 + x0];
    const float d11 = sdf_[row1 + x1];

    const float top = d00 + (d10 - d00) * tx;
    const float bot = d01 + (d11 - d01) * tx;
    return top + (bot - top) * ty;
}

ecosim::agent::Vec2f SdfMap::sample_gradient(float x, float y) const noexcept {
    if (sdf_.empty() || !has_obstacles_) {
        return {0.0f, 0.0f};
    }

    const float min_cx = 0.5f * cell_size_;
    const float min_cy = 0.5f * cell_size_;
    const float max_cx = (static_cast<float>(cols_) - 0.5f) * cell_size_;
    const float max_cy = (static_cast<float>(rows_) - 0.5f) * cell_size_;

    const float h = 0.5f * cell_size_;
    const float x0 = std::max(min_cx, std::min(max_cx, x - h));
    const float x1 = std::max(min_cx, std::min(max_cx, x + h));
    const float y0 = std::max(min_cy, std::min(max_cy, y - h));
    const float y1 = std::max(min_cy, std::min(max_cy, y + h));

    float gx = 0.0f;
    float gy = 0.0f;
    if (x1 > x0 + 1.0e-6f) {
        gx = (sample_distance(x1, y) - sample_distance(x0, y)) / (x1 - x0);
    }
    if (y1 > y0 + 1.0e-6f) {
        gy = (sample_distance(x, y1) - sample_distance(x, y0)) / (y1 - y0);
    }

    const float n2 = gx * gx + gy * gy;
    if (!(n2 > 1.0e-12f)) {
        return {0.0f, 0.0f};
    }
    const float inv_n = 1.0f / std::sqrt(n2);
    return {gx * inv_n, gy * inv_n};
}

bool SdfMap::has_line_of_sight(float x0, float y0, float x1, float y1) const noexcept {
    if (sdf_.empty() || !has_obstacles_) {
        return true;
    }
    const float d0 = sample_distance(x0, y0);
    if (!(d0 > 0.0f)) {
        return false;
    }
    const float d1 = sample_distance(x1, y1);
    if (!(d1 > 0.0f)) {
        return false;
    }

    const float dx  = x1 - x0;
    const float dy  = y1 - y0;
    const float len = std::sqrt(dx * dx + dy * dy);
    if (!(len > 1.0e-5f)) {
        return true;
    }

    const float ux       = dx / len;
    const float uy       = dy / len;
    const float min_step = 0.5f * cell_size_;
    float t              = std::max(min_step, d0 - min_step);

    while (t < len) {
        const float d = sample_distance(x0 + ux * t, y0 + uy * t);
        if (!(d > 0.0f)) {
            return false;
        }
        t += std::max(min_step, d - min_step);
    }
    return true;
}

bool SdfMap::query_nearest_obstacle(float x,
                                    float y,
                                    float max_radius,
                                    ecosim::agent::Vec2f& out_rel_offset,
                                    float* out_surface_dist) const noexcept {
    if (sdf_.empty() || !has_obstacles_ || !(max_radius >= 0.0f)) {
        return false;
    }
    const float d = sample_distance(x, y);
    if (d > max_radius) {
        return false;
    }

    const ecosim::agent::Vec2f grad = sample_gradient(x, y);
    const float surf_d              = std::max(0.0f, d);
    const float dir_scale           = std::max(1.0e-4f, surf_d);
    if (grad.norm_sq() > 1.0e-12f) {
        out_rel_offset = {-grad.x * dir_scale, -grad.y * dir_scale};
    } else {
        out_rel_offset = {0.0f, 0.0f};
    }
    if (out_surface_dist) {
        *out_surface_dist = surf_d;
    }
    return true;
}

bool SdfMap::make_obstacle_observation(std::uint32_t observer_slot,
                                       float x,
                                       float y,
                                       float max_radius,
                                       ecosim::agent::ObservationEvent& out_event) const noexcept {
    ecosim::agent::Vec2f rel{};
    float surf_d = 0.0f;
    if (!query_nearest_obstacle(x, y, max_radius, rel, &surf_d)) {
        return false;
    }
    out_event              = ecosim::agent::ObservationEvent::make_obstacle(observer_slot, rel.x, rel.y, 0.0f);
    out_event.sort_dist_sq = surf_d * surf_d;
    return true;
}

std::size_t SdfMap::collect_directional_obstacles(
    std::uint32_t observer_slot,
    float x,
    float y,
    float max_radius,
    ecosim::agent::ObservationEvent out_events[kNumObstacleDirs]) const noexcept {
    if (sdf_.empty() || !has_obstacles_ || !(max_radius >= 0.0f) || !out_events) {
        return 0u;
    }

    // 先做一次 O(1) SDF 距离读取：若全局最近障碍已在观测半径之外，直接跳过后续全部方向采样
    const float d0 = sample_distance(x, y);
    if (d0 > max_radius) {
        return 0u;
    }

    if (!(d0 > 0.0f)) {
        ecosim::agent::ObservationEvent ev{};
        if (make_obstacle_observation(observer_slot, x, y, max_radius, ev)) {
            out_events[0] = ev;
            return 1u;
        }
        return 0u;
    }

    constexpr float kInvSqrt2               = 0.70710678118654752440f;
    static constexpr float kDirs[8][2] = {
        { 1.0f,       0.0f      }, // 右
        {-1.0f,       0.0f      }, // 左
        { 0.0f,       1.0f      }, // 下
        { 0.0f,      -1.0f      }, // 上
        { kInvSqrt2,  kInvSqrt2 }, // 右下
        {-kInvSqrt2,  kInvSqrt2 }, // 左下
        { kInvSqrt2, -kInvSqrt2 }, // 右上
        {-kInvSqrt2, -kInvSqrt2 }  // 左上
    };

    const float map_w    = static_cast<float>(cols_) * cell_size_;
    const float map_h    = static_cast<float>(rows_) * cell_size_;
    const float hit_eps  = 0.15f * cell_size_;
    const float min_step = 0.25f * cell_size_;
    constexpr int kMaxMarchSteps = 32;

    std::size_t written = 0u;
    for (std::size_t dir = 0u; dir < kNumObstacleDirs; ++dir) {
        const float ux = kDirs[dir][0];
        const float uy = kDirs[dir][1];
        float t        = d0; // 任意方向距障碍表面至少为 d0，可直接从安全半径 d0 起步

        for (int step = 0; step < kMaxMarchSteps && t <= max_radius; ++step) {
            const float px = x + ux * t;
            const float py = y + uy * t;
            if (px < 0.0f || px > map_w || py < 0.0f || py > map_h) {
                break;
            }
            const float d = sample_distance(px, py);
            if (d <= hit_eps) {
                const float hit_t = std::max(0.0f, t + d);
                if (hit_t <= max_radius) {
                    ecosim::agent::ObservationEvent ev = ecosim::agent::ObservationEvent::make_obstacle(
                        observer_slot, ux * hit_t, uy * hit_t, 0.0f);
                    ev.sort_dist_sq       = hit_t * hit_t;
                    out_events[written++] = ev;
                }
                break;
            }
            t += std::max(min_step, d);
        }
    }
    return written;
}

} // namespace world
} // namespace ecosim
