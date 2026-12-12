/**
 * @file rule_engine.cpp
 * @brief 预设规则集智能体核心势场与效用仲裁评估实现。
 */

#include "ruleset/rule_engine.hpp"
#include <algorithm>
#include <cmath>

namespace agent_rule {

namespace {
constexpr float clamp_val(float v, float lo, float hi) noexcept {
    return v < lo ? lo : (v > hi ? hi : v);
}
} // namespace

void evaluate_default_rule(const float* observe,
                           int obs_n,
                           int obs_dim,
                           const float* inner,
                           const RuleWeights& w,
                           float& io_wander_angle,
                           float step_rand_sym,
                           float out_act[2]) noexcept {
    // inner 约定：[0]=health, [1]=reserve, [2]=stamina, [3]=breed, [4]=vx, [5]=vy, [6]=env, [7]=tick
    const float reserve_norm = clamp_val(inner[1], 0.f, 1.f);
    const float stamina      = clamp_val(inner[2], 0.f, 1.f);
    const float hunger       = 1.0f - reserve_norm;

    float fx = 0.f;
    float fy = 0.f;

    // 针对捕食者追捕（type100_attract > 0）选出最高效用单一目标，避免在两只对称猎物之间原地犹豫
    float best_prey_score = 0.f;
    float best_prey_dir_x = 0.f;
    float best_prey_dir_y = 0.f;

    // 针对食物（type == 001）同样聚焦最优邻近食物源
    float best_food_score = 0.f;
    float best_food_dir_x = 0.f;
    float best_food_dir_y = 0.f;

    int ally_count = 0;
    float ally_cx  = 0.f;
    float ally_cy  = 0.f;
    float ally_vx  = 0.f;
    float ally_vy  = 0.f;

    for (int m = 0; m < obs_n; ++m) {
        const float* s  = observe + m * obs_dim;
        const float flag = s[7];
        if (!(flag > 0.f)) {
            continue; // 空槽或零价值槽直接跳过
        }

        const float dx  = s[0];
        const float dy  = s[1];
        const float dvx = s[2];
        const float dvy = s[3];
        const bool b0   = s[4] > 0.5f;
        const bool b1   = s[5] > 0.5f;
        const bool b2   = s[6] > 0.5f;

        const float r2   = dx * dx + dy * dy;
        const float r    = std::sqrt(r2 + 1.0e-8f);
        const float ux   = dx / r;
        const float uy   = dy / r;

        if (!b0 && !b1 && !b2) {
            // 000: 物理障碍短程排斥
            if (r < w.obstacle_safe_dist && w.obstacle_repulse > 0.f) {
                const float pen  = (w.obstacle_safe_dist - r) / std::max(w.obstacle_safe_dist, 1.0e-4f);
                const float push = w.obstacle_repulse * flag * pen * pen;
                fx -= ux * push;
                fy -= uy * push;
            }
        } else if (!b0 && !b1 && b2) {
            // 001: 可食用植物或尸体
            const float food_gain = w.food_base_attract + w.food_hunger_attract * hunger;
            if (food_gain > 0.f) {
                const float score = food_gain * flag / (r + 0.12f);
                if (score > best_food_score) {
                    best_food_score = score;
                    best_food_dir_x = ux;
                    best_food_dir_y = uy;
                }
            }
        } else if (b0 && b1 && !b2) {
            // 110: 同类伙伴（防挤压分离 + 群聚中心 + 速度对齐）
            ++ally_count;
            ally_cx += dx;
            ally_cy += dy;
            ally_vx += dvx;
            ally_vy += dvy;
            if (r < w.ally_separation_dist) {
                const float sep = w.ally_separation_weight * (w.ally_separation_dist - r) /
                                  std::max(w.ally_separation_dist, 1.0e-4f);
                fx -= ux * sep;
                fy -= uy * sep;
            }
        } else if (b0 && !b1 && !b2) {
            // 100: 异种动物
            if (w.type100_attract < 0.f) {
                // 猎物视角：叠加所有邻近捕食者的逃逸斥力（越近、威胁 flag 越高斥力越强）
                const float threat = (-w.type100_attract) * (0.35f + 0.65f * flag) / (r + 0.15f);
                // 若捕食者正高速扑来，叠加少量相对速度偏折帮助侧闪
                fx -= (ux - w.intercept_lead_gain * dvx) * threat;
                fy -= (uy - w.intercept_lead_gain * dvy) * threat;
            } else if (w.type100_attract > 0.f) {
                // 捕食者视角：评估单一最优猎物并叠加前置量截击
                const float hunt_drive = w.type100_attract * (0.25f + 0.75f * hunger);
                const float score      = hunt_drive * flag / (r + 0.18f);
                if (score > best_prey_score) {
                    best_prey_score       = score;
                    const float lead_x    = dx + w.intercept_lead_gain * r * dvx;
                    const float lead_y    = dy + w.intercept_lead_gain * r * dvy;
                    const float lead_norm = std::sqrt(lead_x * lead_x + lead_y * lead_y + 1.0e-8f);
                    best_prey_dir_x       = lead_x / lead_norm;
                    best_prey_dir_y       = lead_y / lead_norm;
                }
            }
        }
    }

    // 融合最优食物与最优猎物目标（若捕食者脚下已有高价值尸体，best_food_score 会自然压过远处活猎物）
    fx += best_food_dir_x * best_food_score + best_prey_dir_x * best_prey_score;
    fy += best_food_dir_y * best_food_score + best_prey_dir_y * best_prey_score;

    if (ally_count > 0) {
        const float inv_n = 1.0f / static_cast<float>(ally_count);
        fx += w.ally_cohesion_weight * (ally_cx * inv_n) + w.ally_vel_align_weight * (ally_vx * inv_n);
        fy += w.ally_cohesion_weight * (ally_cy * inv_n) + w.ally_vel_align_weight * (ally_vy * inv_n);
    }

    // 更新平滑随机游走角，保证视野全空时仍能持续探索环境
    constexpr float kPi    = 3.14159265358979323846f;
    constexpr float kTwoPi = 6.28318530717958647692f;
    io_wander_angle += w.wander_jitter * clamp_val(step_rand_sym, -1.f, 1.f);
    if (io_wander_angle > kPi) {
        io_wander_angle -= kTwoPi;
    } else if (io_wander_angle < -kPi) {
        io_wander_angle += kTwoPi;
    }

    const float stim_mag = std::sqrt(fx * fx + fy * fy);
    const float wander_scale = stim_mag < 0.25f ? w.wander_strength : (0.15f * w.wander_strength);
    fx += wander_scale * std::cos(io_wander_angle);
    fy += wander_scale * std::sin(io_wander_angle);

    const float total_mag = std::sqrt(fx * fx + fy * fy);
    if (total_mag <= 1.0e-7f) {
        out_act[0] = 0.f;
        out_act[1] = 0.f;
        return;
    }

    // 耐力管理：紧急逃生或高优扑杀且体力充沛时输出满模长 1.0，日常觅食/巡航锁定在 cruise_throttle
    const bool should_sprint = (stim_mag >= w.sprint_urgency_gate) && (stamina >= w.sprint_min_stamina);
    const float target_speed = should_sprint
        ? 1.0f
        : clamp_val(w.cruise_throttle, 0.05f, 1.0f);

    const float scale = target_speed / total_mag;
    out_act[0]        = clamp_val(fx * scale, -1.0f, 1.0f);
    out_act[1]        = clamp_val(fy * scale, -1.0f, 1.0f);
}

} // namespace agent_rule
