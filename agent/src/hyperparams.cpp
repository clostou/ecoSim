/**
 * @file hyperparams.cpp
 * @brief 模块化超参数安全区间校验与猎物/捕食者默认预设实现。
 */

#include "hyperparams.hpp"
#include <cmath>
#include <stdexcept>
#include <utility>

namespace ecosim {
namespace agent {

namespace {
inline bool finite_pos(float v) noexcept { return std::isfinite(v) && v > 0.f; }
inline bool finite_nonneg(float v) noexcept { return std::isfinite(v) && v >= 0.f; }
inline bool in_unit_closed(float v) noexcept { return std::isfinite(v) && v >= 0.f && v <= 1.f; }
inline bool in_strictly_dissipative(float v) noexcept { return std::isfinite(v) && v > 0.f && v < 1.f; }
} // namespace

void SensorParams::validate() const {
    if (!finite_pos(vision_radius)) {
        throw std::invalid_argument("SensorParams::vision_radius must be finite and > 0");
    }
    if (!finite_nonneg(radial_k)) {
        throw std::invalid_argument("SensorParams::radial_k must be finite and >= 0");
    }
    if (!finite_pos(eps)) {
        throw std::invalid_argument("SensorParams::eps must be finite and > 0");
    }
    if (!finite_pos(obstacle_ref_radius) || !finite_pos(food_ref_energy)) {
        throw std::invalid_argument("SensorParams reference scales must be finite and > 0");
    }
    if (!in_unit_closed(prey_hurt_bonus)) {
        throw std::invalid_argument("SensorParams::prey_hurt_bonus must be in [0, 1]");
    }
}

void KinematicsParams::validate() const {
    if (!finite_pos(v_max)) {
        throw std::invalid_argument("KinematicsParams::v_max must be finite and > 0");
    }
    if (!std::isfinite(alpha) || alpha <= 0.f || alpha > 1.f) {
        throw std::invalid_argument("KinematicsParams::alpha must be in (0, 1]");
    }
    if (!std::isfinite(cruise_ratio) || cruise_ratio <= 0.f || cruise_ratio > 1.f) {
        throw std::invalid_argument("KinematicsParams::cruise_ratio must be in (0, 1]");
    }
}

void MetabolismParams::validate() const {
    if (!finite_pos(e_max)) {
        throw std::invalid_argument("MetabolismParams::e_max must be finite and > 0");
    }
    if (!finite_nonneg(stamina_drain) || !finite_nonneg(stamina_recover)) {
        throw std::invalid_argument("MetabolismParams stamina rates must be finite and >= 0");
    }
    if (!finite_nonneg(basal_cost) || !finite_nonneg(move_cost) || !finite_nonneg(env_harshness_gain)) {
        throw std::invalid_argument("MetabolismParams metabolic costs must be finite and >= 0");
    }
    if (!finite_pos(crowd_ref_density) || !finite_nonneg(crowd_metabolic_gain) || !finite_nonneg(crowd_breed_shift)) {
        throw std::invalid_argument("MetabolismParams crowding damping parameters invalid");
    }
    if (!in_strictly_dissipative(eat_transfer_eta)) {
        throw std::invalid_argument("MetabolismParams::eat_transfer_eta must be in (0, 1)");
    }
    if (!in_unit_closed(heal_reserve_threshold) || !finite_nonneg(heal_rate) || !finite_pos(heal_energy_kappa)) {
        throw std::invalid_argument("MetabolismParams healing parameters out of valid range");
    }
    if (!finite_nonneg(starve_damage)) {
        throw std::invalid_argument("MetabolismParams::starve_damage must be finite and >= 0");
    }
    if (!in_unit_closed(breed_reserve_threshold) || !in_unit_closed(breed_min_health) || !finite_nonneg(breed_rate)) {
        throw std::invalid_argument("MetabolismParams breed thresholds/rate out of valid range");
    }
    if (!in_strictly_dissipative(breed_split_beta) || !in_strictly_dissipative(breed_transfer_eta)) {
        throw std::invalid_argument("MetabolismParams breed split/transfer ratios must be in (0, 1)");
    }
    if (!std::isfinite(corpse_transfer_eta) || corpse_transfer_eta < 0.f || corpse_transfer_eta >= 1.f) {
        throw std::invalid_argument("MetabolismParams::corpse_transfer_eta must be in [0, 1)");
    }
    if (age_max == 0) {
        throw std::invalid_argument("MetabolismParams::age_max must be > 0");
    }
}

void InteractionParams::validate() const {
    if (!finite_pos(eat_bite_cap)) {
        throw std::invalid_argument("InteractionParams::eat_bite_cap must be finite and > 0");
    }
    if (!finite_nonneg(attack_damage) || !finite_nonneg(attack_stamina_cost)) {
        throw std::invalid_argument("InteractionParams::attack_damage/stamina_cost must be finite and >= 0");
    }
    if (!in_unit_closed(attack_min_stamina)) {
        throw std::invalid_argument("InteractionParams::attack_min_stamina must be in [0, 1]");
    }
}

void RewardParams::validate() const {
    const float vals[] = {alive_bonus, death_penalty, eat_energy_scale, metabolic_cost_scale,
                          damage_dealt_scale, damage_taken_scale, kill_bonus, breed_bonus,
                          wall_collision_penalty_scale};
    for (float v : vals) {
        if (!std::isfinite(v)) {
            throw std::invalid_argument("RewardParams weights must all be finite");
        }
    }
}

void PlantParams::validate() const {
    if (!finite_pos(e_max) || !finite_nonneg(growth_energy_rate)) {
        throw std::invalid_argument("PlantParams e_max/growth_energy_rate invalid");
    }
    if (!std::isfinite(light_threshold) || light_threshold < 0.f || light_threshold >= 1.f) {
        throw std::invalid_argument("PlantParams::light_threshold must be in [0, 1)");
    }
    if (!std::isfinite(growth_saturation) || growth_saturation < 0.f || growth_saturation >= 1.f) {
        throw std::invalid_argument("PlantParams::growth_saturation must be in [0, 1)");
    }
    if (!finite_nonneg(respire_basal_rate) || !finite_nonneg(respire_mass_rate)) {
        throw std::invalid_argument("PlantParams respiration rates must be finite and >= 0");
    }
    if (!finite_pos(min_radius) || !std::isfinite(max_radius) || max_radius < min_radius) {
        throw std::invalid_argument("PlantParams min_radius/max_radius invalid");
    }
    if (!finite_pos(canopy_exponent) ||
        !std::isfinite(canopy_relax_rate) || canopy_relax_rate <= 0.f || canopy_relax_rate > 1.f ||
        !std::isfinite(occlude_density_threshold) || occlude_density_threshold <= 0.f || occlude_density_threshold > 1.f) {
        throw std::invalid_argument("PlantParams canopy parameters out of valid range");
    }
    if (!finite_nonneg(obstacle_wither_rate) || !finite_nonneg(obstacle_spread_decay)) {
        throw std::invalid_argument("PlantParams obstacle wither/decay rates must be >= 0");
    }
    if (!finite_pos(max_local_density) || !in_unit_closed(spread_threshold) || !finite_nonneg(spread_rate)) {
        throw std::invalid_argument("PlantParams max_local_density or spread threshold/rate invalid");
    }
    if (!in_strictly_dissipative(spread_split_beta) || !in_strictly_dissipative(spread_transfer_eta)) {
        throw std::invalid_argument("PlantParams spread split/transfer ratios must be in (0, 1)");
    }
    if (!finite_nonneg(spread_dist_min) || !std::isfinite(spread_dist_max) || spread_dist_max < spread_dist_min) {
        throw std::invalid_argument("PlantParams spread_dist_min/max invalid");
    }
    if (!finite_nonneg(wind_seed_rate) || !in_unit_closed(wind_min_env) ||
        !finite_pos(wind_seed_energy) || !finite_pos(wither_eps)) {
        throw std::invalid_argument("PlantParams wind seed or wither_eps invalid");
    }
}

void CorpseParams::validate() const {
    if (!finite_nonneg(decay_energy_rate) || !finite_nonneg(env_decay_gain) || !finite_nonneg(crowd_decay_gain)) {
        throw std::invalid_argument("CorpseParams decay/env_decay_gain/crowd_decay_gain must be >= 0");
    }
    if (!finite_pos(crowd_ref_density)) {
        throw std::invalid_argument("CorpseParams::crowd_ref_density must be > 0");
    }
    if (!std::isfinite(decay_prop_rate) || decay_prop_rate < 0.f || decay_prop_rate >= 1.f) {
        throw std::invalid_argument("CorpseParams::decay_prop_rate must be in [0, 1)");
    }
    if (!finite_pos(min_radius) || !std::isfinite(max_radius) || max_radius < min_radius) {
        throw std::invalid_argument("CorpseParams min_radius/max_radius invalid");
    }
    if (!finite_pos(ref_energy) || !finite_pos(expire_eps)) {
        throw std::invalid_argument("CorpseParams ref_energy/expire_eps must be > 0");
    }
}

void SpeciesProfile::validate() const {
    if (!finite_pos(body_radius)) {
        throw std::invalid_argument("SpeciesProfile::body_radius must be finite and > 0");
    }
    sensor.validate();
    kinematics.validate();
    metabolism.validate();
    interaction.validate();
    reward.validate();
}

SpeciesProfile SpeciesProfile::make_default_prey(SpeciesId id) {
    SpeciesProfile p{};
    p.id          = id;
    p.name        = "Prey";
    p.body_radius = 4.0f;

    p.sensor.vision_radius          = 80.0f;
    p.sensor.radial_k               = 4.0f;
    p.sensor.obstacle_ref_radius    = 6.0f;
    p.sensor.perceive_obstacles     = true;
    p.sensor.perceive_plants        = true;
    p.sensor.perceive_corpses       = false;
    p.sensor.perceive_allies        = true;
    p.sensor.perceive_other_species = true;
    p.sensor.other_species_is_prey  = false;

    p.kinematics.v_max        = 3.8f;
    p.kinematics.alpha        = 0.42f;
    p.kinematics.cruise_ratio = 0.45f;

    p.metabolism.e_max                   = 100.0f;
    p.metabolism.crowd_ref_density       = 8.0f;
    p.metabolism.crowd_metabolic_gain    = 0.25f;
    p.metabolism.crowd_breed_shift       = 0.15f;
    p.metabolism.eat_transfer_eta        = 0.50f;
    p.metabolism.breed_reserve_threshold = 0.60f;
    p.metabolism.breed_split_beta        = 0.45f;
    p.metabolism.breed_transfer_eta      = 0.55f;
    p.metabolism.corpse_transfer_eta     = 0.50f;

    p.interaction.can_eat_plants      = true;
    p.interaction.can_eat_corpses     = false;
    p.interaction.eat_bite_cap        = 4.0f;
    p.interaction.attack_damage       = 0.0f;
    p.interaction.attack_stamina_cost = 0.0f;
    p.interaction.attack_min_stamina  = 0.0f;

    p.reward.alive_bonus        = 0.01f;
    p.reward.eat_energy_scale   = 0.05f;
    p.reward.damage_taken_scale = 0.40f;
    p.reward.breed_bonus        = 1.0f;
    p.reward.death_penalty      = 1.0f;
    return p;
}

SpeciesProfile SpeciesProfile::make_default_predator(SpeciesId id) {
    SpeciesProfile p{};
    p.id          = id;
    p.name        = "Predator";
    p.body_radius = 5.0f;

    p.sensor.vision_radius          = 160.0f;
    p.sensor.radial_k               = 4.0f;
    p.sensor.obstacle_ref_radius    = 6.0f;
    p.sensor.perceive_obstacles     = true;
    p.sensor.perceive_plants        = true; // 捕食者感知植物树干作为环境障碍，使灌木与猎物同场参与 Top-16 排序
    p.sensor.perceive_corpses       = true;
    p.sensor.perceive_allies        = true;
    p.sensor.perceive_other_species = true;
    p.sensor.other_species_is_prey  = true;

    p.kinematics.v_max        = 4.6f;
    p.kinematics.alpha        = 0.25f;
    p.kinematics.cruise_ratio = 0.40f;

    p.metabolism.e_max                   = 140.0f;
    p.metabolism.basal_cost              = 0.07f;
    p.metabolism.move_cost               = 0.20f;
    p.metabolism.crowd_ref_density       = 3.0f;
    p.metabolism.crowd_metabolic_gain    = 0.35f;
    p.metabolism.crowd_breed_shift       = 0.20f;
    p.metabolism.eat_transfer_eta        = 0.45f;
    p.metabolism.breed_reserve_threshold = 0.65f;
    p.metabolism.breed_split_beta        = 0.50f;
    p.metabolism.breed_transfer_eta      = 0.50f;
    p.metabolism.corpse_transfer_eta     = 0.40f;

    p.interaction.can_eat_plants      = false;
    p.interaction.can_eat_corpses     = true;
    p.interaction.eat_bite_cap        = 10.0f;
    p.interaction.attack_damage       = 0.25f;
    p.interaction.attack_stamina_cost = 0.06f;
    p.interaction.attack_min_stamina  = 0.15f;

    p.reward.alive_bonus        = 0.005f;
    p.reward.eat_energy_scale   = 0.06f;
    p.reward.damage_dealt_scale = 0.25f;
    p.reward.kill_bonus         = 0.80f;
    p.reward.breed_bonus        = 1.20f;
    p.reward.death_penalty      = 1.0f;
    return p;
}

SpeciesCatalog SpeciesCatalog::make_default() {
    SpeciesCatalog cat;
    cat.upsert(SpeciesProfile::make_default_prey(kSpeciesPrey));
    cat.upsert(SpeciesProfile::make_default_predator(kSpeciesPredator));
    return cat;
}

void SpeciesCatalog::upsert(SpeciesProfile profile) {
    profile.validate();
    const std::size_t idx = static_cast<std::size_t>(profile.id);
    if (idx >= profiles_.size()) {
        profiles_.resize(idx + 1);
        present_.resize(idx + 1, 0);
    }
    profiles_[idx] = std::move(profile);
    present_[idx]  = 1;
}

const SpeciesProfile& SpeciesCatalog::at(SpeciesId id) const {
    if (!contains(id)) {
        throw std::out_of_range("SpeciesCatalog::at unregistered species id");
    }
    return profiles_[id];
}

} // namespace agent
} // namespace ecosim
