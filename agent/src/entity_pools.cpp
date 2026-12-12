/**
 * @file entity_pools.cpp
 * @brief 双向接触评估上下文构建与三大有机实体池（PlantPool、FoodPool、AnimalPool）槽位生命周期实现。
 */

#include "entity_pools.hpp"
#include <algorithm>
#include <cmath>
#include <cstdint>

namespace ecosim {
namespace agent {

namespace detail {

namespace {
struct CanonicalPair {
    std::uint64_t key    = 0;
    EntityKind kind_a    = EntityKind::Obstacle;
    EntityKind kind_b    = EntityKind::Obstacle;
    std::uint32_t slot_a = 0;
    std::uint32_t slot_b = 0;
};

inline CanonicalPair make_canonical(EntityKind ka, std::uint32_t sa, EntityKind kb, std::uint32_t sb) noexcept {
    if (static_cast<std::uint8_t>(ka) > static_cast<std::uint8_t>(kb) ||
        (ka == kb && sa > sb)) {
        std::swap(ka, kb);
        std::swap(sa, sb);
    }
    const std::uint64_t k = (static_cast<std::uint64_t>(ka) << 60) |
                            (static_cast<std::uint64_t>(kb) << 56) |
                            (static_cast<std::uint64_t>(sa & 0x0fffffffu) << 28) |
                            static_cast<std::uint64_t>(sb & 0x0fffffffu);
    return CanonicalPair{k, ka, kb, sa, sb};
}
} // namespace

void ContactEvalContext::build(Span<const ContactEvent> contacts,
                               const AnimalPool& animals,
                               const PlantPool& plants,
                               const FoodPool& foods,
                               const SpeciesCatalog& catalog) {
    const std::uint32_t a_hwm = animals.high_water_mark();
    const std::uint32_t p_hwm = plants.high_water_mark();
    const std::uint32_t f_hwm = foods.high_water_mark();

    plant_eaten_raw.assign(p_hwm, 0.f);
    plant_obs_mask.assign(p_hwm, 0u);
    food_eaten_raw.assign(f_hwm, 0.f);

    animal_plant_eaten.assign(a_hwm, 0.f);
    animal_food_eaten.assign(a_hwm, 0.f);
    animal_stamina_spent.assign(a_hwm, 0.f);
    animal_damage_dealt.assign(a_hwm, 0.f);
    animal_damage_taken.assign(a_hwm, 0.f);
    animal_kills.assign(a_hwm, 0.f);
    animal_obs_mask.assign(a_hwm, 0u);

    if (contacts.empty()) {
        return;
    }

    auto is_alive = [&](EntityKind k, std::uint32_t s) noexcept -> bool {
        switch (k) {
        case EntityKind::Animal: return s < a_hwm && animals.alive()[s] != 0u;
        case EntityKind::Plant:  return s < p_hwm && plants.alive()[s] != 0u;
        case EntityKind::Food:   return s < f_hwm && foods.alive()[s] != 0u;
        default: return false;
        }
    };

    std::vector<CanonicalPair> pairs;
    pairs.reserve(contacts.size());

    for (const ContactEvent& ev : contacts) {
        if (ev.self_kind == EntityKind::Obstacle || !is_alive(ev.self_kind, ev.self_slot)) {
            continue;
        }
        if (ev.other_kind == EntityKind::Obstacle) {
            if (ev.self_kind == EntityKind::Plant) {
                plant_obs_mask[ev.self_slot] = 1u;
            } else if (ev.self_kind == EntityKind::Animal) {
                animal_obs_mask[ev.self_slot] = 1u;
            }
            continue;
        }
        if (!is_alive(ev.other_kind, ev.other_slot)) {
            continue;
        }
        if (ev.self_kind == ev.other_kind && ev.self_slot == ev.other_slot) {
            continue;
        }
        pairs.push_back(make_canonical(ev.self_kind, ev.self_slot, ev.other_kind, ev.other_slot));
    }

    if (pairs.empty()) {
        return;
    }

    std::sort(pairs.begin(), pairs.end(),
              [](const CanonicalPair& lhs, const CanonicalPair& rhs) { return lhs.key < rhs.key; });
    pairs.erase(std::unique(pairs.begin(), pairs.end(),
                            [](const CanonicalPair& lhs, const CanonicalPair& rhs) { return lhs.key == rhs.key; }),
                pairs.end());

    struct EatEdge {
        std::uint32_t eater  = 0;
        std::uint32_t target = 0;
        bool is_plant        = true;
        float demand         = 0.f;
    };
    struct AtkEdge {
        std::uint32_t attacker = 0;
        std::uint32_t target   = 0;
        float raw_damage       = 0.f;
    };

    std::vector<EatEdge> eat_edges;
    std::vector<AtkEdge> atk_edges;
    std::vector<std::uint32_t> edible_count(a_hwm, 0u);
    std::vector<std::uint32_t> attack_count(a_hwm, 0u);

    for (const CanonicalPair& pr : pairs) {
        if (pr.kind_a == EntityKind::Plant && pr.kind_b == EntityKind::Plant) {
            plant_obs_mask[pr.slot_a] = 1u;
            plant_obs_mask[pr.slot_b] = 1u;
        } else if (pr.kind_a == EntityKind::Plant && pr.kind_b == EntityKind::Animal) {
            const std::uint32_t p     = pr.slot_a;
            const std::uint32_t a     = pr.slot_b;
            const SpeciesProfile& pro = catalog[animals.species()[a]];
            if (pro.interaction.can_eat_plants && plants.reserve()[p] > 0.f) {
                eat_edges.push_back(EatEdge{a, p, true, 0.f});
                ++edible_count[a];
            }
        } else if (pr.kind_a == EntityKind::Food && pr.kind_b == EntityKind::Animal) {
            const std::uint32_t f     = pr.slot_a;
            const std::uint32_t a     = pr.slot_b;
            const SpeciesProfile& pro = catalog[animals.species()[a]];
            if (pro.interaction.can_eat_corpses && foods.reserve()[f] > 0.f) {
                eat_edges.push_back(EatEdge{a, f, false, 0.f});
                ++edible_count[a];
            }
        } else if (pr.kind_a == EntityKind::Animal && pr.kind_b == EntityKind::Animal) {
            const std::uint32_t u = pr.slot_a;
            const std::uint32_t v = pr.slot_b;
            if (animals.species()[u] == animals.species()[v]) {
                continue;
            }
            auto try_dir = [&](std::uint32_t atk, std::uint32_t tgt) {
                const InteractionParams& ip = catalog[animals.species()[atk]].interaction;
                if (ip.attack_damage > 0.f &&
                    animals.stamina()[atk] >= ip.attack_min_stamina &&
                    animals.health()[tgt] > 1.0e-7f) {
                    atk_edges.push_back(AtkEdge{atk, tgt, 0.f});
                    ++attack_count[atk];
                }
            };
            try_dir(u, v);
            try_dir(v, u);
        }
    }

    if (!eat_edges.empty()) {
        std::vector<float> plant_demand_sum(p_hwm, 0.f);
        std::vector<float> food_demand_sum(f_hwm, 0.f);

        for (EatEdge& e : eat_edges) {
            const SpeciesProfile& pro = catalog[animals.species()[e.eater]];
            const float eta           = pro.metabolism.eat_transfer_eta;
            const float room          = std::max(0.f, pro.metabolism.e_max - animals.reserve()[e.eater]);
            const float need_raw      = room / eta;
            const float per_target    = need_raw / static_cast<float>(edible_count[e.eater]);
            e.demand                  = std::min(pro.interaction.eat_bite_cap, per_target);
            if (e.is_plant) {
                plant_demand_sum[e.target] += e.demand;
            } else {
                food_demand_sum[e.target] += e.demand;
            }
        }

        std::vector<float> plant_rem(p_hwm, 0.f);
        for (std::uint32_t p = 0; p < p_hwm; ++p) plant_rem[p] = plants.reserve()[p];
        std::vector<float> food_rem(f_hwm, 0.f);
        for (std::uint32_t f = 0; f < f_hwm; ++f) food_rem[f] = foods.reserve()[f];

        for (const EatEdge& e : eat_edges) {
            if (!(e.demand > 0.f)) continue;
            if (e.is_plant) {
                const float tot_d = plant_demand_sum[e.target];
                const float avail = plants.reserve()[e.target];
                const float scale = (tot_d > 0.f) ? std::min(1.0f, avail / tot_d) : 0.f;
                const float taken = std::min(plant_rem[e.target], e.demand * scale);
                plant_rem[e.target] -= taken;
                plant_eaten_raw[e.target] += taken;
                animal_plant_eaten[e.eater] += taken;
            } else {
                const float tot_d = food_demand_sum[e.target];
                const float avail = foods.reserve()[e.target];
                const float scale = (tot_d > 0.f) ? std::min(1.0f, avail / tot_d) : 0.f;
                const float taken = std::min(food_rem[e.target], e.demand * scale);
                food_rem[e.target] -= taken;
                food_eaten_raw[e.target] += taken;
                animal_food_eaten[e.eater] += taken;
            }
        }
    }

    if (!atk_edges.empty()) {
        std::vector<float> target_dmg_sum(a_hwm, 0.f);

        for (AtkEdge& e : atk_edges) {
            const InteractionParams& ip = catalog[animals.species()[e.attacker]].interaction;
            const float stam_avail      = animals.stamina()[e.attacker];
            const float tot_cost        = static_cast<float>(attack_count[e.attacker]) * ip.attack_stamina_cost;
            float stam_scale            = 1.0f;
            if (tot_cost > stam_avail && tot_cost > 1.0e-8f) {
                stam_scale = stam_avail / tot_cost;
            }
            animal_stamina_spent[e.attacker] = std::min(stam_avail, tot_cost);
            e.raw_damage                     = ip.attack_damage * stam_scale;
            target_dmg_sum[e.target] += e.raw_damage;
        }

        std::vector<float> target_rem_hp(a_hwm, 0.f);
        for (std::uint32_t s = 0; s < a_hwm; ++s) target_rem_hp[s] = animals.health()[s];

        for (const AtkEdge& e : atk_edges) {
            if (!(e.raw_damage > 0.f)) continue;
            const float tot_in = target_dmg_sum[e.target];
            const float hp0    = animals.health()[e.target];
            const float scale  = (tot_in > 0.f) ? std::min(1.0f, hp0 / tot_in) : 0.f;
            const float actual = std::min(target_rem_hp[e.target], e.raw_damage * scale);
            target_rem_hp[e.target] -= actual;
            animal_damage_taken[e.target] += actual;
            animal_damage_dealt[e.attacker] += actual;
            if (tot_in >= hp0 - 1.0e-7f && tot_in > 0.f) {
                animal_kills[e.attacker] += (e.raw_damage / tot_in);
            }
        }
    }
}

} // namespace detail

// =============================================================================
// PlantPool 槽位操作
// =============================================================================
PlantPool::PlantPool(std::uint32_t max_capacity, float collision_radius)
    : collision_radius_(collision_radius > 0.f ? collision_radius : 2.0f) {
    init_core(max_capacity, 3.0f);
    density_.resize_and_fill(max_capacity, 1.f);
    spread_accum_.resize_and_fill(max_capacity, 0.f);
}

EntityHandle PlantPool::spawn(float x,
                              float y,
                              float canopy_radius,
                              float initial_reserve,
                              float density) {
    const std::uint32_t s = slots_.allocate_slot();
    if (s == 0xffffffffu) {
        return EntityHandle{};
    }
    spatial_.pos_x[s]  = x;
    spatial_.pos_y[s]  = y;
    spatial_.radius[s] = std::max(collision_radius_, canopy_radius);
    reserve_[s]        = std::max(0.f, initial_reserve);
    density_[s]        = clampf(density, 0.f, 1.f);
    spread_accum_[s]   = 0.f;
    record_slot_spawned(s);
    return slots_.make_handle(s);
}

bool PlantPool::release(std::uint32_t slot) {
    if (slot >= slots_.capacity || slots_.alive[slot] == 0u) {
        return false;
    }
    reserve_[slot]      = 0.f;
    density_[slot]      = 0.f;
    spread_accum_[slot] = 0.f;
    const bool ok       = slots_.release_slot(slot);
    if (ok) {
        record_slot_released(slot);
    }
    return ok;
}

// =============================================================================
// FoodPool 槽位操作
// =============================================================================
FoodPool::FoodPool(std::uint32_t max_capacity) {
    init_core(max_capacity, 4.0f);
    decay_rate_.resize_and_fill(max_capacity, 0.1f);
    ticks_left_.resize_and_fill(max_capacity, 0u);
    origin_species_.resize_and_fill(max_capacity, kSpeciesPrey);
}

EntityHandle FoodPool::spawn(float x,
                             float y,
                             float radius,
                             float initial_reserve,
                             SpeciesId origin_species,
                             float decay_rate,
                             std::uint32_t max_ticks) {
    const std::uint32_t s = slots_.allocate_slot();
    if (s == 0xffffffffu) {
        return EntityHandle{};
    }
    spatial_.pos_x[s]  = x;
    spatial_.pos_y[s]  = y;
    spatial_.radius[s] = radius;
    reserve_[s]        = std::max(0.f, initial_reserve);
    decay_rate_[s]     = std::max(0.f, decay_rate);
    ticks_left_[s]     = max_ticks;
    origin_species_[s] = origin_species;
    record_slot_spawned(s);
    return slots_.make_handle(s);
}

bool FoodPool::release(std::uint32_t slot) {
    if (slot >= slots_.capacity || slots_.alive[slot] == 0u) {
        return false;
    }
    reserve_[slot]    = 0.f;
    ticks_left_[slot] = 0u;
    const bool ok     = slots_.release_slot(slot);
    if (ok) {
        record_slot_released(slot);
    }
    return ok;
}

// =============================================================================
// AnimalPool 槽位与控制面操作
// =============================================================================
AnimalPool::AnimalPool(std::uint32_t max_capacity) {
    init_core(max_capacity, 4.0f);
    kinematics_.init(max_capacity);
    vitals_.init(max_capacity);
    species_.resize_and_fill(max_capacity, kSpeciesPrey);

    ctrl_command_.resize_and_fill(max_capacity, static_cast<std::uint32_t>(PolicyCommand::None));
    parent_slot_.resize_and_fill(max_capacity, -1);
    birth_seed_.resize_and_fill(max_capacity, 0ULL);
    pending_reward_.resize_and_fill(max_capacity, 0.f);
    pending_discards_.reserve(256);
}

EntityHandle AnimalPool::spawn(SpeciesId species,
                               float x,
                               float y,
                               float radius,
                               float initial_reserve,
                               std::uint64_t birth_seed,
                               std::int32_t parent_slot) {
    const std::uint32_t s = slots_.allocate_slot();
    if (s == 0xffffffffu) {
        return EntityHandle{};
    }
    species_[s]                    = species;
    spatial_.pos_x[s]              = x;
    spatial_.pos_y[s]              = y;
    spatial_.radius[s]             = radius;
    kinematics_.vel_x[s]           = 0.f;
    kinematics_.vel_y[s]           = 0.f;
    kinematics_.next_vel_x[s]      = 0.f;
    kinematics_.next_vel_y[s]      = 0.f;
    kinematics_.drive_effort_sq[s] = 0.f;

    reserve_[s]        = std::max(0.f, initial_reserve);
    vitals_.health[s]  = 1.0f;
    vitals_.stamina[s] = 1.0f;
    vitals_.breed[s]   = 0.0f;
    vitals_.age[s]     = 0u;

    ctrl_command_[s]   = static_cast<std::uint32_t>(PolicyCommand::Initialize);
    parent_slot_[s]    = parent_slot;
    birth_seed_[s]     = birth_seed;
    pending_reward_[s] = 0.f;

    record_slot_spawned(s);
    return slots_.make_handle(s);
}

bool AnimalPool::mark_dead(std::uint32_t slot, float terminal_reward) {
    if (!slots_.deactivate_only(slot)) {
        return false;
    }
    kinematics_.vel_x[slot]           = 0.f;
    kinematics_.vel_y[slot]           = 0.f;
    kinematics_.next_vel_x[slot]      = 0.f;
    kinematics_.next_vel_y[slot]      = 0.f;
    kinematics_.drive_effort_sq[slot] = 0.f;
    vitals_.health[slot]              = 0.f;
    vitals_.breed[slot]               = 0.f;
    reserve_[slot]                    = 0.f;

    ctrl_command_[slot]   = static_cast<std::uint32_t>(PolicyCommand::Discard);
    parent_slot_[slot]    = -1;
    pending_reward_[slot] = terminal_reward;
    pending_discards_.push_back(slot);
    record_slot_released(slot);
    return true;
}

std::size_t AnimalPool::reclaim_discarded_slots() {
    const std::size_t n = pending_discards_.size();
    for (std::uint32_t s : pending_discards_) {
        if (ctrl_command_[s] == static_cast<std::uint32_t>(PolicyCommand::Discard)) {
            ctrl_command_[s] = static_cast<std::uint32_t>(PolicyCommand::None);
        }
        slots_.recycle_deactivated(s);
    }
    pending_discards_.clear();
    return n;
}

void AnimalPool::consume_controls_range(SlotRange range, AgentCtrl* out_ctrls) noexcept {
    const std::size_t cap = slots_.capacity;
    for (std::size_t i = range.begin; i < range.end; ++i) {
        const std::size_t local = i - range.begin;
        if (i >= cap) {
            out_ctrls[local] = AgentCtrl::none(0.f);
            continue;
        }
        out_ctrls[local] = AgentCtrl{
            pending_reward_[i],
            ctrl_command_[i],
            parent_slot_[i],
            birth_seed_[i]
        };
        pending_reward_[i] = 0.f;
        ctrl_command_[i]   = static_cast<std::uint32_t>(PolicyCommand::None);
        parent_slot_[i]    = -1;
        birth_seed_[i]     = 0ULL;
    }
}

bool AnimalPool::has_block_work(SlotRange block_range) const noexcept {
    const std::size_t end = std::min<std::size_t>(block_range.end, slots_.high_water_mark);
    if (block_range.begin >= end) {
        return false;
    }
    const std::size_t w_beg = block_range.begin >> 6;
    const std::size_t w_end = (end - 1) >> 6;
    for (std::size_t w = w_beg; w <= w_end; ++w) {
        if (slots_.alive_bits[w] != 0ULL) {
            return true;
        }
    }
    for (std::size_t i = block_range.begin; i < end; ++i) {
        if (ctrl_command_[i] != static_cast<std::uint32_t>(PolicyCommand::None)) {
            return true;
        }
    }
    return false;
}

} // namespace agent
} // namespace ecosim
