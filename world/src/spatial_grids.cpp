/**
 * @file spatial_grids.cpp
 * @brief 动态 CSR 网格、静态双向链表网格与可分离 3×3 盒式平滑密度表实现。
 */

#include "spatial_grids.hpp"
#include <algorithm>
#include <stdexcept>

namespace ecosim {
namespace world {

// =============================================================================
// 1. DynamicCSRGrid
// =============================================================================
DynamicCSRGrid::DynamicCSRGrid(const GridSpec& spec, std::uint32_t num_species) {
    reset(spec, num_species);
}

void DynamicCSRGrid::reset(const GridSpec& spec, std::uint32_t num_species) {
    if (spec.cols == 0u || spec.rows == 0u || !(spec.cell_size > 0.f)) {
        throw std::invalid_argument("DynamicCSRGrid::reset: invalid GridSpec");
    }
    spec_        = spec;
    num_species_ = std::max<std::uint32_t>(1u, num_species);

    const std::size_t nc    = spec_.num_cells();
    const std::size_t words = (nc + 63u) / 64u;
    cell_start_.assign(nc + 1u, 0u);
    write_cursor_.assign(nc, 0u);
    sorted_proxies_.clear();
    occ_mask_.assign(words, 0ULL);
    species_cell_counts_.assign(static_cast<std::size_t>(num_species_) * nc, 0u);
}

void DynamicCSRGrid::ensure_species_capacity(std::uint32_t requested_species) {
    if (requested_species > num_species_) {
        num_species_ = requested_species;
    }
    const std::size_t nc = spec_.num_cells();
    if (species_cell_counts_.size() != static_cast<std::size_t>(num_species_) * nc) {
        species_cell_counts_.resize(static_cast<std::size_t>(num_species_) * nc, 0u);
    }
}

void DynamicCSRGrid::extract_and_build(const ecosim::agent::AnimalPool& animals,
                                       ecosim::agent::IParallelFor& executor,
                                       std::uint32_t num_species) {
    const std::size_t nc = spec_.num_cells();
    if (nc == 0u) {
        throw std::invalid_argument("DynamicCSRGrid::extract_and_build: uninitialized grid");
    }
    ensure_species_capacity(num_species);

    const std::uint32_t hwm  = animals.high_water_mark();
    const std::size_t chunks = (hwm + 63u) / 64u;

    if (chunks == 0u) {
        std::fill(cell_start_.begin(), cell_start_.end(), 0u);
        sorted_proxies_.clear();
        std::fill(occ_mask_.begin(), occ_mask_.end(), 0ULL);
        std::fill(species_cell_counts_.begin(), species_cell_counts_.end(), 0u);
        return;
    }

    if (chunk_proxies_.size() < chunks * 64u) {
        chunk_proxies_.resize(chunks * 64u);
    }
    chunk_counts_.assign(chunks, 0u);

    // 64 槽分片无锁并行提取存活几何代理
    executor.parallel_for(chunks, 1u, [&](ecosim::agent::SlotRange cr) {
        for (std::size_t c = cr.begin; c < cr.end; ++c) {
            const std::size_t beg = c * 64u;
            const std::size_t end = std::min<std::size_t>((c + 1u) * 64u, hwm);
            chunk_counts_[c]      = animals.extract_proxies_range(
                {beg, end}, chunk_proxies_.data() + c * 64u);
        }
    });

    // 协调线程单线程串行执行三趟线性构建
    std::fill(cell_start_.begin(), cell_start_.end(), 0u);
    std::fill(occ_mask_.begin(), occ_mask_.end(), 0ULL);
    std::fill(species_cell_counts_.begin(), species_cell_counts_.end(), 0u);

    std::size_t total = 0;
    for (std::size_t c = 0; c < chunks; ++c) {
        total += chunk_counts_[c];
    }

    sorted_proxies_.resize(total);
    if (total == 0u) {
        return;
    }
    if (scratch_cells_.size() < chunks * 64u) {
        scratch_cells_.resize(chunks * 64u);
    }

    // 第一趟：单格代理计数
    for (std::size_t c = 0; c < chunks; ++c) {
        const std::uint32_t cnt                    = chunk_counts_[c];
        const ecosim::agent::EntityProxy* src_base = chunk_proxies_.data() + c * 64u;
        std::uint32_t* cid_base                    = scratch_cells_.data() + c * 64u;
        for (std::uint32_t i = 0; i < cnt; ++i) {
            const std::uint32_t cid = spec_.cell_index(src_base[i].x, src_base[i].y);
            cid_base[i]             = cid;
            ++cell_start_[cid + 1u];
        }
    }

    // 第二趟：前缀和生成 cell_start[0..num_cells]
    for (std::size_t cid = 0; cid < nc; ++cid) {
        cell_start_[cid + 1u] += cell_start_[cid];
        write_cursor_[cid] = cell_start_[cid];
    }

    // 第三趟：散射连续代理、置位 64-bit 占空掩码并按物种统计单格数量
    for (std::size_t c = 0; c < chunks; ++c) {
        const std::uint32_t cnt                    = chunk_counts_[c];
        const ecosim::agent::EntityProxy* src_base = chunk_proxies_.data() + c * 64u;
        const std::uint32_t* cid_base              = scratch_cells_.data() + c * 64u;
        for (std::uint32_t i = 0; i < cnt; ++i) {
            const ecosim::agent::EntityProxy& p = src_base[i];
            const std::uint32_t cid             = cid_base[i];
            const std::uint32_t dst             = write_cursor_[cid]++;
            sorted_proxies_[dst]                = p;
            occ_mask_[cid >> 6u] |= (1ULL << (cid & 63u));

            const ecosim::agent::SpeciesId sp = p.species();
            if (sp < num_species_) {
                ++species_cell_counts_[static_cast<std::size_t>(sp) * nc + cid];
            }
        }
    }
}

void DynamicCSRGrid::build_from_proxies(ecosim::agent::Span<const ecosim::agent::EntityProxy> proxies,
                                        std::uint32_t num_species) {
    const std::size_t nc = spec_.num_cells();
    if (nc == 0u) {
        throw std::invalid_argument("DynamicCSRGrid::build_from_proxies: uninitialized grid");
    }
    ensure_species_capacity(num_species);

    std::fill(cell_start_.begin(), cell_start_.end(), 0u);
    std::fill(occ_mask_.begin(), occ_mask_.end(), 0ULL);
    std::fill(species_cell_counts_.begin(), species_cell_counts_.end(), 0u);

    const std::size_t n = proxies.size();
    sorted_proxies_.resize(n);
    if (n == 0u) {
        return;
    }
    if (scratch_cells_.size() < n) {
        scratch_cells_.resize(n);
    }

    // 第一趟：格子计数
    for (std::size_t i = 0; i < n; ++i) {
        const std::uint32_t cid = spec_.cell_index(proxies[i].x, proxies[i].y);
        scratch_cells_[i]       = cid;
        ++cell_start_[cid + 1u];
    }

    // 第二趟：前缀和
    for (std::size_t cid = 0; cid < nc; ++cid) {
        cell_start_[cid + 1u] += cell_start_[cid];
        write_cursor_[cid] = cell_start_[cid];
    }

    // 第三趟：线性散射、占空掩码置位与物种分格统计
    for (std::size_t i = 0; i < n; ++i) {
        const ecosim::agent::EntityProxy& p = proxies[i];
        const std::uint32_t cid             = scratch_cells_[i];
        const std::uint32_t dst             = write_cursor_[cid]++;
        sorted_proxies_[dst]                = p;
        occ_mask_[cid >> 6u] |= (1ULL << (cid & 63u));

        const ecosim::agent::SpeciesId sp = p.species();
        if (sp < num_species_) {
            ++species_cell_counts_[static_cast<std::size_t>(sp) * nc + cid];
        }
    }
}

// =============================================================================
// 2. StaticEntityGrid
// =============================================================================
StaticEntityGrid::StaticEntityGrid(const GridSpec& spec, std::uint32_t max_slots) {
    reset(spec, max_slots);
}

void StaticEntityGrid::reset(const GridSpec& spec, std::uint32_t max_slots) {
    if (spec.cols == 0u || spec.rows == 0u || !(spec.cell_size > 0.f)) {
        throw std::invalid_argument("StaticEntityGrid::reset: invalid GridSpec");
    }
    spec_         = spec;
    max_slots_    = max_slots;
    total_active_ = 0u;

    const std::size_t nc = spec_.num_cells();
    cell_heads_.assign(nc, ecosim::agent::kInvalidSlot);
    cell_counts_.assign(nc, 0u);
    cell_id_.assign(max_slots_, ecosim::agent::kInvalidSlot);
    prev_.assign(max_slots_, ecosim::agent::kInvalidSlot);
    next_.assign(max_slots_, ecosim::agent::kInvalidSlot);
}

void StaticEntityGrid::clear() noexcept {
    std::fill(cell_heads_.begin(), cell_heads_.end(), ecosim::agent::kInvalidSlot);
    std::fill(cell_counts_.begin(), cell_counts_.end(), 0u);
    std::fill(cell_id_.begin(), cell_id_.end(), ecosim::agent::kInvalidSlot);
    std::fill(prev_.begin(), prev_.end(), ecosim::agent::kInvalidSlot);
    std::fill(next_.begin(), next_.end(), ecosim::agent::kInvalidSlot);
    total_active_ = 0u;
}

void StaticEntityGrid::remove_slot(std::uint32_t slot) noexcept {
    if (slot >= max_slots_) {
        return;
    }
    const std::int32_t cid = cell_id_[slot];
    if (cid == ecosim::agent::kInvalidSlot) {
        return;
    }

    const std::int32_t p = prev_[slot];
    const std::int32_t n = next_[slot];
    if (p != ecosim::agent::kInvalidSlot) {
        next_[static_cast<std::size_t>(p)] = n;
    } else {
        cell_heads_[static_cast<std::size_t>(cid)] = n;
    }
    if (n != ecosim::agent::kInvalidSlot) {
        prev_[static_cast<std::size_t>(n)] = p;
    }

    cell_id_[slot] = ecosim::agent::kInvalidSlot;
    prev_[slot]    = ecosim::agent::kInvalidSlot;
    next_[slot]    = ecosim::agent::kInvalidSlot;

    const auto u_cid = static_cast<std::size_t>(cid);
    if (cell_counts_[u_cid] > 0u) {
        --cell_counts_[u_cid];
    }
    if (total_active_ > 0u) {
        --total_active_;
    }
}

void StaticEntityGrid::insert_slot(std::uint32_t slot, float x, float y) noexcept {
    if (slot >= max_slots_ || cell_heads_.empty()) {
        return;
    }
    if (cell_id_[slot] != ecosim::agent::kInvalidSlot) {
        remove_slot(slot);
    }

    const std::uint32_t cid = spec_.cell_index(x, y);
    const std::int32_t head = cell_heads_[cid];

    cell_id_[slot] = static_cast<std::int32_t>(cid);
    prev_[slot]    = ecosim::agent::kInvalidSlot;
    next_[slot]    = head;
    if (head != ecosim::agent::kInvalidSlot) {
        prev_[static_cast<std::size_t>(head)] = static_cast<std::int32_t>(slot);
    }
    cell_heads_[cid] = static_cast<std::int32_t>(slot);
    ++cell_counts_[cid];
    ++total_active_;
}

void StaticEntityGrid::sync_from_pool(ecosim::agent::OrganicEntityPoolBase& pool) {
    if (pool.capacity() > max_slots_) {
        throw std::invalid_argument("StaticEntityGrid::sync_from_pool: pool capacity exceeds grid max_slots");
    }
    const std::uint8_t* alive_col = pool.alive();
    const float* px_col           = pool.pos_x();
    const float* py_col           = pool.pos_y();
    const std::uint32_t cap       = pool.capacity();

    for (const ecosim::agent::SlotLifecycleEvent& ev : pool.lifecycle_events()) {
        if (ev.op == ecosim::agent::LifecycleOp::Released) {
            remove_slot(ev.slot);
        } else if (ev.slot < cap && alive_col[ev.slot] != 0u) {
            insert_slot(ev.slot, px_col[ev.slot], py_col[ev.slot]);
        }
    }
    pool.clear_lifecycle_events();
}

void StaticEntityGrid::sync_from_manager(ecosim::agent::EcosystemAgentManager& mgr,
                                         ecosim::agent::EntityKind kind) {
    const ecosim::agent::OrganicEntityPoolBase* pool = mgr.pool_of(kind);
    if (!pool) {
        return;
    }
    if (pool->capacity() > max_slots_) {
        throw std::invalid_argument("StaticEntityGrid::sync_from_manager: pool capacity exceeds grid max_slots");
    }
    const std::uint8_t* alive_col = pool->alive();
    const float* px_col           = pool->pos_x();
    const float* py_col           = pool->pos_y();
    const std::uint32_t cap       = pool->capacity();

    for (const ecosim::agent::SlotLifecycleEvent& ev : mgr.lifecycle_events(kind)) {
        if (ev.op == ecosim::agent::LifecycleOp::Released) {
            remove_slot(ev.slot);
        } else if (ev.slot < cap && alive_col[ev.slot] != 0u) {
            insert_slot(ev.slot, px_col[ev.slot], py_col[ev.slot]);
        }
    }
    mgr.clear_lifecycle_events(kind);
}

void StaticEntityGrid::rebuild_from_pool(const ecosim::agent::OrganicEntityPoolBase& pool) {
    if (pool.capacity() > max_slots_) {
        reset(spec_, pool.capacity());
    } else {
        clear();
    }
    const float* px_col = pool.pos_x();
    const float* py_col = pool.pos_y();
    pool.for_each_alive({0u, pool.high_water_mark()}, [&](std::uint32_t s) {
        insert_slot(s, px_col[s], py_col[s]);
    });
}

// =============================================================================
// 3. DensityFieldSet
// =============================================================================
DensityFieldSet::DensityFieldSet(const GridSpec& spec, std::uint32_t num_species) {
    reset(spec, num_species);
}

void DensityFieldSet::reset(const GridSpec& spec, std::uint32_t num_species) {
    if (spec.cols == 0u || spec.rows == 0u || !(spec.cell_size > 0.f)) {
        throw std::invalid_argument("DensityFieldSet::reset: invalid GridSpec");
    }
    spec_        = spec;
    num_species_ = std::max<std::uint32_t>(1u, num_species);

    const std::size_t nc = spec_.num_cells();
    plant_density_.assign(nc, 0.0f);
    food_density_.assign(nc, 0.0f);
    animal_density_.assign(static_cast<std::size_t>(num_species_) * nc, 0.0f);
    scratch_buf_.assign(nc, 0.0f);
}

void DensityFieldSet::smooth_box3x3(ecosim::agent::Span<const std::uint32_t> raw_counts,
                                    std::uint32_t cols,
                                    std::uint32_t rows,
                                    float* temp_row_sum,
                                    float* out_smoothed) {
    const std::size_t total = static_cast<std::size_t>(cols) * static_cast<std::size_t>(rows);
    if (total == 0u) {
        return;
    }
    if (raw_counts.size() < total || !temp_row_sum || !out_smoothed) {
        throw std::invalid_argument("DensityFieldSet::smooth_box3x3: invalid buffer arguments");
    }

    // 横向一维 3 点夹紧求和
    for (std::uint32_t r = 0; r < rows; ++r) {
        const std::size_t row_off = static_cast<std::size_t>(r) * cols;
        const std::uint32_t* src  = raw_counts.data() + row_off;
        float* dst                = temp_row_sum + row_off;

        if (cols == 1u) {
            dst[0] = 3.0f * static_cast<float>(src[0]);
            continue;
        }

        dst[0] = static_cast<float>(src[0] + src[0] + src[1]);
        for (std::uint32_t c = 1u; c + 1u < cols; ++c) {
            dst[c] = static_cast<float>(src[c - 1u] + src[c] + src[c + 1u]);
        }
        dst[cols - 1u] = static_cast<float>(src[cols - 2u] + src[cols - 1u] + src[cols - 1u]);
    }

    // 纵向一维 3 点夹紧求和并乘以 1/9
    constexpr float kInv9 = 1.0f / 9.0f;
    for (std::uint32_t r = 0; r < rows; ++r) {
        const std::uint32_t r_prev = (r > 0u) ? (r - 1u) : 0u;
        const std::uint32_t r_next = (r + 1u < rows) ? (r + 1u) : (rows - 1u);

        const float* row_p = temp_row_sum + static_cast<std::size_t>(r_prev) * cols;
        const float* row_c = temp_row_sum + static_cast<std::size_t>(r) * cols;
        const float* row_n = temp_row_sum + static_cast<std::size_t>(r_next) * cols;
        float* dst         = out_smoothed + static_cast<std::size_t>(r) * cols;

        for (std::uint32_t c = 0; c < cols; ++c) {
            dst[c] = (row_p[c] + row_c[c] + row_n[c]) * kInv9;
        }
    }
}

void DensityFieldSet::update(const DynamicCSRGrid& dynamic_grid,
                             const StaticEntityGrid& plant_grid,
                             const StaticEntityGrid& food_grid) {
    const std::size_t nc = spec_.num_cells();
    if (nc == 0u || plant_grid.num_cells() != nc || food_grid.num_cells() != nc || dynamic_grid.num_cells() != nc) {
        throw std::invalid_argument("DensityFieldSet::update: grid dimensions mismatch");
    }

    if (dynamic_grid.num_species() != num_species_) {
        num_species_ = std::max<std::uint32_t>(1u, dynamic_grid.num_species());
        animal_density_.resize(static_cast<std::size_t>(num_species_) * nc, 0.0f);
    }

    smooth_box3x3(plant_grid.cell_counts(), spec_.cols, spec_.rows, scratch_buf_.data(), plant_density_.data());
    smooth_box3x3(food_grid.cell_counts(), spec_.cols, spec_.rows, scratch_buf_.data(), food_density_.data());

    for (std::uint32_t sp = 0; sp < num_species_; ++sp) {
        const auto sp_counts = dynamic_grid.species_cell_counts(static_cast<ecosim::agent::SpeciesId>(sp));
        float* dst_layer     = animal_density_.data() + static_cast<std::size_t>(sp) * nc;
        if (sp_counts.size() == nc) {
            smooth_box3x3(sp_counts, spec_.cols, spec_.rows, scratch_buf_.data(), dst_layer);
        } else {
            std::fill(dst_layer, dst_layer + nc, 0.0f);
        }
    }
}

} // namespace world
} // namespace ecosim
