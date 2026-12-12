/**
 * @file spatial_grids.hpp
 * @brief 动静分离双空间网格（DynamicCSRGrid、StaticEntityGrid）与 3×3 可分离盒式平滑密度场（DensityFieldSet）。
 *
 * 线程并发与所有权模型：
 * - DynamicCSRGrid：64 槽分片无锁并行提取代理，协调线程单线程串行执行三趟线性构建；构建后在感知与碰撞阶段支持全核无锁只读查询；
 * - StaticEntityGrid：完全由世界模块持有，协调线程单线程按序回放 SlotLifecycleEvent 增量维护双向链表与格计数；查询阶段全核无锁只读；
 * - DensityFieldSet：复用双网格单格原始计数，经横纵可分离 3×3 盒式均值滤波生成连续浮点密度场并导出只读 ScalarGridView。
 */

#pragma once

#include "world_types.hpp"
#include <agent.hpp>
#include <cstddef>
#include <cstdint>
#include <vector>

namespace ecosim {
namespace world {

/**
 * @brief 面向动态动物池的扁平压缩稀疏行（CSR）空间网格。
 *
 * 内存布局：
 * - cell_start_[num_cells + 1]：每格在 sorted_proxies_ 中的起始与结束偏移；
 * - sorted_proxies_[total_proxies]：按格号连续排列的 16 字节紧凑几何代理；
 * - occ_mask_[(num_cells + 63) / 64]：64 位格占空位图，1 表示对应格至少包含 1 个存活个体；
 * - species_cell_counts_[num_species * num_cells]：按 [species * num_cells + cell_id] 行主序存储的分物种每格计数。
 */
class DynamicCSRGrid {
public:
    DynamicCSRGrid() = default;
    DynamicCSRGrid(const GridSpec& spec, std::uint32_t num_species = 2);

    void reset(const GridSpec& spec, std::uint32_t num_species = 2);

    /**
     * @brief 按 64 槽对齐并行提取 AnimalPool 存活代理，随后由协调线程单线程执行三趟 CSR 构建。
     */
    void extract_and_build(const ecosim::agent::AnimalPool& animals,
                           ecosim::agent::IParallelFor& executor,
                           std::uint32_t num_species = 0);

    /**
     * @brief 由协调线程单线程从给定 EntityProxy 序列执行三趟线性构建（计数 → 前缀和 → 散射与位图/物种统计）。
     */
    void build_from_proxies(ecosim::agent::Span<const ecosim::agent::EntityProxy> proxies,
                            std::uint32_t num_species = 0);

    const GridSpec& spec() const noexcept { return spec_; }
    std::uint32_t cols() const noexcept { return spec_.cols; }
    std::uint32_t rows() const noexcept { return spec_.rows; }
    std::uint32_t num_cells() const noexcept { return spec_.num_cells(); }
    float cell_size() const noexcept { return spec_.cell_size; }
    std::uint32_t num_species() const noexcept { return num_species_; }
    std::uint32_t total_proxies() const noexcept { return static_cast<std::uint32_t>(sorted_proxies_.size()); }

    inline std::uint32_t cell_index(float x, float y) const noexcept {
        return spec_.cell_index(x, y);
    }

    inline bool is_cell_occupied(std::uint32_t cid) const noexcept {
        if (cid >= spec_.num_cells()) {
            return false;
        }
        return (occ_mask_[cid >> 6u] & (1ULL << (cid & 63u))) != 0ULL;
    }

    ecosim::agent::Span<const std::uint32_t> cell_start() const noexcept {
        return {cell_start_.data(), cell_start_.size()};
    }

    ecosim::agent::Span<const ecosim::agent::EntityProxy> sorted_proxies() const noexcept {
        return {sorted_proxies_.data(), sorted_proxies_.size()};
    }

    ecosim::agent::Span<const std::uint64_t> occ_mask() const noexcept {
        return {occ_mask_.data(), occ_mask_.size()};
    }

    ecosim::agent::Span<const std::uint32_t> all_species_cell_counts() const noexcept {
        return {species_cell_counts_.data(), species_cell_counts_.size()};
    }

    ecosim::agent::Span<const std::uint32_t> species_cell_counts(ecosim::agent::SpeciesId sp) const noexcept {
        const std::size_t nc = spec_.num_cells();
        if (sp >= num_species_ || nc == 0u) {
            return {};
        }
        return {species_cell_counts_.data() + static_cast<std::size_t>(sp) * nc, nc};
    }

    inline ecosim::agent::Span<const ecosim::agent::EntityProxy> cell_proxies(std::uint32_t cid) const noexcept {
        if (cid >= spec_.num_cells() || cell_start_.empty()) {
            return {};
        }
        const std::uint32_t beg = cell_start_[cid];
        const std::uint32_t end = cell_start_[cid + 1u];
        return {sorted_proxies_.data() + beg, static_cast<std::size_t>(end - beg)};
    }

private:
    void ensure_species_capacity(std::uint32_t requested_species);

    GridSpec spec_{};
    std::uint32_t num_species_ = 2;

    std::vector<std::uint32_t> cell_start_{};
    std::vector<std::uint32_t> write_cursor_{};
    std::vector<ecosim::agent::EntityProxy> sorted_proxies_{};
    std::vector<std::uint64_t> occ_mask_{};
    std::vector<std::uint32_t> species_cell_counts_{};

    std::vector<ecosim::agent::EntityProxy> chunk_proxies_{};
    std::vector<std::uint32_t> chunk_counts_{};
    std::vector<std::uint32_t> scratch_cells_{};
};

/**
 * @brief 面向静态植物与食物实体的固定容量平行数组双向链表空间网格。
 *
 * 内存布局与运行期零分配性质：
 * - cell_heads_[num_cells]：每格双向链表头槽位下标（空表为 kInvalidSlot）；
 * - cell_counts_[num_cells]：每格当前挂载的存活槽位数量；
 * - cell_id_[max_slots]、prev_[max_slots]、next_[max_slots]：以实体池固定 slot 为下标的平行链表节点数组。
 */
class StaticEntityGrid {
public:
    StaticEntityGrid() = default;
    StaticEntityGrid(const GridSpec& spec, std::uint32_t max_slots);

    void reset(const GridSpec& spec, std::uint32_t max_slots);
    void clear() noexcept;

    /**
     * @brief 协调线程单线程按发生顺序回放实体池的 SlotLifecycleEvent 增量同步链表与格计数，并清空已消费流水。
     *
     * - Released：直接依据自身记录的 cell_id_[slot] O(1) 摘除节点并递减旧格计数，不读取可能已被复用的池内坐标；
     * - Spawned：若槽位当前处于存活态，则读取池内当前坐标计算新格号，O(1) 头插并递增新格计数。
     */
    void sync_from_pool(ecosim::agent::OrganicEntityPoolBase& pool);

    /**
     * @brief 通过 EcosystemAgentManager 的类型参数化生命周期流水接口执行增量同步并清空对应流水。
     */
    void sync_from_manager(ecosim::agent::EcosystemAgentManager& mgr, ecosim::agent::EntityKind kind);

    /**
     * @brief 从实体池当前存活快照执行全量重建（用于首次挂载初始化）。
     */
    void rebuild_from_pool(const ecosim::agent::OrganicEntityPoolBase& pool);

    const GridSpec& spec() const noexcept { return spec_; }
    std::uint32_t cols() const noexcept { return spec_.cols; }
    std::uint32_t rows() const noexcept { return spec_.rows; }
    std::uint32_t num_cells() const noexcept { return spec_.num_cells(); }
    std::uint32_t max_slots() const noexcept { return max_slots_; }
    float cell_size() const noexcept { return spec_.cell_size; }
    std::uint32_t total_active() const noexcept { return total_active_; }

    inline std::uint32_t cell_index(float x, float y) const noexcept {
        return spec_.cell_index(x, y);
    }

    inline std::int32_t cell_head(std::uint32_t cid) const noexcept {
        return cid < cell_heads_.size() ? cell_heads_[cid] : ecosim::agent::kInvalidSlot;
    }

    inline std::uint32_t cell_count(std::uint32_t cid) const noexcept {
        return cid < cell_counts_.size() ? cell_counts_[cid] : 0u;
    }

    inline std::int32_t slot_cell(std::uint32_t slot) const noexcept {
        return slot < max_slots_ ? cell_id_[slot] : ecosim::agent::kInvalidSlot;
    }

    inline std::int32_t prev_slot(std::uint32_t slot) const noexcept {
        return slot < max_slots_ ? prev_[slot] : ecosim::agent::kInvalidSlot;
    }

    inline std::int32_t next_slot(std::uint32_t slot) const noexcept {
        return slot < max_slots_ ? next_[slot] : ecosim::agent::kInvalidSlot;
    }

    ecosim::agent::Span<const std::int32_t> cell_heads() const noexcept {
        return {cell_heads_.data(), cell_heads_.size()};
    }

    ecosim::agent::Span<const std::uint32_t> cell_counts() const noexcept {
        return {cell_counts_.data(), cell_counts_.size()};
    }

    template <class Fn>
    inline void for_each_in_cell(std::uint32_t cid, Fn&& fn) const {
        if (cid >= cell_heads_.size()) {
            return;
        }
        std::int32_t cur = cell_heads_[cid];
        while (cur != ecosim::agent::kInvalidSlot) {
            const auto s     = static_cast<std::uint32_t>(cur);
            const auto nxt   = next_[s];
            fn(s);
            cur = nxt;
        }
    }

private:
    void remove_slot(std::uint32_t slot) noexcept;
    void insert_slot(std::uint32_t slot, float x, float y) noexcept;

    GridSpec spec_{};
    std::uint32_t max_slots_    = 0;
    std::uint32_t total_active_ = 0;

    std::vector<std::int32_t> cell_heads_{};
    std::vector<std::uint32_t> cell_counts_{};
    std::vector<std::int32_t> cell_id_{};
    std::vector<std::int32_t> prev_{};
    std::vector<std::int32_t> next_{};
};

/**
 * @brief 基于网格原始计数的横纵可分离 3×3 盒式均值平滑密度表集合。
 */
class DensityFieldSet {
public:
    DensityFieldSet() = default;
    DensityFieldSet(const GridSpec& spec, std::uint32_t num_species = 2);

    void reset(const GridSpec& spec, std::uint32_t num_species = 2);

    /**
     * @brief 对单层二维计数网格执行边界夹紧的横纵可分离 3×3 盒式均值平滑。
     */
    static void smooth_box3x3(ecosim::agent::Span<const std::uint32_t> raw_counts,
                              std::uint32_t cols,
                              std::uint32_t rows,
                              float* temp_row_sum,
                              float* out_smoothed);

    /**
     * @brief 同步平滑植物、食物与多物种动物三套密度表。
     */
    void update(const DynamicCSRGrid& dynamic_grid,
                const StaticEntityGrid& plant_grid,
                const StaticEntityGrid& food_grid);

    std::uint32_t cols() const noexcept { return spec_.cols; }
    std::uint32_t rows() const noexcept { return spec_.rows; }
    std::uint32_t num_species() const noexcept { return num_species_; }
    float cell_size() const noexcept { return spec_.cell_size; }

    ecosim::agent::ScalarGridView plant_density_view() const noexcept {
        return ecosim::agent::ScalarGridView{
            ecosim::agent::Span<const float>(plant_density_.data(), plant_density_.size()),
            spec_.cols,
            spec_.rows,
            1u,
            spec_.cell_size
        };
    }

    ecosim::agent::ScalarGridView food_density_view() const noexcept {
        return ecosim::agent::ScalarGridView{
            ecosim::agent::Span<const float>(food_density_.data(), food_density_.size()),
            spec_.cols,
            spec_.rows,
            1u,
            spec_.cell_size
        };
    }

    ecosim::agent::ScalarGridView animal_density_view() const noexcept {
        return ecosim::agent::ScalarGridView{
            ecosim::agent::Span<const float>(animal_density_.data(), animal_density_.size()),
            spec_.cols,
            spec_.rows,
            num_species_,
            spec_.cell_size
        };
    }

private:
    GridSpec spec_{};
    std::uint32_t num_species_ = 2;

    std::vector<float> plant_density_{};
    std::vector<float> food_density_{};
    std::vector<float> animal_density_{};
    std::vector<float> scratch_buf_{};
};

} // namespace world
} // namespace ecosim
