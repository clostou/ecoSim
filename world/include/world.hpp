/**
 * @file world.hpp
 * @brief 生态世界主控制器（EcosystemWorld）：统管非生物环境场、动静分离空间网格、平滑密度表、物理碰撞解算与单轮闭环驱动。
 *
 * 职责与并发边界：
 * - 独占持有 SdfMap、EnvironmentField、DynamicCSRGrid、植物/食物双实例 StaticEntityGrid 以及 DensityFieldSet；
 * - 与外部传入的 EcosystemAgentManager 协同完成单帧推进，亦支持拆分为帧尾预取首块（begin_frame_and_prefetch_block0）
 *   与下帧完成剩余阶段（finish_prefetched_frame）以实现跨帧流水重叠；
 * - 纯 C++17 接口与实现，不耦合窗口渲染依赖或设备编译器。
 */

#pragma once

#include "climate_env.hpp"
#include "sdf_map.hpp"
#include "spatial_grids.hpp"
#include "world_types.hpp"
#include <agent.hpp>
#include <cstddef>
#include <cstdint>
#include <vector>

namespace ecosim {
namespace world {

/**
 * @brief 连续二维生态世界空间索引、物理碰撞与多阶段步进主控制器。
 */
class EcosystemWorld {
public:
    explicit EcosystemWorld(const WorldConfig& cfg = WorldConfig{});

    /// 按新配置重置世界内部所有网格、距离场与气候环境状态。
    void reset(const WorldConfig& cfg);

    // --- 静态地形障碍烘焙 ---
    /// 从矩形与圆形几何原语烘焙预计算二维欧氏有向距离场（solid_border 为 true 时附加四周边墙）。
    void bake_obstacles(ecosim::agent::Span<const ObstacleBox> boxes,
                        ecosim::agent::Span<const ObstacleCircle> circles,
                        bool solid_border = false);

    /// 从与 SDF 分辨率一致的二值占据栅格烘焙预计算有向距离场。
    void bake_obstacles_from_mask(ecosim::agent::Span<const std::uint8_t> occupied_mask);

    /// 清空全部静态地形障碍，恢复为空旷距离场。
    void clear_obstacles();

    // --- 静态实体空间网格同步 ---
    /// 协调线程串行消费植物与食物池的 SlotLifecycleEvent，增量同步静态双向链表与单格计数。
    void sync_static_grids(ecosim::agent::EcosystemAgentManager& mgr);

    /// 从植物与食物池当前存活快照全量重建静态双向链表网格并清空待消费流水。
    void rebuild_static_grids(ecosim::agent::EcosystemAgentManager& mgr);

    // --- 单帧完整步进与跨帧首块预取流水接口 ---
    /**
     * @brief 无窗口交互重叠时的完整单帧仿真入口（等价于连续调用 begin_frame_and_prefetch_block0 与 finish_prefetched_frame）。
     */
    void step(ecosim::agent::EcosystemAgentManager& mgr);

    /**
     * @brief 跨帧预取接口（前半帧）：在上一帧提交 GPU 异步渲染并处理完 CPU 交互事件后调用，
     *        利用 GPU 光栅化窗口提前完成下一帧的静态网格同步、动态动物 CSR 与平滑密度表重建，并编码提交首个非空决策块（Block 0）以消除帧间 GPU 空泡。
     */
    void begin_frame_and_prefetch_block0(ecosim::agent::EcosystemAgentManager& mgr);

    /**
     * @brief 跨帧推进接口（后半帧）：衔接已预取的 Block 0，继续提交剩余决策块、在尾块等待窗口原位更新气候场与昼夜标量，
     *        回收试探速度后完成全核刚体碰撞投影、双向接触收集、全体实体状态演化及静态网格增量收口，产出供当帧渲染的自洽世界快照。
     */
    void finish_prefetched_frame(ecosim::agent::EcosystemAgentManager& mgr);

    /// 在窗口退出或异常中断时取消已由 begin_frame_and_prefetch_block0 开启但尚未消费的决策步租约。
    void cancel_prefetched_frame(ecosim::agent::EcosystemAgentManager& mgr) noexcept;

    /// 查询当前是否处于已预取首块、等待调用 finish_prefetched_frame 收口的状态。
    bool has_prefetched_frame() const noexcept { return frame_prefetched_; }

    /**
     * @brief 基于当前 next_vel_x/y 独立执行全核 Gather 碰撞排斥、SDF 投影、边界夹紧、commit_physics 与双向 ContactEvent 收集。
     *
     * 供 step / finish_prefetched_frame 内部调用，亦可由外部物理单元测试独立驱动。
     */
    void resolve_physics_and_collect_contacts(ecosim::agent::EcosystemAgentManager& mgr);

    /// 组装绑定当前只读气候、密度与地形视图的 EntityStepEnv。
    ecosim::agent::EntityStepEnv make_entity_step_env(float frame_day_tick) const noexcept;

    // --- 只读状态与子组件访问器 ---
    const WorldConfig& config() const noexcept { return config_; }
    SdfMap& sdf_map() noexcept { return sdf_map_; }
    const SdfMap& sdf_map() const noexcept { return sdf_map_; }

    EnvironmentField& environment() noexcept { return env_field_; }
    const EnvironmentField& environment() const noexcept { return env_field_; }

    const DynamicCSRGrid& dynamic_grid() const noexcept { return dynamic_grid_; }
    const StaticEntityGrid& plant_grid() const noexcept { return plant_grid_; }
    const StaticEntityGrid& food_grid() const noexcept { return food_grid_; }
    const DensityFieldSet& density_fields() const noexcept { return density_fields_; }

    std::uint64_t step_count() const noexcept { return step_count_; }
    std::uint64_t current_tick() const noexcept { return config_.initial_tick + step_count_; }
    float last_frame_day_tick() const noexcept { return frame_day_tick_; }

    ecosim::agent::Span<const ecosim::agent::ContactEvent> last_contacts() const noexcept {
        return {contacts_.data(), contacts_.size()};
    }

private:
    void prepare_spatial_state(ecosim::agent::EcosystemAgentManager& mgr);
    void submit_single_decision_block(ecosim::agent::EcosystemAgentManager& mgr, std::size_t block_id);
    void resolve_physics_and_collect_contacts_ready(ecosim::agent::EcosystemAgentManager& mgr);
    float compute_max_animal_radius(const ecosim::agent::SpeciesCatalog& catalog) const noexcept;

    WorldConfig config_{};
    GridSpec spatial_spec_{};

    SdfMap sdf_map_{};
    EnvironmentField env_field_{};
    DynamicCSRGrid dynamic_grid_{};
    StaticEntityGrid plant_grid_{};
    StaticEntityGrid food_grid_{};
    DensityFieldSet density_fields_{};

    const ecosim::agent::EcosystemAgentManager* attached_mgr_ = nullptr;

    std::uint64_t step_count_          = 0;
    float frame_day_tick_              = 0.0f;
    float max_animal_radius_           = 4.0f;
    bool frame_prefetched_             = false;
    std::size_t next_block_to_submit_  = 0;

    // 复用型工作缓冲，消除稳定运行期堆分配
    std::vector<std::uint32_t> sorted_local_slots_{};
    std::vector<float> block_animal_env_{};
    std::vector<std::vector<ecosim::agent::ObservationEvent>> chunk_obs_bufs_{};
    std::vector<ecosim::agent::ObservationEvent> merged_block_obs_{};

    std::vector<float> resolved_pos_x_{};
    std::vector<float> resolved_pos_y_{};
    std::vector<float> resolved_vel_x_{};
    std::vector<float> resolved_vel_y_{};
    std::vector<std::uint8_t> animal_hit_obstacle_{};
    std::vector<float> chunk_max_disp_{};

    std::vector<std::vector<ecosim::agent::ContactEvent>> chunk_contact_bufs_{};
    std::vector<ecosim::agent::ContactEvent> contacts_{};
};

} // namespace world
} // namespace ecosim
