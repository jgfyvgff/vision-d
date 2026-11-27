#ifndef AUTO_AIM__PLANNER_HPP
#define AUTO_AIM__PLANNER_HPP

#include <Eigen/Dense>
#include <array>
#include <chrono>
#include <cstdint>
#include <list>
#include <optional>
#include <string>

#include "tasks/auto_aim/target.hpp"
#include "tinympc/tiny_api.hpp"

namespace auto_aim
{
class Aimer;

constexpr double DT = 0.01;
constexpr int HALF_HORIZON = 50;
constexpr int HORIZON = HALF_HORIZON * 2;

using Trajectory = Eigen::Matrix<double, 4, HORIZON>;  // yaw, yaw_vel, pitch, pitch_vel

struct Plan
{
  bool control;
  bool fire;
  float target_yaw;
  float target_pitch;
  // 与 MPC 下发角对齐的 20 ms 目标参考；供 MPC 未收敛时回退使用。
  float command_target_yaw = 0.0F;
  float command_target_pitch = 0.0F;
  // 当前物理板的局部 yaw 斜率，单位 rad/s；换板后用于建立新直线。
  float command_target_yaw_vel = 0.0F;
  float command_target_pitch_vel = 0.0F;
  float command_target_pitch_acc = 0.0F;
  // 统一选择 MPC 或回退角后，供 TX 发送的最终 yaw 及其真实时间差分导数。
  float tx_raw_yaw = 0.0F;
  float tx_yaw = 0.0F;
  float tx_yaw_vel_rad_s = 0.0F;
  float tx_yaw_acc_rad_s2 = 0.0F;
  bool tx_yaw_valid = false;
  bool tx_yaw_spike_suppressed = false;
  // 旧配置的预览提前量，单位 rad；统一时间轴模式不使用。
  float tx_preview_advance_yaw = 0.0F;
  // 跨板 TX 诊断：偏差相对当前选中板的原始发送角，单位 rad。
  bool tx_armor_switch = false;
  bool tx_switch_preview_active = false;
  bool tx_cross_board_follow = false;
  double tx_to_raw_error_rad = 0.0;
  double tx_step_yaw_rad = 0.0;
  // 统一时间轴诊断：0 跟板、1 跨板、2 接回当前板；剩余时间单位 ms。
  int tx_timeline_phase = 0;
  double tx_timeline_remaining_ms = 0.0;
  bool tx_mpc_action_finite = false;
  bool tx_mpc_valid = false;
  int tx_mpc_solver_status = -1;
  int tx_mpc_iterations = 0;
  double tx_mpc_acceleration_rad_s2 = 0.0;
  double tx_mpc_primal_residual_max = 0.0;
  double tx_mpc_dual_residual_max = 0.0;
  double gimbal_response_delay_ms = 0.0;
  double target_lead_compensation_ms = 0.0;
  float yaw;
  float yaw_vel;
  float yaw_acc;
  float pitch;
  float pitch_vel;
  float pitch_acc;
  // 100 ms 轨迹仅用于只读对比；角度单位 rad，求解残差使用 TinyMPC 原始单位。
  float target_yaw_100ms = 0.0F;
  float target_pitch_100ms = 0.0F;
  float yaw_100ms = 0.0F;
  float pitch_100ms = 0.0F;
  int yaw_solver_status = -1;
  int pitch_solver_status = -1;
  int yaw_solver_iterations = 0;
  int pitch_solver_iterations = 0;
  double yaw_primal_residual_max = 0.0;
  double yaw_dual_residual_max = 0.0;
  double pitch_primal_residual_max = 0.0;
  double pitch_dual_residual_max = 0.0;
  // 原版路径允许有限的未收敛解参与云台控制；solver_converged 单独记录收敛状态。
  // 开火仍要求求解收敛。
  bool diagnostic_valid = false;
  bool solver_converged = false;
  // 中心参考角对应的 Planner 选板，以及整条预测轨迹逐 10 ms 的选板记录。
  int planner_target_armor_id = -1;
  bool planner_switch_accel_limit_bypassed = false;
  std::array<int, HORIZON> planner_target_armor_id_sequence{};
  // 当前参考角减云台反馈角，单位 rad；仅 feedback_alignment_valid 为 true 时有效。
  double feedback_yaw_error_rad = 0.0;
  double feedback_pitch_error_rad = 0.0;
  // 反馈对准误差有效标记；同济 Planner 入口不读取云台反馈，因此保持 false。
  bool feedback_alignment_valid = false;
  // 两轴反馈误差合成值，单位 rad；仅反馈对准有效时才有意义。
  double fire_alignment_error_rad = 0.0;
  // 规划轨迹与近未来参考轨迹的角度误差，单位 rad；仅真机入口使用。
  double fire_reference_error_rad = 0.0;
  // 从当前时刻算起，预测参考轨迹首次换板的 10 ms 步数；-1 表示窗口内未换板。
  int preview_switch_step = -1;
  int preview_switch_id = -1;
};

// 云台当前状态属于 world 绝对角，单位 rad、rad/s；与轨迹参考共用坐标和符号约定。
struct PlannerState
{
  double yaw = 0.0;
  double yaw_vel = 0.0;
  double pitch = 0.0;
  double pitch_vel = 0.0;
};

// 保存 Planner 未来选板的完整 yaw/角速度序列，TX MPC 按统一时间轴采样。
struct SwitchPreview
{
  bool valid = false;
  int switch_step = -1;
  int switch_id = -1;
  // yaw_rad[0] 相对 plan() 调用时刻的前推量，含响应滞后补偿和弹丸飞行时间。
  double trajectory_base_offset_ms = 0.0;
  std::array<double, HORIZON> yaw_rad{};
  std::array<double, HORIZON> yaw_vel_rad_s{};
  // 与 yaw_rad 同列的装甲 ID，供离线拟合确认单侧差分没有跨板。
  std::array<int, HORIZON> armor_id{};
};

class Planner
{
public:
  Eigen::Vector4d debug_xyza;
  Planner(const std::string & config_path);
  // 设置 TX 到云台响应的有效滞后估计，范围 [0, 100] ms。
  void set_gimbal_response_delay_ms(double delay_ms);
  // 仅在实际准备发送时调用；切板阶段通过统一时标的 Planner Preview 运行 TX MPC。
  // preview_origin 是 plan() 起始时刻；弹丸飞行时间已计入目标角，不叠加到 TX 时标。
  void prepare_tx_yaw(
    Plan & plan, std::uint64_t target_generation, int armor_id,
    std::chrono::steady_clock::time_point now,
    const SwitchPreview * switch_preview = nullptr,
    std::chrono::steady_clock::time_point preview_origin = {},
    const PlannerState * initial_state = nullptr,
    bool use_target_reference = false);
  // 用当前板参考和实际反馈建立连续发送角；开火门按最终发送角重新计算。
  void prepare_control_yaw(
    Plan & plan, std::uint64_t target_generation, int armor_id,
    const PlannerState & feedback,
    std::chrono::steady_clock::time_point now,
    const SwitchPreview * switch_preview,
    std::chrono::steady_clock::time_point preview_origin);
  void reset_tx_yaw();

  Plan plan(Target target, double bullet_speed);
  Plan plan(std::optional<Target> target, double bullet_speed);
  // 两种入口都以实测云台状态为规划初态；传入 Aimer 时才沿未来窗口预览选板。
  // 预览只更新调用方的板号副本，不写回真实 Aimer 的跨帧锁。
  Plan plan(
    Target target, double bullet_speed, const PlannerState & state,
    std::optional<int> armor_id = std::nullopt,
    const Aimer * preview_aimer = nullptr,
    SwitchPreview * switch_preview = nullptr);
  // 仅用于离线比较：重建可确定的选板历史，返回居中窗口当前时刻的规划值。
  // 不设置 control，不允许结果进入真机命令路径。
  Plan plan_centered_diagnostic(
    Target target, double bullet_speed, int armor_id, const Aimer & preview_aimer);

private:
  struct TxYawLine
  {
    bool valid = false;
    std::uint64_t target_generation = 0;
    int armor_id = -1;
    std::chrono::steady_clock::time_point time{};
    double yaw = 0.0;  // 不折返的连续角，单位 rad。
    double velocity = 0.0;  // 单位 rad/s。
    double output_velocity = 0.0;  // 上一条实际 TX 指令的差分速度，供 MPC 交接初态使用。
    double last_rejected_yaw = 0.0;
    double last_rejected_residual = 0.0;  // 上次异常残差，单位 rad；用于确认同向变化。
    int rejected_count = 0;
    int preview_switch_id = -1;
    double preview_advance = 0.0;  // 与同板基准直线分离，单位 rad。
    // 切板阶段锁定已确认的预览板号；settling 阶段回到当前板实时参考。
    enum class Phase { tracking, switching, settling };
    Phase phase = Phase::tracking;
    int trajectory_target_id = -1;
    int preview_candidate_id = -1;
    int preview_candidate_count = 0;
  };

  TxYawLine tx_yaw_line_;
  double yaw_offset_;
  double pitch_offset_;
  double fire_thresh_;
  double fire_alignment_thresh_rad_ = 0.0;  // 当前弹道目标与云台反馈的合成角门限，单位 rad。
  double tx_follow_rate_rad_s_ = 0.0;  // 普通跟踪阶段旧异常恢复逻辑的速率参数；切板 MPC 不使用。
  double tx_mpc_rho_ = 1.0;  // TX MPC 的 ADMM 惩罚参数，须与全局 Planner solver 分开调试。
  bool switch_preview_tx_enabled_ = false;  // 显式启用基于 Planner 预览的 TX MPC。
  // 二次空气阻力系数 k（1/m）与重力加速度（m/s²）。
  double ballistic_resistance_ = 0.092;
  double ballistic_gravity_ = 9.7833;
  double switch_max_yaw_acc_ = 50.0;  // 最终 TX 过渡的独立加速度上限，单位 rad/s²。
  double planner_yaw_max_acc_ = 50.0;
  int previous_planner_target_armor_id_ = -1;
  // 选板变化后保持解除 Planner yaw 加速度约束，直到输出连续两帧追上新参考。
  double planner_switch_settle_tolerance_rad_ = 0.0;
  bool planner_switch_retarget_active_ = false;
  int planner_switch_settled_frames_ = 0;
  double gimbal_response_delay_ms_ = 0.0;
  double preview_max_advance_rad_ = 0.0;
  double preview_advance_rate_rad_s_ = 0.0;
  // TinyMPC 迭代上限。真机日志显示 yaw 的迭代次数中位正好等于 10（撞上限），
  // 是未收敛帧的主要来源，因此做成可配参数以便不重编就能比较收敛率。
  int max_iter_;

  TinySolver * yaw_solver_;
  TinySolver * pitch_solver_;
  TinySolver * tx_yaw_solver_ = nullptr;

  void setup_yaw_solver(const std::string & config_path);
  void setup_pitch_solver(const std::string & config_path);
  void setup_tx_yaw_solver(const std::string & config_path);

  Eigen::Matrix<double, 2, 1> aim(
    const Target & target, double bullet_speed,
    std::optional<int> armor_id = std::nullopt,
    int * selected_armor_id = nullptr);
  Trajectory get_trajectory(
    Target & target, double yaw0, double bullet_speed, bool start_at_now = false,
    std::optional<int> armor_id = std::nullopt,
    const Aimer * preview_aimer = nullptr, int * preview_switch_step = nullptr,
    int * preview_switch_id = nullptr,
    std::array<int, HORIZON> * preview_armor_ids = nullptr);
  std::optional<Trajectory> get_centered_trajectory(
    const Target & target, double yaw0, double bullet_speed,
    int armor_id, const Aimer & preview_aimer);
};

}  // namespace auto_aim

#endif  // AUTO_AIM__PLANNER_HPP
