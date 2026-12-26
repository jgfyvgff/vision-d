#ifndef AUTO_AIM__PLANNER_HPP
#define AUTO_AIM__PLANNER_HPP

#include <Eigen/Dense>
#include <array>
#include <chrono>
#include <cstdint>
#include <deque>
#include <list>
#include <optional>
#include <string>
#include <vector>

#include "tasks/auto_aim/target.hpp"
#include "tinympc/tiny_api.hpp"

namespace auto_aim
{
class Aimer;

constexpr double DT = 0.01;
constexpr int HALF_HORIZON = 50;
constexpr int HORIZON = HALF_HORIZON * 2;

using Trajectory = Eigen::Matrix<double, 4, HORIZON>;  // yaw, yaw_vel, pitch, pitch_vel

// 真机入口可显式选择完整兼容布局，或只创建发送 yaw 与 pitch 所需的两套求解器。
enum class PlannerMode
{
  three_solver,
  tx_pitch_only
};

// 记录最终 TX yaw 的来源分支；只用于诊断，不参与控制或开火判定。
enum class TxExecutionPath
{
  invalid,
  initialized_from_feedback,
  initialized_from_previous_tx,
  initialized_from_target,
  direct_tracking,
  mpc_converged,
  mpc_unconverged_finite,
  mpc_nonfinite_fallback
};

struct TxAdmmIterationRecord
{
  int solve_call = 0;
  int iteration = 0;
  double primal_state = 0.0;
  double primal_input = 0.0;
  double dual_state = 0.0;
  double dual_input = 0.0;
};

// 离线记录主 yaw/pitch MPC 的指定 ADMM 迭代点，保留状态与输入残差分量。
struct MainMpcAdmmIterationRecord
{
    int iteration = 0;
    double primal_state = 0.0;
    double primal_input = 0.0;
    double dual_state = 0.0;
    double dual_input = 0.0;
    double abs_pri_tol = 0.0;
    double abs_dua_tol = 0.0;
    double rho = 0.0;
};

// 主 Yaw MPC 每个预测区间的输入、约束投影、残差和实际边界，供离线活跃性统计。
struct MainYawMpcInputConstraintTrace
{
    std::vector<double> optimized_input_rad_s2;
    std::vector<double> projected_input_rad_s2;
    std::vector<double> input_projection_residual_rad_s2;
    std::vector<double> lower_bound_rad_s2;
    std::vector<double> upper_bound_rad_s2;
};

// 离线对照中单次主 Yaw MPC 求解的完整输出与逐轮残差。
struct MainYawMpcTrialRecord
{
    int max_iterations = 0;
    int solver_status = -1;
    int iterations = 0;
    double elapsed_us = 0.0;
    double primal_residual_state = 0.0;
    double primal_residual_input = 0.0;
    double dual_residual_state = 0.0;
    double dual_residual_input = 0.0;
    double primal_residual_max = 0.0;
    double dual_residual_max = 0.0;
    double max_abs_u_minus_znew = 0.0;
    double yaw_at_next_step_rad = 0.0;
    double first_acceleration_rad_s2 = 0.0;
    std::vector<double> acceleration_sequence_rad_s2;
    std::vector<double> predicted_yaw_sequence_rad;
    std::vector<double> predicted_velocity_sequence_rad_s;
    MainYawMpcInputConstraintTrace input_constraints;
    std::vector<MainMpcAdmmIterationRecord> iteration_trace;
};

// 同帧两分支共享的问题定义；ADMM 热启动变量由 TinyMPC 完整快照在内存中复用。
struct MainYawMpcProblemSnapshot
{
    std::vector<double> x0;
    std::vector<double> x_ref;
    std::vector<double> u_ref;
    std::vector<double> A;
    std::vector<double> B;
    std::vector<double> Q;
    std::vector<double> R;
    std::vector<double> x_min;
    std::vector<double> x_max;
    std::vector<double> u_min;
    std::vector<double> u_max;
    double rho = 0.0;
    double abs_pri_tol = 0.0;
    double abs_dua_tol = 0.0;
    int baseline_max_iterations = 0;
    int check_termination = 0;
    int en_state_bound = 0;
    int en_input_bound = 0;
    int en_state_soc = 0;
    int en_input_soc = 0;
    int en_state_linear = 0;
    int en_input_linear = 0;
};

// 单帧同热启动快照的迭代上限对照结果。
struct MainYawMpcIterationComparison
{
    MainYawMpcProblemSnapshot shared_problem;
    MainYawMpcTrialRecord baseline;
    MainYawMpcTrialRecord extended;
};

// 同帧同热启动下只更改输入加速度边界的离线对照。
struct MainYawMpcBoundComparison
{
    MainYawMpcProblemSnapshot shared_problem;
    double baseline_acceleration_bound_rad_s2 = 0.0;
    double alternate_acceleration_bound_rad_s2 = 0.0;
    MainYawMpcTrialRecord baseline;
    MainYawMpcTrialRecord alternate;
};

// 同一帧从同一完整热启动快照启动的离线 rho 扫描结果。
struct MainYawMpcRhoCandidateRecord
{
    double rho = 0.0;
    double dual_warm_start_scale = 1.0;
    std::vector<double> workspace_Q_diagonal;
    std::vector<double> workspace_R_diagonal;
    std::vector<double> riccati_Q_diagonal;
    std::vector<double> riccati_R_diagonal;
    MainYawMpcTrialRecord trial;
};

struct MainYawMpcRhoSweepRecord
{
    MainYawMpcProblemSnapshot shared_problem;
    double baseline_rho = 1.0;
    double stateful_rho = 1.0;
    int max_iterations = 120;
    std::vector<double> raw_Q_diagonal;
    std::vector<double> raw_R_diagonal;
    std::vector<MainYawMpcRhoCandidateRecord> candidates;
};

struct TxAdmmTrialRecord
{
  int solver_status = -1;
  int solve_calls = 0;
  int final_call_iterations = 0;
  double first_acceleration_rad_s2 = 0.0;
  std::vector<double> acceleration_sequence_rad_s2;
  std::vector<TxAdmmIterationRecord> iteration_trace;
};

struct TxAdmmFourWayRecord
{
  double actual_dt_s = 0.0;
  double future_dt_s = DT;
  std::array<double, 2> x0{};
  std::vector<double> reference_time_offset_s;
  std::vector<double> x_ref_yaw_rad;
  std::vector<double> x_ref_velocity_rad_s;
  std::vector<double> u_ref_original_rad_s2;
  std::vector<double> u_ref_masked_rad_s2;
  std::vector<double> first_A_row_major;
  std::vector<double> first_B_row_major;
  std::vector<double> future_A_row_major;
  std::vector<double> future_B_row_major;
  std::vector<double> objective_Q_diagonal;
  std::vector<double> objective_R_diagonal;
  std::vector<double> internal_Q_diagonal;
  std::vector<double> internal_R_diagonal;
  std::vector<double> x_min_row_major;
  std::vector<double> x_max_row_major;
  std::vector<double> u_min_row_major;
  std::vector<double> u_max_row_major;
  double rho = 0.0;
  double abs_pri_tol = 0.0;
  double abs_dua_tol = 0.0;
  int max_iter = 0;
  int check_termination = 0;
  int en_state_bound = 0;
  int en_input_bound = 0;
  int en_state_soc = 0;
  int en_input_soc = 0;
  int en_state_linear = 0;
  int en_input_linear = 0;
  std::array<TxAdmmTrialRecord, 4> groups{};
};

// 同一 TX 求解前快照分别使用历史/修复 Riccati 缓存的离线对照。
struct TxCacheAbBranchRecord
{
  int solver_status = -1;
  int solve_calls = 0;
  int iterations = 0;
  int solved = 0;
  double elapsed_us = 0.0;
  double primal_residual_state = 0.0;
  double primal_residual_input = 0.0;
  double dual_residual_state = 0.0;
  double dual_residual_input = 0.0;
  double first_u_raw_rad_s2 = 0.0;
  double first_znew_rad_s2 = 0.0;
  double applied_acceleration_rad_s2 = 0.0;
  double first_raw_minus_applied_rad_s2 = 0.0;
  double max_abs_u_minus_znew_rad_s2 = 0.0;
  double cache_rho = 0.0;
  std::vector<double> acceleration_sequence_rad_s2;
  std::vector<double> projected_acceleration_sequence_rad_s2;
  std::vector<double> predicted_yaw_sequence_rad;
  std::vector<double> predicted_velocity_sequence_rad_s;
  std::vector<double> solution_yaw_sequence_rad;
  std::vector<double> solution_velocity_sequence_rad_s;
  std::vector<double> solution_acceleration_sequence_rad_s2;
  std::vector<double> cache_Kinf_row_major;
  std::vector<double> cache_Pinf_row_major;
  std::vector<double> cache_Quu_inv_row_major;
  std::vector<double> cache_AmBKt_row_major;
  std::vector<double> cache_APf;
  std::vector<double> cache_BPf;
  std::vector<double> cache_C1_row_major;
  std::vector<double> cache_C2_row_major;
  std::vector<double> cache_dKinf_drho_row_major;
  std::vector<double> cache_dPinf_drho_row_major;
  std::vector<double> cache_dC1_drho_row_major;
  std::vector<double> cache_dC2_drho_row_major;
  std::vector<double> first_step_Kinf_row_major;
  std::vector<double> first_step_Quu_inv_row_major;
  std::vector<double> first_step_AmBKt_row_major;
  std::vector<double> first_step_APf;
  std::vector<double> first_step_BPf;
  std::vector<TxAdmmIterationRecord> iteration_trace;
};

// 仅离线记录一次 TX MPC 求解前状态，供缓存实现的同条件 A/B 复现。
struct TxCacheAbRecord
{
  int frame = -1;
  int tx_phase = 0;
  int target_armor_id = -1;
  int aimer_armor_id = -1;
  double actual_dt_s = 0.0;
  std::array<double, 2> x0{};
  std::vector<double> x_ref_row_major;
  std::vector<double> u_ref_row_major;
  std::vector<double> first_A_row_major;
  std::vector<double> first_B_row_major;
  std::vector<double> future_A_row_major;
  std::vector<double> future_B_row_major;
  std::vector<double> fdyn;
  std::vector<double> first_step_Adyn_row_major;
  std::vector<double> first_step_Bdyn_row_major;
  std::vector<double> initial_first_step_Kinf_row_major;
  std::vector<double> initial_first_step_Quu_inv_row_major;
  std::vector<double> initial_first_step_AmBKt_row_major;
  std::vector<double> initial_first_step_APf;
  std::vector<double> initial_first_step_BPf;
  std::vector<double> raw_Q_diagonal;
  std::vector<double> raw_R_diagonal;
  std::vector<double> workspace_Q_diagonal;
  std::vector<double> workspace_R_diagonal;
  std::vector<double> x_min_row_major;
  std::vector<double> x_max_row_major;
  std::vector<double> u_min_row_major;
  std::vector<double> u_max_row_major;
  std::vector<double> state_cone_coefficients;
  std::vector<double> input_cone_coefficients;
  std::vector<int> state_cone_offsets;
  std::vector<int> input_cone_offsets;
  std::vector<int> state_cone_dimensions;
  std::vector<int> input_cone_dimensions;
  std::vector<double> linear_state_A_row_major;
  std::vector<double> linear_state_b;
  std::vector<double> linear_input_A_row_major;
  std::vector<double> linear_input_b;
  std::vector<std::string> warm_state_field_names;
  std::vector<int> warm_state_field_sizes;
  std::vector<double> warm_state_values;
  double rho = 0.0;
  int legacy_cache_rebuild_status = -1;
  double abs_pri_tol = 0.0;
  double abs_dua_tol = 0.0;
  int max_iter = 0;
  int check_termination = 0;
  int work_iter = 0;
  int work_status = 0;
  int nx = 0;
  int nu = 0;
  int horizon_points = 0;
  int num_state_cones = 0;
  int num_input_cones = 0;
  int num_state_linear = 0;
  int num_input_linear = 0;
  int first_step_model_enabled = 0;
  double initial_primal_residual_state = 0.0;
  double initial_primal_residual_input = 0.0;
  double initial_dual_residual_state = 0.0;
  double initial_dual_residual_input = 0.0;
  int solution_iter = 0;
  int solution_solved = 0;
  int adaptive_rho = 0;
  int adaptive_rho_enable_clipping = 0;
  double adaptive_rho_min = 0.0;
  double adaptive_rho_max = 0.0;
  int en_state_bound = 0;
  int en_input_bound = 0;
  int en_state_soc = 0;
  int en_input_soc = 0;
  int en_state_linear = 0;
  int en_input_linear = 0;
  TxCacheAbBranchRecord legacy_cache;
  TxCacheAbBranchRecord fixed_cache;
};

// 离线 settling 对照的固定板弹道参考；sample 是 TX 取样时刻，hit 是预测命中时刻。
struct TxSettlingReference
{
    int armor_id = -1;
    double yaw_rad = 0.0;
    std::int64_t sample_steady_ns = 0;
    std::int64_t hit_steady_ns = 0;
    bool fly_time_converged = false;
    int iterations = 0;
    double yaw_velocity_rad_s = 0.0;
    bool yaw_velocity_valid = false;
};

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
  // 参考生成路径显式标记 yaw 位置和速度是否来自有效目标轨迹。
  bool command_target_yaw_reference_valid = false;
  float command_target_pitch_vel = 0.0F;
  float command_target_pitch_acc = 0.0F;
  // 统一选择 MPC 或回退角后，供 TX 发送的最终 yaw 及其真实时间差分导数。
  float tx_raw_yaw = 0.0F;
  float tx_yaw = 0.0F;
  float tx_yaw_vel_rad_s = 0.0F;
  float tx_yaw_acc_rad_s2 = 0.0F;
  // 开环 Yaw->Pitch 抗耦合前馈补偿量（右手系 rad，正值=压低枪口），已叠加至最终 plan.pitch。
  float tx_yaw_to_pitch_ff_rad = 0.0F;
  // 换板前停火瞬间是否已将下发 Pitch 提前切向新板目标高度。
  bool tx_pitch_preview_active = false;
  bool tx_yaw_valid = false;
  TxExecutionPath tx_execution_path = TxExecutionPath::invalid;
  bool tx_yaw_spike_suppressed = false;
  // 跟板异常门的输入残差；用于定位 settling 退出后的首帧拒绝。
  bool tx_tracking_anomaly_gate_triggered = false;
  double tx_tracking_reference_residual_rad = 0.0;
  // 旧配置的预览提前量，单位 rad；统一时间轴模式不使用。
  float tx_preview_advance_yaw = 0.0F;
  // 跨板 TX 诊断：偏差相对当前选中板的原始发送角，单位 rad。
  bool tx_armor_switch = false;
  bool tx_switch_preview_active = false;
  bool tx_cross_board_follow = false;
  double tx_to_raw_error_rad = 0.0;
  bool tx_settling_after_switch = false;
  bool tx_settling_exited = false;
  bool tx_settling_ballistic_reference_valid = false;
  bool tx_settling_ballistic_reference_used = false;
  // 仅记录同板弹道参考与 TX 的相对速度；速度门只在离线 C 组启用。
  bool tx_settling_relative_velocity_valid = false;
  double tx_settling_relative_velocity_rad_s = 0.0;
  bool tx_settling_velocity_gate_active = false;
  bool tx_settling_velocity_gate_pass = false;
  double tx_step_yaw_rad = 0.0;
  // 统一时间轴诊断：0 跟板、1 跨板、2 接回当前板；剩余时间单位 ms。
  int tx_timeline_phase = 0;
  double tx_timeline_remaining_ms = 0.0;
  bool tx_mpc_action_finite = false;
  // 显式记录本帧 TX MPC 是否收敛，供真实执行路径开火门使用。
  bool tx_mpc_solver_converged = false;
  bool tx_mpc_valid = false;
  int tx_mpc_solver_status = -1;
  int tx_mpc_iterations = 0;
  double tx_mpc_acceleration_rad_s2 = 0.0;
  // MPC 原始请求与限幅标记只供回放诊断；最终应用加速度仍记录在上面的字段。
  double tx_mpc_requested_acceleration_rad_s2 = 0.0;
  bool tx_mpc_acceleration_limited = false;
  double tx_mpc_primal_residual_max = 0.0;
  double tx_mpc_dual_residual_max = 0.0;
  // TX MPC 上一发送时刻的参考，供离线检查跨帧与跨阶段跳变。
  bool tx_reference_valid = false;
  double tx_reference_yaw_rad = 0.0;
  double tx_reference_yaw_unwrapped_rad = 0.0;
  double tx_reference_yaw_vel_rad_s = 0.0;
  std::int64_t tx_reference_steady_ns = 0;
    // TX MPC 单步状态诊断；x0 位于上次发送时刻，x1 位于本次发送时刻。
    bool tx_mpc_diagnostic_valid = false;
    double tx_mpc_actual_dt_s = 0.0;
    double tx_mpc_x0_yaw_rad = 0.0;
    double tx_mpc_x0_velocity_rad_s = 0.0;
    double tx_mpc_x1_yaw_rad = 0.0;
    double tx_mpc_x1_velocity_rad_s = 0.0;
    // 仅离线回放：在 Phase 0→1 确认帧注入 legacy 的 TX 初态。
    bool tx_replay_common_x0_requested = false;
    bool tx_replay_common_x0_applied = false;
    double tx_replay_common_x0_yaw_rad = 0.0;
    double tx_replay_common_x0_velocity_rad_s = 0.0;
    // TinyMPC 每次求解的 19 个原始加速度控制量，单位 rad/s²。
    std::vector<double> tx_mpc_acceleration_sequence_rad_s2;
    // 离线回放可导出优化器预测状态；角度 rad，速度 rad/s。
    std::vector<double> tx_mpc_predicted_yaw_sequence_rad;
    std::vector<double> tx_mpc_predicted_velocity_sequence_rad_s;
    // 离线回放导出 MPC 每列参考及其时间轴；from/to 标记插值跨过的板号边界。
    std::vector<double> tx_mpc_reference_time_offset_s;
    std::vector<double> tx_mpc_reference_yaw_sequence_rad;
    std::vector<double> tx_mpc_reference_velocity_sequence_rad_s;
    std::vector<int> tx_mpc_reference_armor_id_from;
    std::vector<int> tx_mpc_reference_armor_id_to;
    // 位置参考差分速度只用于诊断；不会作为控制参考输入 TinyMPC。
    std::vector<double> tx_mpc_position_velocity_raw_rad_s;
  std::vector<double> tx_mpc_u_ref_unmasked_rad_s2;
  std::vector<double> tx_mpc_u_ref_applied_rad_s2;
  std::vector<int> tx_mpc_u_ref_cross_id_mask;
  // 仅离线工具对 frame 6243 置位；四组求解完成后导出完整对照数据。
  bool tx_admm_four_way_requested = false;
  std::optional<TxAdmmFourWayRecord> tx_admm_four_way;
  // 离线回放只对指定帧运行同快照旧/修复缓存对照，不改变随后正式求解状态。
  bool tx_cache_ab_requested = false;
  int tx_cache_ab_frame = -1;
  int tx_cache_ab_target_armor_id = -1;
  int tx_cache_ab_aimer_armor_id = -1;
  std::optional<TxCacheAbRecord> tx_cache_ab;
  bool tx_blend_active = false;
  double tx_blend_duration_ms = 0.0;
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
  double yaw_solver_elapsed_us = 0.0;
  std::optional<MainYawMpcIterationComparison> main_yaw_iteration_comparison;
  std::optional<MainYawMpcBoundComparison> main_yaw_bound_comparison;
  std::optional<MainYawMpcRhoSweepRecord> main_yaw_rho_sweep;
  std::optional<MainYawMpcInputConstraintTrace> main_yaw_input_constraint_trace;
  double pitch_primal_residual_max = 0.0;
  double pitch_dual_residual_max = 0.0;
  std::vector<MainMpcAdmmIterationRecord> yaw_admm_iteration_trace;
  std::vector<MainMpcAdmmIterationRecord> pitch_admm_iteration_trace;
  // 原版路径允许有限的未收敛解参与云台控制；solver_converged 单独记录收敛状态。
  // 开火仍要求求解收敛。
  bool diagnostic_valid = false;
  bool solver_converged = false;
  // 记录主 Yaw 求解器是否实际分配，以及本帧是否跳过求解。
  bool main_yaw_solver_present = false;
  bool main_yaw_solver_skipped = false;
  // 仅 DUAL_YAW_AB 离线回放置位；生产两求解器模式使用上方通用标志。
  bool main_yaw_solver_skipped_for_replay = false;
  // 中心参考角对应的 Planner 选板，以及整条预测轨迹逐 10 ms 的选板记录。
  int planner_target_armor_id = -1;
  bool planner_switch_accel_limit_bypassed = false;
  std::array<int, HORIZON> planner_target_armor_id_sequence{};
  // 当前参考角减云台反馈角，单位 rad；仅 feedback_alignment_valid 为 true 时有效。
  double feedback_yaw_error_rad = 0.0;
  double feedback_pitch_error_rad = 0.0;
  // 反馈对准误差有效标记；同济 Planner 入口不读取云台反馈，因此保持 false。
  bool feedback_alignment_valid = false;
  // 按目标水平距离与装甲板尺寸计算的半宽/半高张角（rad），用于按距离自适应收放开火门控。
  double fire_feedback_armor_half_width_rad = 0.0;
  double fire_feedback_armor_half_height_rad = 0.0;
  double fire_feedback_yaw_tolerance_rad = 0.0;
  double fire_feedback_pitch_tolerance_rad = 0.0;
  // 两轴反馈误差合成值，单位 rad；仅反馈对准有效时才有意义。
  double fire_alignment_error_rad = 0.0;
  // 规划轨迹与最终 TX/Pitch 命令参考的角度误差，单位 rad。
  double fire_reference_error_rad = 0.0;
  // 当前真实发送路径的 Pitch、TX 执行路径、参考偏差、反馈对准和换板前提前停火门状态。
  bool fire_pitch_output_valid = false;
  bool fire_tx_execution_valid = false;
  bool fire_tx_reference_clear = false;
  bool fire_feedback_aligned = true;
  bool fire_pre_switch_clear = true;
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
  // 与 yaw_rad 同列的未来 Pitch 角度与角速度（右手系 rad / rad/s），供高低板换板提前起跑。
  std::array<double, HORIZON> pitch_rad{};
  std::array<double, HORIZON> pitch_vel_rad_s{};
  // 与 yaw_rad 同列的装甲 ID，供离线拟合确认单侧差分没有跨板。
  std::array<int, HORIZON> armor_id{};
};

// 预览窗口默认从 YAML 读取；离线回放可显式覆盖。
struct TxReplayOptions
{
    int preview_window_steps = 0;  // 0 表示读取 YAML；单位为 10 ms/步。
    double blend_duration_ms = 0.0;
    double yaw_velocity_weight = -1.0;  // -1 表示沿用 YAML 的 Q_yaw[1]。
    // 仅用于离线对照 B 矩阵位置项；默认保留现有模型。
    bool corrected_tx_position_model = false;
    // 仅离线对照启用：首步按真实 dt，后续预测步仍使用固定 10 ms。
    bool actual_dt_first_step_model = false;
    bool collect_tx_mpc_trajectory = false;
    // 离线反事实：跨 ID 区间将对应的 u_ref 置零，其余 MPC 参考保持原样。
    bool suppress_cross_id_u_ref = false;
    // 仅离线对照真实换板后的 settling 退出；生产默认仍比较 Planner 当前参考。
    bool ballistic_settling_exit_for_replay = false;
    // 0 关闭速度门；正值仅供离线 C 组使用，单位 rad/s。
    double ballistic_settling_velocity_threshold_rad_s_for_replay = 0.0;
};

class Planner
{
public:
  Eigen::Vector4d debug_xyza;
  // 默认维持兼容布局；两求解器模式只接受带 TX 预览的目标参考入口。
  Planner(
    const std::string & config_path, TxReplayOptions replay_options = {},
    PlannerMode mode = PlannerMode::three_solver);
  bool has_main_yaw_solver() const noexcept { return yaw_solver_ != nullptr; }
  bool has_tx_yaw_solver() const noexcept { return tx_yaw_solver_ != nullptr; }
  bool has_pitch_solver() const noexcept { return pitch_solver_ != nullptr; }
  PlannerMode mode() const noexcept { return planner_mode_; }
  // 设置 TX 到云台响应的有效滞后估计，范围 [0, 100] ms。
  void set_gimbal_response_delay_ms(double delay_ms);
  // 仅离线回放启用；记录主 yaw/pitch MPC 的 ADMM 收敛过程。
  void set_main_mpc_iteration_trace_enabled(bool enabled);
  // 仅离线回放启用；导出主 Yaw MPC 每个预测步的输入约束活跃数据。
  void set_main_yaw_constraint_trace_enabled(bool enabled);
  // 离线回放只覆写主 Yaw MPC 上限；Pitch 与 TX MPC 保持 YAML 设置。
  void set_main_yaw_max_iterations_for_replay(int max_iterations);
  // 仅离线 DUAL_YAW_AB 回放启用；保留目标参考和 Pitch 求解，跳过主 Yaw 求解。
  void set_main_yaw_solver_skipped_for_replay(bool enabled);
  // 仅下一次 plan() 使用同快照双求解；0 关闭，其余数值为扩展分支上限。
  void set_main_yaw_iteration_comparison_limit(int max_iterations);
  // 仅下一次 plan() 从同一完整热启动快照比较另一组对称输入加速度边界。
  void set_main_yaw_bound_comparison_for_replay(double alternate_limit_rad_s2);
  // 仅离线回放启用；每帧候选从共同快照求解，并跨帧保留 stateful_rho 的完整状态。
  void set_main_yaw_rho_sweep_for_replay(
    std::vector<double> rho_candidates, double stateful_rho = 1.0);
  // 仅在实际准备发送时调用；切板阶段通过统一时标的 Planner Preview 运行 TX MPC。
  // preview_origin 是 plan() 起始时刻；弹丸飞行时间已计入目标角，不叠加到 TX 时标。
  void prepare_tx_yaw(
    Plan & plan, std::uint64_t target_generation, int armor_id,
    std::chrono::steady_clock::time_point now,
    const SwitchPreview * switch_preview = nullptr,
    std::chrono::steady_clock::time_point preview_origin = {},
    const PlannerState * initial_state = nullptr,
    bool use_target_reference = false,
    const TxSettlingReference * settling_reference = nullptr);
  // 用当前板参考和实际反馈建立连续发送角；开火门按最终发送角重新计算。
  void prepare_control_yaw(
    Plan & plan, std::uint64_t target_generation, int armor_id,
    const PlannerState & feedback,
    std::chrono::steady_clock::time_point now,
    const SwitchPreview * switch_preview,
    std::chrono::steady_clock::time_point preview_origin,
    const TxSettlingReference * settling_reference = nullptr);
  void reset_tx_yaw();

  Plan plan(Target target, double bullet_speed);
  Plan plan(std::optional<Target> target, double bullet_speed);
  // 扩展入口的 yaw 以反馈为初态，pitch 以目标轨迹为初态；反馈 pitch 仍用于开火对准。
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
    bool settling_from_armor_switch = false;
    bool settling_raw_valid = false;
    double settling_raw_yaw = 0.0;       // 上一帧同板 raw_yaw（wrapped rad）。
    double settling_raw_velocity = 0.0;  // settling 期间同板实测速率平滑估计（rad/s）。
    int preview_candidate_id = -1;
    int preview_candidate_count = 0;
    // 整段连续 MPC：全时域确认未来换板并单调锚定换板绝对时刻，消除离散步长回跳突刺。
    int confirmed_switch_id = -1;
    bool confirmed_switch_time_valid = false;
    std::chrono::steady_clock::time_point confirmed_switch_time{};
    // 确认后冻结端点，避免每帧更新预览使过渡参考重新起跳。
    bool blend_valid = false;
    std::chrono::steady_clock::time_point blend_start_time{};
    std::chrono::steady_clock::time_point blend_end_time{};
    double blend_start_yaw = 0.0;
    double blend_start_velocity = 0.0;
    double blend_end_yaw = 0.0;
    double blend_end_velocity = 0.0;
  };

  TxYawLine tx_yaw_line_;
  TxReplayOptions tx_replay_options_{};
  PlannerMode planner_mode_ = PlannerMode::three_solver;
  bool main_mpc_iteration_trace_enabled_ = false;
  bool main_yaw_solver_skipped_for_replay_ = false;
  bool main_yaw_constraint_trace_enabled_ = false;
  int main_yaw_iteration_comparison_limit_ = 0;
  double main_yaw_bound_comparison_limit_rad_s2_ = 0.0;
  std::vector<double> main_yaw_rho_sweep_for_replay_;
  double main_yaw_rho_stateful_for_replay_ = 1.0;
  bool main_yaw_rho_stateful_initialized_ = false;
  double yaw_offset_;
  double pitch_offset_;
  // 枪管轴线相对云台坐标原点的竖直偏置（m，向上为正；枪管低于原点填负值），与 Aimer 保持一致。
  double barrel_z_offset_m_ = 0.0;
  double fire_thresh_;
  // 一键开关：是否启用 Aimer 目标角与云台反馈角对准门控（true=启用；false=跳过反馈对准，保留连续 MPC 与 ph=1 续射）。
  bool fire_feedback_alignment_enabled_ = true;
  // 当帧无提前量目标（Aimer）与云台反馈的对准开火门限（rad；0 表示关闭）。
  double fire_feedback_yaw_tolerance_rad_ = 0.0;
  double fire_feedback_pitch_tolerance_rad_ = 0.0;
  // 按装甲板半宽/半高比例自动计算门限（0 表示关闭；同时设固定角度时取更严者）。
  double fire_feedback_armor_width_ratio_ = 0.0;
  // 反馈对准速度前推时长（ms；0 表示仅检查当帧静态角误差），拦住换板超调高速掠过中心时的第 1 发飞弹。
  double fire_feedback_lead_ms_ = 0.0;
  // 拨弹盘停转提前量（ms）：在进入换板过渡窗口前再额外提前关火，0 表示关闭。
  double fire_stop_lead_ms_ = 0.0;
  // 允许在换板预览前半段（tx_phase==1、目标仍为旧板且真实反馈对准）继续开火，
  // 回收云台响应滞后导致的旧板黄金射击时间；关闭时一进 tx_phase==1 即停火。
  bool fire_allow_preview_switch_ = false;
  double tx_follow_rate_rad_s_ = 0.0;  // 普通跟踪阶段旧异常恢复逻辑的速率参数；切板 MPC 不使用。
  double tx_mpc_rho_ = 1.0;  // TX MPC 的 ADMM 惩罚参数，须与全局 Planner solver 分开调试。
  bool switch_preview_tx_enabled_ = false;  // 显式启用基于 Planner 预览的 TX MPC。
  // 整段连续 TX MPC：全程使用统一 TX MPC 滚动跟踪预览轨迹，消除分段状态机切入时机抖动与换板突刺。
  bool tx_continuous_mpc_enabled_ = false;
  // 换板 Pitch 提前起跑窗口（ms；0 表示关闭）：停火后距换板 <= 该时长（或已进入 ph=1）时提前切向新板 Pitch。
  double tx_pitch_switch_preview_ms_ = 0.0;
  // 开环 Yaw->Pitch 抗耦合前馈：利用 (tx_yaw - rx_yaw)(t - delay) 提前反向抵消高速跟板时的 Pitch 耦合甩动。
  double tx_yaw_to_pitch_ff_gain_ = 0.0;
  double tx_yaw_to_pitch_ff_delay_ms_ = 15.0;
  double tx_yaw_to_pitch_ff_max_rad_ = 0.6 * 3.14159265358979323846 / 180.0;
  struct YawToPitchFfSample
  {
    std::chrono::steady_clock::time_point time{};
    double yaw_err_rad = 0.0;
  };
  std::deque<YawToPitchFfSample> tx_yaw_to_pitch_ff_history_;
  std::uint64_t tx_yaw_to_pitch_ff_generation_ = 0;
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

  TinySolver * yaw_solver_ = nullptr;
  TinySolver * pitch_solver_ = nullptr;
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
