#include <algorithm>
#include <array>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <fstream>
#include <iostream>
#include <memory>
#include <limits>
#include <optional>
#include <sstream>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

#include <Eigen/Geometry>
#include <nlohmann/json.hpp>

#include "tasks/auto_aim/aimer.hpp"
#include "tasks/auto_aim/planner/planner.hpp"
#include "tools/trajectory.hpp"
#include "tools/yaml.hpp"
#include "tools/gimbal_plant.hpp"

namespace
{
using Json = nlohmann::json;
constexpr double kRadToDeg = 180.0 / 3.14159265358979323846;
constexpr double kDegToRad = 1.0 / kRadToDeg;

bool finite_near(double lhs, double rhs, double tolerance)
{
  return std::isfinite(lhs) && std::isfinite(rhs) &&
         std::abs(lhs - rhs) <= tolerance;
}

bool wrapped_angle_near(double lhs, double rhs, double tolerance)
{
  return std::isfinite(lhs) && std::isfinite(rhs) &&
         std::abs(std::remainder(lhs - rhs, 2.0 * std::acos(-1.0))) <= tolerance;
}

Json numeric_summary(std::vector<double> values)
{
  if (values.empty()) {
    return {{"count", 0}, {"p50", nullptr}, {"p95", nullptr}, {"max", nullptr}};
  }
  std::sort(values.begin(), values.end());
  const auto quantile = [&values](double fraction) {
    const auto index = static_cast<std::size_t>(
        std::ceil(fraction * static_cast<double>(values.size())));
    return values[std::max<std::size_t>(1, index) - 1];
  };
  return {{"count", values.size()}, {"p50", quantile(0.50)},
          {"p95", quantile(0.95)}, {"max", values.back()}};
}

std::optional<bool> json_flag(const Json & object, const std::string & key)
{
  if (!object.contains(key) || object.at(key).is_null()) return std::nullopt;
  const auto & value = object.at(key);
  if (value.is_boolean()) return value.get<bool>();
  if (value.is_number()) return value.get<double>() != 0.0;
  return std::nullopt;
}

Json json_optional_flag(const std::optional<bool> & value)
{
  return value ? Json(*value ? 1 : 0) : Json(nullptr);
}

const char * tx_execution_path_name(auto_aim::TxExecutionPath path)
{
  using auto_aim::TxExecutionPath;
  switch (path) {
    case TxExecutionPath::initialized_from_feedback:
      return "initialized_from_feedback";
    case TxExecutionPath::initialized_from_previous_tx:
      return "initialized_from_previous_tx";
    case TxExecutionPath::initialized_from_target:
      return "initialized_from_target";
    case TxExecutionPath::direct_tracking:
      return "direct_tracking";
    case TxExecutionPath::mpc_converged:
      return "mpc_converged";
    case TxExecutionPath::mpc_unconverged_finite:
      return "mpc_unconverged_finite";
    case TxExecutionPath::mpc_nonfinite_fallback:
      return "mpc_nonfinite_fallback";
    case TxExecutionPath::invalid:
    default:
      return "invalid";
  }
}

const char * gate_outcome_name(bool a, bool b)
{
  if (a && b) return "both_allow";
  if (a) return "a_only";
  if (b) return "b_only";
  return "both_deny";
}

struct FireGateShadowResult
{
  bool common_before_feedback_angle = false;
  bool a_pre_feedback = false;
  bool b_pre_feedback = false;
  bool a_full = false;
  bool b_full = false;
  bool feedback_angle_pass = false;
  bool external_gates_complete = false;
  bool external_gates_pass = false;
  bool send_gate_complete = false;
  bool command_a = false;
  bool command_b = false;
  bool send_a = false;
  bool send_b = false;
  bool pre_feedback_b_only_due_to_yaw = false;
  std::optional<bool> enable_tx;
  std::optional<bool> enable_fire;
  std::optional<bool> gimbal_sweep_enabled;
  std::optional<bool> shooter_fire;
  std::optional<bool> distance_ok;
  std::optional<bool> frame_fresh;
  std::optional<bool> source_cmd_fire;
};

FireGateShadowResult evaluate_fire_gate_shadow(
    const auto_aim::Plan & plan, const Json & row,
    const std::optional<bool> & header_enable_tx,
    const std::optional<bool> & header_enable_fire,
    const std::optional<bool> & header_gimbal_sweep_enabled,
    double fire_threshold_rad, double feedback_threshold_rad)
{
  FireGateShadowResult result;
  result.enable_tx = json_flag(row, "gimbal_command_enabled");
  if (!result.enable_tx) result.enable_tx = header_enable_tx;
  result.enable_fire = json_flag(row, "enable_fire");
  if (!result.enable_fire) result.enable_fire = header_enable_fire;
  result.gimbal_sweep_enabled = header_gimbal_sweep_enabled;
  if (!result.gimbal_sweep_enabled) {
    result.gimbal_sweep_enabled = json_flag(row, "gimbal_sweep_active");
  }
  result.shooter_fire = json_flag(row, "shooter_fire");
  result.distance_ok = json_flag(row, "distance_ok");
  result.frame_fresh = json_flag(row, "frame_fresh");
  result.source_cmd_fire = json_flag(row, "cmd_fire");

  const bool selected_armor = row.contains("aim_armor_id") &&
      row.at("aim_armor_id").is_number_integer() &&
      row.at("aim_armor_id").get<int>() >= 0;
  result.common_before_feedback_angle =
      plan.control && plan.tx_yaw_valid && plan.feedback_alignment_valid &&
      plan.planner_target_armor_id == row.value("aim_armor_id", -1) &&
      plan.tx_timeline_phase == 0 && !plan.tx_yaw_spike_suppressed &&
      std::isfinite(plan.fire_reference_error_rad) &&
      plan.fire_reference_error_rad < fire_threshold_rad;
  result.a_pre_feedback =
      result.common_before_feedback_angle && plan.solver_converged;
  result.b_pre_feedback =
      result.common_before_feedback_angle && plan.pitch_solver_status == 0;
  result.feedback_angle_pass = plan.feedback_alignment_valid &&
      std::isfinite(plan.fire_alignment_error_rad) &&
      plan.fire_alignment_error_rad < feedback_threshold_rad;
  // A 是实际 Planner 开火门；B 只替换主 Yaw 联合收敛条件为 Pitch 收敛。
  result.a_full = plan.fire;
  result.b_full = result.common_before_feedback_angle &&
      result.feedback_angle_pass && plan.pitch_solver_status == 0;
  result.external_gates_complete =
      result.enable_fire.has_value() && result.gimbal_sweep_enabled.has_value() &&
      result.shooter_fire.has_value() &&
      result.distance_ok.has_value() && result.frame_fresh.has_value() &&
      row.contains("aim_armor_id");
  result.send_gate_complete = result.external_gates_complete &&
      result.enable_tx.has_value();
  result.external_gates_pass = result.external_gates_complete &&
      *result.enable_fire && !*result.gimbal_sweep_enabled && selected_armor &&
      *result.shooter_fire && *result.distance_ok && *result.frame_fresh;
  result.command_a = result.external_gates_pass && plan.control && result.a_full;
  result.command_b = result.external_gates_pass && plan.control && result.b_full;
  result.send_a = result.enable_tx.value_or(false) && result.command_a;
  result.send_b = result.enable_tx.value_or(false) && result.command_b;
  result.pre_feedback_b_only_due_to_yaw =
      result.b_pre_feedback && !result.a_pre_feedback &&
      plan.yaw_solver_status != 0;
  return result;
}

Json fire_gate_shadow_json(const FireGateShadowResult & shadow)
{
  return {
      {"common_before_feedback_angle", shadow.common_before_feedback_angle ? 1 : 0},
      {"a_full_planner_gate", shadow.a_full ? 1 : 0},
      {"b_full_planner_gate", shadow.b_full ? 1 : 0},
      {"full_planner_outcome", gate_outcome_name(shadow.a_full, shadow.b_full)},
      {"a_pre_feedback_gate", shadow.a_pre_feedback ? 1 : 0},
      {"b_pre_feedback_gate", shadow.b_pre_feedback ? 1 : 0},
      {"pre_feedback_outcome",
          gate_outcome_name(shadow.a_pre_feedback, shadow.b_pre_feedback)},
      {"feedback_angle_pass", shadow.feedback_angle_pass ? 1 : 0},
      {"external_command_gates_complete", shadow.external_gates_complete ? 1 : 0},
      {"external_command_gates_pass", shadow.external_gates_pass ? 1 : 0},
      {"tx_send_gate_complete", shadow.send_gate_complete ? 1 : 0},
      {"command_fire_candidate_a", shadow.command_a ? 1 : 0},
      {"command_fire_candidate_b", shadow.command_b ? 1 : 0},
      {"command_candidate_outcome", gate_outcome_name(shadow.command_a, shadow.command_b)},
      {"tx_send_fire_candidate_a", shadow.send_a ? 1 : 0},
      {"tx_send_fire_candidate_b", shadow.send_b ? 1 : 0},
      {"tx_send_candidate_outcome", gate_outcome_name(shadow.send_a, shadow.send_b)},
      {"pre_feedback_b_only_due_to_yaw", shadow.pre_feedback_b_only_due_to_yaw ? 1 : 0},
      {"source_enable_tx", json_optional_flag(shadow.enable_tx)},
      {"source_enable_fire", json_optional_flag(shadow.enable_fire)},
      {"source_gimbal_sweep_enabled", json_optional_flag(shadow.gimbal_sweep_enabled)},
      {"source_shooter_fire", json_optional_flag(shadow.shooter_fire)},
      {"source_distance_ok", json_optional_flag(shadow.distance_ok)},
      {"source_frame_fresh", json_optional_flag(shadow.frame_fresh)},
      {"source_cmd_fire", json_optional_flag(shadow.source_cmd_fire)}};
}

struct SingleYawGateShadowResult
{
  FireGateShadowResult current;
  bool pitch_output_valid = false;
  bool target_reference_finite = false;
  bool tx_output_finite = false;
  bool tx_execution_path_valid = false;
  bool tracking_phase_valid = false;
  bool selected_armor_matches = false;
  bool spike_clear = false;
  bool tx_reference_clear = false;
  bool reference_angle_pass = false;
  bool feedback_valid = false;
  bool feedback_angle_pass = false;
  bool candidate_pre_feedback = false;
  bool candidate_full = false;
  bool candidate_command = false;
  bool candidate_send = false;
  bool candidate_pre_feedback_control_false = false;
  bool candidate_full_control_false = false;
  bool plan_fire_checkable = false;
  std::optional<bool> plan_fire_reconstructed;
  std::optional<bool> plan_fire_matches;
};

SingleYawGateShadowResult evaluate_single_yaw_gate_shadow(
    const auto_aim::Plan & plan, const Json & row,
    const std::optional<bool> & header_enable_tx,
    const std::optional<bool> & header_enable_fire,
    const std::optional<bool> & header_gimbal_sweep_enabled,
    double fire_threshold_rad, double feedback_threshold_rad)
{
  SingleYawGateShadowResult result;
  result.current = evaluate_fire_gate_shadow(
      plan, row, header_enable_tx, header_enable_fire,
      header_gimbal_sweep_enabled, fire_threshold_rad,
      feedback_threshold_rad);

  const bool armor_id_valid = row.contains("aim_armor_id") &&
      row.at("aim_armor_id").is_number_integer() &&
      row.at("aim_armor_id").get<int>() >= 0;
  const int armor_id = armor_id_valid
      ? row.at("aim_armor_id").get<int>() : -1;
  result.pitch_output_valid = plan.pitch_solver_status == 0 &&
      std::isfinite(plan.pitch) && std::isfinite(plan.pitch_vel) &&
      std::isfinite(plan.pitch_acc);
  result.target_reference_finite =
      plan.command_target_yaw_reference_valid &&
      std::isfinite(plan.command_target_yaw) &&
      std::isfinite(plan.command_target_pitch) &&
      std::isfinite(plan.command_target_yaw_vel) &&
      std::isfinite(plan.command_target_pitch_vel) &&
      std::isfinite(plan.command_target_pitch_acc);
  result.tx_output_finite = plan.tx_yaw_valid &&
      std::isfinite(plan.tx_yaw) && std::isfinite(plan.tx_yaw_vel_rad_s) &&
      std::isfinite(plan.tx_yaw_acc_rad_s2);
  switch (plan.tx_execution_path) {
    case auto_aim::TxExecutionPath::direct_tracking:
      result.tx_execution_path_valid = true;
      break;
    case auto_aim::TxExecutionPath::mpc_converged:
      result.tx_execution_path_valid = plan.tx_mpc_valid &&
          plan.tx_mpc_action_finite && plan.tx_mpc_solver_converged &&
          plan.tx_mpc_solver_status == 0;
      break;
    default:
      // 初始化、有限未收敛控制及非有限回退不作为单 Yaw 候选有效路径。
      result.tx_execution_path_valid = false;
      break;
  }
  result.tracking_phase_valid = plan.tx_timeline_phase == 0;
  result.selected_armor_matches = armor_id_valid &&
      plan.planner_target_armor_id == armor_id;
  result.spike_clear = !plan.tx_yaw_spike_suppressed;
  result.tx_reference_clear = result.spike_clear &&
      std::isfinite(plan.tx_preview_advance_yaw) &&
      std::abs(plan.tx_preview_advance_yaw) <= 1e-6 &&
      std::isfinite(plan.tx_to_raw_error_rad) &&
      plan.tx_to_raw_error_rad < fire_threshold_rad;
  result.reference_angle_pass =
      std::isfinite(plan.fire_reference_error_rad) &&
      plan.fire_reference_error_rad < fire_threshold_rad;
  result.feedback_valid = plan.feedback_alignment_valid;
  result.feedback_angle_pass = result.feedback_valid &&
      std::isfinite(plan.fire_alignment_error_rad) &&
      plan.fire_alignment_error_rad < feedback_threshold_rad;

  // 候选门仅去掉主 Yaw 收敛和旧 control 总标志，逐项验证最终 TX 执行路径。
  result.candidate_pre_feedback = result.pitch_output_valid &&
      result.target_reference_finite && result.tx_output_finite &&
      result.tx_execution_path_valid && result.tracking_phase_valid &&
      result.selected_armor_matches && result.tx_reference_clear &&
      result.reference_angle_pass && result.feedback_valid;
  result.candidate_full =
      result.candidate_pre_feedback && result.feedback_angle_pass;
  result.candidate_command = result.current.external_gates_pass &&
      result.candidate_full;
  result.candidate_send = result.current.enable_tx.value_or(false) &&
      result.candidate_command;
  result.candidate_pre_feedback_control_false =
      result.candidate_pre_feedback && !plan.control;
  result.candidate_full_control_false = result.candidate_full && !plan.control;

  // prepare_control_yaw() 的实际开火表达式在此逐项重建，防止影子 A 门与生产门漂移。
  result.plan_fire_checkable = armor_id_valid &&
      (!plan.control || plan.diagnostic_valid);
  if (result.plan_fire_checkable) {
    result.plan_fire_reconstructed = plan.control &&
        result.pitch_output_valid && result.target_reference_finite &&
        result.tx_output_finite && result.tx_execution_path_valid &&
        result.tx_reference_clear && plan.feedback_alignment_valid &&
        plan.planner_target_armor_id == armor_id &&
        plan.tx_timeline_phase == 0 &&
        std::isfinite(plan.fire_reference_error_rad) &&
        std::isfinite(plan.fire_alignment_error_rad) &&
        plan.fire_reference_error_rad < fire_threshold_rad &&
        plan.fire_alignment_error_rad < feedback_threshold_rad;
    result.plan_fire_matches =
        *result.plan_fire_reconstructed == plan.fire;
  }
  return result;
}

Json single_yaw_gate_shadow_json(
    const SingleYawGateShadowResult & shadow,
    const auto_aim::Plan & plan)
{
  return {
      {"current_a_pre_feedback", shadow.current.a_pre_feedback ? 1 : 0},
      {"candidate_b_pre_feedback", shadow.candidate_pre_feedback ? 1 : 0},
      {"pre_feedback_outcome",
          gate_outcome_name(shadow.current.a_pre_feedback,
                            shadow.candidate_pre_feedback)},
      {"current_a_full", shadow.current.a_full ? 1 : 0},
      {"candidate_b_full", shadow.candidate_full ? 1 : 0},
      {"full_outcome",
          gate_outcome_name(shadow.current.a_full, shadow.candidate_full)},
      {"current_a_command", shadow.current.command_a ? 1 : 0},
      {"candidate_b_command_hypothetical", shadow.candidate_command ? 1 : 0},
      {"command_outcome",
          gate_outcome_name(shadow.current.command_a,
                            shadow.candidate_command)},
      {"current_a_send", shadow.current.send_a ? 1 : 0},
      {"candidate_b_send_hypothetical", shadow.candidate_send ? 1 : 0},
      {"send_outcome",
          gate_outcome_name(shadow.current.send_a, shadow.candidate_send)},
      {"candidate_pitch_output_valid", shadow.pitch_output_valid ? 1 : 0},
      {"candidate_target_reference_finite",
          shadow.target_reference_finite ? 1 : 0},
      {"candidate_tx_output_finite", shadow.tx_output_finite ? 1 : 0},
      {"candidate_tx_execution_path_valid",
          shadow.tx_execution_path_valid ? 1 : 0},
      {"candidate_tracking_phase_valid",
          shadow.tracking_phase_valid ? 1 : 0},
      {"candidate_selected_armor_matches",
          shadow.selected_armor_matches ? 1 : 0},
      {"candidate_spike_clear", shadow.spike_clear ? 1 : 0},
      {"candidate_tx_reference_clear",
          shadow.tx_reference_clear ? 1 : 0},
      {"candidate_reference_angle_pass",
          shadow.reference_angle_pass ? 1 : 0},
      {"feedback_valid", shadow.feedback_valid ? 1 : 0},
      {"feedback_angle_pass", shadow.feedback_angle_pass ? 1 : 0},
      {"plan_control", plan.control ? 1 : 0},
      {"candidate_pre_feedback_allowed_while_plan_control_false",
          shadow.candidate_pre_feedback_control_false ? 1 : 0},
      {"candidate_full_allowed_while_plan_control_false",
          shadow.candidate_full_control_false ? 1 : 0},
      {"plan_diagnostic_valid", plan.diagnostic_valid ? 1 : 0},
      {"main_solver_converged", plan.solver_converged ? 1 : 0},
      {"main_yaw_solver_status", plan.yaw_solver_status},
      {"pitch_solver_status", plan.pitch_solver_status},
      {"planner_target_armor_id", plan.planner_target_armor_id},
      {"tx_yaw_valid", plan.tx_yaw_valid ? 1 : 0},
      {"tx_timeline_phase", plan.tx_timeline_phase},
      {"tx_execution_path", tx_execution_path_name(plan.tx_execution_path)},
      {"tx_mpc_solver_status", plan.tx_mpc_solver_status},
      {"tx_mpc_valid", plan.tx_mpc_valid ? 1 : 0},
      {"tx_mpc_action_finite", plan.tx_mpc_action_finite ? 1 : 0},
      {"tx_yaw_spike_suppressed", plan.tx_yaw_spike_suppressed ? 1 : 0},
      {"fire_reference_error_deg",
          std::isfinite(plan.fire_reference_error_rad)
              ? Json(plan.fire_reference_error_rad * kRadToDeg) : Json(nullptr)},
      {"feedback_alignment_error_deg",
          plan.feedback_alignment_valid &&
              std::isfinite(plan.fire_alignment_error_rad)
              ? Json(plan.fire_alignment_error_rad * kRadToDeg) : Json(nullptr)},
      {"external_command_gates_complete",
          shadow.current.external_gates_complete ? 1 : 0},
      {"external_command_gates_pass",
          shadow.current.external_gates_pass ? 1 : 0},
      {"tx_send_gate_complete", shadow.current.send_gate_complete ? 1 : 0},
      {"source_enable_tx", json_optional_flag(shadow.current.enable_tx)},
      {"source_enable_fire", json_optional_flag(shadow.current.enable_fire)},
      {"plan_fire", plan.fire ? 1 : 0},
      {"plan_fire_reconstruction_checked",
          shadow.plan_fire_checkable ? 1 : 0},
      {"plan_fire_reconstructed",
          json_optional_flag(shadow.plan_fire_reconstructed)},
      {"plan_fire_reconstruction_matches",
          json_optional_flag(shadow.plan_fire_matches)}};
}

struct FireGateOutcomeCounts
{
  std::size_t a_only = 0;
  std::size_t b_only = 0;
  std::size_t both_allow = 0;
  std::size_t both_deny = 0;

  void add(bool a, bool b)
  {
    if (a && b) {
      ++both_allow;
    } else if (a) {
      ++a_only;
    } else if (b) {
      ++b_only;
    } else {
      ++both_deny;
    }
  }

  Json to_json() const
  {
    return {
        {"a_only", a_only}, {"b_only", b_only},
        {"both_allow", both_allow}, {"both_deny", both_deny},
        {"a_allow", a_only + both_allow}, {"b_allow", b_only + both_allow}};
  }
};

// 只用于离线比较反馈采样时刻与开火决策时刻的角度门，不写回 Plan::fire。
struct FeedbackTimeAlignShadowResult
{
  bool valid = false;
  bool common_gate = false;
  bool a_plan_fire = false;
  bool a_reconstructed = false;
  bool b_time_aligned = false;
  bool plan_fire_matches_a = false;
  bool truth_valid = false;
  bool truth_inside_threshold = false;
  bool a_false_allow = false;
  bool b_false_allow = false;
  bool a_false_reject = false;
  bool b_false_reject = false;
  bool feedback_fresh = false;
  double feedback_age_ms = std::numeric_limits<double>::quiet_NaN();
  double raw_feedback_error_norm_rad = std::numeric_limits<double>::quiet_NaN();
  double aligned_feedback_error_norm_rad = std::numeric_limits<double>::quiet_NaN();
  double truth_alignment_error_norm_rad = std::numeric_limits<double>::quiet_NaN();
  double prediction_error_yaw_rad = std::numeric_limits<double>::quiet_NaN();
  double prediction_error_pitch_rad = std::numeric_limits<double>::quiet_NaN();
  double prediction_error_norm_rad = std::numeric_limits<double>::quiet_NaN();
  double reference_yaw_rad = std::numeric_limits<double>::quiet_NaN();
  double reference_pitch_rad = std::numeric_limits<double>::quiet_NaN();
  double predicted_yaw_rad = std::numeric_limits<double>::quiet_NaN();
  double predicted_pitch_rad = std::numeric_limits<double>::quiet_NaN();
};

FeedbackTimeAlignShadowResult evaluate_feedback_time_align_shadow(
    const auto_aim::Plan & plan, int selected_armor_id,
    double feedback_yaw_rad, double feedback_pitch_rad,
    double estimated_yaw_rate_rad_s, double estimated_pitch_rate_rad_s,
    tools::GimbalPlant::Clock::time_point feedback_sample_at,
    tools::GimbalPlant::Clock::time_point decision_at,
    const tools::GimbalPlant::State & plant_truth, bool plant_truth_valid,
    bool feedback_fresh, double fire_threshold_rad,
    double feedback_threshold_rad)
{
  FeedbackTimeAlignShadowResult result;
  result.a_plan_fire = plan.fire;
  result.feedback_fresh = feedback_fresh;
  const double feedback_age_s = std::chrono::duration<double>(
      decision_at - feedback_sample_at).count();
  result.feedback_age_ms = feedback_age_s * 1000.0;
  if (!std::isfinite(feedback_age_s) || feedback_age_s < 0.0 ||
      !std::isfinite(feedback_yaw_rad) || !std::isfinite(feedback_pitch_rad) ||
      !std::isfinite(estimated_yaw_rate_rad_s) ||
      !std::isfinite(estimated_pitch_rate_rad_s) ||
      !std::isfinite(plan.feedback_yaw_error_rad) ||
      !std::isfinite(plan.feedback_pitch_error_rad) ||
      !std::isfinite(plan.fire_reference_error_rad)) {
    return result;
  }

  const double kTwoPi = 2.0 * std::acos(-1.0);
  // Plan 的有符号反馈误差编码当前发射瞄准方向；它已含弹道飞行预测，时间基准仍是决策时刻。
  result.reference_yaw_rad = std::remainder(
      feedback_yaw_rad + plan.feedback_yaw_error_rad, kTwoPi);
  result.reference_pitch_rad =
      feedback_pitch_rad + plan.feedback_pitch_error_rad;
  result.predicted_yaw_rad = std::remainder(
      feedback_yaw_rad + estimated_yaw_rate_rad_s * feedback_age_s, kTwoPi);
  result.predicted_pitch_rad =
      feedback_pitch_rad + estimated_pitch_rate_rad_s * feedback_age_s;
  const double raw_yaw_error = std::remainder(
      result.reference_yaw_rad - feedback_yaw_rad, kTwoPi);
  const double raw_pitch_error =
      result.reference_pitch_rad - feedback_pitch_rad;
  const double aligned_yaw_error = std::remainder(
      result.reference_yaw_rad - result.predicted_yaw_rad, kTwoPi);
  const double aligned_pitch_error =
      result.reference_pitch_rad - result.predicted_pitch_rad;
  result.raw_feedback_error_norm_rad =
      std::hypot(raw_yaw_error, raw_pitch_error);
  result.aligned_feedback_error_norm_rad =
      std::hypot(aligned_yaw_error, aligned_pitch_error);
  // A/B 共用除反馈角幅值外的 Planner 条件，避免把其他门控差异混入时间补偿。
  result.common_gate = plan.control && plan.solver_converged &&
      plan.feedback_alignment_valid &&
      plan.planner_target_armor_id == selected_armor_id &&
      plan.tx_timeline_phase == 0 && !plan.tx_yaw_spike_suppressed &&
      std::isfinite(plan.fire_reference_error_rad) &&
      plan.fire_reference_error_rad < fire_threshold_rad;
  result.a_reconstructed = result.common_gate &&
      result.raw_feedback_error_norm_rad < feedback_threshold_rad;
  result.b_time_aligned = result.common_gate &&
      result.aligned_feedback_error_norm_rad < feedback_threshold_rad;
  result.plan_fire_matches_a = result.a_reconstructed == plan.fire;
  result.truth_valid = plant_truth_valid &&
      std::isfinite(plant_truth.yaw_rad) &&
      std::isfinite(plant_truth.pitch_rad);
  if (result.truth_valid) {
    result.prediction_error_yaw_rad = std::remainder(
        result.predicted_yaw_rad - plant_truth.yaw_rad, kTwoPi);
    result.prediction_error_pitch_rad =
        result.predicted_pitch_rad - plant_truth.pitch_rad;
    result.prediction_error_norm_rad = std::hypot(
        result.prediction_error_yaw_rad, result.prediction_error_pitch_rad);
    const double truth_yaw_error = std::remainder(
        result.reference_yaw_rad - plant_truth.yaw_rad, kTwoPi);
    const double truth_pitch_error =
        result.reference_pitch_rad - plant_truth.pitch_rad;
    result.truth_alignment_error_norm_rad =
        std::hypot(truth_yaw_error, truth_pitch_error);
    result.truth_inside_threshold =
        result.truth_alignment_error_norm_rad < feedback_threshold_rad;
    result.a_false_allow = plan.fire && !result.truth_inside_threshold;
    result.b_false_allow = result.b_time_aligned && !result.truth_inside_threshold;
    result.a_false_reject = result.common_gate && !plan.fire &&
        result.truth_inside_threshold;
    result.b_false_reject = result.common_gate && !result.b_time_aligned &&
        result.truth_inside_threshold;
  }
  result.valid = result.truth_valid &&
      std::isfinite(result.raw_feedback_error_norm_rad) &&
      std::isfinite(result.aligned_feedback_error_norm_rad) &&
      std::isfinite(result.truth_alignment_error_norm_rad) &&
      std::isfinite(result.prediction_error_norm_rad);
  return result;
}

Json feedback_time_align_shadow_json(
    const FeedbackTimeAlignShadowResult & shadow,
    const auto_aim::Plan & plan, double feedback_yaw_rad,
    double feedback_pitch_rad, double estimated_yaw_rate_rad_s,
    double estimated_pitch_rate_rad_s,
    tools::GimbalPlant::Clock::time_point feedback_sample_at,
    tools::GimbalPlant::Clock::time_point decision_at,
    tools::GimbalPlant::Clock::time_point tx_prepare_at,
    const tools::GimbalPlant::State & plant_truth, bool plant_truth_valid,
    double feedback_threshold_rad, double ballistic_flight_time_ms,
    bool feedback_fresh)
{
  const auto steady_ns = [](tools::GimbalPlant::Clock::time_point at) {
    return std::chrono::duration_cast<std::chrono::nanoseconds>(
        at.time_since_epoch()).count();
  };
  const auto angle_deg = [](double radians, bool wrap) -> Json {
    if (!std::isfinite(radians)) return nullptr;
    return (wrap ? std::remainder(radians, 2.0 * std::acos(-1.0)) : radians) *
        kRadToDeg;
  };
  const auto error_deg = [](double radians) -> Json {
    return std::isfinite(radians) ? Json(std::abs(radians) * kRadToDeg) : Json(nullptr);
  };
  return {
      {"valid", shadow.valid ? 1 : 0},
      {"feedback_sample_steady_ns", steady_ns(feedback_sample_at)},
      {"decision_steady_ns", steady_ns(decision_at)},
      {"reference_steady_ns", steady_ns(decision_at)},
      {"tx_prepare_steady_ns", steady_ns(tx_prepare_at)},
      {"expected_fire_steady_ns", nullptr},
      {"reference_time_basis", "decision_time_launch_orientation"},
      {"expected_fire_time_model_available", false},
      {"ballistic_flight_time_ms", std::isfinite(ballistic_flight_time_ms)
          ? Json(ballistic_flight_time_ms) : Json(nullptr)},
      {"ballistic_target_prediction_includes_flight_time", true},
      {"feedback_age_ms", std::isfinite(shadow.feedback_age_ms)
          ? Json(shadow.feedback_age_ms) : Json(nullptr)},
      {"feedback_fresh", feedback_fresh ? 1 : 0},
      {"feedback_yaw_deg", angle_deg(feedback_yaw_rad, true)},
      {"feedback_pitch_deg", angle_deg(feedback_pitch_rad, false)},
      {"estimated_yaw_rate_deg_s", angle_deg(estimated_yaw_rate_rad_s, false)},
      {"estimated_pitch_rate_deg_s", angle_deg(estimated_pitch_rate_rad_s, false)},
      {"predicted_yaw_at_decision_deg", angle_deg(shadow.predicted_yaw_rad, true)},
      {"predicted_pitch_at_decision_deg", angle_deg(shadow.predicted_pitch_rad, false)},
      {"reference_yaw_deg", angle_deg(shadow.reference_yaw_rad, true)},
      {"reference_pitch_deg", angle_deg(shadow.reference_pitch_rad, false)},
      {"plant_truth_available", shadow.truth_valid ? 1 : 0},
      {"plant_truth_yaw_deg", plant_truth_valid
          ? angle_deg(plant_truth.yaw_rad, true) : Json(nullptr)},
      {"plant_truth_pitch_deg", plant_truth_valid
          ? angle_deg(plant_truth.pitch_rad, false) : Json(nullptr)},
      {"raw_feedback_error_norm_deg", error_deg(shadow.raw_feedback_error_norm_rad)},
      {"time_aligned_feedback_error_norm_deg",
          error_deg(shadow.aligned_feedback_error_norm_rad)},
      {"prediction_error_yaw_deg", error_deg(shadow.prediction_error_yaw_rad)},
      {"prediction_error_pitch_deg", error_deg(shadow.prediction_error_pitch_rad)},
      {"prediction_error_norm_deg", error_deg(shadow.prediction_error_norm_rad)},
      {"plant_truth_alignment_error_norm_deg",
          error_deg(shadow.truth_alignment_error_norm_rad)},
      {"feedback_alignment_threshold_deg", feedback_threshold_rad * kRadToDeg},
      {"common_non_feedback_gates_pass", shadow.common_gate ? 1 : 0},
      {"a_current_plan_fire", shadow.a_plan_fire ? 1 : 0},
      {"a_current_gate_reconstructed", shadow.a_reconstructed ? 1 : 0},
      {"a_reconstruction_matches_plan_fire", shadow.plan_fire_matches_a ? 1 : 0},
      {"b_time_aligned_candidate", shadow.b_time_aligned ? 1 : 0},
      {"plant_truth_inside_threshold", shadow.truth_valid &&
          shadow.truth_inside_threshold ? 1 : 0},
      {"a_false_allow_vs_plant_truth", shadow.a_false_allow ? 1 : 0},
      {"b_false_allow_vs_plant_truth", shadow.b_false_allow ? 1 : 0},
      {"a_false_reject_vs_plant_truth", shadow.a_false_reject ? 1 : 0},
      {"b_false_reject_vs_plant_truth", shadow.b_false_reject ? 1 : 0},
      {"c_uncertainty_margin_applied", false},
      {"c_status", "pending_multiscenario_prediction_error_distribution"},
      {"production_plan_fire_modified", false},
      {"main_yaw_solver_status", plan.yaw_solver_status},
      {"pitch_solver_status", plan.pitch_solver_status},
      {"tx_phase", plan.tx_timeline_phase}};
}

bool dual_yaw_reference_matches(
    const auto_aim::Plan &a, const auto_aim::SwitchPreview &a_preview,
    const auto_aim::Plan &b, const auto_aim::SwitchPreview &b_preview)
{
  constexpr double kPlanReferenceTolerance = 1e-7;
  constexpr double kPreviewTolerance = 1e-12;
  if (!a.diagnostic_valid || !b.diagnostic_valid ||
      a.planner_target_armor_id != b.planner_target_armor_id ||
      a.planner_target_armor_id_sequence != b.planner_target_armor_id_sequence ||
      a.preview_switch_step != b.preview_switch_step ||
      a.preview_switch_id != b.preview_switch_id ||
      !wrapped_angle_near(a.target_yaw, b.target_yaw, kPlanReferenceTolerance) ||
      !finite_near(a.target_pitch, b.target_pitch, kPlanReferenceTolerance) ||
      !wrapped_angle_near(
        a.command_target_yaw, b.command_target_yaw, kPlanReferenceTolerance) ||
      !finite_near(
        a.command_target_pitch, b.command_target_pitch, kPlanReferenceTolerance) ||
      !finite_near(
        a.command_target_yaw_vel, b.command_target_yaw_vel,
        kPlanReferenceTolerance) ||
      !finite_near(
        a.command_target_pitch_vel, b.command_target_pitch_vel,
        kPlanReferenceTolerance) ||
      !finite_near(
        a.command_target_pitch_acc, b.command_target_pitch_acc,
        kPlanReferenceTolerance) ||
      !wrapped_angle_near(
        a.target_yaw_100ms, b.target_yaw_100ms, kPlanReferenceTolerance) ||
      !finite_near(
        a.target_pitch_100ms, b.target_pitch_100ms, kPlanReferenceTolerance) ||
      a_preview.valid != b_preview.valid ||
      a_preview.switch_step != b_preview.switch_step ||
      a_preview.switch_id != b_preview.switch_id ||
      a_preview.armor_id != b_preview.armor_id ||
      !finite_near(
        a_preview.trajectory_base_offset_ms,
        b_preview.trajectory_base_offset_ms, kPreviewTolerance)) {
    return false;
  }
  for (std::size_t index = 0; index < a_preview.yaw_rad.size(); ++index) {
    if (!wrapped_angle_near(
          a_preview.yaw_rad[index], b_preview.yaw_rad[index], kPreviewTolerance) ||
        !finite_near(
          a_preview.yaw_vel_rad_s[index], b_preview.yaw_vel_rad_s[index],
          kPreviewTolerance)) {
      return false;
    }
  }
  return true;
}

struct SingleYawOutputComparison
{
  bool tx_output_match = false;
  bool tx_execution_state_match = false;
  bool tx_sequence_match = false;
  bool tx_residuals_match = false;
  bool tx_solver_match = false;
  bool pitch_output_match = false;
  bool pitch_solver_match = false;
  bool all_match = false;
  bool tx_residuals_comparable = false;
  double tx_primal_residual_abs_delta = 0.0;
  double tx_dual_residual_abs_delta = 0.0;
  std::array<double, 6> absolute_delta_deg{};
  std::array<bool, 6> delta_valid{};
};

SingleYawOutputComparison compare_single_yaw_outputs(
    const auto_aim::Plan &a, const auto_aim::Plan &b)
{
  // 比较量统一来自发送侧 TX 和 Pitch；主 Yaw 跳过状态由单独契约检查。
  constexpr double kStateToleranceRad = 1e-9;
  constexpr double kControlTolerance = 1e-9;
  constexpr double kResidualTolerance = 1e-7;
  SingleYawOutputComparison result;

  result.tx_output_match = a.tx_yaw_valid == b.tx_yaw_valid;
  if (a.tx_yaw_valid && b.tx_yaw_valid) {
    result.tx_output_match =
        result.tx_output_match &&
        wrapped_angle_near(a.tx_yaw, b.tx_yaw, kStateToleranceRad) &&
        finite_near(a.tx_yaw_vel_rad_s, b.tx_yaw_vel_rad_s, kStateToleranceRad) &&
        finite_near(a.tx_yaw_acc_rad_s2, b.tx_yaw_acc_rad_s2, kStateToleranceRad);
    if (std::isfinite(a.tx_yaw) && std::isfinite(b.tx_yaw)) {
      result.absolute_delta_deg[0] = std::abs(std::remainder(
          b.tx_yaw - a.tx_yaw, 2.0 * std::acos(-1.0))) * kRadToDeg;
      result.delta_valid[0] = true;
    }
    if (std::isfinite(a.tx_yaw_vel_rad_s) &&
        std::isfinite(b.tx_yaw_vel_rad_s)) {
      result.absolute_delta_deg[1] =
          std::abs(b.tx_yaw_vel_rad_s - a.tx_yaw_vel_rad_s) * kRadToDeg;
      result.delta_valid[1] = true;
    }
    if (std::isfinite(a.tx_yaw_acc_rad_s2) &&
        std::isfinite(b.tx_yaw_acc_rad_s2)) {
      result.absolute_delta_deg[2] =
          std::abs(b.tx_yaw_acc_rad_s2 - a.tx_yaw_acc_rad_s2) * kRadToDeg;
      result.delta_valid[2] = true;
    }
  }

  result.pitch_output_match =
      std::isfinite(a.pitch) && std::isfinite(b.pitch) &&
      std::isfinite(a.pitch_vel) && std::isfinite(b.pitch_vel) &&
      std::isfinite(a.pitch_acc) && std::isfinite(b.pitch_acc) &&
      finite_near(a.pitch, b.pitch, kStateToleranceRad) &&
      finite_near(a.pitch_vel, b.pitch_vel, kStateToleranceRad) &&
      finite_near(a.pitch_acc, b.pitch_acc, kStateToleranceRad);
  if (std::isfinite(a.pitch) && std::isfinite(b.pitch)) {
    result.absolute_delta_deg[3] = std::abs(b.pitch - a.pitch) * kRadToDeg;
    result.delta_valid[3] = true;
  }
  if (std::isfinite(a.pitch_vel) && std::isfinite(b.pitch_vel)) {
    result.absolute_delta_deg[4] = std::abs(b.pitch_vel - a.pitch_vel) * kRadToDeg;
    result.delta_valid[4] = true;
  }
  if (std::isfinite(a.pitch_acc) && std::isfinite(b.pitch_acc)) {
    result.absolute_delta_deg[5] = std::abs(b.pitch_acc - a.pitch_acc) * kRadToDeg;
    result.delta_valid[5] = true;
  }

  result.tx_execution_state_match =
      a.tx_execution_path == b.tx_execution_path &&
      a.tx_timeline_phase == b.tx_timeline_phase &&
      a.tx_armor_switch == b.tx_armor_switch &&
      a.tx_switch_preview_active == b.tx_switch_preview_active &&
      a.tx_settling_after_switch == b.tx_settling_after_switch &&
      a.tx_settling_exited == b.tx_settling_exited &&
      a.planner_target_armor_id == b.planner_target_armor_id;

  result.tx_sequence_match =
      a.tx_mpc_acceleration_sequence_rad_s2.size() ==
      b.tx_mpc_acceleration_sequence_rad_s2.size();
  if (result.tx_sequence_match) {
    for (std::size_t i = 0;
         i < a.tx_mpc_acceleration_sequence_rad_s2.size(); ++i) {
      if (!finite_near(
            a.tx_mpc_acceleration_sequence_rad_s2[i],
            b.tx_mpc_acceleration_sequence_rad_s2[i],
            kControlTolerance)) {
        result.tx_sequence_match = false;
        break;
      }
    }
  }

  result.tx_residuals_match =
      a.tx_mpc_diagnostic_valid == b.tx_mpc_diagnostic_valid;
  result.tx_residuals_comparable =
      a.tx_mpc_diagnostic_valid && b.tx_mpc_diagnostic_valid;
  if (result.tx_residuals_comparable) {
    result.tx_primal_residual_abs_delta = std::abs(
        a.tx_mpc_primal_residual_max - b.tx_mpc_primal_residual_max);
    result.tx_dual_residual_abs_delta = std::abs(
        a.tx_mpc_dual_residual_max - b.tx_mpc_dual_residual_max);
    result.tx_residuals_match =
        finite_near(a.tx_mpc_primal_residual_max,
                    b.tx_mpc_primal_residual_max, kResidualTolerance) &&
        finite_near(a.tx_mpc_dual_residual_max,
                    b.tx_mpc_dual_residual_max, kResidualTolerance);
  }

  result.tx_solver_match =
      a.tx_mpc_solver_status == b.tx_mpc_solver_status &&
      a.tx_mpc_iterations == b.tx_mpc_iterations &&
      a.tx_mpc_valid == b.tx_mpc_valid &&
      a.tx_mpc_action_finite == b.tx_mpc_action_finite &&
      result.tx_sequence_match && result.tx_residuals_match;
  result.pitch_solver_match =
      a.pitch_solver_status == b.pitch_solver_status &&
      a.pitch_solver_iterations == b.pitch_solver_iterations;
  result.all_match =
      result.tx_output_match && result.tx_execution_state_match &&
      result.tx_solver_match && result.pitch_output_match &&
      result.pitch_solver_match;
  return result;
}

Json admm_trace_json(
    const std::vector<auto_aim::MainMpcAdmmIterationRecord> & trace)
{
    Json result = Json::array();
    for (const auto & sample : trace) {
        result.push_back({
            {"iteration", sample.iteration},
            {"primal_state", sample.primal_state},
            {"primal_input", sample.primal_input},
            {"primal_max", std::max(sample.primal_state, sample.primal_input)},
            {"dual_state", sample.dual_state},
            {"dual_input", sample.dual_input},
            {"dual_max", std::max(sample.dual_state, sample.dual_input)},
            {"abs_pri_tol", sample.abs_pri_tol},
            {"abs_dua_tol", sample.abs_dua_tol},
            {"rho", sample.rho}});
    }
    return result;
}

Json main_yaw_problem_snapshot_json(
    const auto_aim::MainYawMpcProblemSnapshot & snapshot)
{
    return {
        {"x0", snapshot.x0},
        {"x_ref_row_major", snapshot.x_ref},
        {"u_ref_row_major", snapshot.u_ref},
        {"A_row_major", snapshot.A},
        {"B_row_major", snapshot.B},
        {"Q_internal", snapshot.Q},
        {"R_internal", snapshot.R},
        {"x_min_row_major", snapshot.x_min},
        {"x_max_row_major", snapshot.x_max},
        {"u_min_row_major", snapshot.u_min},
        {"u_max_row_major", snapshot.u_max},
        {"rho", snapshot.rho},
        {"abs_pri_tol", snapshot.abs_pri_tol},
        {"abs_dua_tol", snapshot.abs_dua_tol},
        {"baseline_max_iterations", snapshot.baseline_max_iterations},
        {"check_termination", snapshot.check_termination},
        {"en_state_bound", snapshot.en_state_bound},
        {"en_input_bound", snapshot.en_input_bound},
        {"en_state_soc", snapshot.en_state_soc},
        {"en_input_soc", snapshot.en_input_soc},
        {"en_state_linear", snapshot.en_state_linear},
        {"en_input_linear", snapshot.en_input_linear},
        {"warm_start_snapshot_components", {
            "TinyWorkspace", "TinySolution", "TinyCache", "TinySettings"}}};
}

Json main_yaw_input_constraints_json(
    const auto_aim::MainYawMpcInputConstraintTrace & trace)
{
    return {
        {"optimized_input_rad_s2", trace.optimized_input_rad_s2},
        {"projected_input_rad_s2", trace.projected_input_rad_s2},
        {"input_projection_residual_rad_s2", trace.input_projection_residual_rad_s2},
        {"lower_bound_rad_s2", trace.lower_bound_rad_s2},
        {"upper_bound_rad_s2", trace.upper_bound_rad_s2}};
}

Json main_yaw_trial_json(const auto_aim::MainYawMpcTrialRecord & trial)
{
    return {
        {"max_iterations", trial.max_iterations},
        {"solver_status", trial.solver_status},
        {"converged", trial.solver_status == 0 ? 1 : 0},
        {"iterations", trial.iterations},
        {"elapsed_us", trial.elapsed_us},
        {"primal_residual_state", trial.primal_residual_state},
        {"primal_residual_input", trial.primal_residual_input},
        {"dual_residual_state", trial.dual_residual_state},
        {"dual_residual_input", trial.dual_residual_input},
        {"primal_residual_max", trial.primal_residual_max},
        {"dual_residual_max", trial.dual_residual_max},
        {"max_abs_u_minus_znew", trial.max_abs_u_minus_znew},
        {"yaw_at_next_step_rad", trial.yaw_at_next_step_rad},
        {"first_acceleration_rad_s2", trial.first_acceleration_rad_s2},
        {"acceleration_sequence_rad_s2", trial.acceleration_sequence_rad_s2},
        {"predicted_yaw_sequence_rad", trial.predicted_yaw_sequence_rad},
        {"predicted_velocity_sequence_rad_s",
            trial.predicted_velocity_sequence_rad_s},
        {"input_constraints", main_yaw_input_constraints_json(trial.input_constraints)},
        {"iteration_trace", admm_trace_json(trial.iteration_trace)}};
}

Json main_yaw_iteration_comparison_json(
    const auto_aim::MainYawMpcIterationComparison & comparison)
{
    return {
        {"same_full_warm_start_snapshot", true},
        {"shared_problem", main_yaw_problem_snapshot_json(comparison.shared_problem)},
        {"baseline", main_yaw_trial_json(comparison.baseline)},
        {"extended", main_yaw_trial_json(comparison.extended)}};
}

Json main_yaw_bound_comparison_json(
    const auto_aim::MainYawMpcBoundComparison & comparison)
{
    return {
        {"same_full_warm_start_snapshot", true},
        {"same_problem_except_input_bounds", true},
        {"shared_problem", main_yaw_problem_snapshot_json(comparison.shared_problem)},
        {"baseline_acceleration_bound_rad_s2",
            comparison.baseline_acceleration_bound_rad_s2},
        {"alternate_acceleration_bound_rad_s2",
            comparison.alternate_acceleration_bound_rad_s2},
        {"baseline", main_yaw_trial_json(comparison.baseline)},
        {"alternate", main_yaw_trial_json(comparison.alternate)}};
}

Json main_yaw_rho_sweep_json(
    const auto_aim::MainYawMpcRhoSweepRecord & sweep)
{
    Json candidates = Json::array();
    for (const auto & candidate : sweep.candidates) {
        candidates.push_back({
            {"rho", candidate.rho},
            {"dual_warm_start_scale", candidate.dual_warm_start_scale},
            {"workspace_Q_diagonal", candidate.workspace_Q_diagonal},
            {"workspace_R_diagonal", candidate.workspace_R_diagonal},
            {"riccati_Q_diagonal_after_single_rho_add",
                candidate.riccati_Q_diagonal},
            {"riccati_R_diagonal_after_single_rho_add",
                candidate.riccati_R_diagonal},
            {"trial", main_yaw_trial_json(candidate.trial)}});
    }
    return {
        {"same_full_warm_start_snapshot", true},
        {"same_x0_reference_constraints_and_model", true},
        {"scaled_dual_variables", true},
        {"dual_scale_formula", "rho_old_over_rho_new"},
        {"stateful_rho", sweep.stateful_rho},
        {"cache_rho_double_add_corrected", true},
        {"cache_formula", "raw_Q_R_plus_one_rho_identity"},
        {"workspace_formula", "raw_Q_R_plus_one_rho_diagonal"},
        {"shared_problem", main_yaw_problem_snapshot_json(sweep.shared_problem)},
        {"baseline_rho", sweep.baseline_rho},
        {"max_iterations", sweep.max_iterations},
        {"raw_Q_diagonal", sweep.raw_Q_diagonal},
        {"raw_R_diagonal", sweep.raw_R_diagonal},
        {"candidates", std::move(candidates)}};
}

Json tx_cache_ab_branch_json(const auto_aim::TxCacheAbBranchRecord & branch)
{
  Json iterations = Json::array();
  for (const auto & sample : branch.iteration_trace) {
    iterations.push_back({
      {"solve_call", sample.solve_call},
      {"iteration", sample.iteration},
      {"primal_state", sample.primal_state},
      {"primal_input", sample.primal_input},
      {"dual_state", sample.dual_state},
      {"dual_input", sample.dual_input}});
  }
  return {
    {"solver_status", branch.solver_status},
    {"solved", branch.solved},
    {"solve_calls", branch.solve_calls},
    {"iterations_last_call", branch.iterations},
    {"elapsed_us", branch.elapsed_us},
    {"primal_residual_state", branch.primal_residual_state},
    {"primal_residual_input", branch.primal_residual_input},
    {"dual_residual_state", branch.dual_residual_state},
    {"dual_residual_input", branch.dual_residual_input},
    {"first_u_raw_rad_s2", branch.first_u_raw_rad_s2},
    {"first_znew_projected_rad_s2", branch.first_znew_rad_s2},
    {"first_applied_acceleration_rad_s2", branch.applied_acceleration_rad_s2},
    {"first_raw_minus_applied_rad_s2", branch.first_raw_minus_applied_rad_s2},
    {"max_abs_u_minus_znew_rad_s2", branch.max_abs_u_minus_znew_rad_s2},
    {"acceleration_sequence_rad_s2_row_major", branch.acceleration_sequence_rad_s2},
    {"projected_acceleration_sequence_rad_s2_row_major",
      branch.projected_acceleration_sequence_rad_s2},
    {"predicted_yaw_sequence_rad", branch.predicted_yaw_sequence_rad},
    {"predicted_velocity_sequence_rad_s", branch.predicted_velocity_sequence_rad_s},
    {"solution_yaw_sequence_rad", branch.solution_yaw_sequence_rad},
    {"solution_velocity_sequence_rad_s", branch.solution_velocity_sequence_rad_s},
    {"solution_acceleration_sequence_rad_s2",
      branch.solution_acceleration_sequence_rad_s2},
    {"cache_rho", branch.cache_rho},
    {"cache_Kinf_row_major", branch.cache_Kinf_row_major},
    {"cache_Pinf_row_major", branch.cache_Pinf_row_major},
    {"cache_Quu_inv_row_major", branch.cache_Quu_inv_row_major},
    {"cache_AmBKt_row_major", branch.cache_AmBKt_row_major},
    {"cache_APf", branch.cache_APf},
    {"cache_BPf", branch.cache_BPf},
    {"cache_C1_row_major", branch.cache_C1_row_major},
    {"cache_C2_row_major", branch.cache_C2_row_major},
    {"cache_dKinf_drho_row_major", branch.cache_dKinf_drho_row_major},
    {"cache_dPinf_drho_row_major", branch.cache_dPinf_drho_row_major},
    {"cache_dC1_drho_row_major", branch.cache_dC1_drho_row_major},
    {"cache_dC2_drho_row_major", branch.cache_dC2_drho_row_major},
    {"first_step_Kinf_row_major", branch.first_step_Kinf_row_major},
    {"first_step_Quu_inv_row_major", branch.first_step_Quu_inv_row_major},
    {"first_step_AmBKt_row_major", branch.first_step_AmBKt_row_major},
    {"first_step_APf", branch.first_step_APf},
    {"first_step_BPf", branch.first_step_BPf},
    {"iteration_trace", std::move(iterations)}};
}

Json tx_cache_ab_json(const auto_aim::TxCacheAbRecord & record)
{
  return {
    {"frame", record.frame},
    {"tx_phase", record.tx_phase},
    {"target_armor_id", record.target_armor_id},
    {"aimer_armor_id", record.aimer_armor_id},
    {"same_full_warm_start_snapshot", true},
    {"warm_start_snapshot_components", {
      "TinyWorkspace ADMM primal/slack/dual variables", "TinySolution", "TinySettings"}},
    {"same_problem_except_riccati_cache", true},
    {"actual_dt_s", record.actual_dt_s},
    {"x0_yaw_velocity", record.x0},
    {"x_ref_row_major", record.x_ref_row_major},
    {"u_ref_row_major", record.u_ref_row_major},
    {"first_A_row_major", record.first_A_row_major},
    {"first_B_row_major", record.first_B_row_major},
    {"future_A_row_major", record.future_A_row_major},
    {"future_B_row_major", record.future_B_row_major},
    {"fdyn", record.fdyn},
    {"first_step_model_enabled", record.first_step_model_enabled},
    {"first_step_Adyn_row_major", record.first_step_Adyn_row_major},
    {"first_step_Bdyn_row_major", record.first_step_Bdyn_row_major},
    {"initial_first_step_Kinf_row_major", record.initial_first_step_Kinf_row_major},
    {"initial_first_step_Quu_inv_row_major",
      record.initial_first_step_Quu_inv_row_major},
    {"initial_first_step_AmBKt_row_major",
      record.initial_first_step_AmBKt_row_major},
    {"initial_first_step_APf", record.initial_first_step_APf},
    {"initial_first_step_BPf", record.initial_first_step_BPf},
    {"raw_Q_diagonal", record.raw_Q_diagonal},
    {"raw_R_diagonal", record.raw_R_diagonal},
    {"workspace_Q_diagonal", record.workspace_Q_diagonal},
    {"workspace_R_diagonal", record.workspace_R_diagonal},
    {"x_min_row_major", record.x_min_row_major},
    {"x_max_row_major", record.x_max_row_major},
    {"u_min_row_major", record.u_min_row_major},
    {"u_max_row_major", record.u_max_row_major},
    {"workspace_dimensions", {
      {"nx", record.nx}, {"nu", record.nu}, {"horizon_points", record.horizon_points}}},
    {"cone_constraint_metadata", {
      {"num_state_cones", record.num_state_cones},
      {"num_input_cones", record.num_input_cones},
      {"state_coefficients", record.state_cone_coefficients},
      {"input_coefficients", record.input_cone_coefficients},
      {"state_offsets", record.state_cone_offsets},
      {"input_offsets", record.input_cone_offsets},
      {"state_dimensions", record.state_cone_dimensions},
      {"input_dimensions", record.input_cone_dimensions}}},
    {"linear_constraint_metadata", {
      {"num_state_linear", record.num_state_linear},
      {"num_input_linear", record.num_input_linear},
      {"state_A_row_major", record.linear_state_A_row_major},
      {"state_b", record.linear_state_b},
      {"input_A_row_major", record.linear_input_A_row_major},
      {"input_b", record.linear_input_b}}},
    {"warm_state_field_names", record.warm_state_field_names},
    {"warm_state_field_sizes", record.warm_state_field_sizes},
    {"warm_state_values_row_major", record.warm_state_values},
    {"rho", record.rho},
    {"legacy_cache_rebuild_status", record.legacy_cache_rebuild_status},
    {"abs_pri_tol", record.abs_pri_tol},
    {"abs_dua_tol", record.abs_dua_tol},
    {"max_iter", record.max_iter},
    {"check_termination", record.check_termination},
    {"initial_work_iter", record.work_iter},
    {"initial_work_status", record.work_status},
    {"initial_residuals", {
      {"primal_state", record.initial_primal_residual_state},
      {"primal_input", record.initial_primal_residual_input},
      {"dual_state", record.initial_dual_residual_state},
      {"dual_input", record.initial_dual_residual_input}}},
    {"initial_solution_iter", record.solution_iter},
    {"initial_solution_solved", record.solution_solved},
    {"adaptive_rho_settings", {
      {"enabled", record.adaptive_rho},
      {"min", record.adaptive_rho_min},
      {"max", record.adaptive_rho_max},
      {"clipping_enabled", record.adaptive_rho_enable_clipping}}},
    {"constraint_settings", {
      {"en_state_bound", record.en_state_bound},
      {"en_input_bound", record.en_input_bound},
      {"en_state_soc", record.en_state_soc},
      {"en_input_soc", record.en_input_soc},
      {"en_state_linear", record.en_state_linear},
      {"en_input_linear", record.en_input_linear}}},
    {"legacy_cache_formula", "workspace_Q_R_plus_rho_identity"},
    {"fixed_cache_formula", "raw_Q_R_plus_rho_identity"},
    {"legacy_cache", tx_cache_ab_branch_json(record.legacy_cache)},
    {"fixed_cache", tx_cache_ab_branch_json(record.fixed_cache)}};
}

std::vector<double> parse_rho_candidates(const std::string & value)
{
    std::vector<double> candidates;
    std::stringstream stream(value);
    std::string token;
    while (std::getline(stream, token, ',')) {
        if (token.empty()) {
            throw std::invalid_argument("empty rho candidate");
        }
        std::size_t parsed = 0;
        const double rho = std::stod(token, &parsed);
        if (parsed != token.size() || !std::isfinite(rho)) {
            throw std::invalid_argument("invalid rho candidate");
        }
        candidates.push_back(rho);
    }
    if (value.empty() || (!value.empty() && value.back() == ',')) {
        throw std::invalid_argument("rho candidate list is empty or has a trailing comma");
    }
    return candidates;
}

Eigen::VectorXd tracker_state(const Json & row)
{
  const double yaw = row.at("tracker_yaw_rad").get<double>();
  const double pitch = row.at("tracker_pitch_rad").get<double>();
  const double roll = row.at("tracker_roll_rad").get<double>();
  const Eigen::Matrix3d rotation =
    (Eigen::AngleAxisd(yaw, Eigen::Vector3d::UnitZ()) *
     Eigen::AngleAxisd(pitch, Eigen::Vector3d::UnitY()) *
     Eigen::AngleAxisd(roll, Eigen::Vector3d::UnitX())).toRotationMatrix();
  Eigen::Quaterniond quaternion(rotation);
  quaternion.normalize();
  if (quaternion.w() < 0.0) quaternion.coeffs() *= -1.0;
  const double sin_half = quaternion.vec().norm();
  const double angle = 2.0 * std::atan2(sin_half, quaternion.w());
  const Eigen::Vector3d rotation_vector = sin_half < 1e-12
    ? 2.0 * quaternion.vec()
    : (angle / sin_half) * quaternion.vec();

  Eigen::VectorXd state = Eigen::VectorXd::Zero(auto_aim::Target::kStateSize);
  state.head<auto_aim::Target::kLegacyStateSize>() <<
    row.at("tracker_x_m").get<double>(),
    row.at("tracker_vx_mps").get<double>(),
    row.at("tracker_y_m").get<double>(),
    row.at("tracker_vy_mps").get<double>(),
    row.at("tracker_z_m").get<double>(),
    row.at("tracker_vz_mps").get<double>(),
    rotation_vector.z(),
    row.at("tracker_angular_velocity_rad_s").get<double>(),
    row.at("tracker_r1_m").get<double>(),
    row.at("tracker_r2_m").get<double>(),
    row.at("tracker_dz_m").get<double>(),
    row.at("tracker_rot_y_component_rad").get<double>(),
    row.at("tracker_rot_x_component_rad").get<double>();
  if (row.contains("tracker_offset_x_m") && row.at("tracker_offset_x_m").is_number()) {
    state[13] = row.at("tracker_offset_x_m").get<double>();
  }
  if (row.contains("tracker_offset_y_m") && row.at("tracker_offset_y_m").is_number()) {
    state[14] = row.at("tracker_offset_y_m").get<double>();
  }
  if (row.contains("tracker_dz2_m") && row.at("tracker_dz2_m").is_number()) {
    state[15] = row.at("tracker_dz2_m").get<double>();
  }
  if (row.contains("tracker_dz3_m") && row.at("tracker_dz3_m").is_number()) {
    state[16] = row.at("tracker_dz3_m").get<double>();
  }
  if (row.contains("tracker_dr20_m") && row.at("tracker_dr20_m").is_number()) {
    state[17] = row.at("tracker_dr20_m").get<double>();
  }
  if (row.contains("tracker_dr31_m") && row.at("tracker_dr31_m").is_number()) {
    state[18] = row.at("tracker_dr31_m").get<double>();
  }
  return state;
}

std::chrono::steady_clock::time_point steady_time(std::int64_t ns)
{
  return std::chrono::steady_clock::time_point(
    std::chrono::duration_cast<std::chrono::steady_clock::duration>(
      std::chrono::nanoseconds(ns)));
}

struct BallisticReplayParameters
{
    double yaw_offset_rad = 0.0;
    double resistance = 0.092;
    double gravity = 9.7833;
};

std::optional<auto_aim::TxSettlingReference> fixed_armor_ballistic_yaw(
    auto_aim::Target target, double bullet_speed, int armor_id,
    std::chrono::steady_clock::time_point sample_at,
    const BallisticReplayParameters & parameters)
{
    using Clock = std::chrono::steady_clock;
    if (!std::isfinite(bullet_speed) || bullet_speed < 10.0 ||
        bullet_speed > 25.0) {
        return std::nullopt;
    }
    target.predict(sample_at);
    const auto initial_armors = target.armor_xyza_list();
    if (armor_id < 0 ||
        static_cast<std::size_t>(armor_id) >= initial_armors.size()) {
        return std::nullopt;
    }
    const auto & initial = initial_armors[static_cast<std::size_t>(armor_id)];
    const tools::Trajectory initial_flight(
        bullet_speed, initial.head<2>().norm(), initial.z(),
        parameters.resistance, parameters.gravity);
    if (initial_flight.unsolvable || !std::isfinite(initial_flight.fly_time)) {
        return std::nullopt;
    }

    double flight_time = initial_flight.fly_time;
    std::optional<auto_aim::TxSettlingReference> last_valid_reference;
    for (int iteration = 0; iteration < 10; ++iteration) {
        const auto hit_at = sample_at +
            std::chrono::duration_cast<Clock::duration>(
                std::chrono::duration<double>(flight_time));
        auto impact_target = target;
        impact_target.predict(hit_at);
        const auto impact_armors = impact_target.armor_xyza_list();
        const auto & armor = impact_armors[static_cast<std::size_t>(armor_id)];
        const tools::Trajectory updated_flight(
            bullet_speed, armor.head<2>().norm(), armor.z(),
            parameters.resistance, parameters.gravity);
        const double yaw = std::atan2(armor.y(), armor.x()) +
            parameters.yaw_offset_rad;
        if (updated_flight.unsolvable ||
            !std::isfinite(updated_flight.fly_time) ||
            !std::isfinite(yaw)) {
            return std::nullopt;
        }

        const bool converged =
            std::abs(updated_flight.fly_time - flight_time) < 0.001;
        last_valid_reference = auto_aim::TxSettlingReference{
            armor_id,
            std::remainder(yaw, 2.0 * std::acos(-1.0)),
            std::chrono::duration_cast<std::chrono::nanoseconds>(
                sample_at.time_since_epoch()).count(),
            std::chrono::duration_cast<std::chrono::nanoseconds>(
                hit_at.time_since_epoch()).count(),
            converged,
            iteration + 1,
            0.0,
            false};
        if (converged) {
            return last_valid_reference;
        }
        flight_time = updated_flight.fly_time;
    }
    // Aimer 达到十次上限后仍输出末轮有限角度；收敛标志单独供回放诊断。
    return last_valid_reference;
}

void add_fixed_armor_ballistic_yaw_velocity(
    const auto_aim::Target & target, double bullet_speed,
    std::chrono::steady_clock::time_point sample_at,
    const BallisticReplayParameters & parameters,
    auto_aim::TxSettlingReference & reference)
{
    using Clock = std::chrono::steady_clock;
    const auto offset = std::chrono::duration_cast<Clock::duration>(
        std::chrono::duration<double>(auto_aim::DT));
    const auto before_at = sample_at - offset;
    const auto after_at = sample_at + offset;
    // 两侧各自迭代命中时间，但始终固定同一物理板号；角度差按最短弧计算。
    const auto before = fixed_armor_ballistic_yaw(
        target, bullet_speed, reference.armor_id, before_at, parameters);
    const auto after = fixed_armor_ballistic_yaw(
        target, bullet_speed, reference.armor_id, after_at, parameters);
    const double interval_s =
        std::chrono::duration<double>(after_at - before_at).count();
    if (!before || !after || interval_s <= 0.0 ||
        before->armor_id != reference.armor_id ||
        after->armor_id != reference.armor_id) {
        return;
    }
    reference.yaw_velocity_rad_s = std::remainder(
        after->yaw_rad - before->yaw_rad, 2.0 * std::acos(-1.0)) / interval_s;
    reference.yaw_velocity_valid =
        std::isfinite(reference.yaw_velocity_rad_s);
}
}  // namespace

int main(int argc, char ** argv)
{
  if (argc < 4) {
    std::cerr << "Usage: planner_reference_jsonl_replay INPUT.jsonl "
                 "OUTPUT.jsonl CONFIG.yaml [MODE] [OPTIONS]\n"
                 "MODE includes SINGLE_YAW_OFFLINE_INTEGRATION, GIMBAL_PLANT, "
                 "and FEEDBACK_TIME_ALIGN_SHADOW. "
                 "Plant options: "
                 "--plant-natural-frequency-rad-s=14 "
                 "--plant-damping-ratio=1 "
                 "--plant-command-delay-ms=17 "
                 "--plant-yaw-max-rate-deg-s=360\n";
    return 2;
  }
  constexpr std::array<int, 3> kSettlingVelocityThresholdsDegS{5, 10, 15};
  std::string replay_mode = "A";
  bool trace_main_admm = false;
  int compare_main_yaw_frame = -1;
  int compare_main_yaw_bound_frame = -1;
  double main_yaw_alternate_bound = 0.0;
  int main_yaw_max_iterations = 0;
  bool trace_main_yaw_constraints = false;
  std::vector<double> main_yaw_rho_candidates;
  double main_yaw_rho_stateful = 1.0;
  bool main_yaw_rho_stateful_overridden = false;
  bool trace_tx_cache_ab = false;
  bool gimbal_plant_enabled = false;
  tools::GimbalPlant::Config gimbal_plant_config;
  try {
    for (int i = 4; i < argc; ++i) {
      const std::string arg = argv[i];
      if (arg == "A" || arg == "AB" || arg == "SETTLING_AB" ||
          arg == "SETTLING_ABC" || arg == "DUAL_YAW_AB" ||
          arg == "FIRE_GATE_SHADOW_AB" ||
          arg == "SINGLE_YAW_GATE_SHADOW" || arg == "GIMBAL_PLANT" ||
          arg == "FEEDBACK_TIME_ALIGN_SHADOW" ||
          arg == "SINGLE_YAW_OFFLINE_INTEGRATION") {
        replay_mode = arg;
        gimbal_plant_enabled = replay_mode == "GIMBAL_PLANT" ||
            replay_mode == "FEEDBACK_TIME_ALIGN_SHADOW";
      } else if (arg == "--trace-main-admm=1") {
        trace_main_admm = true;
      } else if (arg == "--trace-main-yaw-constraints=1") {
        trace_main_yaw_constraints = true;
      } else if (arg == "--trace-tx-cache-ab=1") {
        trace_tx_cache_ab = true;
      } else if (arg == "--gimbal-plant=1") {
        gimbal_plant_enabled = true;
      } else if (arg.rfind("--plant-natural-frequency-rad-s=", 0) == 0) {
        gimbal_plant_config.natural_frequency_rad_s = std::stod(
            arg.substr(std::string("--plant-natural-frequency-rad-s=").size()));
      } else if (arg.rfind("--plant-damping-ratio=", 0) == 0) {
        gimbal_plant_config.damping_ratio = std::stod(
            arg.substr(std::string("--plant-damping-ratio=").size()));
      } else if (arg.rfind("--plant-max-accel-rad-s2=", 0) == 0) {
        gimbal_plant_config.max_acceleration_rad_s2 = std::stod(
            arg.substr(std::string("--plant-max-accel-rad-s2=").size()));
      } else if (arg.rfind("--plant-yaw-max-rate-deg-s=", 0) == 0) {
        gimbal_plant_config.yaw_max_rate_rad_s = std::stod(
            arg.substr(std::string("--plant-yaw-max-rate-deg-s=").size())) * kDegToRad;
      } else if (arg.rfind("--plant-pitch-max-rate-deg-s=", 0) == 0) {
        gimbal_plant_config.pitch_max_rate_rad_s = std::stod(
            arg.substr(std::string("--plant-pitch-max-rate-deg-s=").size())) * kDegToRad;
      } else if (arg.rfind("--plant-command-delay-ms=", 0) == 0) {
        gimbal_plant_config.command_delay_s = std::stod(
            arg.substr(std::string("--plant-command-delay-ms=").size())) / 1000.0;
      } else if (arg.rfind("--plant-feedback-delay-ms=", 0) == 0) {
        gimbal_plant_config.feedback_delay_s = std::stod(
            arg.substr(std::string("--plant-feedback-delay-ms=").size())) / 1000.0;
      } else if (arg.rfind("--plant-feedback-noise-deg=", 0) == 0) {
        gimbal_plant_config.feedback_noise_stddev_rad = std::stod(
            arg.substr(std::string("--plant-feedback-noise-deg=").size())) * kDegToRad;
      } else if (arg.rfind("--plant-feedback-quantization-deg=", 0) == 0) {
        gimbal_plant_config.feedback_quantization_rad = std::stod(
            arg.substr(std::string("--plant-feedback-quantization-deg=").size())) * kDegToRad;
      } else if (arg.rfind("--plant-feedback-drop-every=", 0) == 0) {
        gimbal_plant_config.feedback_drop_every = std::stoull(
            arg.substr(std::string("--plant-feedback-drop-every=").size()));
      } else if (arg.rfind("--plant-random-seed=", 0) == 0) {
        gimbal_plant_config.random_seed = std::stoull(
            arg.substr(std::string("--plant-random-seed=").size()));
      } else if (arg.rfind("--compare-main-yaw-bound-frame=", 0) == 0) {
        compare_main_yaw_bound_frame = std::stoi(
          arg.substr(std::string("--compare-main-yaw-bound-frame=").size()));
      } else if (arg.rfind("--main-yaw-alternate-bound=", 0) == 0) {
        main_yaw_alternate_bound = std::stod(
          arg.substr(std::string("--main-yaw-alternate-bound=").size()));
      } else if (arg.rfind("--compare-main-yaw-frame=", 0) == 0) {
        compare_main_yaw_frame = std::stoi(arg.substr(25));
      } else if (arg.rfind("--main-yaw-max-iter=", 0) == 0) {
        main_yaw_max_iterations = std::stoi(arg.substr(20));
      } else if (arg.rfind("--main-yaw-rho-sweep=", 0) == 0) {
        main_yaw_rho_candidates = parse_rho_candidates(
          arg.substr(std::string("--main-yaw-rho-sweep=").size()));
      } else if (arg.rfind("--main-yaw-rho-stateful=", 0) == 0) {
        main_yaw_rho_stateful = std::stod(
          arg.substr(std::string("--main-yaw-rho-stateful=").size()));
        main_yaw_rho_stateful_overridden = true;
      } else {
        std::cerr << "Unknown replay option: " << arg << '\n';
        return 2;
      }
    }
  } catch (const std::exception &) {
    std::cerr << "Replay options contain an invalid numeric value.\n";
    return 2;
  }
  if (replay_mode != "A" && replay_mode != "AB" &&
      replay_mode != "SETTLING_AB" && replay_mode != "SETTLING_ABC" &&
      replay_mode != "DUAL_YAW_AB" && replay_mode != "FIRE_GATE_SHADOW_AB" &&
      replay_mode != "SINGLE_YAW_GATE_SHADOW" && replay_mode != "GIMBAL_PLANT" &&
      replay_mode != "FEEDBACK_TIME_ALIGN_SHADOW" &&
      replay_mode != "SINGLE_YAW_OFFLINE_INTEGRATION") {
    std::cerr << "Replay mode must be A, AB, SETTLING_AB, SETTLING_ABC, "
                 "DUAL_YAW_AB, FIRE_GATE_SHADOW_AB, SINGLE_YAW_GATE_SHADOW, "
                 "GIMBAL_PLANT, FEEDBACK_TIME_ALIGN_SHADOW, or "
                 "SINGLE_YAW_OFFLINE_INTEGRATION.\n";
    return 2;
  }
  const bool has_bound_frame = compare_main_yaw_bound_frame >= 0;
  const bool has_alternate_bound = main_yaw_alternate_bound > 0.0;
  if (compare_main_yaw_frame < -1 || compare_main_yaw_bound_frame < -1 ||
      main_yaw_max_iterations < 0 || !std::isfinite(main_yaw_alternate_bound) ||
      has_bound_frame != has_alternate_bound ||
      (compare_main_yaw_frame >= 0 && main_yaw_max_iterations > 0) ||
      (compare_main_yaw_frame >= 0 && has_bound_frame)) {
    std::cerr << "Choose one valid replay override and provide both bound-comparison options.\n";
    return 2;
  }
  const bool has_rho_sweep = !main_yaw_rho_candidates.empty();
  const bool single_yaw_offline_integration =
      replay_mode == "SINGLE_YAW_OFFLINE_INTEGRATION";
  const bool dual_yaw_ab = replay_mode == "DUAL_YAW_AB" ||
      single_yaw_offline_integration;
  const bool fire_gate_shadow_ab = replay_mode == "FIRE_GATE_SHADOW_AB";
  const bool feedback_time_align_shadow_enabled =
      replay_mode == "FEEDBACK_TIME_ALIGN_SHADOW";
  const bool single_yaw_gate_shadow =
      replay_mode == "SINGLE_YAW_GATE_SHADOW" ||
      (gimbal_plant_enabled && !single_yaw_offline_integration);
  if ((dual_yaw_ab || fire_gate_shadow_ab || single_yaw_gate_shadow) &&
      (trace_main_admm || trace_main_yaw_constraints || trace_tx_cache_ab ||
       compare_main_yaw_frame >= 0 || has_bound_frame ||
       main_yaw_max_iterations > 0 || has_rho_sweep)) {
    std::cerr << "Shadow replay modes do not combine with solver override or tracing options.\n";
    return 2;
  }
  if (trace_tx_cache_ab &&
      (replay_mode != "A" || trace_main_admm || trace_main_yaw_constraints ||
       compare_main_yaw_frame >= 0 || has_bound_frame || main_yaw_max_iterations > 0 ||
       has_rho_sweep)) {
    std::cerr << "TX cache A/B tracing must run alone in A mode.\n";
    return 2;
  }
  if (gimbal_plant_enabled && replay_mode != "GIMBAL_PLANT" &&
      replay_mode != "FEEDBACK_TIME_ALIGN_SHADOW" &&
      !single_yaw_offline_integration) {
    std::cerr << "--gimbal-plant=1 is only valid with GIMBAL_PLANT, "
                 "FEEDBACK_TIME_ALIGN_SHADOW, or "
                 "SINGLE_YAW_OFFLINE_INTEGRATION mode.\n";
    return 2;
  }
  if (gimbal_plant_enabled &&
      (trace_main_admm || trace_main_yaw_constraints || trace_tx_cache_ab ||
       compare_main_yaw_frame >= 0 || has_bound_frame ||
       main_yaw_max_iterations > 0 || has_rho_sweep)) {
    std::cerr << "GIMBAL_PLANT mode runs without solver comparison overrides.\n";
    return 2;
  }
  if (main_yaw_rho_stateful_overridden && !has_rho_sweep) {
    std::cerr << "--main-yaw-rho-stateful requires --main-yaw-rho-sweep.\n";
    return 2;
  }
  if (has_rho_sweep &&
      (replay_mode != "A" || trace_main_admm || trace_main_yaw_constraints ||
       compare_main_yaw_frame >= 0 || has_bound_frame || main_yaw_max_iterations > 0)) {
    std::cerr << "Main Yaw rho sweep must run alone in A mode; it uses 120 iterations.\n";
    return 2;
  }

  std::ifstream input(argv[1]);
  std::ofstream output(argv[2]);
  if (!input || !output) {
    std::cerr << "Failed to open input or output JSONL.\n";
    return 1;
  }

  BallisticReplayParameters ballistic_parameters;
  if (replay_mode == "SETTLING_AB" || replay_mode == "SETTLING_ABC") {
    const auto yaml = tools::load(argv[3]);
    ballistic_parameters.yaw_offset_rad =
        tools::read<double>(yaml, "yaw_offset") / 57.3;
    ballistic_parameters.resistance =
        yaml["ballistic_resistance"].IsDefined()
            ? yaml["ballistic_resistance"].as<double>() : 0.092;
    ballistic_parameters.gravity =
        yaml["ballistic_gravity"].IsDefined()
            ? yaml["ballistic_gravity"].as<double>() : 9.7833;
  }
  double shadow_fire_threshold_rad = 0.0;
  double shadow_feedback_threshold_rad = 0.0;
  if (fire_gate_shadow_ab || single_yaw_gate_shadow ||
      single_yaw_offline_integration) {
    const auto yaml = tools::load(argv[3]);
    shadow_fire_threshold_rad = tools::read<double>(yaml, "fire_thresh");
    shadow_feedback_threshold_rad = yaml["planner_fire_alignment_thresh_rad"].IsDefined()
        ? yaml["planner_fire_alignment_thresh_rad"].as<double>()
        : shadow_fire_threshold_rad;
  }
  auto_aim::Planner planner(argv[3]);
  auto_aim::Planner current_state_planner(argv[3]);
  std::unique_ptr<tools::GimbalPlant> gimbal_plant;
  if (gimbal_plant_enabled) {
    gimbal_plant = std::make_unique<tools::GimbalPlant>(gimbal_plant_config);
  }
  current_state_planner.set_main_mpc_iteration_trace_enabled(trace_main_admm);
  current_state_planner.set_main_yaw_constraint_trace_enabled(
    trace_main_yaw_constraints);
  if (has_rho_sweep) {
    current_state_planner.set_main_yaw_rho_sweep_for_replay(
      main_yaw_rho_candidates, main_yaw_rho_stateful);
  }
  if (main_yaw_max_iterations > 0) {
    current_state_planner.set_main_yaw_max_iterations_for_replay(
      main_yaw_max_iterations);
  }
  // 集成 B 真实不分配主 Yaw；旧 DUAL_YAW_AB 仍保留三求解器并仅跳过单帧求解。
  std::unique_ptr<auto_aim::Planner> skipped_main_yaw_planner;
  if (single_yaw_offline_integration) {
    skipped_main_yaw_planner = std::make_unique<auto_aim::Planner>(
        argv[3], auto_aim::TxReplayOptions{},
        auto_aim::PlannerMode::tx_pitch_only);
    if (skipped_main_yaw_planner->has_main_yaw_solver() ||
        !skipped_main_yaw_planner->has_tx_yaw_solver() ||
        !skipped_main_yaw_planner->has_pitch_solver()) {
      throw std::runtime_error("single Yaw integration solver layout mismatch");
    }
  } else if (dual_yaw_ab) {
    skipped_main_yaw_planner =
        std::make_unique<auto_aim::Planner>(argv[3]);
    skipped_main_yaw_planner->set_main_yaw_solver_skipped_for_replay(true);
  }
  // B 组只推进独立 TX 状态与 ADMM 工作区，主 Planner 参考始终复用 A 组结果。
  std::unique_ptr<auto_aim::Planner> aimer_confirmed_tx_planner;
  if (replay_mode == "AB") {
    aimer_confirmed_tx_planner = std::make_unique<auto_aim::Planner>(argv[3]);
  }
  // 两套 TX 各自保留跨帧状态；主 Planner 的本帧结果只计算一次并复制。
  std::unique_ptr<auto_aim::Planner> ballistic_settling_tx_planner;
  if (replay_mode == "SETTLING_AB" || replay_mode == "SETTLING_ABC") {
    auto_aim::TxReplayOptions options;
    options.ballistic_settling_exit_for_replay = true;
    ballistic_settling_tx_planner =
        std::make_unique<auto_aim::Planner>(argv[3], options);
  }
  // C 的三套 TX 状态和 ADMM 工作区独立跨帧推进，只共享主 Planner 结果。
  std::array<std::unique_ptr<auto_aim::Planner>, 3>
      velocity_settling_tx_planners;
  if (replay_mode == "SETTLING_ABC") {
      for (std::size_t i = 0;
           i < kSettlingVelocityThresholdsDegS.size(); ++i) {
          auto_aim::TxReplayOptions options;
          options.ballistic_settling_exit_for_replay = true;
          options.ballistic_settling_velocity_threshold_rad_s_for_replay =
              kSettlingVelocityThresholdsDegS[i] * kDegToRad;
          velocity_settling_tx_planners[i] =
              std::make_unique<auto_aim::Planner>(argv[3], options);
      }
  }
  auto_aim::Aimer preview_aimer(argv[3]);
  std::optional<std::chrono::steady_clock::time_point> previous_feedback_at;
  std::optional<std::uint64_t> previous_generation;
  bool observed_nonzero_armor_id = false;
  double previous_feedback_yaw = 0.0;
  double previous_feedback_pitch = 0.0;
  double estimated_yaw_rate = 0.0;
  double estimated_pitch_rate = 0.0;
  std::optional<tools::GimbalPlant::Clock::time_point> previous_plant_at;
  std::optional<tools::GimbalPlant::Clock::time_point> plant_start_at;
  std::uint64_t plant_feedback_index = 0;
  std::size_t plant_command_count = 0;
  std::size_t plant_feedback_drop_count = 0;
  std::optional<tools::GimbalPlant::Clock::time_point>
      plant_feedback_dropout_started_at;
  std::vector<double> plant_feedback_recovery_ms;
  double plant_feedback_recovery_this_frame_ms =
      std::numeric_limits<double>::quiet_NaN();
  std::size_t plant_nonmonotonic_time_count = 0;
  double plant_min_frame_dt_s = std::numeric_limits<double>::infinity();
  double plant_max_frame_dt_s = 0.0;
  double plant_first_yaw_rad = 0.0;
  double plant_min_yaw_rad = std::numeric_limits<double>::infinity();
  double plant_max_yaw_rad = -std::numeric_limits<double>::infinity();
  std::vector<double> plant_tx_yaw_error_deg;
  std::vector<double> plant_tx_pitch_error_deg;
  std::vector<double> plant_tracking_yaw_error_deg;
  std::vector<double> plant_switching_target_error_deg;
  std::vector<double> plant_a_allowed_target_error_deg;
  std::vector<double> plant_b_allowed_target_error_deg;
  std::size_t plant_a_full_allowed = 0;
  std::size_t plant_b_full_allowed = 0;
  std::size_t feedback_time_align_frames = 0;
  std::size_t feedback_time_align_valid_frames = 0;
  std::size_t feedback_time_align_common_gate_frames = 0;
  std::size_t feedback_time_align_fresh_frames = 0;
  std::size_t feedback_time_align_stale_frames = 0;
  std::size_t feedback_time_align_plan_fire_mismatches = 0;
  std::size_t feedback_time_align_a_false_allow = 0;
  std::size_t feedback_time_align_b_false_allow = 0;
  std::size_t feedback_time_align_a_false_reject = 0;
  std::size_t feedback_time_align_b_false_reject = 0;
  FireGateOutcomeCounts feedback_time_align_gate_counts;
  Json feedback_time_align_plan_fire_mismatch_frames = Json::array();
  std::vector<double> feedback_time_align_age_ms;
  std::vector<double> feedback_time_align_raw_error_deg;
  std::vector<double> feedback_time_align_aligned_error_deg;
  std::vector<double> feedback_time_align_prediction_yaw_error_deg;
  std::vector<double> feedback_time_align_prediction_pitch_error_deg;
  std::vector<double> feedback_time_align_prediction_error_deg;
  std::vector<double> feedback_time_align_truth_error_deg;
  std::string line;
  std::size_t line_number = 0;
  std::size_t replayed = 0;
  std::size_t skipped = 0;
  std::size_t rho_sweep_frames = 0;
  std::size_t rho_sweep_missing_frames = 0;
  bool tx_cache_ab_first_captured = false;
  std::size_t tx_cache_ab_captured_frames = 0;
  std::optional<bool> input_enable_tx;
  std::optional<bool> input_enable_fire;
  std::optional<bool> input_gimbal_sweep_enabled;
  std::size_t fire_gate_shadow_frames = 0;
  FireGateOutcomeCounts fire_gate_full_counts;
  FireGateOutcomeCounts fire_gate_pre_feedback_counts;
  FireGateOutcomeCounts fire_gate_command_counts;
  FireGateOutcomeCounts fire_gate_send_counts;
  std::size_t fire_gate_pre_feedback_b_only_due_to_yaw = 0;
  std::array<std::size_t, 8> fire_gate_pre_feedback_b_only_by_tx_path{};
  std::size_t single_yaw_gate_frames = 0;
  std::size_t single_yaw_plan_fire_checked = 0;
  std::size_t single_yaw_plan_fire_mismatches = 0;
  Json single_yaw_plan_fire_mismatch_frames = Json::array();
  FireGateOutcomeCounts single_yaw_pre_feedback_counts;
  FireGateOutcomeCounts single_yaw_full_counts;
  FireGateOutcomeCounts single_yaw_command_counts;
  FireGateOutcomeCounts single_yaw_send_counts;
  std::array<std::size_t, 8> single_yaw_candidate_by_tx_path{};
  std::array<std::size_t, 8> single_yaw_pre_feedback_b_only_by_tx_path{};
  std::array<std::size_t, 8> single_yaw_full_b_only_by_tx_path{};
  std::size_t single_yaw_pre_feedback_b_only_due_to_yaw = 0;
  std::size_t single_yaw_candidate_pre_feedback_with_control_false = 0;
  std::size_t single_yaw_candidate_full_with_control_false = 0;
  std::size_t single_yaw_pre_feedback_b_only_with_spike = 0;
  std::array<std::size_t, 8> single_yaw_frames_by_tx_path{};
  std::size_t single_yaw_integration_frames = 0;
  std::size_t single_yaw_integration_reference_matches = 0;
  std::size_t single_yaw_integration_skip_contract_matches = 0;
  std::size_t single_yaw_integration_output_matches = 0;
  std::size_t single_yaw_integration_tx_solver_matches = 0;
  std::size_t single_yaw_integration_tx_residuals_comparable = 0;
  std::size_t single_yaw_integration_tx_residual_matches = 0;
  std::size_t single_yaw_integration_pitch_output_matches = 0;
  std::size_t single_yaw_integration_pitch_solver_matches = 0;
  std::size_t single_yaw_integration_mismatches = 0;
  Json single_yaw_integration_first_mismatch_frame = nullptr;
  FireGateOutcomeCounts single_yaw_integration_pre_feedback_counts;
  FireGateOutcomeCounts single_yaw_integration_full_counts;
  FireGateOutcomeCounts single_yaw_integration_command_counts;
  FireGateOutcomeCounts single_yaw_integration_send_counts;
  std::array<std::size_t, 8> single_yaw_integration_candidate_by_tx_path{};
  std::array<std::size_t, 8>
      single_yaw_integration_pre_feedback_b_only_by_tx_path{};
  std::array<std::size_t, 8> single_yaw_integration_full_b_only_by_tx_path{};
  std::size_t single_yaw_integration_pre_feedback_b_only_control_false = 0;
  std::size_t single_yaw_integration_full_b_only_control_false = 0;
  std::array<std::vector<double>, 6> single_yaw_integration_output_deltas_deg;
  while (std::getline(input, line)) {
    ++line_number;
    if (line.empty()) continue;
    const Json row = Json::parse(line);
    if (line_number == 1) {
      input_enable_tx = json_flag(row, "enable_tx");
      input_enable_fire = json_flag(row, "enable_fire");
      input_gimbal_sweep_enabled = json_flag(row, "gimbal_sweep_enabled");
      Json header{
        {"event", "planner_reference_replay"},
        {"source_path", argv[1]},
        {"config_path", argv[3]},
        {"target_model", "four_plate_standard"},
        {"main_yaw_max_iter_override", main_yaw_max_iterations},
        {"main_yaw_comparison_frame", compare_main_yaw_frame},
        {"main_yaw_constraint_trace", trace_main_yaw_constraints},
        {"main_yaw_rho_sweep_enabled", has_rho_sweep},
        {"main_yaw_rho_candidates", main_yaw_rho_candidates},
        {"main_yaw_rho_stateful", has_rho_sweep
          ? Json(main_yaw_rho_stateful) : Json(nullptr)},
        {"main_yaw_rho_max_iterations", has_rho_sweep ? 120 : 0},
        {"main_yaw_bound_comparison_frame", compare_main_yaw_bound_frame},
        {"main_yaw_alternate_bound_rad_s2", main_yaw_alternate_bound},
        {"main_yaw_skip_reference_tolerance", dual_yaw_ab ? 1e-7 : 0.0},
        {"main_yaw_skip_status", dual_yaw_ab ? -2 : 0},
        {"single_yaw_offline_integration_enabled",
            single_yaw_offline_integration},
        {"single_yaw_offline_integration_solver_layout",
            single_yaw_offline_integration
                ? Json("TX Yaw + Pitch; main Yaw not allocated") : Json(nullptr)},
        {"single_yaw_offline_integration_scope",
            single_yaw_offline_integration
                ? Json("offline only; A drives optional Plant; shared simulated feedback; Plan::fire unchanged")
                : Json(nullptr)},
        {"single_yaw_offline_integration_gimbal_plant_driven_by",
            single_yaw_offline_integration && gimbal_plant_enabled
                ? Json("full_planner_A") : Json(nullptr)},
        {"single_yaw_offline_integration_state_tolerance_rad",
            single_yaw_offline_integration ? Json(1e-9) : Json(nullptr)},
        {"single_yaw_offline_integration_tx_residual_tolerance",
            single_yaw_offline_integration ? Json(1e-7) : Json(nullptr)},
        {"tx_cache_ab_trace_enabled", trace_tx_cache_ab},
        {"tx_cache_ab_fixed_frames", {15, 100}},
        {"tx_cache_ab_first_solver_frame", trace_tx_cache_ab
          ? Json("first TX MPC solve encountered") : Json(nullptr)},
        {"fire_gate_shadow_enabled", fire_gate_shadow_ab},
        {"fire_gate_shadow_scope", fire_gate_shadow_ab
          ? Json("diagnostic only; main Yaw MPC still runs; Plan::fire unchanged")
          : Json(nullptr)},
        {"source_enable_tx", json_optional_flag(input_enable_tx)},
        {"source_enable_fire", json_optional_flag(input_enable_fire)},
        {"source_gimbal_sweep_enabled",
          json_optional_flag(input_gimbal_sweep_enabled)},
        {"fire_gate_shadow_fire_threshold_rad", fire_gate_shadow_ab
          ? Json(shadow_fire_threshold_rad) : Json(nullptr)},
        {"fire_gate_shadow_feedback_threshold_rad", fire_gate_shadow_ab
          ? Json(shadow_feedback_threshold_rad) : Json(nullptr)},
        {"single_yaw_gate_shadow_enabled", single_yaw_gate_shadow},
        {"single_yaw_gate_shadow_scope", single_yaw_gate_shadow
          ? Json("diagnostic only; main Yaw MPC and Plan::fire unchanged")
          : Json(nullptr)},
        {"single_yaw_gate_shadow_fire_threshold_rad", single_yaw_gate_shadow
          ? Json(shadow_fire_threshold_rad) : Json(nullptr)},
        {"single_yaw_gate_shadow_feedback_threshold_rad",
          single_yaw_gate_shadow
            ? Json(shadow_feedback_threshold_rad) : Json(nullptr)},
        {"gimbal_plant_enabled", gimbal_plant_enabled},
        {"feedback_time_align_shadow_enabled",
            feedback_time_align_shadow_enabled},
        {"feedback_time_align_shadow_scope",
            feedback_time_align_shadow_enabled
                ? Json("offline only; GimbalPlant feedback; Plan::fire unchanged")
                : Json(nullptr)},
        {"feedback_time_align_reference_time_basis",
            feedback_time_align_shadow_enabled
                ? Json("decision time; ballistic target prediction retains flight time")
                : Json(nullptr)},
        {"feedback_time_align_expected_fire_time_model_available", false},
        {"feedback_time_align_uncertainty_margin_applied", false},
        {"gimbal_plant_model", gimbal_plant_enabled
          ? Json("saturated second-order yaw/pitch servo; 1 ms semi-implicit integration")
          : Json(nullptr)},
        {"plant_natural_frequency_rad_s", gimbal_plant_enabled
          ? Json(gimbal_plant_config.natural_frequency_rad_s) : Json(nullptr)},
        {"plant_damping_ratio", gimbal_plant_enabled
          ? Json(gimbal_plant_config.damping_ratio) : Json(nullptr)},
        {"plant_max_acceleration_rad_s2", gimbal_plant_enabled
          ? Json(gimbal_plant_config.max_acceleration_rad_s2) : Json(nullptr)},
        {"plant_yaw_max_rate_deg_s", gimbal_plant_enabled
          ? Json(gimbal_plant_config.yaw_max_rate_rad_s * kRadToDeg) : Json(nullptr)},
        {"plant_pitch_max_rate_deg_s", gimbal_plant_enabled
          ? Json(gimbal_plant_config.pitch_max_rate_rad_s * kRadToDeg) : Json(nullptr)},
        {"plant_command_delay_ms", gimbal_plant_enabled
          ? Json(gimbal_plant_config.command_delay_s * 1000.0) : Json(nullptr)},
        {"plant_feedback_delay_ms", gimbal_plant_enabled
          ? Json(gimbal_plant_config.feedback_delay_s * 1000.0) : Json(nullptr)},
        {"plant_feedback_noise_stddev_deg", gimbal_plant_enabled
          ? Json(gimbal_plant_config.feedback_noise_stddev_rad * kRadToDeg) : Json(nullptr)},
        {"plant_feedback_quantization_deg", gimbal_plant_enabled
          ? Json(gimbal_plant_config.feedback_quantization_rad * kRadToDeg) : Json(nullptr)},
        {"plant_feedback_drop_every", gimbal_plant_enabled
          ? Json(gimbal_plant_config.feedback_drop_every) : Json(nullptr)},
        {"plant_random_seed", gimbal_plant_enabled
          ? Json(gimbal_plant_config.random_seed) : Json(nullptr)},
        {"plant_feedback_velocity_source", gimbal_plant_enabled
          ? Json("delayed noisy/quantized angle difference with existing 20 ms LPF")
          : Json(nullptr)},
        {"replay_mode", replay_mode},
        {"settling_ab_reference",
          replay_mode == "SETTLING_AB" || replay_mode == "SETTLING_ABC"
          ? Json("tx_prepare_at + 20 ms + fixed-ID iterated flight")
          : Json(nullptr)}};
      if (replay_mode == "SETTLING_ABC") {
          header["settling_c_velocity_thresholds_deg_s"] =
              kSettlingVelocityThresholdsDegS;
          header["settling_c_velocity_center_step_ms"] =
              auto_aim::DT * 1000.0;
      }
      output << header.dump() << '\n';
      continue;
    }
    if (row.value("event", std::string()) != "frame") continue;
    if (!row.value("planner_attempted", false) ||
        !row.contains("capture_steady_ns") ||
        !row.contains("planner_start_steady_ns")) {
      ++skipped;
      continue;
    }

    try {
      const std::uint64_t generation = row.value("tracker_generation", std::uint64_t{0});
      if (!previous_generation || *previous_generation != generation) {
        observed_nonzero_armor_id = false;
      }
      previous_generation = generation;
      observed_nonzero_armor_id = observed_nonzero_armor_id ||
        row.value("tracker_last_armor_id", 0) != 0;
      auto target = auto_aim::Target::from_prediction_state(
        tracker_state(row), auto_aim::ArmorName::one, 4,
        steady_time(row.at("capture_steady_ns").get<std::int64_t>()));
      target.jumped = observed_nonzero_armor_id;
      // 运行入口给 Aimer 和 Planner 共用速度副本；重建候选时也保留该输入差异。
      auto prediction_state = tracker_state(row);
      prediction_state[1] = row.value("aim_prediction_vx_mps", prediction_state[1]);
      prediction_state[3] = row.value("aim_prediction_vy_mps", prediction_state[3]);
      auto control_target = auto_aim::Target::from_prediction_state(
        prediction_state, auto_aim::ArmorName::one, 4,
        steady_time(row.at("capture_steady_ns").get<std::int64_t>()));
      control_target.jumped = observed_nonzero_armor_id;
      target.predict(steady_time(
        row.at("planner_start_steady_ns").get<std::int64_t>()));
      control_target.predict(steady_time(
        row.at("planner_start_steady_ns").get<std::int64_t>()));
      const auto planning_at = steady_time(
        row.at("planner_start_steady_ns").get<std::int64_t>());
      // 两组使用同一发送时刻；旧日志缺字段时按记录的规划延迟重建。
      const auto tx_prepare_at = row.contains("planner_tx_prepare_steady_ns")
        ? steady_time(row.at("planner_tx_prepare_steady_ns").get<std::int64_t>())
        : planning_at + std::chrono::duration_cast<
            std::chrono::steady_clock::duration>(std::chrono::duration<double, std::milli>(
              row.value("latency_planner_ms", 0.0)));
      double feedback_yaw = row.at("rx_feedback_yaw_deg").get<double>() * kDegToRad;
      double feedback_pitch = row.at("rx_feedback_pitch_deg").get<double>() * kDegToRad;
      auto feedback_sample_at = planning_at;
      bool feedback_sample_fresh = true;
      if (gimbal_plant_enabled) {
        if (!gimbal_plant) throw std::logic_error("GimbalPlant is unavailable");
        if (!previous_plant_at) {
          gimbal_plant->initialize(feedback_yaw, feedback_pitch, planning_at);
          plant_start_at = planning_at;
          plant_first_yaw_rad = feedback_yaw;
        } else {
          const double frame_dt = std::chrono::duration<double>(
              planning_at - *previous_plant_at).count();
          if (frame_dt < 0.0) {
            ++plant_nonmonotonic_time_count;
            throw std::invalid_argument("GimbalPlant replay timestamps went backwards");
          }
          if (frame_dt > 0.0) {
            plant_min_frame_dt_s = std::min(plant_min_frame_dt_s, frame_dt);
            plant_max_frame_dt_s = std::max(plant_max_frame_dt_s, frame_dt);
          }
        }
        gimbal_plant->advance_to(planning_at);
        previous_plant_at = planning_at;
        const auto simulated_feedback = gimbal_plant->feedback_at(
            planning_at, ++plant_feedback_index);
        feedback_yaw = simulated_feedback.yaw_rad;
        feedback_pitch = simulated_feedback.pitch_rad;
        feedback_sample_at = simulated_feedback.source_at;
        feedback_sample_fresh = simulated_feedback.fresh;
        if (!feedback_sample_fresh) {
          ++plant_feedback_drop_count;
          if (!plant_feedback_dropout_started_at) {
            plant_feedback_dropout_started_at = planning_at;
          }
        } else if (plant_feedback_dropout_started_at) {
          plant_feedback_recovery_this_frame_ms =
              std::chrono::duration<double, std::milli>(
                  planning_at - *plant_feedback_dropout_started_at).count();
          plant_feedback_recovery_ms.push_back(
              plant_feedback_recovery_this_frame_ms);
          plant_feedback_dropout_started_at.reset();
        }
      }
      // 速度只由反馈角度差分得到；丢包期间保持估值，恢复后使用实际样本间隔。
      if (feedback_sample_fresh) {
        if (previous_feedback_at) {
          const double dt = std::chrono::duration<double>(
            feedback_sample_at - *previous_feedback_at).count();
          if (dt >= 0.002 && dt <= 0.1) {
            const double alpha = -std::expm1(-dt / 0.02);
            const double yaw_rate = std::remainder(
              feedback_yaw - previous_feedback_yaw, 2.0 * std::acos(-1.0)) / dt;
            const double pitch_rate = (feedback_pitch - previous_feedback_pitch) / dt;
            estimated_yaw_rate += alpha * (yaw_rate - estimated_yaw_rate);
            estimated_pitch_rate += alpha * (pitch_rate - estimated_pitch_rate);
          } else if (dt > 0.1) {
            estimated_yaw_rate = 0.0;
            estimated_pitch_rate = 0.0;
          }
        }
        previous_feedback_at = feedback_sample_at;
        previous_feedback_yaw = feedback_yaw;
        previous_feedback_pitch = feedback_pitch;
      }
      auto plan = auto_aim::Plan{};
      if (!dual_yaw_ab && !gimbal_plant_enabled) {
        plan = planner.plan(
          target, row.at("aim_bullet_speed_mps").get<double>());
      }
      const auto_aim::PlannerState feedback_state{
        feedback_yaw, estimated_yaw_rate,
        feedback_pitch, estimated_pitch_rate};
      auto_aim::SwitchPreview switch_preview{};
      const int current_frame = row.value("frame", -1);
      current_state_planner.set_main_yaw_iteration_comparison_limit(
        current_frame == compare_main_yaw_frame ? 120 : 0);
      current_state_planner.set_main_yaw_bound_comparison_for_replay(
        current_frame == compare_main_yaw_bound_frame ? main_yaw_alternate_bound : 0.0);
      auto current_plan = current_state_planner.plan(
        control_target, row.at("aim_bullet_speed_mps").get<double>(),
        feedback_state, row.at("aim_armor_id").get<int>(),
        &preview_aimer, &switch_preview);
      auto skipped_main_yaw_plan = auto_aim::Plan{};
      auto_aim::SwitchPreview skipped_main_yaw_preview{};
      bool main_yaw_skip_reference_match = !dual_yaw_ab;
      if (skipped_main_yaw_planner) {
        skipped_main_yaw_plan = skipped_main_yaw_planner->plan(
          control_target, row.at("aim_bullet_speed_mps").get<double>(),
          feedback_state, row.at("aim_armor_id").get<int>(),
          &preview_aimer, &skipped_main_yaw_preview);
        main_yaw_skip_reference_match = dual_yaw_reference_matches(
              current_plan, switch_preview,
              skipped_main_yaw_plan, skipped_main_yaw_preview);
        if (!main_yaw_skip_reference_match) {
          if (single_yaw_offline_integration) {
            output << Json{
                {"event", "single_yaw_offline_integration_reference_mismatch"},
                {"frame", row.value("frame", -1)},
                {"main_yaw_skip_reference_match", false}}
                .dump() << '\n';
          }
          std::cerr << "main_yaw_skip_reference_match=false frame="
                    << row.value("frame", -1) << '\n';
          return 3;
        }
        if (single_yaw_offline_integration) {
          ++single_yaw_integration_reference_matches;
        }
      }
      const auto & diagnostic_plan =
          (dual_yaw_ab || fire_gate_shadow_ab || single_yaw_gate_shadow ||
           gimbal_plant_enabled)
            ? current_plan : plan;
      // 各组复制同一主 Planner 结果，分别推进独立 TX 状态。
      auto preview_plan = current_plan;
      auto aimer_confirmed_plan = current_plan;
      auto ballistic_settling_plan = current_plan;
      auto skipped_main_yaw_tx_plan = skipped_main_yaw_plan;
      std::vector<auto_aim::Plan> velocity_settling_plans;
      if (replay_mode == "SETTLING_ABC") {
          velocity_settling_plans.assign(
              kSettlingVelocityThresholdsDegS.size(), current_plan);
      }
      std::optional<auto_aim::TxSettlingReference> selected_ballistic_reference;
      Json ballistic_yaw_deg_by_armor = Json::array();
      Json ballistic_hit_steady_ns_by_armor = Json::array();
      Json tx_sample_steady_ns = nullptr;
      if (ballistic_settling_tx_planner) {
        const auto sample_at = tx_prepare_at +
            std::chrono::duration_cast<std::chrono::steady_clock::duration>(
                std::chrono::duration<double>(2.0 * auto_aim::DT));
        tx_sample_steady_ns =
            std::chrono::duration_cast<std::chrono::nanoseconds>(
                sample_at.time_since_epoch()).count();
        const auto armor_count = control_target.armor_xyza_list().size();
        for (std::size_t id = 0; id < armor_count; ++id) {
          const auto reference = fixed_armor_ballistic_yaw(
              control_target, row.at("aim_bullet_speed_mps").get<double>(),
              static_cast<int>(id), sample_at, ballistic_parameters);
          ballistic_yaw_deg_by_armor.push_back(reference
              ? Json(reference->yaw_rad * kRadToDeg) : Json(nullptr));
          ballistic_hit_steady_ns_by_armor.push_back(reference
              ? Json(reference->hit_steady_ns) : Json(nullptr));
          if (reference &&
              static_cast<int>(id) == row.at("aim_armor_id").get<int>()) {
            selected_ballistic_reference = reference;
          }
        }
        if (replay_mode == "SETTLING_ABC" &&
            selected_ballistic_reference) {
            add_fixed_armor_ballistic_yaw_velocity(
                control_target,
                row.at("aim_bullet_speed_mps").get<double>(),
                sample_at, ballistic_parameters,
                *selected_ballistic_reference);
        }
      }
      preview_plan.tx_cache_ab_requested = trace_tx_cache_ab &&
        (!tx_cache_ab_first_captured || current_frame == 15 || current_frame == 100);
      preview_plan.tx_cache_ab_frame = current_frame;
      preview_plan.tx_cache_ab_target_armor_id = current_plan.diagnostic_valid
        ? current_plan.planner_target_armor_id : -1;
      preview_plan.tx_cache_ab_aimer_armor_id = row.value("aim_armor_id", -1);
      current_state_planner.prepare_control_yaw(
        preview_plan, generation,
        row.at("aim_armor_id").get<int>(), feedback_state,
        tx_prepare_at, &switch_preview, planning_at,
        replay_mode == "SETTLING_ABC" && selected_ballistic_reference
            ? &*selected_ballistic_reference : nullptr);
      bool main_yaw_skip_contract_match = !dual_yaw_ab;
      if (skipped_main_yaw_planner) {
        skipped_main_yaw_planner->prepare_control_yaw(
          skipped_main_yaw_tx_plan, generation,
          row.at("aim_armor_id").get<int>(), feedback_state,
          tx_prepare_at, &skipped_main_yaw_preview, planning_at);
        const bool skipped_status_matches =
            skipped_main_yaw_tx_plan.main_yaw_solver_skipped &&
            skipped_main_yaw_tx_plan.yaw_solver_status == -2 &&
            skipped_main_yaw_tx_plan.yaw_solver_iterations == 0 &&
            !skipped_main_yaw_tx_plan.solver_converged &&
            !skipped_main_yaw_tx_plan.fire;
        const bool allocation_matches = single_yaw_offline_integration
            ? (!skipped_main_yaw_planner->has_main_yaw_solver() &&
               !skipped_main_yaw_tx_plan.main_yaw_solver_present)
            : (skipped_main_yaw_planner->has_main_yaw_solver() &&
               skipped_main_yaw_tx_plan.main_yaw_solver_present &&
               skipped_main_yaw_tx_plan.main_yaw_solver_skipped_for_replay);
        main_yaw_skip_contract_match =
            skipped_status_matches && allocation_matches;
        if (!main_yaw_skip_contract_match) {
          if (single_yaw_offline_integration) {
            output << Json{
                {"event", "single_yaw_offline_integration_skip_contract_failure"},
                {"frame", row.value("frame", -1)},
                {"main_yaw_solver_present",
                    skipped_main_yaw_tx_plan.main_yaw_solver_present},
                {"main_yaw_solver_skipped",
                    skipped_main_yaw_tx_plan.main_yaw_solver_skipped},
                {"main_yaw_solver_skipped_for_replay",
                    skipped_main_yaw_tx_plan.main_yaw_solver_skipped_for_replay},
                {"main_yaw_solver_status",
                    skipped_main_yaw_tx_plan.yaw_solver_status},
                {"main_yaw_solver_iterations",
                    skipped_main_yaw_tx_plan.yaw_solver_iterations},
                {"solver_converged", skipped_main_yaw_tx_plan.solver_converged},
                {"plan_fire", skipped_main_yaw_tx_plan.fire}}
                .dump() << '\n';
          }
          std::cerr << "main_yaw_skip_contract_failed frame="
                    << row.value("frame", -1) << '\n';
          return 4;
        }
        if (single_yaw_offline_integration) {
          ++single_yaw_integration_skip_contract_matches;
        }
      }
      if (aimer_confirmed_tx_planner) {
        aimer_confirmed_tx_planner->prepare_control_yaw(
          aimer_confirmed_plan, generation,
          row.at("aim_armor_id").get<int>(), feedback_state,
          tx_prepare_at, nullptr, planning_at);
      }
      if (ballistic_settling_tx_planner) {
        ballistic_settling_tx_planner->prepare_control_yaw(
          ballistic_settling_plan, generation,
          row.at("aim_armor_id").get<int>(), feedback_state,
          tx_prepare_at, &switch_preview, planning_at,
          selected_ballistic_reference
              ? &*selected_ballistic_reference : nullptr);
      }
      for (std::size_t i = 0; i < velocity_settling_plans.size(); ++i) {
          velocity_settling_tx_planners[i]->prepare_control_yaw(
              velocity_settling_plans[i], generation,
              row.at("aim_armor_id").get<int>(), feedback_state,
              tx_prepare_at, &switch_preview, planning_at,
              selected_ballistic_reference
                  ? &*selected_ballistic_reference : nullptr);
      }
      if (preview_plan.tx_cache_ab) {
        tx_cache_ab_first_captured = true;
        ++tx_cache_ab_captured_frames;
      }

      auto policy_diagnostics = [&](const auto & policy_plan) {
        Json diagnostics{
          {"planner_target_armor_id", policy_plan.diagnostic_valid
            ? Json(policy_plan.planner_target_armor_id) : Json(nullptr)},
          {"tx_yaw_deg", policy_plan.tx_yaw_valid
            ? Json(policy_plan.tx_yaw * kRadToDeg) : Json(nullptr)},
          {"tx_yaw_velocity_deg_s", policy_plan.tx_yaw_valid
            ? Json(policy_plan.tx_yaw_vel_rad_s * kRadToDeg) : Json(nullptr)},
          {"tx_yaw_acceleration_deg_s2", policy_plan.tx_yaw_valid
            ? Json(policy_plan.tx_yaw_acc_rad_s2 * kRadToDeg) : Json(nullptr)},
          {"tx_execution_path", tx_execution_path_name(policy_plan.tx_execution_path)},
          {"tx_phase", policy_plan.tx_timeline_phase},
          {"tx_settling_after_switch",
            policy_plan.tx_settling_after_switch ? 1 : 0},
          {"tx_settling_exited", policy_plan.tx_settling_exited ? 1 : 0},
          {"tx_settling_ballistic_reference_valid",
            policy_plan.tx_settling_ballistic_reference_valid ? 1 : 0},
          {"tx_settling_ballistic_reference_used",
            policy_plan.tx_settling_ballistic_reference_used ? 1 : 0},
          {"tx_to_planner_error_deg", policy_plan.tx_yaw_valid
            ? Json(policy_plan.tx_to_raw_error_rad * kRadToDeg) : Json(nullptr)},
          {"tx_to_ballistic_error_deg",
            policy_plan.tx_yaw_valid && selected_ballistic_reference
              ? Json(std::abs(std::remainder(
                  policy_plan.tx_yaw - selected_ballistic_reference->yaw_rad,
                  2.0 * std::acos(-1.0))) * kRadToDeg)
              : Json(nullptr)},
          {"tx_preview_active", policy_plan.tx_switch_preview_active ? 1 : 0},
          {"tx_armor_switch", policy_plan.tx_armor_switch ? 1 : 0},
          {"tx_mpc_valid", policy_plan.tx_mpc_valid ? 1 : 0},
          {"tx_mpc_action_finite", policy_plan.tx_mpc_action_finite ? 1 : 0},
          {"tx_mpc_solver_status", policy_plan.tx_mpc_solver_status},
          {"tx_mpc_iterations", policy_plan.tx_mpc_iterations},
          {"tx_mpc_requested_acceleration_deg_s2",
            policy_plan.tx_mpc_diagnostic_valid
              ? Json(policy_plan.tx_mpc_requested_acceleration_rad_s2 * kRadToDeg)
              : Json(nullptr)},
          {"tx_mpc_applied_acceleration_deg_s2",
            policy_plan.tx_mpc_diagnostic_valid
              ? Json(policy_plan.tx_mpc_acceleration_rad_s2 * kRadToDeg)
              : Json(nullptr)},
          {"tx_mpc_acceleration_limited",
            policy_plan.tx_mpc_diagnostic_valid
              ? Json(policy_plan.tx_mpc_acceleration_limited ? 1 : 0)
              : Json(nullptr)},
          {"tx_yaw_spike_suppressed", policy_plan.tx_yaw_spike_suppressed ? 1 : 0},
          {"tx_mpc_primal_residual_max", policy_plan.tx_mpc_primal_residual_max},
          {"tx_mpc_dual_residual_max", policy_plan.tx_mpc_dual_residual_max},
          {"main_solver_converged", policy_plan.solver_converged ? 1 : 0},
          {"main_yaw_solver_skipped",
            policy_plan.main_yaw_solver_skipped_for_replay ? 1 : 0},
          {"main_yaw_solver_status", policy_plan.yaw_solver_status},
          {"main_yaw_solver_iterations", policy_plan.yaw_solver_iterations},
          {"main_yaw_solver_elapsed_us",
            std::isfinite(policy_plan.yaw_solver_elapsed_us)
              ? Json(policy_plan.yaw_solver_elapsed_us) : Json(nullptr)},
          {"main_yaw_output_deg", std::isfinite(policy_plan.yaw)
            ? Json(policy_plan.yaw * kRadToDeg) : Json(nullptr)},
          {"main_yaw_primal_residual_max",
            std::isfinite(policy_plan.yaw_primal_residual_max)
              ? Json(policy_plan.yaw_primal_residual_max) : Json(nullptr)},
          {"main_yaw_dual_residual_max",
            std::isfinite(policy_plan.yaw_dual_residual_max)
              ? Json(policy_plan.yaw_dual_residual_max) : Json(nullptr)},
          {"pitch_output_deg", std::isfinite(policy_plan.pitch)
            ? Json(policy_plan.pitch * kRadToDeg) : Json(nullptr)},
          {"pitch_velocity_deg_s", std::isfinite(policy_plan.pitch_vel)
            ? Json(policy_plan.pitch_vel * kRadToDeg) : Json(nullptr)},
          {"pitch_acceleration_deg_s2", std::isfinite(policy_plan.pitch_acc)
            ? Json(policy_plan.pitch_acc * kRadToDeg) : Json(nullptr)},
          {"main_pitch_solver_status", policy_plan.pitch_solver_status},
          {"main_pitch_solver_iterations", policy_plan.pitch_solver_iterations},
          {"main_pitch_primal_residual_max", policy_plan.pitch_primal_residual_max},
          {"main_pitch_dual_residual_max", policy_plan.pitch_dual_residual_max},
          {"feedback_alignment_valid", policy_plan.feedback_alignment_valid ? 1 : 0},
          {"feedback_alignment_error_deg",
            policy_plan.feedback_alignment_valid &&
                std::isfinite(policy_plan.fire_alignment_error_rad)
              ? Json(policy_plan.fire_alignment_error_rad * kRadToDeg)
              : Json(nullptr)},
          {"fire_reference_error_deg",
            std::isfinite(policy_plan.fire_reference_error_rad)
              ? Json(policy_plan.fire_reference_error_rad * kRadToDeg)
              : Json(nullptr)},
          {"fire", policy_plan.fire ? 1 : 0}};
        if (fire_gate_shadow_ab) {
            const auto shadow = evaluate_fire_gate_shadow(
                policy_plan, row, input_enable_tx, input_enable_fire,
                input_gimbal_sweep_enabled, shadow_fire_threshold_rad,
                shadow_feedback_threshold_rad);
            diagnostics["fire_gate_shadow"] = fire_gate_shadow_json(shadow);
        }
        if (replay_mode == "SETTLING_ABC") {
            diagnostics["tx_settling_relative_velocity_deg_s"] =
                policy_plan.tx_settling_relative_velocity_valid
                    ? Json(policy_plan.tx_settling_relative_velocity_rad_s *
                           kRadToDeg)
                    : Json(nullptr);
            diagnostics["tx_settling_velocity_gate_active"] =
                policy_plan.tx_settling_velocity_gate_active ? 1 : 0;
            diagnostics["tx_settling_velocity_gate_pass"] =
                policy_plan.tx_settling_velocity_gate_pass ? 1 : 0;
            diagnostics["tx_tracking_anomaly_gate_triggered"] =
                policy_plan.tx_tracking_anomaly_gate_triggered ? 1 : 0;
            diagnostics["tx_tracking_reference_residual_deg"] =
                policy_plan.tx_yaw_valid &&
                policy_plan.tx_timeline_phase == 0
                    ? Json(policy_plan.tx_tracking_reference_residual_rad *
                           kRadToDeg)
                    : Json(nullptr);
        }
        return diagnostics;
        };
      const auto preview_fire_gate_shadow = fire_gate_shadow_ab
          ? evaluate_fire_gate_shadow(
              preview_plan, row, input_enable_tx, input_enable_fire,
              input_gimbal_sweep_enabled, shadow_fire_threshold_rad,
              shadow_feedback_threshold_rad)
          : FireGateShadowResult{};
      auto preview_single_yaw_gate_shadow = single_yaw_gate_shadow
          ? evaluate_single_yaw_gate_shadow(
              preview_plan, row, input_enable_tx, input_enable_fire,
              input_gimbal_sweep_enabled, shadow_fire_threshold_rad,
              shadow_feedback_threshold_rad)
          : SingleYawGateShadowResult{};
      const auto integration_a_fire_shadow = single_yaw_offline_integration
          ? evaluate_fire_gate_shadow(
              preview_plan, row, input_enable_tx, input_enable_fire,
              input_gimbal_sweep_enabled, shadow_fire_threshold_rad,
              shadow_feedback_threshold_rad)
          : FireGateShadowResult{};
      const auto integration_b_gate_shadow = single_yaw_offline_integration
          ? evaluate_single_yaw_gate_shadow(
              skipped_main_yaw_tx_plan, row, input_enable_tx, input_enable_fire,
              input_gimbal_sweep_enabled, shadow_fire_threshold_rad,
              shadow_feedback_threshold_rad)
          : SingleYawGateShadowResult{};
      const auto integration_output_comparison = single_yaw_offline_integration
          ? compare_single_yaw_outputs(preview_plan, skipped_main_yaw_tx_plan)
          : SingleYawOutputComparison{};
      const bool integration_frame_match = !single_yaw_offline_integration ||
          (main_yaw_skip_reference_match && main_yaw_skip_contract_match &&
           !skipped_main_yaw_tx_plan.fire &&
           integration_output_comparison.all_match);
      Json integration_frame_diagnostic = nullptr;
      if (single_yaw_offline_integration) {
        ++single_yaw_integration_frames;
        if (integration_output_comparison.all_match) {
          ++single_yaw_integration_output_matches;
        } else {
          ++single_yaw_integration_mismatches;
          if (single_yaw_integration_first_mismatch_frame.is_null()) {
            single_yaw_integration_first_mismatch_frame = current_frame;
          }
        }
        single_yaw_integration_tx_solver_matches +=
            integration_output_comparison.tx_solver_match ? 1 : 0;
        single_yaw_integration_tx_residuals_comparable +=
            integration_output_comparison.tx_residuals_comparable ? 1 : 0;
        single_yaw_integration_tx_residual_matches +=
            integration_output_comparison.tx_residuals_comparable &&
                integration_output_comparison.tx_residuals_match ? 1 : 0;
        single_yaw_integration_pitch_output_matches +=
            integration_output_comparison.pitch_output_match ? 1 : 0;
        single_yaw_integration_pitch_solver_matches +=
            integration_output_comparison.pitch_solver_match ? 1 : 0;
        single_yaw_integration_pre_feedback_counts.add(
            integration_a_fire_shadow.a_pre_feedback,
            integration_b_gate_shadow.candidate_pre_feedback);
        single_yaw_integration_full_counts.add(
            integration_a_fire_shadow.a_full,
            integration_b_gate_shadow.candidate_full);
        single_yaw_integration_command_counts.add(
            integration_a_fire_shadow.command_a,
            integration_b_gate_shadow.candidate_command);
        single_yaw_integration_send_counts.add(
            integration_a_fire_shadow.send_a,
            integration_b_gate_shadow.candidate_send);

        const auto path_index = static_cast<std::size_t>(
            skipped_main_yaw_tx_plan.tx_execution_path);
        if (path_index < single_yaw_integration_candidate_by_tx_path.size()) {
          if (integration_b_gate_shadow.candidate_pre_feedback) {
            ++single_yaw_integration_candidate_by_tx_path[path_index];
          }
          if (integration_b_gate_shadow.candidate_pre_feedback &&
              !integration_a_fire_shadow.a_pre_feedback) {
            ++single_yaw_integration_pre_feedback_b_only_by_tx_path[path_index];
          }
          if (integration_b_gate_shadow.candidate_full &&
              !integration_a_fire_shadow.a_full) {
            ++single_yaw_integration_full_b_only_by_tx_path[path_index];
          }
        }
        single_yaw_integration_pre_feedback_b_only_control_false +=
            integration_b_gate_shadow.candidate_pre_feedback_control_false ? 1 : 0;
        single_yaw_integration_full_b_only_control_false +=
            integration_b_gate_shadow.candidate_full_control_false ? 1 : 0;
        for (std::size_t i = 0;
             i < integration_output_comparison.delta_valid.size(); ++i) {
          if (integration_output_comparison.delta_valid[i]) {
            single_yaw_integration_output_deltas_deg[i].push_back(
                integration_output_comparison.absolute_delta_deg[i]);
          }
        }
        const auto delta_json = [&](std::size_t index) {
          return integration_output_comparison.delta_valid[index]
              ? Json(integration_output_comparison.absolute_delta_deg[index])
              : Json(nullptr);
        };
        integration_frame_diagnostic = {
          {"main_yaw_skip_reference_match", main_yaw_skip_reference_match},
          {"main_yaw_skip_contract_match", main_yaw_skip_contract_match},
          {"main_yaw_solver_present",
              skipped_main_yaw_tx_plan.main_yaw_solver_present},
          {"main_yaw_solver_skipped",
              skipped_main_yaw_tx_plan.main_yaw_solver_skipped},
          {"main_yaw_solver_skipped_for_replay",
              skipped_main_yaw_tx_plan.main_yaw_solver_skipped_for_replay},
          {"main_yaw_solver_status", skipped_main_yaw_tx_plan.yaw_solver_status},
          {"main_yaw_solver_iterations",
              skipped_main_yaw_tx_plan.yaw_solver_iterations},
          {"b_original_plan_fire", skipped_main_yaw_tx_plan.fire},
          {"a_plan_fire", preview_plan.fire},
          {"a_pre_feedback_allowed", integration_a_fire_shadow.a_pre_feedback},
          {"b_pre_feedback_allowed",
              integration_b_gate_shadow.candidate_pre_feedback},
          {"pre_feedback_outcome", gate_outcome_name(
              integration_a_fire_shadow.a_pre_feedback,
              integration_b_gate_shadow.candidate_pre_feedback)},
          {"a_full_allowed", integration_a_fire_shadow.a_full},
          {"b_full_allowed", integration_b_gate_shadow.candidate_full},
          {"full_outcome", gate_outcome_name(
              integration_a_fire_shadow.a_full,
              integration_b_gate_shadow.candidate_full)},
          {"a_command_candidate", integration_a_fire_shadow.command_a},
          {"b_command_candidate", integration_b_gate_shadow.candidate_command},
          {"a_send_candidate", integration_a_fire_shadow.send_a},
          {"b_send_candidate", integration_b_gate_shadow.candidate_send},
          {"b_tx_execution_path",
              tx_execution_path_name(skipped_main_yaw_tx_plan.tx_execution_path)},
          {"b_tx_timeline_phase", skipped_main_yaw_tx_plan.tx_timeline_phase},
          {"b_plan_control", skipped_main_yaw_tx_plan.control},
          {"b_candidate_pre_feedback_while_plan_control_false",
              integration_b_gate_shadow.candidate_pre_feedback_control_false},
          {"b_candidate_full_while_plan_control_false",
              integration_b_gate_shadow.candidate_full_control_false},
          {"tx_output_match", integration_output_comparison.tx_output_match},
          {"tx_execution_state_match",
              integration_output_comparison.tx_execution_state_match},
          {"tx_acceleration_sequence_match",
              integration_output_comparison.tx_sequence_match},
          {"tx_solver_match", integration_output_comparison.tx_solver_match},
          {"tx_residuals_comparable",
              integration_output_comparison.tx_residuals_comparable},
          {"tx_residuals_match", integration_output_comparison.tx_residuals_match},
          {"a_tx_primal_residual_max",
              preview_plan.tx_mpc_diagnostic_valid
                  ? Json(preview_plan.tx_mpc_primal_residual_max) : Json(nullptr)},
          {"b_tx_primal_residual_max",
              skipped_main_yaw_tx_plan.tx_mpc_diagnostic_valid
                  ? Json(skipped_main_yaw_tx_plan.tx_mpc_primal_residual_max)
                  : Json(nullptr)},
          {"tx_primal_residual_abs_delta",
              integration_output_comparison.tx_residuals_comparable
                  ? Json(integration_output_comparison.tx_primal_residual_abs_delta)
                  : Json(nullptr)},
          {"a_tx_dual_residual_max",
              preview_plan.tx_mpc_diagnostic_valid
                  ? Json(preview_plan.tx_mpc_dual_residual_max) : Json(nullptr)},
          {"b_tx_dual_residual_max",
              skipped_main_yaw_tx_plan.tx_mpc_diagnostic_valid
                  ? Json(skipped_main_yaw_tx_plan.tx_mpc_dual_residual_max)
                  : Json(nullptr)},
          {"tx_dual_residual_abs_delta",
              integration_output_comparison.tx_residuals_comparable
                  ? Json(integration_output_comparison.tx_dual_residual_abs_delta)
                  : Json(nullptr)},
          {"pitch_output_match", integration_output_comparison.pitch_output_match},
          {"pitch_solver_match", integration_output_comparison.pitch_solver_match},
          {"absolute_deltas_deg", {
              {"tx_yaw", delta_json(0)},
              {"tx_yaw_velocity", delta_json(1)},
              {"tx_yaw_acceleration", delta_json(2)},
              {"pitch", delta_json(3)},
              {"pitch_velocity", delta_json(4)},
              {"pitch_acceleration", delta_json(5)}}},
          {"frame_match", integration_frame_match}};
      }
      tools::GimbalPlant::State plant_truth{};
      bool plant_truth_valid = false;
      double plant_yaw_command_error_deg = std::numeric_limits<double>::quiet_NaN();
      double plant_pitch_command_error_deg = std::numeric_limits<double>::quiet_NaN();
      double plant_target_yaw_error_deg = std::numeric_limits<double>::quiet_NaN();
      double plant_target_pitch_error_deg = std::numeric_limits<double>::quiet_NaN();
      double plant_target_error_norm_deg = std::numeric_limits<double>::quiet_NaN();
      const bool plant_a_gate_allowed = single_yaw_offline_integration
          ? integration_a_fire_shadow.a_full
          : preview_single_yaw_gate_shadow.current.a_full;
      const bool plant_b_gate_allowed = single_yaw_offline_integration
          ? integration_b_gate_shadow.candidate_full
          : preview_single_yaw_gate_shadow.candidate_full;
      if (gimbal_plant_enabled) {
        plant_truth = gimbal_plant->state();
        plant_truth_valid = true;
        plant_min_yaw_rad = std::min(plant_min_yaw_rad, plant_truth.yaw_rad);
        plant_max_yaw_rad = std::max(plant_max_yaw_rad, plant_truth.yaw_rad);
        if (preview_plan.tx_yaw_valid && std::isfinite(preview_plan.tx_yaw)) {
          plant_yaw_command_error_deg = std::abs(std::remainder(
              plant_truth.yaw_rad - preview_plan.tx_yaw, 2.0 * std::acos(-1.0))) *
              kRadToDeg;
          plant_tx_yaw_error_deg.push_back(plant_yaw_command_error_deg);
          if (preview_plan.tx_timeline_phase == 0) {
            plant_tracking_yaw_error_deg.push_back(plant_yaw_command_error_deg);
          }
        }
        if (std::isfinite(preview_plan.pitch)) {
          plant_pitch_command_error_deg =
              std::abs(plant_truth.pitch_rad - preview_plan.pitch) * kRadToDeg;
          plant_tx_pitch_error_deg.push_back(plant_pitch_command_error_deg);
        }
        if (std::isfinite(preview_plan.command_target_yaw) &&
            std::isfinite(preview_plan.command_target_pitch)) {
          plant_target_yaw_error_deg = std::abs(std::remainder(
              plant_truth.yaw_rad - preview_plan.command_target_yaw,
              2.0 * std::acos(-1.0))) * kRadToDeg;
          plant_target_pitch_error_deg =
              std::abs(plant_truth.pitch_rad - preview_plan.command_target_pitch) *
              kRadToDeg;
          plant_target_error_norm_deg = std::hypot(
              plant_target_yaw_error_deg, plant_target_pitch_error_deg);
          if (preview_plan.tx_timeline_phase != 0) {
            plant_switching_target_error_deg.push_back(plant_target_error_norm_deg);
          }
          if (plant_a_gate_allowed) {
            ++plant_a_full_allowed;
            plant_a_allowed_target_error_deg.push_back(plant_target_error_norm_deg);
          }
          if (plant_b_gate_allowed) {
            ++plant_b_full_allowed;
            plant_b_allowed_target_error_deg.push_back(plant_target_error_norm_deg);
          }
        }
        if (preview_plan.tx_yaw_valid && std::isfinite(preview_plan.pitch)) {
          gimbal_plant->enqueue_command(
              tx_prepare_at, preview_plan.tx_yaw, preview_plan.pitch);
          ++plant_command_count;
        }
      }
      const auto preview_feedback_time_align_shadow =
          feedback_time_align_shadow_enabled
          ? evaluate_feedback_time_align_shadow(
              preview_plan, row.value("aim_armor_id", -1),
              feedback_yaw, feedback_pitch, estimated_yaw_rate,
              estimated_pitch_rate, feedback_sample_at, planning_at,
              plant_truth, plant_truth_valid, feedback_sample_fresh,
              shadow_fire_threshold_rad, shadow_feedback_threshold_rad)
          : FeedbackTimeAlignShadowResult{};
      if (feedback_time_align_shadow_enabled) {
        ++feedback_time_align_frames;
        if (preview_feedback_time_align_shadow.valid) {
          ++feedback_time_align_valid_frames;
          feedback_time_align_common_gate_frames +=
              preview_feedback_time_align_shadow.common_gate ? 1 : 0;
          feedback_time_align_fresh_frames +=
              preview_feedback_time_align_shadow.feedback_fresh ? 1 : 0;
          feedback_time_align_stale_frames +=
              preview_feedback_time_align_shadow.feedback_fresh ? 0 : 1;
          feedback_time_align_gate_counts.add(
              preview_feedback_time_align_shadow.a_plan_fire,
              preview_feedback_time_align_shadow.b_time_aligned);
          feedback_time_align_age_ms.push_back(
              preview_feedback_time_align_shadow.feedback_age_ms);
          feedback_time_align_raw_error_deg.push_back(
              preview_feedback_time_align_shadow.raw_feedback_error_norm_rad *
              kRadToDeg);
          feedback_time_align_aligned_error_deg.push_back(
              preview_feedback_time_align_shadow.aligned_feedback_error_norm_rad *
              kRadToDeg);
          feedback_time_align_prediction_yaw_error_deg.push_back(
              std::abs(preview_feedback_time_align_shadow.prediction_error_yaw_rad) *
              kRadToDeg);
          feedback_time_align_prediction_pitch_error_deg.push_back(
              std::abs(preview_feedback_time_align_shadow.prediction_error_pitch_rad) *
              kRadToDeg);
          feedback_time_align_prediction_error_deg.push_back(
              preview_feedback_time_align_shadow.prediction_error_norm_rad *
              kRadToDeg);
          feedback_time_align_truth_error_deg.push_back(
              preview_feedback_time_align_shadow.truth_alignment_error_norm_rad *
              kRadToDeg);
          feedback_time_align_a_false_allow +=
              preview_feedback_time_align_shadow.a_false_allow ? 1 : 0;
          feedback_time_align_b_false_allow +=
              preview_feedback_time_align_shadow.b_false_allow ? 1 : 0;
          feedback_time_align_a_false_reject +=
              preview_feedback_time_align_shadow.a_false_reject ? 1 : 0;
          feedback_time_align_b_false_reject +=
              preview_feedback_time_align_shadow.b_false_reject ? 1 : 0;
          if (!preview_feedback_time_align_shadow.plan_fire_matches_a) {
            ++feedback_time_align_plan_fire_mismatches;
            feedback_time_align_plan_fire_mismatch_frames.push_back(
                row.value("frame", -1));
          }
        }
      }
      if (fire_gate_shadow_ab && preview_plan.diagnostic_valid) {
          ++fire_gate_shadow_frames;
          fire_gate_full_counts.add(
              preview_fire_gate_shadow.a_full,
              preview_fire_gate_shadow.b_full);
          fire_gate_pre_feedback_counts.add(
              preview_fire_gate_shadow.a_pre_feedback,
              preview_fire_gate_shadow.b_pre_feedback);
          fire_gate_command_counts.add(
              preview_fire_gate_shadow.command_a,
              preview_fire_gate_shadow.command_b);
          fire_gate_send_counts.add(
              preview_fire_gate_shadow.send_a,
              preview_fire_gate_shadow.send_b);
          if (preview_fire_gate_shadow.pre_feedback_b_only_due_to_yaw) {
              ++fire_gate_pre_feedback_b_only_due_to_yaw;
              const auto path_index = static_cast<std::size_t>(
                  preview_plan.tx_execution_path);
              if (path_index < fire_gate_pre_feedback_b_only_by_tx_path.size()) {
                  ++fire_gate_pre_feedback_b_only_by_tx_path[path_index];
              }
          }
      }
      if (single_yaw_gate_shadow) {
          ++single_yaw_gate_frames;
          const auto path_index = static_cast<std::size_t>(
              preview_plan.tx_execution_path);
          if (path_index < single_yaw_frames_by_tx_path.size()) {
              ++single_yaw_frames_by_tx_path[path_index];
              if (preview_single_yaw_gate_shadow.candidate_pre_feedback) {
                  ++single_yaw_candidate_by_tx_path[path_index];
              }
              if (preview_single_yaw_gate_shadow.candidate_pre_feedback &&
                  !preview_single_yaw_gate_shadow.current.a_pre_feedback) {
                  ++single_yaw_pre_feedback_b_only_by_tx_path[path_index];
              }
              if (preview_single_yaw_gate_shadow.candidate_full &&
                  !preview_single_yaw_gate_shadow.current.a_full) {
                  ++single_yaw_full_b_only_by_tx_path[path_index];
              }
          }
          single_yaw_pre_feedback_counts.add(
              preview_single_yaw_gate_shadow.current.a_pre_feedback,
              preview_single_yaw_gate_shadow.candidate_pre_feedback);
          single_yaw_full_counts.add(
              preview_single_yaw_gate_shadow.current.a_full,
              preview_single_yaw_gate_shadow.candidate_full);
          single_yaw_command_counts.add(
              preview_single_yaw_gate_shadow.current.command_a,
              preview_single_yaw_gate_shadow.candidate_command);
          single_yaw_send_counts.add(
              preview_single_yaw_gate_shadow.current.send_a,
              preview_single_yaw_gate_shadow.candidate_send);
          if (preview_single_yaw_gate_shadow.candidate_pre_feedback &&
              !preview_single_yaw_gate_shadow.current.a_pre_feedback &&
              preview_plan.control && preview_plan.pitch_solver_status == 0 &&
              !preview_plan.solver_converged &&
              preview_plan.yaw_solver_status != 0) {
              ++single_yaw_pre_feedback_b_only_due_to_yaw;
          }
          if (preview_single_yaw_gate_shadow.candidate_pre_feedback &&
              !preview_single_yaw_gate_shadow.current.a_pre_feedback &&
              preview_plan.tx_yaw_spike_suppressed) {
              ++single_yaw_pre_feedback_b_only_with_spike;
          }
          single_yaw_candidate_pre_feedback_with_control_false +=
              preview_single_yaw_gate_shadow
                  .candidate_pre_feedback_control_false ? 1 : 0;
          single_yaw_candidate_full_with_control_false +=
              preview_single_yaw_gate_shadow.candidate_full_control_false ? 1 : 0;
          if (preview_single_yaw_gate_shadow.plan_fire_checkable) {
              ++single_yaw_plan_fire_checked;
              if (!*preview_single_yaw_gate_shadow.plan_fire_matches) {
                  ++single_yaw_plan_fire_mismatches;
                  single_yaw_plan_fire_mismatch_frames.push_back(
                      row.value("frame", -1));
                  std::cerr << "single_yaw_gate_plan_fire_mismatch frame="
                            << row.value("frame", -1) << '\n';
              }
          }
      }
      const Json video_frame_index = row.value("video_frame_index", Json(nullptr));
      const Json skipped_tx_yaw_delta_deg =
        dual_yaw_ab && preview_plan.tx_yaw_valid &&
        skipped_main_yaw_tx_plan.tx_yaw_valid &&
        std::isfinite(preview_plan.tx_yaw) &&
        std::isfinite(skipped_main_yaw_tx_plan.tx_yaw)
          ? Json(std::remainder(
              (skipped_main_yaw_tx_plan.tx_yaw - preview_plan.tx_yaw) * kRadToDeg,
              360.0))
          : Json(nullptr);
      const Json skipped_pitch_delta_deg =
        dual_yaw_ab && std::isfinite(preview_plan.pitch) &&
        std::isfinite(skipped_main_yaw_tx_plan.pitch)
          ? Json((skipped_main_yaw_tx_plan.pitch - preview_plan.pitch) * kRadToDeg)
          : Json(nullptr);
      Json result{
        {"event", "planner_reference_replay_frame"},
        {"frame", row.value("frame", -1)},
        {"video_frame_index", video_frame_index},
        {"aim_armor_id", row.value("aim_armor_id", -1)},
        {"planner_target_armor_id", diagnostic_plan.diagnostic_valid
          ? Json(diagnostic_plan.planner_target_armor_id) : Json(nullptr)},
        {"planner_target_armor_id_sequence", Json::array()},
        {"source_planner_target_yaw_deg", row.value("planner_target_yaw_deg", 0.0)},
        {"replay_planner_target_yaw_deg", diagnostic_plan.diagnostic_valid
          ? Json(diagnostic_plan.target_yaw * kRadToDeg) : Json(nullptr)},
        {"current_state_target_yaw_deg", preview_plan.diagnostic_valid
          ? Json(preview_plan.target_yaw * kRadToDeg) : Json(nullptr)},
        {"current_state_cmd_yaw_deg", preview_plan.diagnostic_valid
          ? Json(preview_plan.yaw * kRadToDeg) : Json(nullptr)},
        {"current_state_tx_yaw_deg", preview_plan.tx_yaw_valid
          ? Json(preview_plan.tx_yaw * kRadToDeg) : Json(nullptr)},
        {"current_state_tx_yaw_vel_deg_s", preview_plan.tx_yaw_valid
          ? Json(preview_plan.tx_yaw_vel_rad_s * kRadToDeg) : Json(nullptr)},
        {"current_state_tx_yaw_acc_deg_s2", preview_plan.tx_yaw_valid
          ? Json(preview_plan.tx_yaw_acc_rad_s2 * kRadToDeg) : Json(nullptr)},
        {"current_state_tx_phase", preview_plan.tx_timeline_phase},
        {"current_state_tx_switch", preview_plan.tx_armor_switch ? 1 : 0},
        {"current_state_preview_switch_step", preview_plan.preview_switch_step},
        {"current_state_tx_mpc_valid", preview_plan.tx_mpc_valid ? 1 : 0},
        {"current_state_tx_mpc_action_finite", preview_plan.tx_mpc_action_finite ? 1 : 0},
        {"current_state_tx_mpc_iterations", preview_plan.tx_mpc_iterations},
        {"current_state_cmd_yaw_vel_deg_s", preview_plan.diagnostic_valid
          ? Json(preview_plan.yaw_vel * kRadToDeg) : Json(nullptr)},
        {"current_state_cmd_yaw_acc_deg_s2", preview_plan.diagnostic_valid
          ? Json(preview_plan.yaw_acc * kRadToDeg) : Json(nullptr)},
        {"current_state_planner_target_armor_id", preview_plan.diagnostic_valid
          ? Json(preview_plan.planner_target_armor_id) : Json(nullptr)},
        {"current_state_solver_converged", preview_plan.solver_converged ? 1 : 0},
        {"current_state_fire", preview_plan.fire ? 1 : 0},
        {"main_yaw_skip_reference_match",
            dual_yaw_ab ? Json(main_yaw_skip_reference_match) : Json(nullptr)},
        {"main_yaw_skip_tx_yaw_delta_deg", skipped_tx_yaw_delta_deg},
        {"main_yaw_skip_pitch_delta_deg", skipped_pitch_delta_deg},
        {"main_yaw_skip_tx_solver_status_match", dual_yaw_ab
          ? Json(preview_plan.tx_mpc_solver_status ==
                 skipped_main_yaw_tx_plan.tx_mpc_solver_status)
          : Json(nullptr)},
        {"main_yaw_skip_tx_iterations_match", dual_yaw_ab
          ? Json(preview_plan.tx_mpc_iterations ==
                 skipped_main_yaw_tx_plan.tx_mpc_iterations)
          : Json(nullptr)},
        {"main_yaw_skip_pitch_solver_status_match", dual_yaw_ab
          ? Json(preview_plan.pitch_solver_status ==
                 skipped_main_yaw_tx_plan.pitch_solver_status)
          : Json(nullptr)},
        {"main_yaw_skip_fire", dual_yaw_ab
          ? Json(skipped_main_yaw_tx_plan.fire ? 1 : 0) : Json(nullptr)},
        {"main_yaw_skip_solver_present",
            dual_yaw_ab
                ? Json(skipped_main_yaw_tx_plan.main_yaw_solver_present)
                : Json(nullptr)},
        {"main_yaw_skip_solver_skipped",
            dual_yaw_ab
                ? Json(skipped_main_yaw_tx_plan.main_yaw_solver_skipped)
                : Json(nullptr)},
        {"main_yaw_skip_solver_skipped_for_replay",
            dual_yaw_ab
                ? Json(skipped_main_yaw_tx_plan.main_yaw_solver_skipped_for_replay)
                : Json(nullptr)},
        {"main_yaw_skip_solver_status",
            dual_yaw_ab ? Json(skipped_main_yaw_tx_plan.yaw_solver_status)
                        : Json(nullptr)},
        {"main_yaw_skip_solver_iterations",
            dual_yaw_ab ? Json(skipped_main_yaw_tx_plan.yaw_solver_iterations)
                        : Json(nullptr)},
        {"main_yaw_skip_contract_match",
            dual_yaw_ab ? Json(main_yaw_skip_contract_match) : Json(nullptr)},
        {"fire_gate_shadow", fire_gate_shadow_ab
          ? fire_gate_shadow_json(preview_fire_gate_shadow) : Json(nullptr)},
        {"single_yaw_gate_shadow", single_yaw_gate_shadow
          ? single_yaw_gate_shadow_json(
              preview_single_yaw_gate_shadow, preview_plan)
          : Json(nullptr)},
        {"feedback_time_align_shadow", feedback_time_align_shadow_enabled
          ? feedback_time_align_shadow_json(
              preview_feedback_time_align_shadow, preview_plan,
              feedback_yaw, feedback_pitch, estimated_yaw_rate,
              estimated_pitch_rate, feedback_sample_at, planning_at,
              tx_prepare_at, plant_truth, plant_truth_valid,
              shadow_feedback_threshold_rad,
              row.value("aimer_fly_time_ms",
                  std::numeric_limits<double>::quiet_NaN()),
                  feedback_sample_fresh)
          : Json(nullptr)},
        {"single_yaw_offline_integration", integration_frame_diagnostic},
        {"main_yaw_rho_sweep_present",
            preview_plan.main_yaw_rho_sweep.has_value() ? 1 : 0},
        {"feedback_velocity_source", "frame_interval_estimate"},
        {"replay_mode", replay_mode},
        {"tx_prepare_steady_ns",
          std::chrono::duration_cast<std::chrono::nanoseconds>(
            tx_prepare_at.time_since_epoch()).count()},
        {"tx_sample_steady_ns", tx_sample_steady_ns},
        {"ballistic_yaw_deg_by_armor", ballistic_yaw_deg_by_armor},
        {"ballistic_hit_steady_ns_by_armor",
          ballistic_hit_steady_ns_by_armor},
        {"tx_settling_ballistic_reference_valid",
          selected_ballistic_reference ? 1 : 0},
        {"tx_settling_ballistic_fly_time_converged",
          selected_ballistic_reference
            ? Json(selected_ballistic_reference->fly_time_converged ? 1 : 0)
            : Json(nullptr)},
        {"tx_settling_ballistic_iterations",
          selected_ballistic_reference
            ? Json(selected_ballistic_reference->iterations)
            : Json(nullptr)},
        {"policy_a_preview", policy_diagnostics(preview_plan)},
        {"policy_b_main_yaw_skipped", skipped_main_yaw_planner
          ? policy_diagnostics(skipped_main_yaw_tx_plan) : Json(nullptr)},
        {"policy_b_aimer_confirmed", aimer_confirmed_tx_planner
          ? policy_diagnostics(aimer_confirmed_plan) : Json(nullptr)},
        {"policy_b_ballistic_settling", ballistic_settling_tx_planner
          ? policy_diagnostics(ballistic_settling_plan) : Json(nullptr)}};
      if (replay_mode == "SETTLING_ABC") {
          result["tx_settling_ballistic_yaw_velocity_valid"] =
              selected_ballistic_reference &&
              selected_ballistic_reference->yaw_velocity_valid ? 1 : 0;
          result["tx_settling_ballistic_yaw_velocity_deg_s"] =
              selected_ballistic_reference &&
              selected_ballistic_reference->yaw_velocity_valid
                  ? Json(selected_ballistic_reference->yaw_velocity_rad_s *
                         kRadToDeg)
                  : Json(nullptr);
          for (std::size_t i = 0;
               i < velocity_settling_plans.size(); ++i) {
              result[
                  "policy_c_velocity_" +
                  std::to_string(kSettlingVelocityThresholdsDegS[i]) +
                  "_deg_s"] =
                  policy_diagnostics(velocity_settling_plans[i]);
          }
      }
      if (trace_main_admm) {
        result["main_yaw_admm_iteration_trace"] =
          admm_trace_json(preview_plan.yaw_admm_iteration_trace);
        result["main_pitch_admm_iteration_trace"] =
          admm_trace_json(preview_plan.pitch_admm_iteration_trace);
      }
      if (preview_plan.main_yaw_iteration_comparison) {
        result["main_yaw_iteration_comparison"] =
          main_yaw_iteration_comparison_json(
            *preview_plan.main_yaw_iteration_comparison);
      }
      if (preview_plan.main_yaw_bound_comparison) {
        result["main_yaw_bound_comparison"] = main_yaw_bound_comparison_json(
          *preview_plan.main_yaw_bound_comparison);
      }
      if (preview_plan.main_yaw_rho_sweep) {
        ++rho_sweep_frames;
        result["main_yaw_rho_sweep"] = main_yaw_rho_sweep_json(
          *preview_plan.main_yaw_rho_sweep);
      } else if (has_rho_sweep) {
        ++rho_sweep_missing_frames;
      }
      if (preview_plan.main_yaw_input_constraint_trace) {
        result["main_yaw_input_constraint_trace"] =
          main_yaw_input_constraints_json(
            *preview_plan.main_yaw_input_constraint_trace);
      }
      if (preview_plan.tx_cache_ab) {
        result["tx_cache_ab"] = tx_cache_ab_json(*preview_plan.tx_cache_ab);
      }
      if (gimbal_plant_enabled) {
        const auto plant_time_ns = std::chrono::duration_cast<
            std::chrono::nanoseconds>(gimbal_plant->time().time_since_epoch()).count();
        const double truth_yaw_deg = std::remainder(
            plant_truth.yaw_rad, 2.0 * std::acos(-1.0)) * kRadToDeg;
        const double truth_pitch_deg = plant_truth.pitch_rad * kRadToDeg;
        result["gimbal_plant"] = {
          {"simulation_steady_ns", plant_time_ns},
          {"feedback_yaw_deg", feedback_yaw * kRadToDeg},
          {"feedback_pitch_deg", feedback_pitch * kRadToDeg},
          {"feedback_fresh", feedback_sample_fresh ? 1 : 0},
          {"feedback_recovery_after_dropout_ms",
              std::isfinite(plant_feedback_recovery_this_frame_ms)
                  ? Json(plant_feedback_recovery_this_frame_ms) : Json(nullptr)},
          {"feedback_sample_steady_ns", std::chrono::duration_cast<
              std::chrono::nanoseconds>(feedback_sample_at.time_since_epoch()).count()},
          {"feedback_velocity_source", "angle_difference_with_existing_20ms_lpf"},
          {"yaw_truth_deg_diagnostic_only", truth_yaw_deg},
          {"pitch_truth_deg_diagnostic_only", truth_pitch_deg},
          {"yaw_velocity_truth_deg_s_diagnostic_only",
              plant_truth.yaw_velocity_rad_s * kRadToDeg},
          {"pitch_velocity_truth_deg_s_diagnostic_only",
              plant_truth.pitch_velocity_rad_s * kRadToDeg},
          {"tx_yaw_command_deg", preview_plan.tx_yaw_valid
              ? Json(preview_plan.tx_yaw * kRadToDeg) : Json(nullptr)},
          {"tx_pitch_command_deg", std::isfinite(preview_plan.pitch)
              ? Json(preview_plan.pitch * kRadToDeg) : Json(nullptr)},
          {"yaw_abs_error_to_tx_command_deg",
              std::isfinite(plant_yaw_command_error_deg)
                  ? Json(plant_yaw_command_error_deg) : Json(nullptr)},
          {"pitch_abs_error_to_tx_command_deg",
              std::isfinite(plant_pitch_command_error_deg)
                  ? Json(plant_pitch_command_error_deg) : Json(nullptr)},
          {"yaw_abs_error_to_target_deg",
              std::isfinite(plant_target_yaw_error_deg)
                  ? Json(plant_target_yaw_error_deg) : Json(nullptr)},
          {"pitch_abs_error_to_target_deg",
              std::isfinite(plant_target_pitch_error_deg)
                  ? Json(plant_target_pitch_error_deg) : Json(nullptr)},
          {"target_error_norm_deg",
              std::isfinite(plant_target_error_norm_deg)
                  ? Json(plant_target_error_norm_deg) : Json(nullptr)},
          {"tx_phase", preview_plan.tx_timeline_phase},
          {"current_a_full_allowed",
              plant_a_gate_allowed ? 1 : 0},
          {"candidate_b_full_allowed",
              plant_b_gate_allowed ? 1 : 0},
          {"candidate_b_pre_feedback_allowed",
              single_yaw_offline_integration
                  ? integration_b_gate_shadow.candidate_pre_feedback ? 1 : 0
                  : preview_single_yaw_gate_shadow.candidate_pre_feedback ? 1 : 0},
          {"a_target_error_norm_if_allowed_deg",
              plant_a_gate_allowed &&
                      std::isfinite(plant_target_error_norm_deg)
                  ? Json(plant_target_error_norm_deg) : Json(nullptr)},
          {"b_target_error_norm_if_allowed_deg",
              plant_b_gate_allowed &&
                      std::isfinite(plant_target_error_norm_deg)
                  ? Json(plant_target_error_norm_deg) : Json(nullptr)}};
      }
      if (diagnostic_plan.diagnostic_valid) {
        for (const int id : diagnostic_plan.planner_target_armor_id_sequence) {
          result["planner_target_armor_id_sequence"].push_back(id);
        }
        result["target_yaw_error_deg"] = std::abs(
          std::remainder(
            diagnostic_plan.target_yaw * kRadToDeg -
            row.value("planner_target_yaw_deg", 0.0), 360.0));
      } else {
        ++skipped;
      }
      output << result.dump() << '\n';
      ++replayed;
      if (single_yaw_offline_integration && !integration_frame_match) {
        std::cerr << "single_yaw_offline_integration_output_mismatch frame="
                  << current_frame << '\n';
        break;
      }
    } catch (const std::exception &) {
      ++skipped;
    }
  }

  if (gimbal_plant_enabled && plant_start_at && previous_plant_at) {
    const double duration_s = std::chrono::duration<double>(
        *previous_plant_at - *plant_start_at).count();
    const auto final_yaw = gimbal_plant->state().yaw_rad;
    Json summary{
      {"event", "gimbal_plant_summary"},
      {"planner_frames", plant_feedback_index},
      {"commands_scheduled", plant_command_count},
      {"feedback_dropped_or_held", plant_feedback_drop_count},
      {"feedback_recovery_time_ms", numeric_summary(plant_feedback_recovery_ms)},
      {"nonmonotonic_time_count", plant_nonmonotonic_time_count},
      {"simulation_duration_s", duration_s},
      {"frame_dt_min_ms", std::isfinite(plant_min_frame_dt_s)
          ? Json(plant_min_frame_dt_s * 1000.0) : Json(nullptr)},
      {"frame_dt_max_ms", plant_max_frame_dt_s * 1000.0},
      {"yaw_position_span_deg", std::isfinite(plant_min_yaw_rad)
          ? Json((plant_max_yaw_rad - plant_min_yaw_rad) * kRadToDeg)
          : Json(nullptr)},
      {"yaw_final_minus_initial_deg",
          (final_yaw - plant_first_yaw_rad) * kRadToDeg},
      {"tx_yaw_tracking_error_deg", numeric_summary(plant_tx_yaw_error_deg)},
      {"tx_pitch_tracking_error_deg", numeric_summary(plant_tx_pitch_error_deg)},
      {"steady_tracking_yaw_error_deg", numeric_summary(plant_tracking_yaw_error_deg)},
      {"switching_target_error_deg", numeric_summary(plant_switching_target_error_deg)},
      {"current_a_full_allowed", plant_a_full_allowed},
      {"candidate_b_full_allowed", plant_b_full_allowed},
      {"a_target_error_when_allowed_deg", numeric_summary(plant_a_allowed_target_error_deg)},
      {"b_target_error_when_allowed_deg", numeric_summary(plant_b_allowed_target_error_deg)}};
    output << summary.dump() << '\n';
  }
  if (feedback_time_align_shadow_enabled) {
    output << Json{
        {"event", "feedback_time_align_shadow_summary"},
        {"planner_frames", feedback_time_align_frames},
        {"valid_frames_with_plant_truth", feedback_time_align_valid_frames},
        {"common_non_feedback_gate_frames",
            feedback_time_align_common_gate_frames},
        {"fresh_feedback_frames", feedback_time_align_fresh_frames},
        {"held_feedback_frames", feedback_time_align_stale_frames},
        {"reference_time_basis", "decision_time_launch_orientation"},
        {"expected_fire_time_model_available", false},
        {"uncertainty_margin_applied", false},
        {"c_status", "pending_multiscenario_prediction_error_distribution"},
        {"current_a_vs_time_aligned_b",
            feedback_time_align_gate_counts.to_json()},
        {"a_false_allow_vs_plant_truth", feedback_time_align_a_false_allow},
        {"b_false_allow_vs_plant_truth", feedback_time_align_b_false_allow},
        {"a_false_reject_vs_plant_truth", feedback_time_align_a_false_reject},
        {"b_false_reject_vs_plant_truth", feedback_time_align_b_false_reject},
        {"plan_fire_reconstruction_checked", feedback_time_align_valid_frames},
        {"plan_fire_reconstruction_mismatches",
            feedback_time_align_plan_fire_mismatches},
        {"plan_fire_mismatch_frames",
            feedback_time_align_plan_fire_mismatch_frames},
        {"feedback_age_ms", numeric_summary(feedback_time_align_age_ms)},
        {"raw_feedback_error_norm_deg",
            numeric_summary(feedback_time_align_raw_error_deg)},
        {"time_aligned_feedback_error_norm_deg",
            numeric_summary(feedback_time_align_aligned_error_deg)},
        {"prediction_error_yaw_deg",
            numeric_summary(feedback_time_align_prediction_yaw_error_deg)},
        {"prediction_error_pitch_deg",
            numeric_summary(feedback_time_align_prediction_pitch_error_deg)},
        {"prediction_error_norm_deg",
            numeric_summary(feedback_time_align_prediction_error_deg)},
        {"plant_truth_alignment_error_norm_deg",
            numeric_summary(feedback_time_align_truth_error_deg)}}
        .dump() << '\n';
  }
  std::cout << "replayed_frames=" << replayed
            << " skipped_frames=" << skipped;
  if (has_rho_sweep) {
    std::cout << " rho_sweep_frames=" << rho_sweep_frames
              << " rho_sweep_missing_frames=" << rho_sweep_missing_frames;
  }
  if (trace_tx_cache_ab) {
    std::cout << " tx_cache_ab_captured_frames=" << tx_cache_ab_captured_frames;
  }
  if (fire_gate_shadow_ab) {
    Json tx_path_counts = Json::object();
    for (std::size_t index = 0;
         index < fire_gate_pre_feedback_b_only_by_tx_path.size(); ++index) {
      const auto path = static_cast<auto_aim::TxExecutionPath>(index);
      tx_path_counts[tx_execution_path_name(path)] =
          fire_gate_pre_feedback_b_only_by_tx_path[index];
    }
    output << Json{
        {"event", "fire_gate_shadow_summary"},
        {"planner_frames", fire_gate_shadow_frames},
        {"full_planner_gate", fire_gate_full_counts.to_json()},
        {"pre_feedback_angle_gate", fire_gate_pre_feedback_counts.to_json()},
        {"command_fire_candidate", fire_gate_command_counts.to_json()},
        {"tx_send_fire_candidate", fire_gate_send_counts.to_json()},
        {"pre_feedback_b_only_due_to_main_yaw",
            fire_gate_pre_feedback_b_only_due_to_yaw},
        {"pre_feedback_b_only_by_tx_execution_path", tx_path_counts}}
        .dump() << '\n';
    std::cout << " fire_gate_shadow_frames=" << fire_gate_shadow_frames
              << " pre_feedback_a_only=" << fire_gate_pre_feedback_counts.a_only
              << " pre_feedback_b_only=" << fire_gate_pre_feedback_counts.b_only
              << " full_b_only=" << fire_gate_full_counts.b_only
              << " command_b_only=" << fire_gate_command_counts.b_only;
  }
  if (single_yaw_gate_shadow) {
    auto tx_path_counts_json = [](const std::array<std::size_t, 8> & counts) {
      Json result = Json::object();
      for (std::size_t index = 0; index < counts.size(); ++index) {
        const auto path = static_cast<auto_aim::TxExecutionPath>(index);
        result[tx_execution_path_name(path)] = counts[index];
      }
      return result;
    };
    output << Json{
        {"event", "single_yaw_gate_shadow_summary"},
        {"planner_frames", single_yaw_gate_frames},
        {"current_vs_candidate_pre_feedback",
            single_yaw_pre_feedback_counts.to_json()},
        {"current_vs_candidate_full_planner_gate",
            single_yaw_full_counts.to_json()},
        {"current_vs_candidate_command", single_yaw_command_counts.to_json()},
        {"current_vs_candidate_send", single_yaw_send_counts.to_json()},
        {"tx_execution_path_frames",
            tx_path_counts_json(single_yaw_frames_by_tx_path)},
        {"candidate_pre_feedback_by_tx_execution_path",
            tx_path_counts_json(single_yaw_candidate_by_tx_path)},
        {"pre_feedback_b_only_by_tx_execution_path",
            tx_path_counts_json(single_yaw_pre_feedback_b_only_by_tx_path)},
        {"full_b_only_by_tx_execution_path",
            tx_path_counts_json(single_yaw_full_b_only_by_tx_path)},
        {"pre_feedback_b_only_due_to_main_yaw",
            single_yaw_pre_feedback_b_only_due_to_yaw},
        {"pre_feedback_b_only_with_spike_suppressed",
            single_yaw_pre_feedback_b_only_with_spike},
        {"candidate_pre_feedback_allowed_while_plan_control_false",
            single_yaw_candidate_pre_feedback_with_control_false},
        {"candidate_full_allowed_while_plan_control_false",
            single_yaw_candidate_full_with_control_false},
        {"plan_fire_consistency_checked", single_yaw_plan_fire_checked},
        {"plan_fire_consistency_mismatches",
            single_yaw_plan_fire_mismatches},
        {"plan_fire_mismatch_frames",
            single_yaw_plan_fire_mismatch_frames}}
        .dump() << '\n';
    std::cout << " single_yaw_gate_shadow_frames=" << single_yaw_gate_frames
              << " pre_feedback_a_only=" << single_yaw_pre_feedback_counts.a_only
              << " pre_feedback_b_only=" << single_yaw_pre_feedback_counts.b_only
              << " full_b_only=" << single_yaw_full_counts.b_only
              << " plan_fire_mismatches=" << single_yaw_plan_fire_mismatches;
  }
  if (single_yaw_offline_integration) {
    auto tx_path_counts_json = [](const std::array<std::size_t, 8> & counts) {
      Json result = Json::object();
      for (std::size_t index = 0; index < counts.size(); ++index) {
        const auto path = static_cast<auto_aim::TxExecutionPath>(index);
        result[tx_execution_path_name(path)] = counts[index];
      }
      return result;
    };
    Json delta_summaries = Json::object();
    constexpr std::array<const char *, 6> kDeltaNames{
      "tx_yaw_deg", "tx_yaw_velocity_deg_s", "tx_yaw_acceleration_deg_s2",
      "pitch_deg", "pitch_velocity_deg_s", "pitch_acceleration_deg_s2"};
    for (std::size_t index = 0; index < kDeltaNames.size(); ++index) {
      delta_summaries[kDeltaNames[index]] =
          numeric_summary(single_yaw_integration_output_deltas_deg[index]);
    }
    output << Json{
        {"event", "single_yaw_offline_integration_summary"},
        {"planner_frames", single_yaw_integration_frames},
        {"reference_match_frames", single_yaw_integration_reference_matches},
        {"skip_contract_match_frames",
            single_yaw_integration_skip_contract_matches},
        {"output_match_frames", single_yaw_integration_output_matches},
        {"tx_solver_match_frames", single_yaw_integration_tx_solver_matches},
        {"tx_residual_comparable_frames",
            single_yaw_integration_tx_residuals_comparable},
        {"tx_residual_match_frames",
            single_yaw_integration_tx_residual_matches},
        {"pitch_output_match_frames",
            single_yaw_integration_pitch_output_matches},
        {"pitch_solver_match_frames",
            single_yaw_integration_pitch_solver_matches},
        {"output_mismatch_frames", single_yaw_integration_mismatches},
        {"first_output_mismatch_frame",
            single_yaw_integration_first_mismatch_frame},
        {"pre_feedback_gate_outcomes",
            single_yaw_integration_pre_feedback_counts.to_json()},
        {"full_planner_gate_outcomes",
            single_yaw_integration_full_counts.to_json()},
        {"command_gate_outcomes",
            single_yaw_integration_command_counts.to_json()},
        {"send_gate_outcomes",
            single_yaw_integration_send_counts.to_json()},
        {"b_candidate_pre_feedback_by_tx_execution_path",
            tx_path_counts_json(single_yaw_integration_candidate_by_tx_path)},
        {"pre_feedback_b_only_by_tx_execution_path",
            tx_path_counts_json(
                single_yaw_integration_pre_feedback_b_only_by_tx_path)},
        {"full_b_only_by_tx_execution_path",
            tx_path_counts_json(single_yaw_integration_full_b_only_by_tx_path)},
        {"b_candidate_pre_feedback_allowed_while_plan_control_false",
            single_yaw_integration_pre_feedback_b_only_control_false},
        {"b_candidate_full_allowed_while_plan_control_false",
            single_yaw_integration_full_b_only_control_false},
        {"output_absolute_delta_deg", delta_summaries},
        {"production_plan_fire_modified", false},
        {"plant_command_source",
            gimbal_plant_enabled ? "full_planner_A" : "disabled"},
        {"feedback_policy",
            gimbal_plant_enabled
                ? "same_simulated_feedback_shared_with_A_and_B"
                : "same_recorded_feedback_shared_with_A_and_B"}}
        .dump() << '\n';
    std::cout << " single_yaw_offline_integration_frames="
              << single_yaw_integration_frames
              << " output_mismatches=" << single_yaw_integration_mismatches;
  }
  std::cout << '\n';
  if (single_yaw_integration_mismatches > 0) return 6;
  return single_yaw_plan_fire_mismatches == 0 ? 0 : 5;
}
