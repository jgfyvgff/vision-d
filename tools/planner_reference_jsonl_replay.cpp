#include <cmath>
#include <cstdint>
#include <fstream>
#include <iostream>
#include <optional>
#include <stdexcept>
#include <string>

#include <Eigen/Geometry>
#include <nlohmann/json.hpp>

#include "tasks/auto_aim/aimer.hpp"
#include "tasks/auto_aim/planner/planner.hpp"

namespace
{
using Json = nlohmann::json;
constexpr double kRadToDeg = 180.0 / 3.14159265358979323846;
constexpr double kDegToRad = 1.0 / kRadToDeg;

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

  Eigen::VectorXd state(auto_aim::Target::kStateSize);
  state <<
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
  return state;
}

std::chrono::steady_clock::time_point steady_time(std::int64_t ns)
{
  return std::chrono::steady_clock::time_point(
    std::chrono::duration_cast<std::chrono::steady_clock::duration>(
      std::chrono::nanoseconds(ns)));
}
}  // namespace

int main(int argc, char ** argv)
{
  if (argc != 4) {
    std::cerr << "Usage: planner_reference_jsonl_replay INPUT.jsonl "
                 "OUTPUT.jsonl CONFIG.yaml\n";
    return 2;
  }

  std::ifstream input(argv[1]);
  std::ofstream output(argv[2]);
  if (!input || !output) {
    std::cerr << "Failed to open input or output JSONL.\n";
    return 1;
  }

  auto_aim::Planner planner(argv[3]);
  auto_aim::Planner current_state_planner(argv[3]);
  auto_aim::Aimer preview_aimer(argv[3]);
  std::optional<std::chrono::steady_clock::time_point> previous_feedback_at;
  std::optional<std::uint64_t> previous_generation;
  bool observed_nonzero_armor_id = false;
  double previous_feedback_yaw = 0.0;
  double previous_feedback_pitch = 0.0;
  double estimated_yaw_rate = 0.0;
  double estimated_pitch_rate = 0.0;
  std::string line;
  std::size_t line_number = 0;
  std::size_t replayed = 0;
  std::size_t skipped = 0;
  while (std::getline(input, line)) {
    ++line_number;
    if (line.empty()) continue;
    const Json row = Json::parse(line);
    if (line_number == 1) {
      output << Json{
        {"event", "planner_reference_replay"},
        {"source_path", argv[1]},
        {"config_path", argv[3]},
        {"target_model", "four_plate_standard"}}.dump() << '\n';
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
      const double feedback_yaw = row.at("rx_feedback_yaw_deg").get<double>() * kDegToRad;
      const double feedback_pitch = row.at("rx_feedback_pitch_deg").get<double>() * kDegToRad;
      // 旧日志没有 RX 速度；回放按图像行间隔近似估计，与实机接收线程的采样率不同。
      if (previous_feedback_at) {
        const double dt = std::chrono::duration<double>(
          planning_at - *previous_feedback_at).count();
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
      previous_feedback_at = planning_at;
      previous_feedback_yaw = feedback_yaw;
      previous_feedback_pitch = feedback_pitch;
      const auto plan = planner.plan(
        target, row.at("aim_bullet_speed_mps").get<double>());
      const auto_aim::PlannerState feedback_state{
        feedback_yaw, estimated_yaw_rate,
        feedback_pitch, estimated_pitch_rate};
      auto_aim::SwitchPreview switch_preview{};
      auto current_plan = current_state_planner.plan(
        control_target, row.at("aim_bullet_speed_mps").get<double>(),
        feedback_state, row.at("aim_armor_id").get<int>(),
        &preview_aimer, &switch_preview);
      current_state_planner.prepare_control_yaw(
        current_plan, generation,
        row.at("aim_armor_id").get<int>(), feedback_state,
        planning_at, &switch_preview, planning_at);

      const Json video_frame_index = row.value("video_frame_index", Json(nullptr));
      Json result{
        {"event", "planner_reference_replay_frame"},
        {"frame", row.value("frame", -1)},
        {"video_frame_index", video_frame_index},
        {"aim_armor_id", row.value("aim_armor_id", -1)},
        {"planner_target_armor_id", plan.diagnostic_valid
          ? Json(plan.planner_target_armor_id) : Json(nullptr)},
        {"planner_target_armor_id_sequence", Json::array()},
        {"source_planner_target_yaw_deg", row.value("planner_target_yaw_deg", 0.0)},
        {"replay_planner_target_yaw_deg", plan.diagnostic_valid
          ? Json(plan.target_yaw * kRadToDeg) : Json(nullptr)},
        {"current_state_target_yaw_deg", current_plan.diagnostic_valid
          ? Json(current_plan.target_yaw * kRadToDeg) : Json(nullptr)},
        {"current_state_cmd_yaw_deg", current_plan.diagnostic_valid
          ? Json(current_plan.yaw * kRadToDeg) : Json(nullptr)},
        {"current_state_tx_yaw_deg", current_plan.tx_yaw_valid
          ? Json(current_plan.tx_yaw * kRadToDeg) : Json(nullptr)},
        {"current_state_tx_yaw_vel_deg_s", current_plan.tx_yaw_valid
          ? Json(current_plan.tx_yaw_vel_rad_s * kRadToDeg) : Json(nullptr)},
        {"current_state_tx_yaw_acc_deg_s2", current_plan.tx_yaw_valid
          ? Json(current_plan.tx_yaw_acc_rad_s2 * kRadToDeg) : Json(nullptr)},
        {"current_state_tx_phase", current_plan.tx_timeline_phase},
        {"current_state_tx_switch", current_plan.tx_armor_switch ? 1 : 0},
        {"current_state_preview_switch_step", current_plan.preview_switch_step},
        {"current_state_tx_mpc_valid", current_plan.tx_mpc_valid ? 1 : 0},
        {"current_state_tx_mpc_action_finite", current_plan.tx_mpc_action_finite ? 1 : 0},
        {"current_state_tx_mpc_iterations", current_plan.tx_mpc_iterations},
        {"current_state_cmd_yaw_vel_deg_s", current_plan.diagnostic_valid
          ? Json(current_plan.yaw_vel * kRadToDeg) : Json(nullptr)},
        {"current_state_cmd_yaw_acc_deg_s2", current_plan.diagnostic_valid
          ? Json(current_plan.yaw_acc * kRadToDeg) : Json(nullptr)},
        {"current_state_planner_target_armor_id", current_plan.diagnostic_valid
          ? Json(current_plan.planner_target_armor_id) : Json(nullptr)},
        {"current_state_solver_converged", current_plan.solver_converged ? 1 : 0},
        {"current_state_fire", current_plan.fire ? 1 : 0},
        {"feedback_velocity_source", "frame_interval_estimate"}};
      if (plan.diagnostic_valid) {
        for (const int id : plan.planner_target_armor_id_sequence) {
          result["planner_target_armor_id_sequence"].push_back(id);
        }
        result["target_yaw_error_deg"] = std::abs(
          std::remainder(
            plan.target_yaw * kRadToDeg -
            row.value("planner_target_yaw_deg", 0.0), 360.0));
      } else {
        ++skipped;
      }
      output << result.dump() << '\n';
      ++replayed;
    } catch (const std::exception &) {
      ++skipped;
    }
  }

  std::cout << "replayed_frames=" << replayed
            << " skipped_frames=" << skipped << '\n';
  return 0;
}
