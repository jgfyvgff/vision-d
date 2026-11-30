#include <algorithm>
#include <cmath>
#include <cstdint>
#include <fstream>
#include <iostream>
#include <iterator>
#include <limits>
#include <map>
#include <optional>
#include <stdexcept>
#include <string>
#include <vector>

#include <nlohmann/json.hpp>

#include "tasks/auto_aim/planner/planner.hpp"
#include "tools/math_tools.hpp"
#include "tools/yaml.hpp"

namespace
{
using Json = nlohmann::json;
constexpr double kRadToDeg = 180.0 / 3.14159265358979323846;
constexpr double kDegToRad = 1.0 / kRadToDeg;

double number(const Json & row, const char * key, double fallback = 0.0)
{
  const auto it = row.find(key);
  return it != row.end() && it->is_number() ? it->get<double>() : fallback;
}

int integer(const Json & row, const char * key, int fallback = -1)
{
  const auto it = row.find(key);
  return it != row.end() && it->is_number_integer() ? it->get<int>() : fallback;
}

bool boolean(const Json & row, const char * key, bool fallback = false)
{
  const auto it = row.find(key);
  if (it == row.end()) return fallback;
  if (it->is_boolean()) return it->get<bool>();
  if (it->is_number()) return it->get<int>() != 0;
  return fallback;
}

std::optional<std::int64_t> int64_value(const Json & row, const char * key)
{
  const auto it = row.find(key);
  if (it == row.end() || !it->is_number_integer()) return std::nullopt;
  return it->get<std::int64_t>();
}

std::vector<double> numeric_array(const Json & row, const char * key)
{
  std::vector<double> result;
  const auto it = row.find(key);
  if (it == row.end() || !it->is_array()) return result;
  result.reserve(it->size());
  for (const auto & value : *it) {
    if (!value.is_number()) return {};
    result.push_back(value.get<double>());
  }
  return result;
}

std::vector<int> integer_array(const Json & row, const char * key)
{
  std::vector<int> result;
  const auto it = row.find(key);
  if (it == row.end() || !it->is_array()) return result;
  result.reserve(it->size());
  for (const auto & value : *it) {
    if (!value.is_number_integer()) return {};
    result.push_back(value.get<int>());
  }
  return result;
}

double percentile(std::vector<double> values, double fraction)
{
  if (values.empty()) return std::numeric_limits<double>::quiet_NaN();
  std::sort(values.begin(), values.end());
  const auto index = static_cast<std::size_t>(
    std::ceil(fraction * static_cast<double>(values.size())) - 1.0);
  return values[std::min(index, values.size() - 1)];
}

struct Sample
{
  std::int64_t time_ns = 0;
  std::uint64_t generation = 0;
  int armor_id = -1;
  double raw_yaw_deg = 0.0;
  double baseline_yaw_deg = 0.0;
  double replay_yaw_deg = 0.0;
  double baseline_error_deg = 0.0;
  double replay_error_deg = 0.0;
  double replay_velocity_deg_s = 0.0;
  bool reference_valid = false;
  double reference_yaw_deg = 0.0;
  double reference_velocity_deg_s = 0.0;
  std::int64_t reference_time_ns = 0;
  bool baseline_fire = false;
  bool replay_fire = false;
  bool mpc_action_finite = false;
  int phase = 0;
  int baseline_phase = 0;
  bool mpc_valid = false;
  int mpc_status = -1;
  int mpc_iterations = 0;
  double mpc_acceleration_rad_s2 = 0.0;
  double mpc_primal_residual = 0.0;
  double mpc_dual_residual = 0.0;
  double mpc_solve_time_ms = 0.0;
};

void print_percentiles(
  const char * label, const std::vector<double> & values, const char * unit)
{
  std::vector<double> finite_values;
  std::copy_if(values.begin(), values.end(), std::back_inserter(finite_values),
    [](double value) {return std::isfinite(value);});
  if (finite_values.empty()) {
    std::cout << label << " P50/P90/P95 = n/a (n=0)\n";
    return;
  }
  std::cout << label << " P50/P90/P95 = "
            << percentile(finite_values, 0.50) << "/"
            << percentile(finite_values, 0.90) << "/"
            << percentile(finite_values, 0.95) << ' ' << unit
            << " (n=" << finite_values.size() << ")\n";
}

struct CommonTxX0
{
  double yaw_deg = 0.0;
  double velocity_deg_s = 0.0;
};

using CommonTxX0Key = std::pair<int, std::uint64_t>;
using CommonTxX0Map = std::map<CommonTxX0Key, CommonTxX0>;

CommonTxX0Map read_common_x0_reference(
  const std::string & path, int expected_preview_steps)
{
  std::ifstream reference(path);
  if (!reference) throw std::runtime_error("failed to open common-x0 reference");

  CommonTxX0Map result;
  std::optional<std::uint64_t> previous_generation;
  int previous_phase = -1;
  std::string text;
  while (std::getline(reference, text)) {
    if (text.empty()) continue;
    const Json row = Json::parse(text);
    if (row.value("event", std::string()) != "planner_tx_mpc_replay") continue;
    if (row.value("tx_model", std::string()) != "legacy" ||
        row.value("variant", std::string()) != "A" ||
        integer(row, "preview_window_steps") != expected_preview_steps) {
      throw std::runtime_error(
        "common-x0 reference must be a matching legacy A replay");
    }

    const int frame = integer(row, "frame");
    const auto generation = static_cast<std::uint64_t>(
      std::max(0, integer(row, "tracker_generation", 0)));
    const int phase = integer(row, "tx_phase", -1);
    if (previous_generation && *previous_generation == generation &&
        previous_phase == 0 && phase == 1) {
      const auto yaw = row.find("tx_mpc_x0_yaw_unwrapped_deg");
      const auto velocity = row.find("tx_mpc_x0_velocity_deg_s");
      if (frame < 0 || yaw == row.end() || !yaw->is_number() ||
          velocity == row.end() || !velocity->is_number()) {
        throw std::runtime_error("legacy Phase 0->1 row is missing TX x0");
      }
      result[{frame, generation}] = {yaw->get<double>(), velocity->get<double>()};
    }
    previous_generation = generation;
    previous_phase = phase;
  }
  if (result.empty()) throw std::runtime_error("no legacy Phase 0->1 TX states found");
  return result;
}

}  // namespace

int main(int argc, char ** argv)
{
  if (argc < 3 || argc > 8) {
    std::cerr << "Usage: planner_tx_jsonl_replay INPUT.jsonl OUTPUT.jsonl "
                 "[CONFIG.yaml] [A|B|C|D] [PREVIEW_WINDOW_STEPS] "
                 "[legacy|corrected|corrected_dt0] [COMMON_X0_REFERENCE.jsonl]\n";
    return 2;
  }

  const std::string input_path = argv[1];
  const std::string output_path = argv[2];
  const std::string config_path = argc >= 4 ? argv[3] : "configs/sentry_srm.yaml";
  const std::string variant = argc >= 5 ? argv[4] : "A";
  const std::string tx_model = argc >= 7 ? argv[6] : "legacy";
  const std::string common_x0_path = argc >= 8 ? argv[7] : "";
  if (variant != "A" && variant != "B" && variant != "C" && variant != "D") {
    std::cerr << "Variant must be A, B, C, or D.\n";
    return 2;
  }
    if (tx_model != "legacy" && tx_model != "corrected" &&
        tx_model != "corrected_dt0" &&
        tx_model != "corrected_dt0_mask_cross_id_uref" &&
        tx_model != "corrected_dt0_admm_four_way") {
        std::cerr << "Invalid TX replay model.\n";
        return 2;
    }

  std::ifstream input(input_path);
  std::ofstream output(output_path);
  if (!input || !output) {
    std::cerr << "Failed to open input or output JSONL.\n";
    return 1;
  }

  auto config = tools::load(config_path);
  auto_aim::TxReplayOptions options;
  options.preview_window_steps = 10;  // A 组固定原始 100 ms 基线。
  if (variant != "A") {
    options.preview_window_steps = 14;
    options.yaw_velocity_weight = 0.0;
  }
  if (variant == "C" || variant == "D") options.blend_duration_ms = 120.0;
  if (variant == "D") options.yaw_velocity_weight = 5000.0;
    const bool four_way_admm = tx_model == "corrected_dt0_admm_four_way";
    const bool actual_dt_model = tx_model == "corrected_dt0" ||
        tx_model == "corrected_dt0_mask_cross_id_uref" || four_way_admm;
    options.corrected_tx_position_model =
        tx_model == "corrected" || actual_dt_model;
    options.actual_dt_first_step_model = actual_dt_model;
    options.suppress_cross_id_u_ref =
        tx_model == "corrected_dt0_mask_cross_id_uref";
    options.collect_tx_mpc_trajectory =
        tx_model == "corrected" || actual_dt_model;
  // A 组显式步数只扫描预览时机，沿用 YAML 权重且不启用过渡。
  if (argc >= 6) {
    const std::string value = argv[5];
    std::size_t parsed = 0;
    try {
      options.preview_window_steps = std::stoi(value, &parsed);
    } catch (const std::exception &) {
      std::cerr << "PREVIEW_WINDOW_STEPS must be an integer in [1, HORIZON).\n";
      return 2;
    }
    if (parsed != value.size() || options.preview_window_steps < 1 ||
        options.preview_window_steps >= auto_aim::HORIZON) {
      std::cerr << "PREVIEW_WINDOW_STEPS must be an integer in [1, HORIZON).\n";
      return 2;
    }
  }
  CommonTxX0Map common_x0_reference;
  if (!common_x0_path.empty()) {
    if (!options.corrected_tx_position_model || variant != "A" ||
        options.preview_window_steps != 8 || options.blend_duration_ms != 0.0) {
      std::cerr << "Common-x0 replay requires a corrected model, A variant, "
                   "80 ms preview, and no blend.\n";
      return 2;
    }
    try {
      common_x0_reference = read_common_x0_reference(
        common_x0_path, options.preview_window_steps);
    } catch (const std::exception & error) {
      std::cerr << "Invalid common-x0 reference: " << error.what() << '\n';
      return 2;
    }
  }
  auto_aim::Planner planner(config_path, options);
  std::vector<Sample> samples;
  std::vector<double> baseline_errors;
  std::vector<double> replay_errors;
  std::vector<double> replay_vs_logged_errors;
  std::vector<double> phase01_reference_entry_errors;
  std::vector<double> phase12_reference_replan_errors;
  std::vector<double> phase1_old_board_errors;
  std::vector<double> switch_new_board_errors;
  std::vector<double> active_blend_durations_ms;
  std::size_t historical_fire_lost = 0;
  std::size_t historical_fire_gained = 0;
  std::size_t phase_mismatch_frames = 0;
  std::size_t fire_mismatch_frames = 0;
  std::string line_text;
  std::size_t line_number = 0;
  std::size_t parsed_frames = 0;
  std::size_t replayed_frames = 0;
  std::size_t common_x0_requested_frames = 0;
  std::size_t common_x0_applied_frames = 0;
  std::size_t fallback_clock_frames = 0;
  std::size_t invalid_json_rows = 0;
  std::int64_t first_time_ns = 0;

  while (std::getline(input, line_text)) {
    ++line_number;
    if (line_text.empty()) continue;
    Json row;
    try {
      row = Json::parse(line_text);
    } catch (const std::exception & error) {
      ++invalid_json_rows;
      std::cerr << "Skipping invalid JSON at line " << line_number << ": "
                << error.what() << '\n';
      continue;
    }
    if (row.value("event", std::string()) != "frame") continue;
    ++parsed_frames;
    const auto start_ns = int64_value(row, "planner_start_steady_ns");
    const auto exact_tx_ns = int64_value(row, "planner_tx_prepare_steady_ns");
    const double planner_ms = number(row, "latency_planner_ms", 0.0);
    if (!start_ns || !row.contains("aim_armor_id") ||
        !row["aim_armor_id"].is_number_integer() ||
        !boolean(row, "planner_diagnostic_valid")) {
      continue;
    }

    std::int64_t now_ns = exact_tx_ns.value_or(
      *start_ns + static_cast<std::int64_t>(planner_ms * 1e6));
    if (!exact_tx_ns) ++fallback_clock_frames;
    if (first_time_ns == 0) first_time_ns = now_ns;

    const double feedback_yaw_deg = number(
      row, "rx_feedback_yaw_deg", std::numeric_limits<double>::quiet_NaN());
    if (!std::isfinite(feedback_yaw_deg)) continue;
    auto_aim::Plan plan{};
    plan.control = boolean(row, "planner_control");
    plan.fire = boolean(row, "planner_fire");
    plan.diagnostic_valid = true;
    plan.solver_converged = boolean(row, "planner_solver_converged");
    plan.feedback_alignment_valid = boolean(row, "planner_feedback_alignment_valid");
    plan.planner_target_armor_id = integer(row, "planner_target_armor_id");
    plan.fire_alignment_error_rad = number(
      row, "planner_fire_alignment_error_deg",
      std::numeric_limits<double>::infinity()) * kDegToRad;
    plan.yaw = static_cast<float>(number(row, "planner_yaw_deg") * kDegToRad);
    plan.yaw_vel = static_cast<float>(number(row, "planner_yaw_vel_rad_s"));
    plan.pitch = static_cast<float>(number(row, "planner_pitch_deg") * kDegToRad);
    plan.command_target_yaw = static_cast<float>(
      number(row, "planner_command_target_yaw_deg") * kDegToRad);
    plan.command_target_yaw_vel = static_cast<float>(
      number(row, "planner_command_target_yaw_vel_rad_s"));
    plan.command_target_pitch = static_cast<float>(
      number(row, "planner_command_target_pitch_deg") * kDegToRad);
    const int armor_id = integer(row, "aim_armor_id");
    const auto generation = static_cast<std::uint64_t>(
      std::max<std::int64_t>(0, static_cast<std::int64_t>(
        number(row, "tracker_generation", 0.0))));
    plan.tx_admm_four_way_requested = four_way_admm &&
      integer(row, "frame", -1) == 6243 && generation == 4;
    const auto common_x0 = common_x0_reference.find(
      {integer(row, "frame", -1), generation});
    if (common_x0 != common_x0_reference.end()) {
      plan.tx_replay_common_x0_requested = true;
      plan.tx_replay_common_x0_yaw_rad =
        common_x0->second.yaw_deg * kDegToRad;
      plan.tx_replay_common_x0_velocity_rad_s =
        common_x0->second.velocity_deg_s * kDegToRad;
      ++common_x0_requested_frames;
    }

    auto_aim::SwitchPreview preview{};
    preview.valid = boolean(row, "planner_preview_valid");
    preview.switch_step = integer(row, "planner_preview_switch_step");
    preview.switch_id = integer(row, "planner_preview_switch_id");
    preview.trajectory_base_offset_ms = number(
      row, "planner_preview_base_offset_ms", 0.0);
    const auto yaw_degrees = numeric_array(row, "planner_preview_yaw_sequence_deg");
    const auto armor_ids = integer_array(row, "planner_preview_armor_id_sequence");
    const auto yaw_velocities = numeric_array(
      row, "planner_preview_yaw_velocity_sequence_rad_s");
    if (preview.valid && yaw_degrees.size() == auto_aim::HORIZON &&
        armor_ids.size() == auto_aim::HORIZON) {
      for (std::size_t step = 0; step < auto_aim::HORIZON; ++step) {
        preview.yaw_rad[step] = yaw_degrees[step] * kDegToRad;
        preview.armor_id[step] = armor_ids[step];
      }
      if (yaw_velocities.size() == auto_aim::HORIZON) {
        std::copy(yaw_velocities.begin(), yaw_velocities.end(),
          preview.yaw_vel_rad_s.begin());
      } else {
        // 旧日志没有每列角速度；按同一时间轴角度的最短角差重建，供离线反事实。
        for (int step = 0; step < auto_aim::HORIZON - 1; ++step) {
          preview.yaw_vel_rad_s[static_cast<std::size_t>(step)] =
            tools::limit_rad(preview.yaw_rad[static_cast<std::size_t>(step + 1)] -
                             preview.yaw_rad[static_cast<std::size_t>(step)]) /
            auto_aim::DT;
        }
        preview.yaw_vel_rad_s.back() = preview.yaw_vel_rad_s[
          static_cast<std::size_t>(auto_aim::HORIZON - 2)];
        if (preview.switch_step >= 0 && preview.switch_step < auto_aim::HORIZON) {
          const double switch_velocity = number(
            row, "planner_preview_switch_yaw_vel_rad_s",
            std::numeric_limits<double>::quiet_NaN());
          if (std::isfinite(switch_velocity)) {
            preview.yaw_vel_rad_s[static_cast<std::size_t>(preview.switch_step)] =
              switch_velocity;
          }
        }
      }
    } else {
      preview.valid = false;
    }

    const auto clock_time = std::chrono::steady_clock::time_point(
      std::chrono::duration_cast<std::chrono::steady_clock::duration>(
        std::chrono::nanoseconds(now_ns)));
    const auto preview_origin = std::chrono::steady_clock::time_point(
      std::chrono::duration_cast<std::chrono::steady_clock::duration>(
        std::chrono::nanoseconds(*start_ns)));
    // 回放与实机共用反馈初态、目标参考及最终开火门，避免 TX 阶段统计失真。
    const auto_aim::PlannerState feedback{
      feedback_yaw_deg * kDegToRad,
      number(row, "rx_feedback_yaw_vel_deg_s") * kDegToRad,
      -number(row, "rx_feedback_pitch_deg") * kDegToRad,
      -number(row, "rx_feedback_pitch_vel_deg_s") * kDegToRad};
    const auto solve_started = std::chrono::steady_clock::now();
    planner.prepare_control_yaw(
      plan, generation, armor_id, feedback, clock_time, &preview, preview_origin);
    common_x0_applied_frames += plan.tx_replay_common_x0_applied ? 1U : 0U;
    const double solve_time_ms = std::chrono::duration<double, std::milli>(
      std::chrono::steady_clock::now() - solve_started).count();
    if (!plan.tx_yaw_valid) continue;
    ++replayed_frames;

    const double raw_deg = plan.tx_raw_yaw * kRadToDeg;
    const double baseline_deg = number(row, "planner_tx_yaw_deg", raw_deg);
    const double replay_deg = plan.tx_yaw * kRadToDeg;
    const double baseline_error = std::abs(tools::limit_rad(
      (baseline_deg - raw_deg) * kDegToRad)) * kRadToDeg;
    const double replay_error = std::abs(tools::limit_rad(
      (replay_deg - raw_deg) * kDegToRad)) * kRadToDeg;
    const bool replay_fire = plan.fire;
    const double replay_vs_logged_error = std::abs(tools::limit_rad(
      (replay_deg - baseline_deg) * kDegToRad)) * kRadToDeg;
    const int baseline_phase = integer(row, "planner_tx_phase", 0);
    phase_mismatch_frames += baseline_phase != plan.tx_timeline_phase ? 1U : 0U;
    fire_mismatch_frames += boolean(row, "planner_fire") != replay_fire ? 1U : 0U;
    const bool same_generation = !samples.empty() &&
      samples.back().generation == generation;
    const bool board_switch = same_generation && samples.back().armor_id != armor_id;
    const bool phase01 = same_generation && samples.back().phase == 0 &&
      plan.tx_timeline_phase == 1;
    const bool phase12 = same_generation && samples.back().phase == 1 &&
      plan.tx_timeline_phase == 2;
    double reference_replan_error = std::numeric_limits<double>::quiet_NaN();
    if (same_generation && samples.back().reference_valid &&
        plan.tx_reference_valid) {
      const double reference_dt = (plan.tx_reference_steady_ns -
        samples.back().reference_time_ns) * 1e-9;
      if (reference_dt >= 0.0 && reference_dt <= 0.2) {
        const double previous_reference = samples.back().reference_yaw_deg +
          samples.back().reference_velocity_deg_s * reference_dt;
        reference_replan_error = std::abs(tools::limit_rad(
          (plan.tx_reference_yaw_rad * kRadToDeg - previous_reference) *
          kDegToRad)) * kRadToDeg;
      }
    }
    double phase01_entry_error = std::numeric_limits<double>::quiet_NaN();
    if (phase01 && plan.tx_reference_valid) {
      phase01_entry_error = std::abs(tools::limit_rad(
        plan.tx_reference_yaw_rad - samples.back().replay_yaw_deg *
        kDegToRad)) * kRadToDeg;
      phase01_reference_entry_errors.push_back(phase01_entry_error);
      if (plan.tx_blend_active) {
        active_blend_durations_ms.push_back(plan.tx_blend_duration_ms);
      }
    }
    if (phase12 && std::isfinite(reference_replan_error)) {
      phase12_reference_replan_errors.push_back(reference_replan_error);
    }
    if (plan.tx_timeline_phase == 1) phase1_old_board_errors.push_back(replay_error);
    if (board_switch) switch_new_board_errors.push_back(replay_error);
    historical_fire_lost += boolean(row, "planner_fire") && !replay_fire ? 1U : 0U;
    historical_fire_gained += !boolean(row, "planner_fire") && replay_fire ? 1U : 0U;

    Sample sample;
    sample.time_ns = now_ns;
    sample.generation = generation;
    sample.armor_id = armor_id;
    sample.raw_yaw_deg = raw_deg;
    sample.baseline_yaw_deg = baseline_deg;
    sample.replay_yaw_deg = replay_deg;
    sample.baseline_error_deg = baseline_error;
    sample.replay_error_deg = replay_error;
    sample.replay_velocity_deg_s = 0.0;
    sample.reference_valid = plan.tx_reference_valid;
    sample.reference_yaw_deg = plan.tx_reference_yaw_rad * kRadToDeg;
    sample.reference_velocity_deg_s = plan.tx_reference_yaw_vel_rad_s * kRadToDeg;
    sample.reference_time_ns = plan.tx_reference_steady_ns;
    sample.baseline_fire = boolean(row, "planner_fire");
    sample.replay_fire = replay_fire;
    sample.mpc_action_finite = plan.tx_mpc_action_finite;
    sample.phase = plan.tx_timeline_phase;
    sample.baseline_phase = baseline_phase;
    sample.mpc_valid = plan.tx_mpc_valid;
    sample.mpc_status = plan.tx_mpc_solver_status;
    sample.mpc_iterations = plan.tx_mpc_iterations;
    sample.mpc_acceleration_rad_s2 = plan.tx_mpc_acceleration_rad_s2;
    sample.mpc_primal_residual = plan.tx_mpc_primal_residual_max;
    sample.mpc_dual_residual = plan.tx_mpc_dual_residual_max;
    sample.mpc_solve_time_ms = solve_time_ms;
    if (!samples.empty() && samples.back().generation == generation) {
      const double dt = (now_ns - samples.back().time_ns) * 1e-9;
      if (dt > 0.0) {
        sample.replay_velocity_deg_s = tools::limit_rad(
          (replay_deg - samples.back().replay_yaw_deg) * kDegToRad) * kRadToDeg / dt;
      }
    }
    samples.push_back(sample);
    baseline_errors.push_back(baseline_error);
    replay_errors.push_back(replay_error);
    replay_vs_logged_errors.push_back(replay_vs_logged_error);

    const double time_s = (now_ns - first_time_ns) * 1e-9;
    Json acceleration_sequence = nullptr;
    Json predicted_yaw_sequence = nullptr;
    Json predicted_velocity_sequence = nullptr;
    if (plan.tx_mpc_diagnostic_valid &&
        (plan.tx_timeline_phase == 1 || plan.tx_timeline_phase == 2 ||
         board_switch)) {
      acceleration_sequence = plan.tx_mpc_acceleration_sequence_rad_s2;
    }
    if (!plan.tx_mpc_predicted_yaw_sequence_rad.empty()) {
      predicted_yaw_sequence = Json::array();
      predicted_velocity_sequence = Json::array();
      for (const double value : plan.tx_mpc_predicted_yaw_sequence_rad) {
        predicted_yaw_sequence.push_back(value * kRadToDeg);
      }
      for (const double value : plan.tx_mpc_predicted_velocity_sequence_rad_s) {
        predicted_velocity_sequence.push_back(value * kRadToDeg);
      }
    }
    Json out{
      {"event", "planner_tx_mpc_replay"},
      {"variant", variant},
      {"tx_model", tx_model},
      {"preview_window_steps", options.preview_window_steps},
      {"frame", integer(row, "frame", -1)},
      {"time_s", time_s},
      {"aim_armor_id", armor_id},
      {"tracker_generation", generation},
      {"raw_yaw_deg", raw_deg},
      {"baseline_tx_yaw_deg", baseline_deg},
      {"mpc_tx_yaw_deg", replay_deg},
      {"replay_vs_logged_tx_error_deg", replay_vs_logged_error},
      {"baseline_tx_error_deg", baseline_error},
      {"mpc_tx_error_deg", replay_error},
      {"mpc_tx_velocity_deg_s", sample.replay_velocity_deg_s},
      {"tx_reference_yaw_deg", plan.tx_reference_valid
        ? Json(sample.reference_yaw_deg) : Json(nullptr)},
      {"tx_reference_velocity_deg_s", plan.tx_reference_valid
        ? Json(sample.reference_velocity_deg_s) : Json(nullptr)},
      {"tx_reference_steady_ns", plan.tx_reference_valid
        ? Json(sample.reference_time_ns) : Json(nullptr)},
      {"tx_mpc_actual_dt_ms", plan.tx_mpc_diagnostic_valid
        ? Json(plan.tx_mpc_actual_dt_s * 1000.0) : Json(nullptr)},
      {"tx_mpc_model_dt_ms", plan.tx_mpc_diagnostic_valid
        ? Json(auto_aim::DT * 1000.0) : Json(nullptr)},
      {"tx_mpc_first_stage_dt_ms", plan.tx_mpc_diagnostic_valid
        ? Json((options.actual_dt_first_step_model
            ? plan.tx_mpc_actual_dt_s : auto_aim::DT) * 1000.0)
        : Json(nullptr)},
      {"tx_mpc_future_stage_dt_ms", plan.tx_mpc_diagnostic_valid
        ? Json(auto_aim::DT * 1000.0) : Json(nullptr)},
      {"tx_mpc_x0_time_s", plan.tx_mpc_diagnostic_valid
        ? Json(time_s - plan.tx_mpc_actual_dt_s) : Json(nullptr)},
      {"tx_mpc_x0_reference_time_s", plan.tx_mpc_diagnostic_valid
        ? Json(time_s - plan.tx_mpc_actual_dt_s + 2.0 * auto_aim::DT)
        : Json(nullptr)},
      {"tx_mpc_x0_yaw_unwrapped_deg", plan.tx_mpc_diagnostic_valid
        ? Json(plan.tx_mpc_x0_yaw_rad * kRadToDeg) : Json(nullptr)},
      {"tx_mpc_x0_velocity_deg_s", plan.tx_mpc_diagnostic_valid
        ? Json(plan.tx_mpc_x0_velocity_rad_s * kRadToDeg) : Json(nullptr)},
      {"tx_common_x0_requested", plan.tx_replay_common_x0_requested ? 1 : 0},
      {"tx_common_x0_applied", plan.tx_replay_common_x0_applied ? 1 : 0},
      {"tx_mpc_reference_time_s", plan.tx_reference_valid
        ? Json(time_s + (plan.tx_reference_steady_ns - now_ns) * 1e-9)
        : Json(nullptr)},
      {"tx_mpc_reference_yaw_unwrapped_deg", plan.tx_reference_valid
        ? Json(plan.tx_reference_yaw_unwrapped_rad * kRadToDeg) : Json(nullptr)},
      {"tx_mpc_reference_velocity_deg_s", plan.tx_reference_valid
        ? Json(plan.tx_reference_yaw_vel_rad_s * kRadToDeg) : Json(nullptr)},
      {"tx_mpc_x1_time_s", plan.tx_mpc_diagnostic_valid
        ? Json(time_s) : Json(nullptr)},
      {"tx_mpc_x1_yaw_unwrapped_deg", plan.tx_mpc_diagnostic_valid
        ? Json(plan.tx_mpc_x1_yaw_rad * kRadToDeg) : Json(nullptr)},
      {"tx_mpc_x1_velocity_deg_s", plan.tx_mpc_diagnostic_valid
        ? Json(plan.tx_mpc_x1_velocity_rad_s * kRadToDeg) : Json(nullptr)},
      {"tx_mpc_optimizer_acceleration_sequence_rad_s2", acceleration_sequence},
      {"tx_mpc_predicted_yaw_sequence_deg", predicted_yaw_sequence},
      {"tx_mpc_predicted_velocity_sequence_deg_s", predicted_velocity_sequence},
      {"tx_mpc_reference_time_offset_ms_sequence",
        [&]() {
          Json values = Json::array();
          for (double value : plan.tx_mpc_reference_time_offset_s) {
            values.push_back(value * 1000.0);
          }
          return values;
        }()},
      {"tx_mpc_reference_yaw_sequence_deg", [&]() {
        Json values = Json::array();
        for (double value : plan.tx_mpc_reference_yaw_sequence_rad) {
          values.push_back(value * kRadToDeg);
        }
        return values;
      }()},
      {"tx_mpc_reference_velocity_sequence_deg_s", [&]() {
        Json values = Json::array();
        for (double value : plan.tx_mpc_reference_velocity_sequence_rad_s) {
          values.push_back(value * kRadToDeg);
        }
        return values;
      }()},
      {"tx_mpc_reference_armor_id_from_sequence",
        plan.tx_mpc_reference_armor_id_from},
      {"tx_mpc_reference_armor_id_to_sequence",
        plan.tx_mpc_reference_armor_id_to},
      {"tx_mpc_position_velocity_raw_deg_s_sequence", [&]() {
        Json values = Json::array();
        for (double value : plan.tx_mpc_position_velocity_raw_rad_s) {
          values.push_back(value * kRadToDeg);
        }
        return values;
      }()},
      {"tx_mpc_u_ref_unmasked_rad_s2_sequence",
        plan.tx_mpc_u_ref_unmasked_rad_s2},
      {"tx_mpc_u_ref_applied_rad_s2_sequence",
        plan.tx_mpc_u_ref_applied_rad_s2},
      {"tx_mpc_u_ref_cross_id_mask_sequence",
        plan.tx_mpc_u_ref_cross_id_mask},
      {"tx_reference_replan_error_deg", std::isfinite(reference_replan_error)
        ? Json(reference_replan_error) : Json(nullptr)},
      {"phase01_reference_entry_error_deg", std::isfinite(phase01_entry_error)
        ? Json(phase01_entry_error) : Json(nullptr)},
      {"tx_blend_active", plan.tx_blend_active ? 1 : 0},
      {"tx_blend_duration_ms", plan.tx_blend_active
        ? Json(plan.tx_blend_duration_ms) : Json(nullptr)},
      {"mpc_tx_acceleration_rad_s2", plan.tx_mpc_acceleration_rad_s2},
      {"mpc_solver_valid", plan.tx_mpc_valid ? 1 : 0},
      {"mpc_action_finite", plan.tx_mpc_action_finite ? 1 : 0},
      {"mpc_solver_status", plan.tx_mpc_solver_status},
      {"mpc_solver_iterations", plan.tx_mpc_iterations},
      {"mpc_primal_residual_max", plan.tx_mpc_primal_residual_max},
      {"mpc_dual_residual_max", plan.tx_mpc_dual_residual_max},
      {"mpc_solve_time_ms", solve_time_ms},
      {"tx_phase", plan.tx_timeline_phase},
      {"baseline_tx_phase", baseline_phase},
      {"board_switch", board_switch ? 1 : 0},
      {"baseline_fire_eligible", sample.baseline_fire ? 1 : 0},
      {"mpc_fire_eligible", replay_fire ? 1 : 0}};
    if (plan.tx_admm_four_way) {
      const auto &diagnostic = *plan.tx_admm_four_way;
      static const std::array<const char *, 4> names{
        "A_original_cold", "B_masked_cold", "C_original_hot", "D_masked_hot"};
      Json groups = Json::array();
      for (std::size_t index = 0; index < diagnostic.groups.size(); ++index) {
        const auto &group = diagnostic.groups[index];
        Json iterations = Json::array();
        for (const auto &sample : group.iteration_trace) {
          iterations.push_back({
            {"solve_call", sample.solve_call}, {"iteration", sample.iteration},
            {"primal_state", sample.primal_state},
            {"primal_input", sample.primal_input},
            {"dual_state", sample.dual_state}, {"dual_input", sample.dual_input}});
        }
        groups.push_back({
          {"name", names[index]}, {"solver_status", group.solver_status},
          {"solve_calls", group.solve_calls},
          {"final_call_iterations", group.final_call_iterations},
          {"first_acceleration_rad_s2", group.first_acceleration_rad_s2},
          {"acceleration_sequence_rad_s2", group.acceleration_sequence_rad_s2},
          {"iterations", std::move(iterations)}});
      }
      out["tx_admm_four_way"] = {
        {"problem", {
          {"actual_dt_s", diagnostic.actual_dt_s},
          {"future_dt_s", diagnostic.future_dt_s},
          {"x0", diagnostic.x0},
          {"reference_time_offset_s", diagnostic.reference_time_offset_s},
          {"x_ref_yaw_rad", diagnostic.x_ref_yaw_rad},
          {"x_ref_velocity_rad_s", diagnostic.x_ref_velocity_rad_s},
          {"u_ref_original_rad_s2", diagnostic.u_ref_original_rad_s2},
          {"u_ref_masked_rad_s2", diagnostic.u_ref_masked_rad_s2},
          {"first_A_row_major", diagnostic.first_A_row_major},
          {"first_B_row_major", diagnostic.first_B_row_major},
          {"future_A_row_major", diagnostic.future_A_row_major},
          {"future_B_row_major", diagnostic.future_B_row_major},
          {"objective_Q_diagonal", diagnostic.objective_Q_diagonal},
          {"objective_R_diagonal", diagnostic.objective_R_diagonal},
          {"internal_Q_diagonal", diagnostic.internal_Q_diagonal},
          {"internal_R_diagonal", diagnostic.internal_R_diagonal},
          {"x_min_row_major", diagnostic.x_min_row_major},
          {"x_max_row_major", diagnostic.x_max_row_major},
          {"u_min_row_major", diagnostic.u_min_row_major},
          {"u_max_row_major", diagnostic.u_max_row_major},
          {"rho", diagnostic.rho}, {"abs_pri_tol", diagnostic.abs_pri_tol},
          {"abs_dua_tol", diagnostic.abs_dua_tol}, {"max_iter", diagnostic.max_iter},
          {"check_termination", diagnostic.check_termination},
          {"en_state_bound", diagnostic.en_state_bound},
          {"en_input_bound", diagnostic.en_input_bound},
          {"en_state_soc", diagnostic.en_state_soc},
          {"en_input_soc", diagnostic.en_input_soc},
          {"en_state_linear", diagnostic.en_state_linear},
          {"en_input_linear", diagnostic.en_input_linear}}},
        {"hot_snapshot", {
          {"source", "frame6243_pre_solve"},
          {"restored_for", {"C_original_hot", "D_masked_hot"}},
          {"copied_objects", {"TinyWorkspace", "TinySolution", "TinyCache"}},
          {"workspace_state", {
            "x", "u", "q", "r", "p", "d", "v", "vnew", "z", "znew",
            "g", "y", "vc", "vcnew", "zc", "zcnew", "gc", "yc",
            "vl", "vlnew", "zl", "zlnew", "gl", "yl", "Qu"}}}},
        {"groups", std::move(groups)}};
    }
    output << out.dump() << '\n';
  }

  std::vector<double> tx_rates;
  std::vector<double> tx_accelerations;
  std::vector<double> mpc_phase_accelerations;
  std::vector<double> mpc_phase_solve_times;
  std::vector<double> mpc_phase_primal_residuals;
  std::vector<double> mpc_phase_dual_residuals;
  std::size_t baseline_fire_frames = 0;
  std::size_t replay_fire_frames = 0;
  std::size_t switch_count = 0;
  std::size_t mpc_phase_frames = 0;
  std::size_t mpc_converged_frames = 0;
  std::size_t mpc_finite_action_frames = 0;
  std::vector<double> baseline_recovery_ms;
  std::vector<double> replay_recovery_ms;
  for (std::size_t index = 0; index < samples.size(); ++index) {
    baseline_fire_frames += samples[index].baseline_fire ? 1U : 0U;
    replay_fire_frames += samples[index].replay_fire ? 1U : 0U;
    if (samples[index].phase != 0) {
      ++mpc_phase_frames;
      mpc_converged_frames += samples[index].mpc_valid ? 1U : 0U;
      mpc_finite_action_frames += samples[index].mpc_action_finite ? 1U : 0U;
      mpc_phase_accelerations.push_back(
        std::abs(samples[index].mpc_acceleration_rad_s2) * kRadToDeg);
      mpc_phase_solve_times.push_back(samples[index].mpc_solve_time_ms);
      mpc_phase_primal_residuals.push_back(samples[index].mpc_primal_residual);
      mpc_phase_dual_residuals.push_back(samples[index].mpc_dual_residual);
    }
    if (index == 0 || samples[index - 1].generation != samples[index].generation) continue;
    const double dt = (samples[index].time_ns - samples[index - 1].time_ns) * 1e-9;
    if (dt <= 0.0) continue;
    const double velocity = tools::limit_rad(
      (samples[index].replay_yaw_deg - samples[index - 1].replay_yaw_deg) *
      kDegToRad) * kRadToDeg / dt;
    tx_rates.push_back(std::abs(velocity));
    if (index > 1 && samples[index - 2].generation == samples[index].generation) {
      const double previous_dt =
        (samples[index - 1].time_ns - samples[index - 2].time_ns) * 1e-9;
      if (previous_dt > 0.0) {
        const double previous_velocity = tools::limit_rad(
          (samples[index - 1].replay_yaw_deg - samples[index - 2].replay_yaw_deg) *
          kDegToRad) * kRadToDeg / previous_dt;
        tx_accelerations.push_back(std::abs((velocity - previous_velocity) / dt));
      }
    }
    if (samples[index - 1].armor_id == samples[index].armor_id) continue;
    ++switch_count;
    const auto first_after = index;
    const auto last_after = std::min(samples.size(), index + 101);
    auto recovery = [&](bool replay) -> double {
      for (std::size_t next = first_after; next < last_after; ++next) {
        if (samples[next].generation != samples[index].generation) break;
        const double error = replay
          ? samples[next].replay_error_deg : samples[next].baseline_error_deg;
        if (error <= 0.172) {
          return (samples[next].time_ns - samples[index].time_ns) * 1e-6;
        }
      }
      return std::numeric_limits<double>::quiet_NaN();
    };
    const double baseline_ms = recovery(false);
    const double replay_ms = recovery(true);
    if (std::isfinite(baseline_ms)) baseline_recovery_ms.push_back(baseline_ms);
    if (std::isfinite(replay_ms)) replay_recovery_ms.push_back(replay_ms);
  }

  std::cout << "Variant=" << variant
            << ", preview window=" << options.preview_window_steps << " steps"
            << ", JSONL frames=" << parsed_frames
            << ", replayed=" << replayed_frames
            << ", clock fallback rows=" << fallback_clock_frames
            << ", invalid rows skipped=" << invalid_json_rows << '\n';
  std::cout << "Armor switches=" << switch_count << '\n';
  std::cout << "Common TX x0 requested/applied="
            << common_x0_requested_frames << "/" << common_x0_applied_frames << '\n';
  print_percentiles("Baseline |TX-raw|", baseline_errors, "deg");
  print_percentiles("MPC |TX-raw|", replay_errors, "deg");
  print_percentiles("Replay vs logged |TX|", replay_vs_logged_errors, "deg");
  std::cout << "Baseline phase mismatches=" << phase_mismatch_frames
            << ", fire mismatches=" << fire_mismatch_frames << '\n';
  std::cout << "TX max observed speed="
            << (tx_rates.empty() ? 0.0 : *std::max_element(tx_rates.begin(), tx_rates.end()))
            << " deg/s; max finite-difference acceleration="
            << (tx_accelerations.empty() ? 0.0 :
                *std::max_element(tx_accelerations.begin(), tx_accelerations.end()))
            << " deg/s^2\n";
  std::cout << "MPC-phase max applied acceleration="
            << (mpc_phase_accelerations.empty() ? 0.0 :
                *std::max_element(mpc_phase_accelerations.begin(),
                                  mpc_phase_accelerations.end()))
            << " deg/s^2 (limit "
            << tools::read<double>(config, "max_yaw_acc") * kRadToDeg
            << " deg/s^2)\n";
  std::cout << "MPC phase frames=" << mpc_phase_frames
            << ", converged=" << mpc_converged_frames
            << ", finite-action solves=" << mpc_finite_action_frames << '\n';
  print_percentiles("MPC-phase solve time", mpc_phase_solve_times, "ms");
  print_percentiles("MPC-phase primal residual", mpc_phase_primal_residuals, "rad/state");
  print_percentiles("MPC-phase dual residual", mpc_phase_dual_residuals, "solver units");
  std::cout << "Fire-eligible frames (baseline logged / MPC reconstructed)="
            << baseline_fire_frames << "/" << replay_fire_frames << '\n';
  print_percentiles("Baseline post-switch TX gate recovery", baseline_recovery_ms, "ms");
  print_percentiles("MPC post-switch TX gate recovery", replay_recovery_ms, "ms");
  print_percentiles("Phase 0->1 reference entry error",
    phase01_reference_entry_errors, "deg");
  print_percentiles("Phase 1->2 reference replan error",
    phase12_reference_replan_errors, "deg");
  print_percentiles("Phase 1 TX error to old board",
    phase1_old_board_errors, "deg");
  print_percentiles("At-switch TX error to new board",
    switch_new_board_errors, "deg");
  print_percentiles("Active blend duration", active_blend_durations_ms, "ms");
  std::cout << "Historical-feedback fire eligibility lost/gained="
            << historical_fire_lost << "/" << historical_fire_gained << '\n';
  std::cout << "Replay JSONL: " << output_path << '\n';
  std::cout << "Offline command-side replay only; it does not simulate gimbal feedback or shots.\n";
  return samples.empty() ? 1 : 0;
}
