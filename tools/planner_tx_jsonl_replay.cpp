#include <algorithm>
#include <cmath>
#include <cstdint>
#include <fstream>
#include <iostream>
#include <iterator>
#include <limits>
#include <optional>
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
  bool baseline_fire = false;
  bool replay_fire = false;
  bool mpc_action_finite = false;
  int phase = 0;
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

}  // namespace

int main(int argc, char ** argv)
{
  if (argc < 3 || argc > 4) {
    std::cerr << "Usage: planner_tx_jsonl_replay INPUT.jsonl OUTPUT.jsonl "
                 "[CONFIG.yaml]\n";
    return 2;
  }

  const std::string input_path = argv[1];
  const std::string output_path = argv[2];
  const std::string config_path = argc >= 4 ? argv[3] : "configs/sentry_srm.yaml";

  std::ifstream input(input_path);
  std::ofstream output(output_path);
  if (!input || !output) {
    std::cerr << "Failed to open input or output JSONL.\n";
    return 1;
  }

  auto config = tools::load(config_path);
  const double fire_thresh_rad = tools::read<double>(config, "fire_thresh");
  const double fire_alignment_thresh_rad =
    config["planner_fire_alignment_thresh_rad"].IsDefined()
      ? config["planner_fire_alignment_thresh_rad"].as<double>()
      : fire_thresh_rad;
  auto_aim::Planner planner(config_path);
  std::vector<Sample> samples;
  std::vector<double> baseline_errors;
  std::vector<double> replay_errors;
  std::string line_text;
  std::size_t line_number = 0;
  std::size_t parsed_frames = 0;
  std::size_t replayed_frames = 0;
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

    auto_aim::Plan plan{};
    plan.control = boolean(row, "planner_control");
    plan.fire = boolean(row, "planner_fire");
    plan.diagnostic_valid = true;
    plan.yaw = static_cast<float>(number(row, "planner_yaw_deg") * kDegToRad);
    plan.yaw_vel = static_cast<float>(number(row, "planner_yaw_vel_rad_s"));
    plan.command_target_yaw = static_cast<float>(
      number(row, "planner_command_target_yaw_deg") * kDegToRad);
    plan.command_target_yaw_vel = static_cast<float>(
      number(row, "planner_command_target_yaw_vel_rad_s"));
    const int armor_id = integer(row, "aim_armor_id");
    const auto generation = static_cast<std::uint64_t>(
      std::max<std::int64_t>(0, static_cast<std::int64_t>(
        number(row, "tracker_generation", 0.0))));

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
    const auto solve_started = std::chrono::steady_clock::now();
    planner.prepare_tx_yaw(
      plan, generation, armor_id, clock_time, &preview, preview_origin);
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
    const double alignment_error_rad = number(
      row, "planner_fire_alignment_error_deg",
      std::numeric_limits<double>::infinity()) * kDegToRad;
    const double reference_error_rad = number(
      row, "planner_fire_reference_error_deg",
      std::numeric_limits<double>::infinity()) * kDegToRad;
    const bool raw_plan_fire = plan.control &&
      alignment_error_rad < fire_alignment_thresh_rad &&
      reference_error_rad < fire_thresh_rad;
    const bool replay_fire = raw_plan_fire &&
      (plan.tx_timeline_phase == 0 || plan.tx_mpc_action_finite) &&
      replay_error * kDegToRad < fire_thresh_rad;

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
    sample.baseline_fire = boolean(row, "planner_fire");
    sample.replay_fire = replay_fire;
    sample.mpc_action_finite = plan.tx_mpc_action_finite;
    sample.phase = plan.tx_timeline_phase;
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

    const double time_s = (now_ns - first_time_ns) * 1e-9;
    Json out{
      {"event", "planner_tx_mpc_replay"},
      {"frame", integer(row, "frame", -1)},
      {"time_s", time_s},
      {"aim_armor_id", armor_id},
      {"tracker_generation", generation},
      {"raw_yaw_deg", raw_deg},
      {"baseline_tx_yaw_deg", baseline_deg},
      {"mpc_tx_yaw_deg", replay_deg},
      {"baseline_tx_error_deg", baseline_error},
      {"mpc_tx_error_deg", replay_error},
      {"mpc_tx_velocity_deg_s", sample.replay_velocity_deg_s},
      {"mpc_tx_acceleration_rad_s2", plan.tx_mpc_acceleration_rad_s2},
      {"mpc_solver_valid", plan.tx_mpc_valid ? 1 : 0},
      {"mpc_action_finite", plan.tx_mpc_action_finite ? 1 : 0},
      {"mpc_solver_status", plan.tx_mpc_solver_status},
      {"mpc_solver_iterations", plan.tx_mpc_iterations},
      {"mpc_primal_residual_max", plan.tx_mpc_primal_residual_max},
      {"mpc_dual_residual_max", plan.tx_mpc_dual_residual_max},
      {"mpc_solve_time_ms", solve_time_ms},
      {"tx_phase", plan.tx_timeline_phase},
      {"board_switch", (!samples.empty() && samples.size() > 1 &&
        samples[samples.size() - 2].generation == generation &&
        samples[samples.size() - 2].armor_id != armor_id) ? 1 : 0},
      {"baseline_fire_eligible", sample.baseline_fire ? 1 : 0},
      {"mpc_fire_eligible", replay_fire ? 1 : 0}};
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

  std::cout << "JSONL frames=" << parsed_frames << ", replayed=" << replayed_frames
            << ", clock fallback rows=" << fallback_clock_frames
            << ", invalid rows skipped=" << invalid_json_rows << '\n';
  std::cout << "Armor switches=" << switch_count << '\n';
  print_percentiles("Baseline |TX-raw|", baseline_errors, "deg");
  print_percentiles("MPC |TX-raw|", replay_errors, "deg");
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
  std::cout << "Replay JSONL: " << output_path << '\n';
  std::cout << "Offline command-side replay only; it does not simulate gimbal feedback or shots.\n";
  return samples.empty() ? 1 : 0;
}
