#include <chrono>
#include <cmath>
#include <iostream>
#include <stdexcept>
#include <vector>

#include <opencv2/opencv.hpp>

#include "tasks/auto_aim/target.hpp"
#include <opencv2/calib3d.hpp>
#include <opencv2/core/eigen.hpp>
#include <yaml-cpp/yaml.h>

#include "tasks/auto_aim/solver.hpp"
#include "tools/extended_kalman_filter.hpp"
#include "tools/math_tools.hpp"
#include "tools/trajectory.hpp"

namespace
{
void require(bool condition, const char * message)
{
  if (!condition) throw std::runtime_error(message);
}

void test_drag_ballistics()
{
  constexpr double speed = 20.0;
  constexpr double distance = 5.0;
  constexpr double height = 0.25;
  constexpr double resistance = 0.092;
  constexpr double gravity = 9.7833;
  const tools::Trajectory trajectory(speed, distance, height, resistance, gravity);
  require(!trajectory.unsolvable, "drag trajectory should be solvable");
  require(
    std::isfinite(trajectory.fly_time) && trajectory.fly_time > 0.0,
    "drag trajectory flight time should be finite and positive");

  const double horizontal = std::log1p(
    resistance * speed * std::cos(trajectory.pitch) * trajectory.fly_time) / resistance;
  const double vertical = speed * std::sin(trajectory.pitch) * trajectory.fly_time -
    0.5 * gravity * trajectory.fly_time * trajectory.fly_time;
  require(std::abs(horizontal - distance) < 1e-8, "drag range must match target distance");
  require(std::abs(vertical - height) < 1e-8, "drag height must match target height");

  const tools::Trajectory vacuum(speed, distance, height);
  require(!vacuum.unsolvable, "legacy vacuum trajectory should remain solvable");
  require(
    std::abs(trajectory.pitch - vacuum.pitch) > 1e-5,
    "configured drag should affect the solved pitch");
}

void test_so3_target_state()
{
  const std::vector<cv::Point2f> corners{
    {0.0F, 0.0F}, {100.0F, 0.0F}, {100.0F, 50.0F}, {0.0F, 50.0F}};
  auto_aim::Armor armor(0, 0.9F, cv::Rect(0, 0, 100, 50), corners);
  armor.name = auto_aim::ArmorName::three;
  armor.type = auto_aim::ArmorType::small;
  armor.priority = auto_aim::ArmorPriority::first;
  armor.xyz_in_world << 3.0, -0.2, 0.6;
  armor.ypr_in_world << 0.35, 0.20, -0.12;
  armor.ypd_in_world = tools::xyz2ypd(armor.xyz_in_world);
  armor.yaw_raw = armor.ypr_in_world[0];

  Eigen::VectorXd covariance = Eigen::VectorXd::Constant(13, 0.1);
  const auto now = std::chrono::steady_clock::now();
  auto_aim::Target target(armor, now, 0.2, 4, covariance);
  const Eigen::VectorXd state = target.ekf_x();
  require(state.size() == auto_aim::Target::kStateSize, "target state must include all extended SO(3) components");
  require(state.tail<6>().isZero(0.0), "13-dim legacy P0 must keep extended geometry states zero");
  require(std::abs(state[11]) > 1e-3, "target state must retain pitch");
  require(std::abs(state[12]) > 1e-3, "target state must retain roll");
  const Eigen::Matrix3d observed_rotation =
    Eigen::AngleAxisd(armor.ypr_in_world[0], Eigen::Vector3d::UnitZ()).toRotationMatrix() *
    Eigen::AngleAxisd(armor.ypr_in_world[1], Eigen::Vector3d::UnitY()).toRotationMatrix() *
    Eigen::AngleAxisd(armor.ypr_in_world[2], Eigen::Vector3d::UnitX()).toRotationMatrix();
  const Eigen::Matrix3d armor_mount = Eigen::AngleAxisd(
    15.0 * CV_PI / 180.0, Eigen::Vector3d::UnitY()).toRotationMatrix();
  const Eigen::Vector3d expected_car_ypr = tools::eulers(
    observed_rotation * armor_mount.transpose(), 2, 1, 0);
  const auto center_ypr = target.center_ypr();
  require((center_ypr - expected_car_ypr).norm() < 1e-8, "vehicle pose should remove plate mount pitch");

  const auto predicted_armors = target.armor_xyza_list();
  require(predicted_armors.size() == 4, "standard target should expose four predicted armors");
  require(
    (predicted_armors.front().head<3>() - armor.xyz_in_world).norm() < 1e-8,
    "initial armor pose should reconstruct the observed position");
  const auto match = target.match_armor(armor);
  require(match.valid && match.id == 0, "six-dimensional pose observation should match its plate");
  require(target.update(armor, 0), "six-dimensional pose observation should update EKF");
}

void test_iterated_multi_error_state_update()
{
  Eigen::VectorXd x0(1);
  x0 << 0.0;
  Eigen::MatrixXd p0(1, 1);
  p0 << 1.0;
  tools::ExtendedKalmanFilter filter(x0, p0);

  std::vector<tools::ErrorStateObservation> observations(2);
  for (auto & observation : observations) {
    observation.z = Eigen::VectorXd::Constant(1, 2.0);
    observation.R = Eigen::MatrixXd::Identity(1, 1);
    observation.predict = [](const Eigen::VectorXd & state) { return state; };
    observation.residual = [](
      const Eigen::VectorXd & predicted, const Eigen::VectorXd & measured) {
        return measured - predicted;
      };
    observation.jacobian = [](const Eigen::VectorXd &) {
        return Eigen::MatrixXd::Identity(1, 1);
      };
  }
  filter.update_iterated_multi(observations, 5);
  require(std::abs(filter.x[0] - 4.0 / 3.0) < 1e-8,
    "iterated update should preserve the linear Kalman posterior mean");
  require(std::abs(filter.P(0, 0) - 1.0 / 3.0) < 1e-8,
    "multi-observation covariance should use both independent factors");
}

void test_uvl_projection_and_noise()
{
  auto_aim::Solver solver("configs/demo.yaml");
  solver.set_gimbal_to_world(Eigen::Quaterniond::Identity());

  const std::vector<cv::Point2f> placeholder_corners{
    {0.0F, 0.0F}, {100.0F, 0.0F}, {100.0F, 50.0F}, {0.0F, 50.0F}};
  auto_aim::Armor seed(0, 0.9F, cv::Rect(0, 0, 100, 50), placeholder_corners);
  seed.name = auto_aim::ArmorName::three;
  seed.type = auto_aim::ArmorType::small;
  seed.priority = auto_aim::ArmorPriority::first;
  seed.xyz_in_world << 3.0, 0.0, 0.6;
  seed.ypr_in_world << 0.0, 0.0, 0.0;
  seed.ypd_in_world = tools::xyz2ypd(seed.xyz_in_world);
  seed.yaw_raw = 0.0;

  Eigen::VectorXd covariance = Eigen::VectorXd::Constant(13, 0.1);
  auto_aim::Target target(seed, std::chrono::steady_clock::now(), 0.2, 4, covariance);
  const auto predicted_armor = target.armor_xyza_list().front();
  const Eigen::Vector3d car_ypr = target.center_ypr();
  const Eigen::Matrix3d car_rotation =
    Eigen::AngleAxisd(car_ypr[0], Eigen::Vector3d::UnitZ()).toRotationMatrix() *
    Eigen::AngleAxisd(car_ypr[1], Eigen::Vector3d::UnitY()).toRotationMatrix() *
    Eigen::AngleAxisd(car_ypr[2], Eigen::Vector3d::UnitX()).toRotationMatrix();
  const Eigen::Matrix3d plate_mount = Eigen::AngleAxisd(
    15.0 * CV_PI / 180.0, Eigen::Vector3d::UnitY()).toRotationMatrix();
  const auto projected = solver.reproject_armor_pose(
    predicted_armor.head<3>(), car_rotation * plate_mount, seed.type);
  require(projected.size() == 4, "UVL test projection should produce four corners");

  const auto single_bar_time = std::chrono::steady_clock::now();
  auto_aim::Target single_bar_target(seed, single_bar_time, 0.2, 4, covariance);
  auto_aim::Target no_trace_target(seed, single_bar_time, 0.2, 4, covariance);
  const std::vector<auto_aim::UVLBarObservation> single_bar_observation{
    {projected[0], projected[3], 0, true, true}};
  auto_aim::TargetUpdateTrace single_bar_trace;
  require(
    single_bar_target.update_uvl_bars(
      single_bar_observation, solver, 5, std::nullopt, &single_bar_trace),
    "one associated lightbar should update an existing target");
  require(no_trace_target.update_uvl_bars(single_bar_observation, solver, 5),
    "the same lightbar should also update without diagnostics");
  require(single_bar_trace.attempted && single_bar_trace.accepted &&
    single_bar_trace.uvl_factors.size() == 1 &&
    single_bar_trace.uvl_factors.front().independent &&
    single_bar_trace.uvl_factors.front().valid &&
    std::isfinite(single_bar_trace.uvl_factors.front().nis),
    "single-lightbar trace should contain a valid prior NIS");
  // 额外的数值雅可比诊断只能读预测先验，不能改变原有滤波后验。
  require((single_bar_target.ekf().x - no_trace_target.ekf().x).norm() < 1e-12 &&
    (single_bar_target.ekf().P - no_trace_target.ekf().P).norm() < 1e-12,
    "diagnostics must not change the state or covariance update");
  const Eigen::MatrixXd & single_bar_noise = single_bar_target.ekf().last_measurement_noise;
  require(single_bar_noise.rows() == 4 && single_bar_noise.cols() == 4,
    "a single lightbar should contribute one four-dimensional UVL factor");
  require(std::abs(single_bar_noise(0, 0) - 0.005) < 1e-12,
    "single-lightbar angular variance should retain the AWAKENING coefficient");
  const double single_bar_length = cv::norm(projected[0] - projected[3]);
  require(
    std::abs(single_bar_noise(1, 1) - std::pow(0.2 * single_bar_length, 2) / 2.0) < 1e-8,
    "single-lightbar pixel variance should scale with observed length");

  const auto gate_test_time = std::chrono::steady_clock::now();
  // 收紧合成目标先验，确保测试离群像素偏移确实越过 NIS 门限。
  const Eigen::VectorXd gate_covariance = Eigen::VectorXd::Constant(13, 1e-5);
  auto_aim::Target mixed_factor_target(seed, gate_test_time, 0.2, 4, gate_covariance);
  auto_aim::Target full_factor_target(seed, gate_test_time, 0.2, 4, gate_covariance);
  auto_aim::Target rejected_factor_target(seed, gate_test_time, 0.2, 4, gate_covariance);
  const auto full_factor = auto_aim::UVLBarObservation{
    projected[0], projected[3], 0, true, false};
  const auto independent_outlier = auto_aim::UVLBarObservation{
    projected[1] + cv::Point2f(300.0F, 0.0F),
    projected[2] + cv::Point2f(300.0F, 0.0F), 0, false, true};
  auto_aim::TargetUpdateTrace mixed_factor_trace;
  require(mixed_factor_target.update_uvl_bars(
      {full_factor, independent_outlier}, solver, 5, std::nullopt,
      &mixed_factor_trace, 13.28),
    "a valid armor factor should still update when an independent outlier is gated");
  require(full_factor_target.update_uvl_bars(
      {full_factor}, solver, 5, std::nullopt, nullptr, 13.28),
    "the valid full-armor factor should update by itself");
  require(mixed_factor_trace.uvl_factors.size() == 2 &&
      !mixed_factor_trace.uvl_factors[0].rejected_by_nis_gate &&
      mixed_factor_trace.uvl_factors[0].contributed_to_accepted_update &&
      mixed_factor_trace.uvl_factors[1].valid &&
      mixed_factor_trace.uvl_factors[1].nis > 13.28 &&
      mixed_factor_trace.uvl_factors[1].rejected_by_nis_gate &&
      !mixed_factor_trace.uvl_factors[1].contributed_to_accepted_update &&
      mixed_factor_trace.uvl_factors[1].reject_reason == "independent_factor_nis",
    "the trace should identify and exclude only the high-NIS independent factor");
  require((mixed_factor_target.ekf().x - full_factor_target.ekf().x).norm() < 1e-12 &&
      (mixed_factor_target.ekf().P - full_factor_target.ekf().P).norm() < 1e-12,
    "gating the independent outlier should match the full-factor-only posterior");
  const Eigen::VectorXd state_before_all_rejected = rejected_factor_target.ekf().x;
  const Eigen::MatrixXd covariance_before_all_rejected = rejected_factor_target.ekf().P;
  auto_aim::TargetUpdateTrace rejected_factor_trace;
  require(!rejected_factor_target.update_uvl_bars(
      {independent_outlier}, solver, 5, std::nullopt,
      &rejected_factor_trace, 13.28),
    "an update with only a high-NIS independent factor should be rejected");
  require(rejected_factor_trace.attempted && !rejected_factor_trace.accepted &&
      rejected_factor_trace.reject_reason == "all_factors_rejected_by_nis_gate" &&
      (rejected_factor_target.ekf().x - state_before_all_rejected).norm() == 0.0 &&
      (rejected_factor_target.ekf().P - covariance_before_all_rejected).norm() == 0.0,
    "rejecting all factors must preserve both predicted state and covariance");

  auto_aim::Armor observed(0, 0.9F, cv::Rect(), projected);
  observed.points = projected;
  require(
    target.update_uvl({{&observed, 0}}, solver, 5),
    "a detection generated from the target projection should update successfully");
  const Eigen::MatrixXd & noise = target.ekf().last_measurement_noise;
  require(noise.rows() == 8 && noise.cols() == 8,
    "a complete armor should contribute two independent four-dimensional UVL factors");
  require(std::abs(noise(0, 0) - 0.005) < 1e-12,
    "UVL angle variance should match the AWAKENING coefficient");
  const double left_length = cv::norm(projected[0] - projected[3]);
  const double expected_center_variance = std::pow(0.2 * left_length, 2) / 2.0;
  require(std::abs(noise(1, 1) - expected_center_variance) < 1e-8,
    "UVL pixel variance should scale with observed lightbar length");
  require(std::abs(noise(0, 4)) < 1e-12,
    "left and right UVL factors should have block-diagonal measurement noise");
}

void test_uvl_adaptive_planar_q_on_turnaround()
{
  auto_aim::Solver solver("configs/demo.yaml");
  solver.set_gimbal_to_world(Eigen::Quaterniond::Identity());

  const std::vector<cv::Point2f> placeholder_corners{
    {0.0F, 0.0F}, {100.0F, 0.0F}, {100.0F, 50.0F}, {0.0F, 50.0F}};
  auto_aim::Armor seed(0, 0.9F, cv::Rect(0, 0, 100, 50), placeholder_corners);
  seed.name = auto_aim::ArmorName::four;
  seed.type = auto_aim::ArmorType::small;
  seed.priority = auto_aim::ArmorPriority::first;
  seed.xyz_in_world << 3.5, 0.0, 0.0;
  seed.ypr_in_world << 0.0, 0.0, 0.0;
  seed.ypd_in_world = tools::xyz2ypd(seed.xyz_in_world);
  seed.yaw_raw = 0.0;

  const Eigen::VectorXd covariance = Eigen::VectorXd::Constant(13, 0.02);
  auto now = std::chrono::steady_clock::now();
  auto_aim::Target target(seed, now, 0.22, 4, covariance);
  target.set_awakening_process_noise({30.0, 30.0, 0.05}, 3.0, 1e-7, 1e-7, 5e-4);
  target.set_uvl_noise_model(0.1, 0.2, 0.3);

  // 1. 稳态零残差更新 8 帧：创新自适应倍率必须保持 1.0，避免匀速/静止段引入多余抖动。
  for (int i = 0; i < 8; ++i) {
    now += std::chrono::milliseconds(11);
    target.predict(now);
    const auto predicted = target.armor_xyza_list().front();
    const auto corners = solver.reproject_armor_pose(
      predicted.head<3>(), target.armor_rotation_matrix(0), seed.type);
    require(corners.size() == 4, "steady reprojection must yield four corners");
    auto_aim::Armor obs(0, 0.9F, cv::Rect(), corners);
    obs.points = corners;
    require(target.update_uvl({{&obs, 0}}, solver, 5), "steady UVL update must succeed");
    require(std::abs(target.planar_q_scale() - 1.0) < 1e-9,
      "steady zero-residual tracking must keep planar_q_scale at 1.0");
  }

  // 2. 单帧孤立噪声毛刺不应误触发倍率，保持静止小陀螺平滑。
  now += std::chrono::milliseconds(11);
  target.predict(now);
  {
    const auto predicted = target.armor_xyza_list().front();
    auto glitch = solver.reproject_armor_pose(
      predicted.head<3>(), target.armor_rotation_matrix(0), seed.type);
    for (auto & pt : glitch) pt.x += 12.0F;
    auto_aim::Armor glitch_obs(0, 0.9F, cv::Rect(), glitch);
    glitch_obs.points = glitch;
    require(target.update_uvl({{&glitch_obs, 0}}, solver, 5),
      "single-frame glitch update must succeed");
    require(std::abs(target.planar_q_scale() - 1.0) < 1e-9,
      "isolated single-frame glitch must not trigger planar_q_scale");
  }

  // 3. 持续多帧同向机动偏移（模拟 6 m/s² 折返急刹反向）：倍率应平滑抬高且严格受限于 [1.0, 30.0]。
  double peak_scale = 1.0;
  for (int i = 0; i < 8; ++i) {
    now += std::chrono::milliseconds(11);
    target.predict(now);
    const auto predicted = target.armor_xyza_list().front();
    auto shifted = solver.reproject_armor_pose(
      predicted.head<3>(), target.armor_rotation_matrix(0), seed.type);
    for (auto & pt : shifted) pt.x += 18.0F;
    auto_aim::Armor maneuver_obs(0, 0.9F, cv::Rect(), shifted);
    maneuver_obs.points = shifted;
    require(target.update_uvl({{&maneuver_obs, 0}}, solver, 5),
      "sustained maneuver UVL update must succeed");
    peak_scale = std::max(peak_scale, target.planar_q_scale());
  }
  require(peak_scale > 2.0 && peak_scale <= 40.0,
    "sustained directional maneuver must raise planar_q_scale within (2.0, 40.0]");

  // 4. 负 dt 外推不得破坏倍率；正向 predict 应按指数平滑回落至 1.0。
  const double before_neg = target.planar_q_scale();
  target.predict(-0.01);
  require(std::abs(target.planar_q_scale() - before_neg) < 1e-12,
    "negative dt predict must not decay planar_q_scale");
  for (int i = 0; i < 300; ++i) {
    target.predict(0.01);
  }
  require(std::abs(target.planar_q_scale() - 1.0) < 1e-3,
    "planar_q_scale must decay smoothly back to 1.0 after maneuver ends");
}

void test_uvl_six_mps2_turnaround_convergence()
{
  const auto run_case = [](
    const char * label, const char * config_path, double dt_s,
    const Eigen::Vector3d & q_xyz, double q_wpr, double init_tilt_var) {
  auto_aim::Solver solver(config_path);
  const auto now0 = std::chrono::steady_clock::now();
  auto now = now0;

  // 复现往返旋转靶的完整几何：cx=1.6m，cy 从 -3.6m 向远端 -4.5m 运动 (vy=-1.5m/s)，
  // 在 -4.5m 处以 +6.0 m/s² 急刹反向至 +1.5 m/s，随后一路逼近近端 -1.2m 再以 -6.0 m/s² 反向。
  constexpr double kCx = 1.6;
  constexpr double kCz = -0.18;
  constexpr double kRadius = 0.22;
  constexpr double kWz = 3.0;
  double true_cy = -3.6;
  double true_vy = -1.5;
  double true_yaw = 0.0;
  int phase = 0;  // 0=receding, 1=far_turn, 2=approaching, 3=near_turn, 4=receding2

  const auto true_armor_pose = [&](int id) {
    const double armor_yaw = true_yaw + id * (CV_PI / 2.0);
    const Eigen::Vector3d center(kCx, true_cy, kCz);
    const Eigen::Vector3d armor_xyz =
      center - Eigen::Vector3d(kRadius * std::cos(armor_yaw), kRadius * std::sin(armor_yaw), 0.0);
    const Eigen::Matrix3d rot =
      Eigen::AngleAxisd(armor_yaw, Eigen::Vector3d::UnitZ()).toRotationMatrix() *
      Eigen::AngleAxisd(15.0 * CV_PI / 180.0, Eigen::Vector3d::UnitY()).toRotationMatrix();
    return std::pair<Eigen::Vector3d, Eigen::Matrix3d>{armor_xyz, rot};
  };

  auto init_pose = true_armor_pose(0);
  const std::vector<cv::Point2f> placeholder_corners{
    {0.0F, 0.0F}, {100.0F, 0.0F}, {100.0F, 50.0F}, {0.0F, 50.0F}};
  auto_aim::Armor seed(0, 0.9F, cv::Rect(0, 0, 100, 50), placeholder_corners);
  seed.name = auto_aim::ArmorName::four;
  seed.type = auto_aim::ArmorType::small;
  seed.priority = auto_aim::ArmorPriority::first;
  seed.xyz_in_world = init_pose.first;
  seed.ypr_in_world = tools::eulers(init_pose.second, 2, 1, 0);
  seed.ypd_in_world = tools::xyz2ypd(seed.xyz_in_world);
  seed.yaw_raw = seed.ypr_in_world[0];

  Eigen::VectorXd p0(13);
  p0 << 0.1, 4.0, 0.1, 4.0, 0.05, 0.2, 0.1, 4.0, 4e-4, 1e-6, 0.01, init_tilt_var, init_tilt_var;
  auto_aim::Target target(seed, now, kRadius, 4, p0);
  target.set_radius_delta_constraint(0.0, 1e-6);
  target.set_awakening_process_noise(q_xyz, 3.0, 1e-7, 1e-7, q_wpr);
  target.set_uvl_noise_model(0.1, 0.2, 0.3);

  double max_dist_err_m = 0.0;
  double max_nis_fail_rate = 0.0;
  double peak_q_scale = 1.0;
  const int total_steps = static_cast<int>(5.0 / dt_s);
  const int warmup_steps = static_cast<int>(0.33 / dt_s);
  const auto dt_us = std::chrono::microseconds(static_cast<int>(std::llround(dt_s * 1e6)));
  for (int step = 0; step < total_steps; ++step) {
    // 推进真值物理
    if (phase == 0 && true_cy <= -4.31) phase = 1;
    if (phase == 1) {
      true_vy += 6.0 * dt_s;
      if (true_vy >= 1.5) { true_vy = 1.5; phase = 2; }
    } else if (phase == 2 && true_cy >= -1.39) {
      phase = 3;
    } else if (phase == 3) {
      true_vy -= 6.0 * dt_s;
      if (true_vy <= -1.5) { true_vy = -1.5; phase = 4; }
    }
    true_cy += true_vy * dt_s;
    true_yaw = tools::limit_rad(true_yaw + kWz * dt_s);
    now += dt_us;

    // 云台对准真实目标中心
    const double cam_yaw = std::atan2(true_cy, kCx);
    const double cam_pitch = -std::atan2(kCz, std::hypot(kCx, true_cy));
    const Eigen::Quaterniond gimbal_q(
      Eigen::AngleAxisd(cam_yaw, Eigen::Vector3d::UnitZ()).toRotationMatrix() *
      Eigen::AngleAxisd(cam_pitch, Eigen::Vector3d::UnitY()).toRotationMatrix());
    solver.set_gimbal_to_world(gimbal_q);

    target.predict(now);

    // 选择朝向相机的可见装甲板（与视线夹角 < 60 deg）
    std::vector<auto_aim::Armor> obs_storage;
    std::vector<std::pair<const auto_aim::Armor *, int>> obs_ptrs;
    const Eigen::Vector2d to_cam = Eigen::Vector2d(-kCx, -true_cy).normalized();
    for (int id = 0; id < 4; ++id) {
      const double armor_yaw = true_yaw + id * (CV_PI / 2.0);
      const Eigen::Vector2d normal(-std::cos(armor_yaw), -std::sin(armor_yaw));
      if (normal.dot(to_cam) < 0.5) continue;  // > 60 deg 不可见
      const auto pose = true_armor_pose(id);
      const auto corners = solver.reproject_armor_pose(pose.first, pose.second, seed.type);
      if (corners.size() != 4) continue;
      obs_storage.emplace_back(0, 0.9F, cv::Rect(), corners);
      obs_storage.back().points = corners;
      obs_ptrs.emplace_back(nullptr, id);
    }
    for (std::size_t idx = 0; idx < obs_storage.size(); ++idx) {
      obs_ptrs[idx].first = &obs_storage[idx];
    }
    if (!obs_ptrs.empty()) {
      require(target.update_uvl(obs_ptrs, solver, 5),
        "turnaround UVL update must succeed");
    }

    if (step >= warmup_steps) {
      const auto x = target.ekf_x();
      const double est_d = std::hypot(x[0], x[2]);
      const double true_d = std::hypot(kCx, true_cy);
      max_dist_err_m = std::max(max_dist_err_m, std::abs(est_d - true_d));
      peak_q_scale = std::max(peak_q_scale, target.planar_q_scale());
      const auto it = target.ekf().data.find("recent_nis_failures");
      if (it != target.ekf().data.end()) {
        max_nis_fail_rate = std::max(max_nis_fail_rate, it->second);
      }
    }
  }
  std::cout << "  [" << label << "] max_dist_err=" << max_dist_err_m
            << "m max_nis_fail_rate=" << max_nis_fail_rate
            << " peak_q_scale=" << peak_q_scale << "\n";
  // 双精度 UVL 雅可比消除了 float32 量化误差，6 m/s² 径向折返可直接收敛至更紧误差带内。
  require(max_dist_err_m < 0.35,
    "6 m/s^2 radial turnaround must keep distance error below 0.35m");
  require(max_nis_fail_rate < 0.05,
    "6 m/s^2 radial turnaround must stay well below 0.40 NIS lost threshold");
  require(peak_q_scale >= 1.0 && peak_q_scale <= 40.0,
    "6 m/s^2 radial turnaround must keep planar_q_scale within [1.0, 40.0]");
  };

  // 仿真 90 FPS 与真机 150 FPS 两组参数同时回归验证
  run_case("sim 90Hz", "configs/sim_daedalus.yaml", 0.011, {30.0, 30.0, 0.05}, 5e-4, 0.04);
  run_case("real 150Hz", "configs/sentry_srm.yaml", 0.0067, {80.0, 80.0, 0.1}, 4e-3, 0.16);
}

void test_uvl_pitch_jitter_ab_suite()
{
  struct Metrics
  {
    double max_vel_err_mps = 0.0;
    double max_w_err_rad_s = 0.0;
    double max_dist_err_m = 0.0;
    double max_z_err_m = 0.0;
    double max_tilt_rad = 0.0;
    double peak_planar_q = 1.0;
    double peak_yaw_q = 1.0;
  };

  struct Variant
  {
    const char * name;
    double vertical_r_scale;
    double huber_sigma;
    bool ignore_v_maneuver;
  };

  const Variant kBefore{"BEFORE(main)", 1.0, 0.0, false};
  const Variant kAfterDefault{"AFTER(default,r=1)", 1.0, 1.5, true};
  const Variant kAfterDualPitch{"AFTER(dual-pitch,r=4)", 4.0, 1.5, true};

  auto_aim::Solver solver("configs/sentry_srm.yaml");
  constexpr double kDtS = 0.0067;  // 150 Hz
  constexpr double kRadius = 0.22;
  const auto dt_us = std::chrono::microseconds(6700);

  const auto run_scenario = [&](
      const char * scenario_name,
      const Variant & variant,
      int total_steps,
      int eval_start_step,
      auto && step_truth,
      auto && perturb_corners) -> Metrics {
    auto now = std::chrono::steady_clock::now();
    Eigen::Vector3d center0;
    Eigen::Vector3d vel0;
    double yaw0 = 0.0;
    double wz0 = 0.0;
    step_truth(0, 0.0, center0, vel0, yaw0, wz0);

    const auto armor_pose = [](const Eigen::Vector3d & center, double yaw, int id) {
      const double a_yaw = yaw + id * (CV_PI / 2.0);
      const Eigen::Vector3d xyz =
        center - Eigen::Vector3d(kRadius * std::cos(a_yaw), kRadius * std::sin(a_yaw), 0.0);
      const Eigen::Matrix3d rot =
        Eigen::AngleAxisd(a_yaw, Eigen::Vector3d::UnitZ()).toRotationMatrix() *
        Eigen::AngleAxisd(15.0 * CV_PI / 180.0, Eigen::Vector3d::UnitY()).toRotationMatrix();
      return std::pair<Eigen::Vector3d, Eigen::Matrix3d>{xyz, rot};
    };

    const auto init_pose = armor_pose(center0, yaw0, 0);
    const std::vector<cv::Point2f> placeholder{
      {0.0F, 0.0F}, {100.0F, 0.0F}, {100.0F, 50.0F}, {0.0F, 50.0F}};
    auto_aim::Armor seed(0, 0.9F, cv::Rect(0, 0, 100, 50), placeholder);
    seed.name = auto_aim::ArmorName::four;
    seed.type = auto_aim::ArmorType::small;
    seed.priority = auto_aim::ArmorPriority::first;
    seed.xyz_in_world = init_pose.first;
    seed.ypr_in_world = tools::eulers(init_pose.second, 2, 1, 0);
    seed.ypd_in_world = tools::xyz2ypd(seed.xyz_in_world);
    seed.yaw_raw = seed.ypr_in_world[0];

    Eigen::VectorXd p0(13);
    p0 << 0.05, 4.0, 0.05, 4.0, 0.05, 0.5, 0.05, 4.0, 4e-4, 1e-6, 0.01, 0.04, 0.04;
    auto_aim::Target target(seed, now, kRadius, 4, p0);
    target.set_radius_delta_constraint(0.0, 1e-6);
    target.set_awakening_process_noise({40.0, 40.0, 0.1}, 30.0, 1e-7, 1e-7, 4e-3);
    target.set_uvl_noise_model(0.1, 0.2, 0.3);
    target.set_uvl_vertical_robustness(
      variant.vertical_r_scale, variant.huber_sigma, variant.ignore_v_maneuver);

    Metrics m;
    for (int step = 0; step < total_steps; ++step) {
      const double t_s = step * kDtS;
      Eigen::Vector3d true_c;
      Eigen::Vector3d true_v;
      double true_yaw = 0.0;
      double true_wz = 0.0;
      step_truth(step, t_s, true_c, true_v, true_yaw, true_wz);

      const double cam_yaw = std::atan2(true_c.y(), true_c.x());
      const double cam_pitch = -std::atan2(true_c.z(), std::hypot(true_c.x(), true_c.y()));
      const Eigen::Quaterniond gimbal_q(
        Eigen::AngleAxisd(cam_yaw, Eigen::Vector3d::UnitZ()).toRotationMatrix() *
        Eigen::AngleAxisd(cam_pitch, Eigen::Vector3d::UnitY()).toRotationMatrix());
      solver.set_gimbal_to_world(gimbal_q);

      if (step > 0) {
        now += dt_us;
        target.predict(now);
      }

      std::vector<auto_aim::Armor> obs_storage;
      std::vector<std::pair<const auto_aim::Armor *, int>> obs_ptrs;
      const Eigen::Vector2d to_cam = Eigen::Vector2d(-true_c.x(), -true_c.y()).normalized();
      for (int id = 0; id < 4; ++id) {
        const double a_yaw = true_yaw + id * (CV_PI / 2.0);
        const Eigen::Vector2d normal(-std::cos(a_yaw), -std::sin(a_yaw));
        if (normal.dot(to_cam) < 0.52) continue;
        const auto pose = armor_pose(true_c, true_yaw, id);
        auto corners = solver.reproject_armor_pose(pose.first, pose.second, seed.type);
        if (corners.size() != 4) continue;
        perturb_corners(step, t_s, corners);
        obs_storage.emplace_back(0, 0.9F, cv::Rect(), corners);
        obs_storage.back().points = corners;
        obs_ptrs.emplace_back(nullptr, id);
      }
      for (std::size_t idx = 0; idx < obs_storage.size(); ++idx) {
        obs_ptrs[idx].first = &obs_storage[idx];
      }
      if (!obs_ptrs.empty()) {
        require(target.update_uvl(obs_ptrs, solver, 5),
          "pitch jitter A/B suite UVL update must succeed");
      }

      if (step >= eval_start_step) {
        const auto x = target.ekf_x();
        const double vel_err = std::hypot(x[1] - true_v.x(), x[3] - true_v.y());
        const double w_err = std::abs(x[7] - true_wz);
        const double dist_err = std::abs(std::hypot(x[0], x[2]) - std::hypot(true_c.x(), true_c.y()));
        const double z_err = std::abs(x[4] - true_c.z());
        const double tilt = std::hypot(x[11], x[12]);
        m.max_vel_err_mps = std::max(m.max_vel_err_mps, vel_err);
        m.max_w_err_rad_s = std::max(m.max_w_err_rad_s, w_err);
        m.max_dist_err_m = std::max(m.max_dist_err_m, dist_err);
        m.max_z_err_m = std::max(m.max_z_err_m, z_err);
        m.max_tilt_rad = std::max(m.max_tilt_rad, tilt);
        m.peak_planar_q = std::max(m.peak_planar_q, target.planar_q_scale());
        m.peak_yaw_q = std::max(m.peak_yaw_q, target.yaw_q_scale());
      }
    }
    std::cout << "  [AB " << scenario_name << " | " << variant.name << "]"
              << " max_v_err=" << m.max_vel_err_mps << "m/s"
              << " max_w_err=" << m.max_w_err_rad_s << "rad/s"
              << " max_d_err=" << m.max_dist_err_m << "m"
              << " max_z_err=" << m.max_z_err_m << "m"
              << " max_tilt=" << m.max_tilt_rad << "rad"
              << " peak_planarQ=" << m.peak_planar_q
              << " peak_yawQ=" << m.peak_yaw_q << "\n";
    return m;
  };

  // --- 组 1a：大 Pitch 机械低中频晃动（5 Hz，±0.8° ≈ ±25 px 竖直残差 + 10% 曝光拖影）---
  const auto spin_truth = [](int, double t_s, Eigen::Vector3d & c, Eigen::Vector3d & v,
                             double & yaw, double & wz) {
    c = Eigen::Vector3d(3.2, 0.0, 0.0);
    v = Eigen::Vector3d::Zero();
    wz = 4.0;
    yaw = tools::limit_rad(wz * t_s);
  };
  const auto pitch_bounce_perturb = [](int step, double t_s, std::vector<cv::Point2f> & pts) {
    if (step < 60) return;  // 先让滤波器稳定收敛 0.4 s，再施加大 Pitch 机械晃动
    const double phase = 2.0 * CV_PI * 5.0 * t_s;
    const float dv = static_cast<float>(25.0 * std::sin(phase));
    const float blur_stretch = static_cast<float>(0.10 * std::abs(std::cos(phase)));
    const float cy_l = 0.5F * (pts[0].y + pts[3].y);
    const float cy_r = 0.5F * (pts[1].y + pts[2].y);
    pts[0].y = cy_l + (pts[0].y - cy_l) * (1.0F + blur_stretch) + dv;
    pts[3].y = cy_l + (pts[3].y - cy_l) * (1.0F + blur_stretch) + dv;
    pts[1].y = cy_r + (pts[1].y - cy_r) * (1.0F + blur_stretch) + dv;
    pts[2].y = cy_r + (pts[2].y - cy_r) * (1.0F + blur_stretch) + dv;
  };
  const auto g1a_before = run_scenario("G1a_pitch_5Hz_25px", kBefore, 260, 65, spin_truth, pitch_bounce_perturb);
  const auto g1a_after1 = run_scenario("G1a_pitch_5Hz_25px", kAfterDefault, 260, 65, spin_truth, pitch_bounce_perturb);
  const auto g1a_after4 = run_scenario("G1a_pitch_5Hz_25px", kAfterDualPitch, 260, 65, spin_truth, pitch_bounce_perturb);
  require(g1a_before.peak_planar_q > 1.5 && g1a_before.peak_yaw_q > 1.5,
    "G1a baseline must falsely trigger maneuver Q explosion under 5Hz ±25px pitch bounce");
  require(g1a_after1.peak_planar_q < 1.05 && g1a_after1.peak_yaw_q < 1.05,
    "G1a AFTER(r=1) must completely block maneuver Q explosion under pitch bounce");
  require(g1a_after4.peak_planar_q < 1.05 && g1a_after4.peak_yaw_q < 1.05,
    "G1a AFTER(r=4) must completely block maneuver Q explosion under pitch bounce");
  require(g1a_after1.max_vel_err_mps < g1a_before.max_vel_err_mps * 0.5 &&
          g1a_after4.max_vel_err_mps < g1a_before.max_vel_err_mps * 0.5,
    "G1a AFTER must slash spurious planar velocity error by >50%");
  require(g1a_after4.max_vel_err_mps < g1a_after1.max_vel_err_mps &&
          g1a_after4.max_w_err_rad_s < g1a_after1.max_w_err_rad_s &&
          g1a_after4.max_dist_err_m < g1a_after1.max_dist_err_m &&
          g1a_after4.max_tilt_rad < g1a_after1.max_tilt_rad &&
          g1a_after4.max_z_err_m < 0.055,
    "G1a AFTER(r=4) must further cut v/w/d/tilt jitter vs r=1 while keeping z tight");

  // --- 组 1b：高频 Pitch 抖动（15 Hz，±18 px 竖直残差 + 12% 曝光拖影）---
  const auto pitch_hf_perturb = [](int step, double t_s, std::vector<cv::Point2f> & pts) {
    if (step < 60) return;
    const double phase = 2.0 * CV_PI * 15.0 * t_s;
    const float dv = static_cast<float>(18.0 * std::sin(phase));
    const float blur_stretch = static_cast<float>(0.12 * std::abs(std::cos(phase)));
    const float cy_l = 0.5F * (pts[0].y + pts[3].y);
    const float cy_r = 0.5F * (pts[1].y + pts[2].y);
    pts[0].y = cy_l + (pts[0].y - cy_l) * (1.0F + blur_stretch) + dv;
    pts[3].y = cy_l + (pts[3].y - cy_l) * (1.0F + blur_stretch) + dv;
    pts[1].y = cy_r + (pts[1].y - cy_r) * (1.0F + blur_stretch) + dv;
    pts[2].y = cy_r + (pts[2].y - cy_r) * (1.0F + blur_stretch) + dv;
  };
  const auto g1b_before = run_scenario("G1b_pitch_15Hz_18px", kBefore, 240, 65, spin_truth, pitch_hf_perturb);
  const auto g1b_after1 = run_scenario("G1b_pitch_15Hz_18px", kAfterDefault, 240, 65, spin_truth, pitch_hf_perturb);
  const auto g1b_after4 = run_scenario("G1b_pitch_15Hz_18px", kAfterDualPitch, 240, 65, spin_truth, pitch_hf_perturb);
  require(g1b_after1.peak_planar_q < 1.05 && g1b_after4.peak_planar_q < 1.05 &&
          g1b_after1.peak_yaw_q < 1.05 && g1b_after4.peak_yaw_q < 1.05,
    "G1b AFTER must not trigger maneuver Q explosion under 15Hz pitch jitter");
  require(g1b_after4.max_vel_err_mps < g1b_after1.max_vel_err_mps &&
          g1b_after1.max_vel_err_mps < g1b_before.max_vel_err_mps &&
          g1b_after4.max_w_err_rad_s < g1b_after1.max_w_err_rad_s &&
          g1b_after1.max_w_err_rad_s < g1b_before.max_w_err_rad_s &&
          g1b_after4.max_dist_err_m < g1b_after1.max_dist_err_m &&
          g1b_after1.max_dist_err_m < g1b_before.max_dist_err_m &&
          g1b_after4.max_z_err_m < 0.035,
    "G1b AFTER must monotonically cut v/w/d errors from BEFORE -> r=1 -> r=4");

  // --- 组 1c：建轨首 4 帧（update_count_ < 5）遭遇 +24 px 竖直冲击 ---
  {
    auto now = std::chrono::steady_clock::now();
    solver.set_gimbal_to_world(Eigen::Quaterniond::Identity());
    const Eigen::Vector3d armor_xyz(3.2 - kRadius, 0.0, 0.0);
    const Eigen::Matrix3d armor_rot =
      Eigen::AngleAxisd(15.0 * CV_PI / 180.0, Eigen::Vector3d::UnitY()).toRotationMatrix();
    const auto true_corners = solver.reproject_armor_pose(armor_xyz, armor_rot, auto_aim::ArmorType::small);
    auto_aim::Armor seed(0, 0.9F, cv::Rect(), true_corners);
    seed.name = auto_aim::ArmorName::four;
    seed.type = auto_aim::ArmorType::small;
    seed.xyz_in_world = armor_xyz;
    seed.ypr_in_world = tools::eulers(armor_rot, 2, 1, 0);
    seed.ypd_in_world = tools::xyz2ypd(armor_xyz);
    seed.yaw_raw = 0.0;
    Eigen::VectorXd early_cov = Eigen::VectorXd::Constant(13, 0.02);
    early_cov[1] = 64.0;
    early_cov[3] = 64.0;
    early_cov[11] = 0.04;
    early_cov[12] = 0.04;
    auto_aim::Target fresh_target(seed, now, kRadius, 4, early_cov);
    fresh_target.set_awakening_process_noise({15.0, 15.0, 0.1}, 30.0, 1e-7, 1e-7, 5e-4);
    fresh_target.set_uvl_noise_model(0.1, 0.2, 0.3);
    const auto x0 = fresh_target.ekf_x();
    for (int i = 0; i < 4; ++i) {
      now += std::chrono::milliseconds(11);
      fresh_target.predict(now);
      auto shocked = true_corners;
      for (auto & pt : shocked) pt.y += 24.0F;
      auto_aim::Armor obs(0, 0.9F, cv::Rect(), shocked);
      obs.points = shocked;
      require(fresh_target.update_uvl({{&obs, 0}}, solver, 5),
        "early-acquisition pitch shock UVL update must succeed");
      const auto x = fresh_target.ekf_x();
      require(std::abs(x[3] - x0[3]) < 0.15 && std::hypot(x[11] - x0[11], x[12] - x0[12]) < 0.18,
        "early-acquisition pitch shock must not leak large lateral velocity or tilt");
    }
  }

  // --- 组 2：防退化——正常变速小陀螺（无 Pitch 干扰）---
  const auto no_perturb = [](int, double, std::vector<cv::Point2f> &) {};
  const auto var_spin_truth = [](int, double t_s, Eigen::Vector3d & c, Eigen::Vector3d & v,
                                 double & yaw, double & wz) {
    c = Eigen::Vector3d(3.4, 0.2, -0.05);
    v = Eigen::Vector3d::Zero();
    wz = 4.5 + 1.5 * std::sin(1.8 * t_s);
    yaw = tools::limit_rad(4.5 * t_s - (1.5 / 1.8) * (std::cos(1.8 * t_s) - 1.0));
  };
  const auto g2_before = run_scenario("G2_var_spin", kBefore, 260, 70, var_spin_truth, no_perturb);
  const auto g2_after1 = run_scenario("G2_var_spin", kAfterDefault, 260, 70, var_spin_truth, no_perturb);
  const auto g2_after4 = run_scenario("G2_var_spin", kAfterDualPitch, 260, 70, var_spin_truth, no_perturb);
  require(g2_after1.max_w_err_rad_s <= g2_before.max_w_err_rad_s + 0.05 &&
          g2_after1.max_dist_err_m <= g2_before.max_dist_err_m + 0.02,
    "G2 normal variable spin must have zero regression");
  require(g2_after4.max_w_err_rad_s <= g2_before.max_w_err_rad_s + 0.15 &&
          g2_after4.max_dist_err_m <= g2_before.max_dist_err_m + 0.03,
    "G2 dual-pitch r=4 must keep clean variable-spin tracking accurate");

  // --- 组 3：防退化——剧烈横向折返机动（vy: +2.5 -> -2.5 m/s, 14 m/s^2）---
  const auto lateral_reversal_truth = [](int, double t_s, Eigen::Vector3d & c, Eigen::Vector3d & v,
                                         double & yaw, double & wz) {
    constexpr double t_brake = 0.45;
    constexpr double a_rev = 14.0;
    constexpr double t_done = t_brake + 5.0 / a_rev;
    double y = 0.0;
    double vy = 2.5;
    if (t_s <= t_brake) {
      y = -0.8 + 2.5 * t_s;
      vy = 2.5;
    } else if (t_s <= t_done) {
      const double dt = t_s - t_brake;
      y = -0.8 + 2.5 * t_brake + 2.5 * dt - 0.5 * a_rev * dt * dt;
      vy = 2.5 - a_rev * dt;
    } else {
      const double dt_turn = t_done - t_brake;
      const double y_turn = -0.8 + 2.5 * t_brake + 2.5 * dt_turn - 0.5 * a_rev * dt_turn * dt_turn;
      y = y_turn - 2.5 * (t_s - t_done);
      vy = -2.5;
    }
    c = Eigen::Vector3d(3.5, y, 0.0);
    v = Eigen::Vector3d(0.0, vy, 0.0);
    wz = 2.5;
    yaw = tools::limit_rad(wz * t_s);
  };
  const auto g3_before = run_scenario("G3_lat_reversal", kBefore, 260, 65, lateral_reversal_truth, no_perturb);
  const auto g3_after1 = run_scenario("G3_lat_reversal", kAfterDefault, 260, 65, lateral_reversal_truth, no_perturb);
  const auto g3_after4 = run_scenario("G3_lat_reversal", kAfterDualPitch, 260, 65, lateral_reversal_truth, no_perturb);
  require(g3_before.peak_planar_q > 1.5 &&
          g3_after1.peak_planar_q > 1.5 && g3_after4.peak_planar_q > 1.5,
    "G3 sharp lateral reversal must trigger adaptive planar_q_scale in BEFORE and AFTER");
  require(g3_after1.max_vel_err_mps <= g3_before.max_vel_err_mps + 0.15 &&
          g3_after4.max_vel_err_mps <= g3_before.max_vel_err_mps + 0.25,
    "G3 lateral reversal tracking agility must not regress");

  // --- 组 4：防退化——真实缓慢爬坡（vz = +0.35 m/s, 爬升 0.42 m）---
  const auto gentle_slope_truth = [](int, double t_s, Eigen::Vector3d & c, Eigen::Vector3d & v,
                                     double & yaw, double & wz) {
    constexpr double t_ramp = 0.40;
    const double z = t_s <= t_ramp ? 0.0 : 0.35 * (t_s - t_ramp);
    const double vz = t_s <= t_ramp ? 0.0 : 0.35;
    c = Eigen::Vector3d(3.3, 0.0, z);
    v = Eigen::Vector3d(0.0, 0.0, vz);
    wz = 2.0;
    yaw = tools::limit_rad(wz * t_s);
  };
  const auto g4_before = run_scenario("G4_gentle_slope", kBefore, 240, 60, gentle_slope_truth, no_perturb);
  const auto g4_after1 = run_scenario("G4_gentle_slope", kAfterDefault, 240, 60, gentle_slope_truth, no_perturb);
  const auto g4_after4 = run_scenario("G4_gentle_slope", kAfterDualPitch, 240, 60, gentle_slope_truth, no_perturb);
  require(g4_after1.max_z_err_m < 0.08 && g4_after4.max_z_err_m < 0.12,
    "G4 gentle real slope must still track vertical z accurately");

  // --- 组 5：云台切板高速甩头（150 deg/s + 2500 deg/s²）伴随弹性扭振与 4 ms 同步滞后 ---
  {
    const auto run_whip = [&](bool adaptive_enabled) {
      auto now = std::chrono::steady_clock::now();
      constexpr double kWz = 4.5;
      constexpr double kDist = 2.75;
      const auto armor_pose = [&](double yaw, int id) {
        const double a_yaw = yaw + id * (CV_PI / 2.0);
        const Eigen::Vector3d center(kDist, 0.0, 0.0);
        const Eigen::Vector3d xyz =
          center - Eigen::Vector3d(kRadius * std::cos(a_yaw), kRadius * std::sin(a_yaw), 0.0);
        const Eigen::Matrix3d rot =
          Eigen::AngleAxisd(a_yaw, Eigen::Vector3d::UnitZ()).toRotationMatrix() *
          Eigen::AngleAxisd(15.0 * CV_PI / 180.0, Eigen::Vector3d::UnitY()).toRotationMatrix();
        return std::pair<Eigen::Vector3d, Eigen::Matrix3d>{xyz, rot};
      };
      const auto init_pose = armor_pose(0.0, 0);
      const std::vector<cv::Point2f> placeholder{
        {0.0F, 0.0F}, {100.0F, 0.0F}, {100.0F, 50.0F}, {0.0F, 50.0F}};
      auto_aim::Armor seed(0, 0.9F, cv::Rect(0, 0, 100, 50), placeholder);
      seed.name = auto_aim::ArmorName::four;
      seed.type = auto_aim::ArmorType::small;
      seed.priority = auto_aim::ArmorPriority::first;
      seed.xyz_in_world = init_pose.first;
      seed.ypr_in_world = tools::eulers(init_pose.second, 2, 1, 0);
      seed.ypd_in_world = tools::xyz2ypd(seed.xyz_in_world);
      seed.yaw_raw = seed.ypr_in_world[0];

      Eigen::VectorXd p0(13);
      p0 << 0.05, 4.0, 0.05, 4.0, 0.05, 0.5, 0.05, 4.0, 4e-4, 1e-6, 0.01, 0.04, 0.04;
      auto_aim::Target target(seed, now, kRadius, 4, p0);
      target.set_radius_delta_constraint(0.0, 1e-6);
      target.set_awakening_process_noise({40.0, 40.0, 0.1}, 30.0, 1e-7, 1e-7, 4e-3);
      target.set_uvl_noise_model(0.1, 0.2, 0.3);

      double max_v_err = 0.0;
      double max_w_err = 0.0;
      double peak_planar_q = 1.0;
      constexpr double kDegToRad = CV_PI / 180.0;
      for (int step = 0; step < 240; ++step) {
        const double t_s = step * kDtS;
        const double true_yaw = tools::limit_rad(kWz * t_s);
        // 模拟切板周期（~3 Hz）云台往返猛甩：±4° 正弦摆动 + 3 倍频急启急停，峰值 ~150 deg/s, ~2800 deg/s²
        double gimbal_yaw = 0.0;
        double gimbal_yv = 0.0;
        double gimbal_ya = 0.0;
        if (step >= 60) {
          const double w1 = 2.0 * CV_PI * 3.0;
          const double w3 = 2.0 * CV_PI * 9.0;
          const double a1 = 4.0 * kDegToRad;
          const double a3 = 0.9 * kDegToRad;
          gimbal_yaw = a1 * std::sin(w1 * t_s) + a3 * std::sin(w3 * t_s);
          gimbal_yv = a1 * w1 * std::cos(w1 * t_s) + a3 * w3 * std::cos(w3 * t_s);
          gimbal_ya = -a1 * w1 * w1 * std::sin(w1 * t_s) - a3 * w3 * w3 * std::sin(w3 * t_s);
        }
        // 物理畸变：4 ms 一阶同步滞后 + (10 ms)^2 二阶扭振滞后 -> 转化为真实相机姿态偏离回传姿态
        const double uncomp_yaw_err = 0.004 * gimbal_yv + 1e-4 * gimbal_ya;
        const Eigen::Quaterniond q_true_cam(
          Eigen::AngleAxisd(gimbal_yaw + uncomp_yaw_err, Eigen::Vector3d::UnitZ()).toRotationMatrix());
        const Eigen::Quaterniond q_reported(
          Eigen::AngleAxisd(gimbal_yaw, Eigen::Vector3d::UnitZ()).toRotationMatrix());

        if (step > 0) {
          now += dt_us;
          target.predict(now);
        }

        // 用真实相机姿态投影像素，再用回传姿态更新 EKF
        solver.set_gimbal_to_world(q_true_cam);
        std::vector<auto_aim::UVLBarObservation> bars;
        for (int id = 0; id < 4; ++id) {
          const double a_yaw = true_yaw + id * (CV_PI / 2.0);
          if (-std::cos(a_yaw) < 0.52) continue;
          const auto pose = armor_pose(true_yaw, id);
          const auto pts = solver.reproject_armor_pose(pose.first, pose.second, seed.type);
          if (pts.size() != 4) continue;
          bars.push_back({pts[0], pts[3], id, true, false});
          bars.push_back({pts[1], pts[2], id, false, false});
        }
        solver.set_gimbal_to_world(q_reported);
        const double extra_u = adaptive_enabled
          ? std::hypot(0.003 * std::abs(gimbal_yv) * solver.fx(),
                       1e-4 * std::abs(gimbal_ya) * solver.fx())
          : 0.0;
        if (!bars.empty()) {
          require(target.update_uvl_bars(bars, solver, 5, std::nullopt, nullptr, 0.0, extra_u, 0.0),
            "G5 gimbal whip UVL update must succeed");
        }
        if (step >= 65) {
          const auto x = target.ekf_x();
          max_v_err = std::max(max_v_err, std::hypot(x[1], x[3]));
          max_w_err = std::max(max_w_err, std::abs(x[7] - kWz));
          peak_planar_q = std::max(peak_planar_q, target.planar_q_scale());
        }
      }
      std::cout << "  [AB G5_gimbal_whip | " << (adaptive_enabled ? "AFTER(vel+acc R)" : "BEFORE(fixed R)")
                << "] max_v_err=" << max_v_err << "m/s"
                << " max_w_err=" << max_w_err << "rad/s"
                << " peak_planarQ=" << peak_planar_q << "\n";
      return std::tuple<double, double, double>{max_v_err, max_w_err, peak_planar_q};
    };
    const auto [v_bef, w_bef, q_bef] = run_whip(false);
    const auto [v_aft, w_aft, q_aft] = run_whip(true);
    require(v_aft < v_bef * 0.65 && w_aft < w_bef * 0.80 && q_aft <= q_bef,
      "G5 gimbal motion adaptive R must substantially cut spurious v/w under whip torsion+lag");
  }
}

void test_fast_rollout_and_direct_projection_equivalence()
{
  const std::string config_path = "configs/sentry_srm.yaml";
  auto_aim::Solver solver(config_path);
  Eigen::Quaterniond q(0.71, 0.04, -0.05, 0.70);
  q.normalize();
  solver.set_gimbal_to_world(q);

  // 1. 直接投影必须与 OpenCV cv::projectPoints 在带畸变相机上保持亚万分之一像素一致。
  const auto yaml = YAML::LoadFile(config_path);
  const auto R_c2g_data = yaml["R_camera2gimbal"].as<std::vector<double>>();
  const auto t_c2g_data = yaml["t_camera2gimbal"].as<std::vector<double>>();
  const auto cam_data = yaml["camera_matrix"].as<std::vector<double>>();
  const auto dist_data = yaml["distort_coeffs"].as<std::vector<double>>();
  const Eigen::Matrix3d R_c2g = Eigen::Matrix<double, 3, 3, Eigen::RowMajor>(R_c2g_data.data());
  const Eigen::Vector3d t_c2g(t_c2g_data.data());
  cv::Mat K, D;
  cv::eigen2cv(Eigen::Matrix<double, 3, 3, Eigen::RowMajor>(cam_data.data()), K);
  cv::eigen2cv(Eigen::Matrix<double, 1, 5>(dist_data.data()), D);
  const double lb = yaml["pnp_lightbar_length"].IsDefined()
    ? yaml["pnp_lightbar_length"].as<double>() : 0.056;
  const std::vector<cv::Point3f> obj_small{
    {0, 0.135F / 2.0F, static_cast<float>(lb / 2.0)},
    {0, -0.135F / 2.0F, static_cast<float>(lb / 2.0)},
    {0, -0.135F / 2.0F, static_cast<float>(-lb / 2.0)},
    {0, 0.135F / 2.0F, static_cast<float>(-lb / 2.0)}};

  const Eigen::Vector3d xyz_w(3.4, -0.7, 0.25);
  const Eigen::Matrix3d R_a2w =
    Eigen::AngleAxisd(0.45, Eigen::Vector3d(0.08, -0.15, 0.98).normalized()).toRotationMatrix();
  const auto fast_pts = solver.reproject_armor_pose(xyz_w, R_a2w, auto_aim::ArmorType::small);
  const Eigen::Matrix3d R_a2c = R_c2g.transpose() * solver.R_gimbal2world().transpose() * R_a2w;
  const Eigen::Vector3d t_a2c =
    R_c2g.transpose() * (solver.R_gimbal2world().transpose() * xyz_w - t_c2g);
  cv::Mat R_cv;
  cv::eigen2cv(R_a2c, R_cv);
  cv::Vec3d rvec;
  cv::Rodrigues(R_cv, rvec);
  const cv::Vec3d tvec(t_a2c[0], t_a2c[1], t_a2c[2]);
  std::vector<cv::Point2f> cv_pts;
  cv::projectPoints(obj_small, rvec, tvec, K, D, cv_pts);
  require(fast_pts.size() == 4 && cv_pts.size() == 4, "reprojection must return 4 corners");
  for (std::size_t i = 0; i < 4; ++i) {
    require(cv::norm(fast_pts[i] - cv_pts[i]) < 1e-4,
      "direct reproject_armor_pose must match cv::projectPoints");
  }

  // 2. 双精度灯条投影在 eps=1e-6 与 eps=1e-4 下的深度差分必须平滑一致，防止退回 float32 量化阶梯。
  const auto uvl_of = [&](const Eigen::Vector3d & pos) -> Eigen::Vector4d {
    const auto [top, bottom] =
      solver.reproject_armor_bar_pose(pos, R_a2w, auto_aim::ArmorType::small, true);
    const Eigen::Vector2d d = top - bottom;
    const Eigen::Vector2d c = 0.5 * (top + bottom);
    return {std::atan2(d.x(), d.y()), c.x(), c.y(), d.norm()};
  };
  const Eigen::Vector4d diff_1e6 =
    (uvl_of(xyz_w + Eigen::Vector3d(1e-6, 0, 0)) - uvl_of(xyz_w - Eigen::Vector3d(1e-6, 0, 0))) /
    2e-6;
  const Eigen::Vector4d diff_1e4 =
    (uvl_of(xyz_w + Eigen::Vector3d(1e-4, 0, 0)) - uvl_of(xyz_w - Eigen::Vector3d(1e-4, 0, 0))) /
    2e-4;
  require((diff_1e6 - diff_1e4).norm() / std::max(1.0, diff_1e4.norm()) < 1e-3,
    "double-precision bar projection must yield smooth finite differences at eps=1e-6");

  // 3. Target::predict_state_only 必须与 Target::predict 的均值完全一致，且不改动协方差 P。
  const auto now = std::chrono::steady_clock::now();
  Eigen::VectorXd x0(13);
  x0 << 4.2, 1.3, -1.1, -2.1, 0.2, 0.15, 0.7, 3.8, 0.22, 0.01, -0.02, -0.04, 0.05;
  auto full_target = auto_aim::Target::from_prediction_state(
    x0, auto_aim::ArmorName::one, 4, now);
  auto fast_target = full_target;
  const Eigen::MatrixXd P_before = fast_target.ekf().P;
  for (int step = 0; step < 50; ++step) {
    full_target.predict(0.01);
    fast_target.predict_state_only(0.01);
  }
  full_target.predict(-0.02);
  fast_target.predict_state_only(-0.02);
  require((full_target.ekf_x() - fast_target.ekf_x()).norm() < 1e-12,
    "predict_state_only must match full predict state mean");
  require((fast_target.ekf().P - P_before).norm() == 0.0,
    "predict_state_only must leave covariance matrix untouched");

  // 4. armor_xyza(id) 与 prepare_armor_match_prior 必须与原全量接口一致。
  const auto list = full_target.armor_xyza_list();
  for (int id = 0; id < full_target.armor_num(); ++id) {
    require((full_target.armor_xyza(id) - list[static_cast<std::size_t>(id)]).norm() < 1e-12,
      "armor_xyza(id) must match armor_xyza_list()[id]");
  }
  const std::vector<cv::Point2f> corners{
    {640.0F, 520.0F}, {690.0F, 520.0F}, {690.0F, 550.0F}, {640.0F, 550.0F}};
  auto_aim::Armor probe(0, 0.95F, cv::Rect(640, 520, 50, 30), corners);
  probe.name = auto_aim::ArmorName::one;
  probe.type = auto_aim::ArmorType::small;
  probe.xyz_in_world = list[0].head<3>() + Eigen::Vector3d(0.03, -0.02, 0.01);
  probe.ypd_in_world = tools::xyz2ypd(probe.xyz_in_world);
  probe.ypr_in_world << list[0][3] + 0.02, 0.25, 0.01;
  auto_aim::Target cov_target(
    probe, now, 0.22, 4, Eigen::VectorXd::Constant(13, 0.05));
  cov_target.predict(0.01);
  const auto all_matches = cov_target.match_armors(probe);
  for (const auto & expected : all_matches) {
    const auto prior = cov_target.prepare_armor_match_prior(expected.id);
    const auto actual = cov_target.match_armor_with_prior(probe, prior);
    require(actual.valid &&
      std::abs(actual.mahalanobis_distance - expected.mahalanobis_distance) < 1e-12 &&
      std::abs(actual.angle_error - expected.angle_error) < 1e-12,
      "match_armor_with_prior must match match_armors");
  }
}

void test_upright_bootstrap_strips_single_frame_pnp_tilt()
{
  const auto now = std::chrono::steady_clock::now();
  const std::vector<cv::Point2f> corners{
    {640.0F, 520.0F}, {690.0F, 520.0F}, {690.0F, 550.0F}, {640.0F, 550.0F}};
  auto_aim::Armor noisy(0, 0.95F, cv::Rect(640, 520, 50, 30), corners);
  noisy.name = auto_aim::ArmorName::one;
  noisy.type = auto_aim::ArmorType::small;
  noisy.xyz_in_world << 3.3, 0.0, -0.17;
  noisy.ypd_in_world = tools::xyz2ypd(noisy.xyz_in_world);
  // 模拟切目标首帧单板 PnP 带 -8° 俯仰、-3° 滚转噪声（世界坐标系 +15° 装甲板安装角）。
  noisy.ypr_in_world << -1.2, (15.0 - 8.0) * CV_PI / 180.0, -3.0 * CV_PI / 180.0;

  Eigen::VectorXd p0 = Eigen::VectorXd::Constant(13, 0.05);
  p0[5] = 0.25;
  p0[11] = 0.01;
  p0[12] = 0.01;

  auto_aim::Target raw_target(noisy, now, 0.22, 4, p0, false);
  auto_aim::Target upright_target(noisy, now, 0.22, 4, p0, true);

  const auto x_raw = raw_target.ekf_x();
  const auto x_up = upright_target.ekf_x();
  require(std::hypot(x_raw[11], x_raw[12]) > 0.10,
    "raw bootstrap must preserve PnP tilt for backward compatibility");
  require(std::hypot(x_up[11], x_up[12]) < 1e-9,
    "upright bootstrap must strip noisy single-frame PnP roll/pitch");
  require(std::abs(x_up[4] - noisy.xyz_in_world.z()) < 1e-9,
    "upright bootstrap must not shift center z from PnP pitch noise");
  require(std::abs(upright_target.ekf().P(5, 5) - 0.25) < 1e-12,
    "vertical velocity initial covariance must use dedicated tight variance");
}

void test_uvl_eccentric_and_four_distinct_heights()
{
  auto_aim::Solver solver("configs/sentry_srm.yaml");
  const Eigen::Vector3d true_center(3.2, 0.0, -0.15);
  // 完全复现 Bevy asymmetric 构型：偏心 (ox=+3, oy=-2) cm + 四板全不等半径 + 四板全不等高。
  const std::array<double, 4> true_r{0.28, 0.21, 0.24, 0.31};
  const double true_ox = 0.03;
  const double true_oy = -0.02;
  const std::array<double, 4> true_z{0.0, -0.08, -0.04, -0.10};
  const double true_omega = 7.5;
  const Eigen::Matrix3d mount_rot =
    Eigen::AngleAxisd(15.0 * CV_PI / 180.0, Eigen::Vector3d::UnitY()).toRotationMatrix();

  auto true_armor_pose = [&](double car_yaw, int id) -> std::pair<Eigen::Vector3d, Eigen::Matrix3d> {
    const double local_yaw = id * (CV_PI / 2.0);
    const double radius = true_r[static_cast<std::size_t>(id)];
    const Eigen::Matrix3d car_rot =
      Eigen::AngleAxisd(car_yaw, Eigen::Vector3d::UnitZ()).toRotationMatrix();
    const Eigen::Vector3d local_pos(
      true_ox - radius * std::cos(local_yaw),
      true_oy - radius * std::sin(local_yaw),
      true_z[static_cast<std::size_t>(id)]);
    const Eigen::Vector3d world_pos = true_center + car_rot * local_pos;
    const Eigen::Matrix3d armor_rot =
      car_rot * Eigen::AngleAxisd(local_yaw, Eigen::Vector3d::UnitZ()).toRotationMatrix() * mount_rot;
    return {world_pos, armor_rot};
  };

  auto run_sim = [&](double ecc_var, double asym_h_var, double asym_r_var) {
    auto now = std::chrono::steady_clock::now();
    const auto init_pose = true_armor_pose(0.0, 0);
    const std::vector<cv::Point2f> placeholder{
      {0.0F, 0.0F}, {100.0F, 0.0F}, {100.0F, 50.0F}, {0.0F, 50.0F}};
    auto_aim::Armor seed(0, 0.9F, cv::Rect(0, 0, 100, 50), placeholder);
    seed.name = auto_aim::ArmorName::four;
    seed.type = auto_aim::ArmorType::small;
    seed.priority = auto_aim::ArmorPriority::first;
    seed.xyz_in_world = init_pose.first;
    seed.ypr_in_world = tools::eulers(init_pose.second, 2, 1, 0);
    seed.ypd_in_world = tools::xyz2ypd(seed.xyz_in_world);
    seed.yaw_raw = seed.ypr_in_world[0];

    Eigen::VectorXd p0(auto_aim::Target::kStateSize);
    p0 << 0.1, 4.0, 0.1, 4.0, 0.05, 0.25, 0.2, 50.0,
          0.005, 0.005, 0.005, 0.002, 0.002,
          ecc_var, ecc_var, asym_h_var, asym_h_var, asym_r_var, asym_r_var;
    auto_aim::Target target(seed, now, 0.22, 4, p0, true);
    target.set_awakening_process_noise({20.0, 20.0, 0.1}, 30.0, 1e-7, 1e-7, 5e-4);
    target.set_uvl_noise_model(0.1, 0.2, 0.3);

    const double cam_yaw = std::atan2(true_center.y(), true_center.x());
    const double cam_pitch = -std::atan2(true_center.z(), std::hypot(true_center.x(), true_center.y()));
    const Eigen::Quaterniond gimbal_q(
      Eigen::AngleAxisd(cam_yaw, Eigen::Vector3d::UnitZ()).toRotationMatrix() *
      Eigen::AngleAxisd(cam_pitch, Eigen::Vector3d::UnitY()).toRotationMatrix());
    solver.set_gimbal_to_world(gimbal_q);

    double armor_pos_err_sum = 0.0;
    int eval_count = 0;
    constexpr double kDt = 0.01;
    for (int step = 0; step < 350; ++step) {
      const double car_yaw = step * kDt * true_omega;
      if (step > 0) {
        now += std::chrono::milliseconds(10);
        target.predict(now);
      }
      std::vector<auto_aim::Armor> obs_storage;
      std::vector<std::pair<const auto_aim::Armor *, int>> obs_ptrs;
      const Eigen::Vector2d to_cam = Eigen::Vector2d(-true_center.x(), -true_center.y()).normalized();
      for (int id = 0; id < 4; ++id) {
        const double a_yaw = car_yaw + id * (CV_PI / 2.0);
        const Eigen::Vector2d normal(-std::cos(a_yaw), -std::sin(a_yaw));
        if (normal.dot(to_cam) < 0.45) continue;
        const auto pose = true_armor_pose(car_yaw, id);
        auto corners = solver.reproject_armor_pose(pose.first, pose.second, seed.type);
        if (corners.size() != 4) continue;
        obs_storage.emplace_back(0, 0.95F, cv::Rect(), corners);
        obs_storage.back().points = corners;
        obs_ptrs.emplace_back(nullptr, id);
      }
      for (std::size_t k = 0; k < obs_storage.size(); ++k) {
        obs_ptrs[k].first = &obs_storage[k];
      }
      if (!obs_ptrs.empty()) {
        target.update_uvl(obs_ptrs, solver, 5, 20.0);
      }
      if (step >= 220) {
        const auto pred = target.armor_xyza_list();
        for (int id = 0; id < 4; ++id) {
          const auto truth = true_armor_pose(car_yaw, id);
          armor_pos_err_sum += (pred[static_cast<std::size_t>(id)].head<3>() - truth.first).norm();
          ++eval_count;
        }
      }
    }
    return std::make_pair(target.ekf_x(), armor_pos_err_sum / std::max(1, eval_count));
  };

  const auto [x_legacy, err_legacy] = run_sim(0.0, 0.0, 0.0);
  const auto [x_ext, err_ext] = run_sim(0.0025, 0.005, 0.005);
  std::cout << "  [Asym19] legacy_err=" << err_legacy << "m ext_err=" << err_ext << "m"
            << " | ox=" << x_ext[13] << " oy=" << x_ext[14]
            << " r=[" << x_ext[8] << "," << (x_ext[8] + x_ext[9]) << ","
            << (x_ext[8] + x_ext[17]) << "," << (x_ext[8] + x_ext[9] + x_ext[18]) << "]"
            << " z=[0," << x_ext[10] << "," << x_ext[15] << "," << (x_ext[10] + x_ext[16]) << "]\n";

  require(x_legacy.tail<6>().isZero(0.0),
    "disabled extended variances must keep states 13..18 strictly zero");
  require(std::abs(x_ext[13] - true_ox) < 0.01 && std::abs(x_ext[14] - true_oy) < 0.01,
    "19-dim EKF must converge body-frame eccentricity (ox, oy) within 1 cm");
  require(std::abs(x_ext[8] - true_r[0]) < 0.01 &&
          std::abs((x_ext[8] + x_ext[9]) - true_r[1]) < 0.01 &&
          std::abs((x_ext[8] + x_ext[17]) - true_r[2]) < 0.01 &&
          std::abs((x_ext[8] + x_ext[9] + x_ext[18]) - true_r[3]) < 0.01,
    "19-dim EKF must converge all 4 distinct armor radii within 1 cm");
  require(std::abs(x_ext[10] - true_z[1]) < 0.01 &&
          std::abs(x_ext[15] - true_z[2]) < 0.01 &&
          std::abs((x_ext[10] + x_ext[16]) - true_z[3]) < 0.01,
    "19-dim EKF must converge all 4 distinct armor heights within 1 cm");
  require(err_ext < 0.008 && err_ext < err_legacy * 0.2,
    "19-dim EKF must drastically beat legacy 13-dim EKF on full asymmetric target");
}
}  // namespace

int main()
{
  test_drag_ballistics();
  test_so3_target_state();
  test_iterated_multi_error_state_update();
  test_uvl_projection_and_noise();
  test_uvl_adaptive_planar_q_on_turnaround();
  test_uvl_six_mps2_turnaround_convergence();
  test_uvl_pitch_jitter_ab_suite();
  test_fast_rollout_and_direct_projection_equivalence();
  test_upright_bootstrap_strips_single_frame_pnp_tilt();
  test_uvl_eccentric_and_four_distinct_heights();
  std::cout << "auto_aim_model_test passed\n";
  return 0;
}
