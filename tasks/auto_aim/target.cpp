#include "target.hpp"

#include <algorithm>
#include <cmath>
#include <Eigen/Geometry>
#include <limits>
#include <numeric>
#include <stdexcept>

#include "solver.hpp"
#include "tools/logger.hpp"
#include "tools/math_tools.hpp"

namespace
{
constexpr Eigen::Index kCx = 0;
constexpr Eigen::Index kVcx = 1;
constexpr Eigen::Index kCy = 2;
constexpr Eigen::Index kVcy = 3;
constexpr Eigen::Index kCz = 4;
constexpr Eigen::Index kVcz = 5;
constexpr Eigen::Index kRotZ = 6;
constexpr Eigen::Index kYawRate = 7;
constexpr Eigen::Index kRadius = 8;
constexpr Eigen::Index kRadiusDelta = 9;
constexpr Eigen::Index kHeightDelta = 10;
constexpr Eigen::Index kRotY = 11;
constexpr Eigen::Index kRotX = 12;
constexpr Eigen::Index kOffsetX = 13;
constexpr Eigen::Index kOffsetY = 14;
constexpr Eigen::Index kHeightDelta2 = 15;
constexpr Eigen::Index kHeightDelta3 = 16;
constexpr Eigen::Index kRadiusDelta2 = 17;
constexpr Eigen::Index kRadiusDelta3 = 18;

double armor_local_z(const Eigen::VectorXd & x, int armor_num, auto_aim::ArmorName name, int id)
{
  if (armor_num == 4) {
    if (id == 1) return x[kHeightDelta];
    if (id == 2) return x[kHeightDelta2];
    if (id == 3) return x[kHeightDelta] + x[kHeightDelta3];
    return 0.0;
  }
  if (name == auto_aim::ArmorName::outpost && armor_num == 3) {
    if (id == 1) return x[kRadiusDelta];
    if (id == 2) return x[kHeightDelta];
  }
  return 0.0;
}

double armor_radius(const Eigen::VectorXd & x, int armor_num, int id)
{
  if (armor_num != 4) return x[kRadius];
  if (id == 1) return x[kRadius] + x[kRadiusDelta];
  if (id == 2) return x[kRadius] + x[kRadiusDelta2];
  if (id == 3) return x[kRadius] + x[kRadiusDelta] + x[kRadiusDelta3];
  return x[kRadius];
}

Eigen::Vector3d armor_local_position(
  const Eigen::VectorXd & x, int armor_num, auto_aim::ArmorName name, int id)
{
  const double local_yaw = id * 2.0 * CV_PI / armor_num;
  const double radius = armor_radius(x, armor_num, id);
  const double ox = (armor_num == 4) ? x[kOffsetX] : 0.0;
  const double oy = (armor_num == 4) ? x[kOffsetY] : 0.0;
  const double local_z = armor_local_z(x, armor_num, name, id);
  return {ox - radius * std::cos(local_yaw), oy - radius * std::sin(local_yaw), local_z};
}

Eigen::Index armor_local_z_col(int armor_num, auto_aim::ArmorName name, int id)
{
  if (armor_num == 4) {
    if (id == 1 || id == 3) return kHeightDelta;
    if (id == 2) return kHeightDelta2;
    return -1;
  }
  if (name == auto_aim::ArmorName::outpost && armor_num == 3) {
    if (id == 1) return kRadiusDelta;
    if (id == 2) return kHeightDelta;
  }
  return -1;
}

Eigen::Vector3d rotation_vector(const Eigen::VectorXd & state)
{
  return {state[kRotX], state[kRotY], state[kRotZ]};
}

Eigen::Matrix3d so3_exp(const Eigen::Vector3d & vector)
{
  const double angle = vector.norm();
  if (angle < 1e-12) return Eigen::Matrix3d::Identity();
  return Eigen::AngleAxisd(angle, vector / angle).toRotationMatrix();
}

Eigen::Vector3d so3_log(const Eigen::Matrix3d & rotation)
{
  Eigen::Quaterniond quaternion(rotation);
  quaternion.normalize();
  if (quaternion.w() < 0.0) quaternion.coeffs() *= -1.0;
  const double sin_half_angle = quaternion.vec().norm();
  if (sin_half_angle < 1e-12) return 2.0 * quaternion.vec();
  const double angle = 2.0 * std::atan2(sin_half_angle, quaternion.w());
  return (angle / sin_half_angle) * quaternion.vec();
}

Eigen::Matrix3d rotation_from_ypr(const Eigen::Vector3d & ypr)
{
  return (Eigen::AngleAxisd(ypr[0], Eigen::Vector3d::UnitZ()) *
          Eigen::AngleAxisd(ypr[1], Eigen::Vector3d::UnitY()) *
          Eigen::AngleAxisd(ypr[2], Eigen::Vector3d::UnitX())).toRotationMatrix();
}

Eigen::Vector4d points_to_uvl(const Eigen::Vector2d & top, const Eigen::Vector2d & bottom)
{
  const Eigen::Vector2d delta = top - bottom;
  const Eigen::Vector2d center = 0.5 * (top + bottom);
  return {std::atan2(delta.x(), delta.y()), center.x(), center.y(), delta.norm()};
}

Eigen::Vector4d points_to_uvl(const cv::Point2f & top, const cv::Point2f & bottom)
{
  return points_to_uvl(
    Eigen::Vector2d(top.x, top.y), Eigen::Vector2d(bottom.x, bottom.y));
}

Eigen::VectorXd uvl_residual(
  const Eigen::VectorXd & predicted, const Eigen::VectorXd & observed)
{
  Eigen::VectorXd residual = observed - predicted;
  residual[0] = tools::limit_rad(residual[0]);
  return residual;
}

Eigen::VectorXd state_boxplus(
  const Eigen::VectorXd & state, const Eigen::VectorXd & delta)
{
  Eigen::VectorXd result = state + delta;
  if (delta[kRotX] == 0.0 && delta[kRotY] == 0.0 && delta[kRotZ] == 0.0) {
    return result;
  }
  const Eigen::Vector3d delta_rotation(delta[kRotX], delta[kRotY], delta[kRotZ]);
  const Eigen::Matrix3d rotation =
    so3_exp(rotation_vector(state)) * so3_exp(delta_rotation);
  const Eigen::Vector3d vector = so3_log(rotation);
  result[kRotX] = vector.x();
  result[kRotY] = vector.y();
  result[kRotZ] = vector.z();
  return result;
}

Eigen::VectorXd state_boxminus(
  const Eigen::VectorXd & reference, const Eigen::VectorXd & value)
{
  Eigen::VectorXd result = value - reference;
  const Eigen::Vector3d delta = so3_log(
    so3_exp(rotation_vector(reference)).transpose() * so3_exp(rotation_vector(value)));
  result[kRotX] = delta.x();
  result[kRotY] = delta.y();
  result[kRotZ] = delta.z();
  return result;
}

Eigen::VectorXd observation_boxminus(
  const Eigen::VectorXd & reference, const Eigen::VectorXd & value)
{
  Eigen::VectorXd result = value - reference;
  result[0] = tools::limit_rad(result[0]);
  result[1] = tools::limit_rad(result[1]);
  const Eigen::Vector3d delta = so3_log(
    so3_exp(reference.segment<3>(3)).transpose() * so3_exp(value.segment<3>(3)));
  result.segment<3>(3) = delta;
  return result;
}

void predict_state_in_place(Eigen::VectorXd & state, double dt)
{
  state[kCx] += state[kVcx] * dt;
  state[kCy] += state[kVcy] * dt;
  state[kCz] += state[kVcz] * dt;
  const double delta_yaw = state[kYawRate] * dt;
  if (std::abs(delta_yaw) < 1e-12) return;
  const double cos_yaw = std::cos(delta_yaw);
  const double sin_yaw = std::sin(delta_yaw);
  Eigen::Matrix3d delta_rotation;
  delta_rotation << cos_yaw, -sin_yaw, 0.0,
                    sin_yaw,  cos_yaw, 0.0,
                    0.0,      0.0,     1.0;
  const Eigen::Vector3d predicted_rotation = so3_log(
    so3_exp(rotation_vector(state)) * delta_rotation);
  state[kRotX] = predicted_rotation.x();
  state[kRotY] = predicted_rotation.y();
  state[kRotZ] = predicted_rotation.z();
}

Eigen::VectorXd predict_state(const Eigen::VectorXd & state, double dt)
{
  Eigen::VectorXd result = state;
  predict_state_in_place(result, dt);
  return result;
}

Eigen::MatrixXd analytical_transition_jacobian(
  const Eigen::VectorXd & state, double dt)
{
  // R' = R * exp([0,0,wz*dt]) 在右切空间误差坐标中满足：
  // R' * exp(δφ') = R * exp(δφ) * R_z(wz*dt) => δφ' = R_z(wz*dt)^T * δφ + [0,0,dt]^T * δwz。
  // 与中心差分数值雅可比在机器精度内一致，省去 26 次 SO(3) exp/log 扰动。
  Eigen::MatrixXd jacobian = Eigen::MatrixXd::Identity(state.size(), state.size());
  jacobian(kCx, kVcx) = dt;
  jacobian(kCy, kVcy) = dt;
  jacobian(kCz, kVcz) = dt;
  const double theta = state[kYawRate] * dt;
  const double cos_theta = std::cos(theta);
  const double sin_theta = std::sin(theta);
  jacobian(kRotX, kRotX) = cos_theta;
  jacobian(kRotX, kRotY) = sin_theta;
  jacobian(kRotY, kRotX) = -sin_theta;
  jacobian(kRotY, kRotY) = cos_theta;
  jacobian(kRotZ, kYawRate) = dt;
  return jacobian;
}
}  // namespace

namespace auto_aim
{
Target::Target(
  const Armor & armor, std::chrono::steady_clock::time_point t, double radius, int armor_num,
  Eigen::VectorXd P0_dig, bool upright_bootstrap)
: name(armor.name),
  armor_type(armor.type),
  jumped(false),
  last_id(0),
  update_count_(0),
  armor_num_(armor_num),
  t_(t),
  is_switch_(false),
  is_converged_(false),
  switch_count_(0)
{
  // 保留 Tracker 配置化前独立构造前哨站目标时的过程噪声默认值。
  if (name == ArmorName::outpost) {
    translation_acceleration_variance_ = 10.0;
    angular_acceleration_variance_ = 0.1;
  }
  auto r = radius;
  priority = armor.priority;
  const Eigen::VectorXd & xyz = armor.xyz_in_world;
  const Eigen::VectorXd & ypr = armor.ypr_in_world;

  const Eigen::Matrix3d armor_rotation = rotation_from_ypr(ypr);
  Eigen::Matrix3d car_rotation = armor_rotation * armor_mount_rotation(name).transpose();
  if (name == ArmorName::outpost || upright_bootstrap) {
    // 建轨剥离单帧 PnP 的 roll/pitch 噪声，仅保留纯水平 yaw，避免初始假倾角压低装甲板 z。
    const double car_yaw = tools::eulers(car_rotation, 2, 1, 0)[0];
    car_rotation = Eigen::AngleAxisd(car_yaw, Eigen::Vector3d::UnitZ()).toRotationMatrix();
  }
  const Eigen::Vector3d center = xyz + car_rotation * Eigen::Vector3d(r, 0.0, 0.0);

  // 19 维状态兼容旧 13 维索引：[0..12] 不变，[13..18] 为 [ox, oy, dh20, dh31, dr20, dr31]。
  const Eigen::Vector3d orientation = so3_log(car_rotation);
  Eigen::VectorXd x0 = Eigen::VectorXd::Zero(kStateSize);
  x0.head<kLegacyStateSize>() << center.x(), 0, center.y(), 0, center.z(), 0,
    orientation.z(), 0, r, 0, 0, orientation.y(), orientation.x();
  Eigen::VectorXd P0_full = Eigen::VectorXd::Zero(kStateSize);
  if (P0_dig.size() == kLegacyStateSize || P0_dig.size() == 17 || P0_dig.size() == kStateSize) {
    P0_full.head(P0_dig.size()) = P0_dig;
  } else {
    throw std::invalid_argument("Invalid Target P0 diagonal size");
  }
  eccentricity_enabled_ =
    (armor_num_ == 4) && (P0_full[kOffsetX] > 0.0 || P0_full[kOffsetY] > 0.0);
  asymmetric_height_enabled_ =
    (armor_num_ == 4) && (P0_full[kHeightDelta2] > 0.0 || P0_full[kHeightDelta3] > 0.0);
  asymmetric_radius_enabled_ =
    (armor_num_ == 4) && (P0_full[kRadiusDelta2] > 0.0 || P0_full[kRadiusDelta3] > 0.0);
  Eigen::MatrixXd P0 = P0_full.asDiagonal();//初始化协方差矩阵，这里使用对角矩阵

  // 防止夹角求和出现异常值
  auto x_add = [](const Eigen::VectorXd & a, const Eigen::VectorXd & b) {
    return state_boxplus(a, b);
  };

  ekf_ = tools::ExtendedKalmanFilter(x0, P0, x_add);  //初始化滤波器（预测量、预测量协方差）
}

Target::Target(double x, double vyaw, double radius, double h) : armor_num_(4)
{
  Eigen::VectorXd x0 = Eigen::VectorXd::Zero(kStateSize);
  x0.head<kLegacyStateSize>() << x, 0, 0, 0, 0, 0, 0, vyaw, radius, 0, h, 0, 0;
  Eigen::MatrixXd P0 = Eigen::MatrixXd::Zero(kStateSize, kStateSize);

  // 防止夹角求和出现异常值
  auto x_add = [](const Eigen::VectorXd & a, const Eigen::VectorXd & b) {
    return state_boxplus(a, b);
  };

  ekf_ = tools::ExtendedKalmanFilter(x0, P0, x_add);  //初始化滤波器（预测量、预测量协方差）
}

Target Target::from_prediction_state(
  const Eigen::VectorXd & state, ArmorName target_name, int armor_num,
  std::chrono::steady_clock::time_point timestamp)
{
  if ((state.size() != kStateSize && state.size() != 17 && state.size() != kLegacyStateSize) ||
      !state.allFinite() || armor_num < 2 || armor_num > 4) {
    throw std::invalid_argument("Invalid replay target state");
  }
  Eigen::VectorXd full_state = Eigen::VectorXd::Zero(kStateSize);
  full_state.head(state.size()) = state;

  Target target;
  target.name = target_name;
  target.armor_type = ArmorType::small;
  target.priority = ArmorPriority::first;
  target.jumped = false;
  target.last_id = 0;
  target.armor_num_ = armor_num;
  target.switch_count_ = 0;
  target.update_count_ = 0;
  target.is_switch_ = false;
  target.is_converged_ = false;
  target.isinit = true;
  target.t_ = timestamp;

  const Eigen::MatrixXd covariance =
    Eigen::MatrixXd::Zero(kStateSize, kStateSize);
  auto state_add = [](const Eigen::VectorXd & x, const Eigen::VectorXd & dx) {
    return state_boxplus(x, dx);
  };
  target.ekf_ = tools::ExtendedKalmanFilter(full_state, covariance, state_add);
  return target;
}

void Target::predict(std::chrono::steady_clock::time_point t)
{
  auto dt = tools::delta_time(t, t_);
  predict(dt);
  t_ = t;
}

void Target::predict_state_only(std::chrono::steady_clock::time_point t)
{
  const double dt = tools::delta_time(t, t_);
  predict_state_only(dt);
  t_ = t;
}

void Target::predict_state_only(double dt)
{
  // Planner/Aimer 轨迹推演只读状态均值，无需构造 Q 或传播 13x13 协方差 P。
  if (this->convergened() && this->name == ArmorName::outpost && std::abs(this->ekf_.x[7]) > 2) {
    this->ekf_.x[7] = this->ekf_.x[7] > 0 ? 2.51 : -2.51;
  }
  predict_state_in_place(ekf_.x, dt);
}

void Target::predict(double dt)
{
  // SO(3) 右乘状态需要在局部误差坐标中线性化，不能直接对旋转向量做 F*x。

  // Piecewise White Noise Model
  // https://github.com/rlabbe/Kalman-and-Bayesian-Filters-in-Python/blob/master/07-Kalman-Filter-Math.ipynb
//   在这 `dt` 内，假设有一个恒定的随机加速度 `a_noise`（方差为 σ²，每步独立）：
// 位置: x' = x + v·dt + ½·a_noise·dt²
// 速度: v' = v + a_noise·dt
//              ↑                     ↑
//         (加速度对位置的影响)   (加速度对速度的影响)
// __这个随机加速度给位置和速度带来的不确定量：
// Δ位置 = ½·a_noise·dt²
// Δ速度 = a_noise·dt
// 成向量形式：`噪声 = [½dt²; dt] · a_noise`
// __协方差__ = 噪声×噪声ᵀ 的期望：
// Q_2x2 = E[ [½dt²]·a_noise · a_noise·[½dt², dt] ]
//            [ dt ]
//       = [½dt²]·E[a_noise²]·[½dt², dt]
//         [ dt ]
//       = σ² · [½dt²]·[½dt², dt]
//              [ dt ]
//       = σ² · [ dt²·dt²/4   dt·dt²/2 ]
//              [ dt·dt²/2    dt·dt     ]
//       = σ² · [ dt⁴/4   dt³/2 ]
//              [ dt³/2   dt²   ]





  const double q_position = std::pow(dt, 4) / 4.0;
  const double q_cross = std::pow(dt, 3) / 2.0;
  const double q_velocity = dt * dt;
  Eigen::MatrixXd Q = Eigen::MatrixXd::Zero(kStateSize, kStateSize);
  if (awakening_process_noise_enabled_) {
    const Eigen::Matrix3d car_rotation = so3_exp(rotation_vector(ekf_.x));
    const Eigen::Vector3d scaled_q_xyz(
      q_xyz_body_.x() * planar_q_scale_,
      q_xyz_body_.y() * planar_q_scale_,
      q_xyz_body_.z());
    const Eigen::Matrix3d q_acceleration =
      car_rotation * scaled_q_xyz.asDiagonal() * car_rotation.transpose();
    if (dt > 0.0) {
      last_positive_predict_dt_s_ = std::clamp(dt, 0.001, 0.15);
      constexpr double kAdaptiveQDecayTauSeconds = 0.25;
      if (planar_q_scale_ > 1.0) {
        planar_q_scale_ =
          1.0 + (planar_q_scale_ - 1.0) * std::exp(-dt / kAdaptiveQDecayTauSeconds);
        if (planar_q_scale_ < 1.001) planar_q_scale_ = 1.0;
      }
      if (yaw_q_scale_ > 1.0) {
        yaw_q_scale_ =
          1.0 + (yaw_q_scale_ - 1.0) * std::exp(-dt / kAdaptiveQDecayTauSeconds);
        if (yaw_q_scale_ < 1.001) yaw_q_scale_ = 1.0;
      }
      // 仅在超过 50 ms 的丢帧空窗才额外衰减机动 EMA，避免正常帧率下削弱持续机动累积。
      if (dt > 0.05) {
        constexpr double kManeuverEmaGapDecayTauSeconds = 0.30;
        const double ema_decay = std::exp(-(dt - 0.05) / kManeuverEmaGapDecayTauSeconds);
        uvl_innovation_bias_ema_ *= ema_decay;
        uvl_normalized_nis_ema_ *= ema_decay;
        planar_accel_ema_ *= ema_decay;
      }
    }
    constexpr std::array<Eigen::Index, 3> position_indices{kCx, kCy, kCz};
    constexpr std::array<Eigen::Index, 3> velocity_indices{kVcx, kVcy, kVcz};
    for (Eigen::Index row = 0; row < 3; ++row) {
      for (Eigen::Index column = 0; column < 3; ++column) {
        const double acceleration_covariance = q_acceleration(row, column);
        Q(position_indices[row], position_indices[column]) =
          q_position * acceleration_covariance;
        Q(position_indices[row], velocity_indices[column]) =
          q_cross * acceleration_covariance;
        Q(velocity_indices[row], position_indices[column]) =
          q_cross * acceleration_covariance;
        Q(velocity_indices[row], velocity_indices[column]) =
          q_velocity * acceleration_covariance;
      }
    }
    const double scaled_q_yaw = q_yaw_ * yaw_q_scale_;
    Q(kRotZ, kRotZ) = q_position * scaled_q_yaw;
    Q(kRotZ, kYawRate) = q_cross * scaled_q_yaw;
    Q(kYawRate, kRotZ) = q_cross * scaled_q_yaw;
    Q(kYawRate, kYawRate) = q_velocity * scaled_q_yaw;
    Q(kRotY, kRotY) = q_wpr_ * std::abs(dt);
    Q(kRotX, kRotX) = q_wpr_ * std::abs(dt);
    Q(kRadius, kRadius) = q_radius_;
    if (armor_num_ == 4) {
      // AWAKENING 扰动两组独立半径；转换到 [r1, r2-r1] 后协方差含负相关项。
      Q(kRadius, kRadiusDelta) = -q_radius_;
      Q(kRadiusDelta, kRadius) = -q_radius_;
      Q(kRadiusDelta, kRadiusDelta) = 2.0 * q_radius_;
      Q(kHeightDelta, kHeightDelta) = q_height_;
      if (eccentricity_enabled_) {
        Q(kOffsetX, kOffsetX) = q_radius_;
        Q(kOffsetY, kOffsetY) = q_radius_;
      }
      if (asymmetric_height_enabled_) {
        Q(kHeightDelta2, kHeightDelta2) = q_height_;
        Q(kHeightDelta3, kHeightDelta3) = q_height_;
      }
      if (asymmetric_radius_enabled_) {
        Q(kRadiusDelta2, kRadiusDelta2) = q_radius_;
        Q(kRadiusDelta3, kRadiusDelta3) = q_radius_;
      }
    }
  } else {
    const double v1 = translation_acceleration_variance_;
    const double v2 = angular_acceleration_variance_;
    for (const Eigen::Index position : {kCx, kCy, kCz}) {
      const Eigen::Index velocity = position + 1;
      Q(position, position) = q_position * v1;
      Q(position, velocity) = q_cross * v1;
      Q(velocity, position) = q_cross * v1;
      Q(velocity, velocity) = q_velocity * v1;
    }
    Q(kRotZ, kRotZ) = q_position * v2;
    Q(kRotZ, kYawRate) = q_cross * v2;
    Q(kYawRate, kRotZ) = q_cross * v2;
    Q(kYawRate, kYawRate) = q_velocity * v2;
    // roll/pitch 没有独立角速度状态；保留旧模式的小随机游走。
    Q(kRotY, kRotY) = 1e-6 * std::abs(dt);
    Q(kRotX, kRotX) = 1e-6 * std::abs(dt);
  }

  auto f = [dt](const Eigen::VectorXd & state) { return predict_state(state, dt); };

  // 前哨站转速特判
  if (this->convergened() && this->name == ArmorName::outpost && std::abs(this->ekf_.x[7]) > 2)
    this->ekf_.x[7] = this->ekf_.x[7] > 0 ? 2.51 : -2.51;

  const Eigen::MatrixXd F = analytical_transition_jacobian(ekf_.x, dt);
  ekf_.predict(F, Q, f);
}

ArmorMatchPrior Target::prepare_armor_match_prior(int id) const
{
  ArmorMatchPrior prior;
  if (id < 0 || id >= armor_num_) return prior;
  prior.id = id;
  prior.xyza = armor_xyza(id);
  prior.ypd = tools::xyz2ypd(prior.xyza.head<3>());
  prior.expected_measurement = h_measurement(ekf_.x, id);
  const Eigen::MatrixXd H = h_jacobian(ekf_.x, id);
  prior.innovation_prior_covariance = H * ekf_.P * H.transpose();
  prior.valid = prior.expected_measurement.allFinite() &&
    prior.innovation_prior_covariance.allFinite();
  return prior;
}

ArmorMatch Target::match_armor_with_prior(
  const Armor & armor, const ArmorMatchPrior & prior) const
{
  if (!prior.valid) return {};
  const auto R = measurement_noise(armor);
  Eigen::VectorXd z(kMeasurementSize);
  z.head<3>() = armor.ypd_in_world;
  z.tail<3>() = so3_log(rotation_from_ypr(armor.ypr_in_world));

  const double angle_error =
    std::abs(tools::limit_rad(armor.ypr_in_world[0] - prior.xyza[3])) +
    std::abs(tools::limit_rad(armor.ypd_in_world[0] - prior.ypd[0]));
  const Eigen::VectorXd innovation = observation_boxminus(prior.expected_measurement, z);
  const Eigen::Matrix<double, kMeasurementSize, kMeasurementSize> S =
    prior.innovation_prior_covariance + R;
  Eigen::LDLT<Eigen::Matrix<double, kMeasurementSize, kMeasurementSize>> ldlt(S);
  if (ldlt.info() != Eigen::Success) return {};

  const double squared_distance = innovation.dot(ldlt.solve(innovation));
  if (!std::isfinite(squared_distance) || squared_distance < 0.0) return {};
  return {prior.id, angle_error, std::sqrt(squared_distance), true};
}

std::vector<ArmorMatch> Target::match_armors(const Armor & armor) const
{
  std::vector<ArmorMatch> matches;
  matches.reserve(static_cast<std::size_t>(armor_num_));
  for (int i = 0; i < armor_num_; i++) {
    const auto prior = prepare_armor_match_prior(i);
    const auto match = match_armor_with_prior(armor, prior);
    if (match.valid) matches.push_back(match);
  }
  return matches;
}

ArmorMatch Target::match_armor(const Armor & armor) const
{
  const auto matches = match_armors(armor);
  if (matches.empty()) return {};
  return *std::min_element(
    matches.begin(), matches.end(),
    [](const ArmorMatch & a, const ArmorMatch & b) {
      if (a.mahalanobis_distance != b.mahalanobis_distance) {
        return a.mahalanobis_distance < b.mahalanobis_distance;
      }
      return std::abs(a.angle_error) < std::abs(b.angle_error);
    });
}

bool Target::update(const Armor & armor)
{
  return update(armor, match_armor(armor).id);
}

bool Target::update(
  const Armor & armor, int id, std::optional<double> max_posterior_distance_error,
  std::optional<double> max_abs_angular_velocity,
  const Armor * measurement_noise_reference, double distance_update_r_scale,
  TargetUpdateTrace * update_trace, double yaw_update_sigma_deg,
  std::optional<double> distance_variance_override_m2)
{
  if (update_trace != nullptr) *update_trace = TargetUpdateTrace{};
  if (
    max_posterior_distance_error &&
    (!std::isfinite(*max_posterior_distance_error) || *max_posterior_distance_error <= 0.0))
  {
    throw std::invalid_argument("Invalid posterior distance error limit");
  }
  if (
    max_abs_angular_velocity &&
    (!std::isfinite(*max_abs_angular_velocity) || *max_abs_angular_velocity <= 0.0))
  {
    throw std::invalid_argument("Invalid angular velocity limit");
  }
  if (!std::isfinite(distance_update_r_scale) || distance_update_r_scale < 1.0) {
    throw std::invalid_argument("Distance update R scale must be finite and at least 1");
  }
  if (!std::isfinite(yaw_update_sigma_deg) ||
      yaw_update_sigma_deg < 0.0 || yaw_update_sigma_deg > 180.0) {
    throw std::invalid_argument("Yaw update sigma must be finite and in [0, 180] degrees");
  }
  // 几何尺度模式只在离线实验使用；方差必须有限且非负，避免静默放宽到非法值。
  if (distance_variance_override_m2.has_value() &&
      (!std::isfinite(*distance_variance_override_m2) || *distance_variance_override_m2 < 0.0)) {
    throw std::invalid_argument("Distance variance override must be finite and non-negative");
  }
  if (id < 0 || id >= armor_num_) return false;

  // 状态机计数只在 EKF 更新成功后提交；失败帧不应伪装成一次装甲切换。
  if (!update_ypda(
        armor, id, max_posterior_distance_error, max_abs_angular_velocity,
        measurement_noise_reference, distance_update_r_scale, update_trace,
        yaw_update_sigma_deg, distance_variance_override_m2)) {
    return false;
  }

  if (id != 0) jumped = true;//如果id不为0，说明跳过了

  if (id != last_id) {
    is_switch_ = true;//如果id不等于上一次的id，说明切换了装甲板
  } else {
    is_switch_ = false;
  }

  if (is_switch_) switch_count_++;//如果切换了装甲板，切换计数器加1

  last_id = id;
  update_count_++;//更新计数器加1

  return true;
}

bool Target::update_uvl(
  const std::vector<std::pair<const Armor *, int>> & observations,
  const Solver & solver, int iteration_num,
  std::optional<double> max_abs_angular_velocity,
  TargetUpdateTrace * update_trace)
{
  if (update_trace != nullptr) {
    *update_trace = TargetUpdateTrace{};
    update_trace->center_before = {ekf_.x[kCx], ekf_.x[kCy], ekf_.x[kCz]};
    update_trace->center_after_attempt = update_trace->center_before;
    update_trace->center_after_commit = update_trace->center_before;
  }
  std::vector<UVLBarObservation> bar_observations;
  bar_observations.reserve(observations.size() * 2);
  for (const auto & [armor, id] : observations) {
    if (armor == nullptr || id < 0 || id >= armor_num_ || armor->points.size() != 4) {
      return false;
    }
    bar_observations.push_back({armor->points[0], armor->points[3], id, true});
    bar_observations.push_back({armor->points[1], armor->points[2], id, false});
  }
  return update_uvl_bars(
    bar_observations, solver, iteration_num, max_abs_angular_velocity, update_trace);
}

bool Target::update_uvl_bars(
  const std::vector<UVLBarObservation> & observations,
  const Solver & solver, int iteration_num,
  std::optional<double> max_abs_angular_velocity,
  TargetUpdateTrace * update_trace,
  double independent_factor_nis_gate,
  double gimbal_motion_extra_sigma_u_px,
  double gimbal_motion_extra_sigma_v_px)
{
  if (update_trace != nullptr) {
    *update_trace = TargetUpdateTrace{};
    update_trace->center_before = {
      ekf_.x[kCx], ekf_.x[kCy], ekf_.x[kCz]};
    update_trace->center_after_attempt = update_trace->center_before;
    update_trace->center_after_commit = update_trace->center_before;
  }
  if (observations.empty() || iteration_num < 1) {
    if (update_trace != nullptr) update_trace->reject_reason = "no_valid_observation";
    return false;
  }
  if (!std::isfinite(independent_factor_nis_gate) || independent_factor_nis_gate < 0.0) {
    throw std::invalid_argument("Invalid independent UVL factor NIS gate");
  }
  const double extra_sigma_u_px =
    (std::isfinite(gimbal_motion_extra_sigma_u_px) && gimbal_motion_extra_sigma_u_px > 0.0)
      ? gimbal_motion_extra_sigma_u_px : 0.0;
  const double extra_sigma_v_px =
    (std::isfinite(gimbal_motion_extra_sigma_v_px) && gimbal_motion_extra_sigma_v_px > 0.0)
      ? gimbal_motion_extra_sigma_v_px : 0.0;
  if (max_abs_angular_velocity &&
      (!std::isfinite(*max_abs_angular_velocity) || *max_abs_angular_velocity <= 0.0)) {
    throw std::invalid_argument("Invalid angular velocity limit");
  }

  const auto prior_ekf = ekf_;
  // 建轨前 10 帧（单板尚未转开、ox/oy 与中心平移共线不可观）或强平动机动瞬间冻结 (ox, oy) 更新，
  // 避免远距急刹/换向把平动加速度残差耦合进静态机械偏心量。
  constexpr int kEccentricityWarmupUpdates = 5;
  constexpr double kEccentricityFreezePlanarQScale = 1.5;
  constexpr double kEccentricityFreezeAccelMps2 = 3.5;
  const bool freeze_eccentricity =
    eccentricity_enabled_ && armor_num_ == 4 &&
    (update_count_ < kEccentricityWarmupUpdates ||
     planar_q_scale_ > kEccentricityFreezePlanarQScale ||
     planar_accel_ema_.norm() > kEccentricityFreezeAccelMps2);
  const bool outpost_converged = (name == ArmorName::outpost && this->convergened());
  const double outpost_center_yaw =
    outpost_converged ? std::atan2(prior_ekf.x[kCy], prior_ekf.x[kCx]) : 0.0;
  constexpr double kOutpostMaxObliqueRad = 45.0 * CV_PI / 180.0;
  constexpr double kOutpostFactorNisGate = 25.0;
  std::vector<tools::ErrorStateObservation> factors;
  factors.reserve(observations.size());
  std::vector<bool> included_factors;
  included_factors.reserve(observations.size());
  for (const auto & observation : observations) {
    const int id = observation.armor_id;
    const auto & top = observation.top;
    const auto & bottom = observation.bottom;
    const double pixel_length = cv::norm(top - bottom);
    if (id < 0 || id >= armor_num_ || !std::isfinite(pixel_length) || pixel_length <= 1e-3 ||
        !std::isfinite(top.x) || !std::isfinite(top.y) ||
        !std::isfinite(bottom.x) || !std::isfinite(bottom.y)) {
      if (update_trace != nullptr) update_trace->reject_reason = "invalid_observation";
      return false;
    }

    // 前哨站收敛后，大斜角侧板外侧灯条易被前哨站壳体半遮挡；跳过更新避免污染距离与 NIS。
    if (outpost_converged) {
      const auto predicted_xyza = armor_xyza(id);
      const double oblique_rad = std::abs(tools::limit_rad(predicted_xyza[3] - outpost_center_yaw));
      if (oblique_rad > kOutpostMaxObliqueRad) {
        if (update_trace != nullptr) {
          UVLFactorTrace skipped_trace;
          skipped_trace.armor_id = id;
          skipped_trace.is_left = observation.is_left;
          skipped_trace.independent = observation.independent;
          skipped_trace.rejected_by_nis_gate = true;
          skipped_trace.reject_reason = "outpost_oblique_occluded";
          update_trace->uvl_factors.push_back(skipped_trace);
        }
        included_factors.push_back(false);
        continue;
      }
    }

    tools::ErrorStateObservation factor;
    factor.z = points_to_uvl(top, bottom);
    factor.R = Eigen::Matrix4d::Zero();
    const double sigma_px = uvl_sigma_px_by_length_ratio_ * pixel_length;
    const double sigma_length = uvl_sigma_length_by_length_ratio_ * pixel_length;
    const double base_var_u = sigma_px * sigma_px / 2.0;
    const double base_var_v = sigma_px * sigma_px / 2.0 * uvl_vertical_r_scale_;
    // 云台切板猛加减速/高速甩动瞬间叠加弹性扭振与同步滞后方差，上限 150x（静态/匀速云台下增量为 0）。
    constexpr double kMaxMotionExtraVarMultiple = 150.0;
    const double motion_var_u = std::min(
      extra_sigma_u_px * extra_sigma_u_px, kMaxMotionExtraVarMultiple * base_var_u);
    const double motion_var_v = std::min(
      extra_sigma_v_px * extra_sigma_v_px, kMaxMotionExtraVarMultiple * base_var_v);
    factor.R.diagonal() <<
      uvl_sigma_angle_ * uvl_sigma_angle_ / 2.0,
      base_var_u + motion_var_u,
      base_var_v + motion_var_v,
      sigma_length * sigma_length / 2.0;

    const bool is_left = observation.is_left;
    const double local_yaw = id * 2.0 * CV_PI / armor_num_;
    const double cos_local_yaw = std::cos(local_yaw);
    const double sin_local_yaw = std::sin(local_yaw);
    const bool use_l_h = (armor_num_ == 4) && (id == 1 || id == 3);
    const Eigen::Index local_z_col = armor_local_z_col(armor_num_, name, id);
    const int cur_armor_num = armor_num_;
    const ArmorName cur_name = name;
    Eigen::Matrix3d local_z_rot;
    local_z_rot << cos_local_yaw, -sin_local_yaw, 0.0,
                   sin_local_yaw,  cos_local_yaw, 0.0,
                   0.0,            0.0,           1.0;
    const Eigen::Matrix3d local_rotation = local_z_rot * armor_mount_rotation(name);
    const auto current_armor_type = armor_type;

    const auto project_pose = [&solver, current_armor_type, is_left](
        const Eigen::Vector3d & xyz, const Eigen::Matrix3d & armor_rot) -> Eigen::Vector4d {
        const auto [top_px, bottom_px] = solver.reproject_armor_bar_pose(
          xyz, armor_rot, current_armor_type, is_left);
        return points_to_uvl(top_px, bottom_px);
      };

    const auto eval_predict = [project_pose, cur_armor_num, cur_name, id, local_rotation](
        const Eigen::VectorXd & state) -> Eigen::VectorXd {
        const Eigen::Matrix3d car_rot = so3_exp(rotation_vector(state));
        const Eigen::Vector3d local_pos =
          armor_local_position(state, cur_armor_num, cur_name, id);
        const Eigen::Vector3d xyz =
          Eigen::Vector3d(state[kCx], state[kCy], state[kCz]) + car_rot * local_pos;
        return Eigen::VectorXd(project_pose(xyz, car_rot * local_rotation));
      };

    const bool use_eccentricity_jac = eccentricity_enabled_ && !freeze_eccentricity;
    const bool use_asym_height_jac = asymmetric_height_enabled_;
    const bool use_asym_radius_jac = asymmetric_radius_enabled_;
    const auto eval_jacobian = [project_pose, cos_local_yaw, sin_local_yaw, use_l_h,
                                local_z_col, cur_armor_num, cur_name, id, local_rotation,
                                use_eccentricity_jac, use_asym_height_jac, use_asym_radius_jac](
        const Eigen::VectorXd & state) -> Eigen::MatrixXd {
        // 速度列（vx,vy,vz,wz）及未启用几何列对单帧静态投影偏导恒为零；
        // 仅对有效几何/姿态列求中心差分，并复用名义旋转矩阵避免重复 SO(3) exp/log。
        Eigen::MatrixXd jacobian = Eigen::MatrixXd::Zero(4, kStateSize);
        const Eigen::Matrix3d car_rot = so3_exp(rotation_vector(state));
        const Eigen::Vector3d center(state[kCx], state[kCy], state[kCz]);
        const Eigen::Vector3d local_pos =
          armor_local_position(state, cur_armor_num, cur_name, id);
        const Eigen::Vector3d nominal_xyz = center + car_rot * local_pos;
        const Eigen::Matrix3d nominal_armor_rot = car_rot * local_rotation;
        const Eigen::Vector4d nominal = project_pose(nominal_xyz, nominal_armor_rot);

        constexpr double epsilon = 1e-6;
        constexpr double inv_two_epsilon = 0.5 / epsilon;
        const auto assign_column = [&](
            Eigen::Index column, const Eigen::Vector4d & plus, const Eigen::Vector4d & minus) {
          Eigen::Vector4d diff_plus = plus - nominal;
          diff_plus[0] = tools::limit_rad(diff_plus[0]);
          Eigen::Vector4d diff_minus = minus - nominal;
          diff_minus[0] = tools::limit_rad(diff_minus[0]);
          jacobian.col(column) = (diff_plus - diff_minus) * inv_two_epsilon;
        };

        // 中心平移列：旋转不变。
        constexpr std::array<Eigen::Index, 3> center_cols{kCx, kCy, kCz};
        for (int axis = 0; axis < 3; ++axis) {
          Eigen::Vector3d xyz_plus = nominal_xyz;
          Eigen::Vector3d xyz_minus = nominal_xyz;
          xyz_plus[axis] += epsilon;
          xyz_minus[axis] -= epsilon;
          assign_column(
            center_cols[static_cast<std::size_t>(axis)],
            project_pose(xyz_plus, nominal_armor_rot),
            project_pose(xyz_minus, nominal_armor_rot));
        }

        // 半径与高度列：偶数板仅依赖 r，奇数板 r 与 l 偏导恒相等。
        const Eigen::Vector3d dr_world =
          car_rot * Eigen::Vector3d(-epsilon * cos_local_yaw, -epsilon * sin_local_yaw, 0.0);
        assign_column(
          kRadius,
          project_pose(nominal_xyz + dr_world, nominal_armor_rot),
          project_pose(nominal_xyz - dr_world, nominal_armor_rot));
        if (use_l_h) {
          jacobian.col(kRadiusDelta) = jacobian.col(kRadius);
        }
        if (use_asym_radius_jac && cur_armor_num == 4) {
          if (id == 2) jacobian.col(kRadiusDelta2) = jacobian.col(kRadius);
          if (id == 3) jacobian.col(kRadiusDelta3) = jacobian.col(kRadius);
        }
        if (use_eccentricity_jac && cur_armor_num == 4) {
          const Eigen::Vector3d dox_world = car_rot * Eigen::Vector3d(epsilon, 0.0, 0.0);
          assign_column(
            kOffsetX,
            project_pose(nominal_xyz + dox_world, nominal_armor_rot),
            project_pose(nominal_xyz - dox_world, nominal_armor_rot));
          const Eigen::Vector3d doy_world = car_rot * Eigen::Vector3d(0.0, epsilon, 0.0);
          assign_column(
            kOffsetY,
            project_pose(nominal_xyz + doy_world, nominal_armor_rot),
            project_pose(nominal_xyz - doy_world, nominal_armor_rot));
        }
        const bool need_z_col =
          (local_z_col >= 0 && (local_z_col != kHeightDelta2 || use_asym_height_jac));
        if (need_z_col) {
          const Eigen::Vector3d dh_world = car_rot * Eigen::Vector3d(0.0, 0.0, epsilon);
          assign_column(
            local_z_col,
            project_pose(nominal_xyz + dh_world, nominal_armor_rot),
            project_pose(nominal_xyz - dh_world, nominal_armor_rot));
          if (use_asym_height_jac && cur_armor_num == 4 && id == 3) {
            jacobian.col(kHeightDelta3) = jacobian.col(kHeightDelta);
          }
        }

        // SO(3) 右乘扰动列：直接构造 car_rot * exp(±eps * e_axis)。
        const double cos_eps = std::cos(epsilon);
        const double sin_eps = std::sin(epsilon);
        const auto assign_rotation_column = [&](
            Eigen::Index column, const Eigen::Matrix3d & dR_plus, const Eigen::Matrix3d & dR_minus) {
          const Eigen::Matrix3d R_plus = car_rot * dR_plus;
          const Eigen::Matrix3d R_minus = car_rot * dR_minus;
          assign_column(
            column,
            project_pose(center + R_plus * local_pos, R_plus * local_rotation),
            project_pose(center + R_minus * local_pos, R_minus * local_rotation));
        };
        Eigen::Matrix3d rx_p, rx_m, ry_p, ry_m, rz_p, rz_m;
        rx_p << 1.0, 0.0, 0.0,  0.0, cos_eps, -sin_eps,  0.0, sin_eps, cos_eps;
        rx_m << 1.0, 0.0, 0.0,  0.0, cos_eps,  sin_eps,  0.0, -sin_eps, cos_eps;
        ry_p << cos_eps, 0.0, sin_eps,  0.0, 1.0, 0.0,  -sin_eps, 0.0, cos_eps;
        ry_m << cos_eps, 0.0, -sin_eps,  0.0, 1.0, 0.0,  sin_eps, 0.0, cos_eps;
        rz_p << cos_eps, -sin_eps, 0.0,  sin_eps, cos_eps, 0.0,  0.0, 0.0, 1.0;
        rz_m << cos_eps,  sin_eps, 0.0,  -sin_eps, cos_eps, 0.0,  0.0, 0.0, 1.0;
        assign_rotation_column(kRotX, rx_p, rx_m);
        assign_rotation_column(kRotY, ry_p, ry_m);
        assign_rotation_column(kRotZ, rz_p, rz_m);
        return jacobian;
      };

    factor.residual = uvl_residual;
    UVLFactorTrace factor_trace;
    factor_trace.armor_id = id;
    factor_trace.is_left = observation.is_left;
    factor_trace.independent = observation.independent;
    // 从建轨首帧起即对超阈值纯竖直离群残差启用 Huber 降权，避免 Pitch 抖动/丢锁重捕前 5 帧
    // 把俯仰冲击泄成虚假速度、距离跳变或车体倾角飞跃；正常阈值内观测保持原始权重。
    const bool enable_vertical_robust_weight =
      awakening_process_noise_enabled_ && uvl_vertical_robust_threshold_sigma_ > 0.0;
    const bool needs_nis = update_trace != nullptr || outpost_converged ||
      enable_vertical_robust_weight ||
      (observation.independent && independent_factor_nis_gate > 0.0);
    bool has_cached_prior = false;
    Eigen::VectorXd cached_prior_predicted;
    Eigen::MatrixXd cached_prior_jacobian;
    double prior_v_innovation = 0.0;
    if (needs_nis) {
      try {
        // NIS 固定使用本帧更新前先验和原始 R，门控与日志因此采用同一统计量；
        // 同时缓存先验预测与雅可比，供 ESEKF 首轮迭代直接复用。
        cached_prior_predicted = eval_predict(prior_ekf.x);
        const Eigen::VectorXd innovation = factor.residual(cached_prior_predicted, factor.z);
        prior_v_innovation = innovation.size() >= 3 ? innovation[2] : 0.0;
        cached_prior_jacobian = eval_jacobian(prior_ekf.x);
        has_cached_prior = cached_prior_predicted.allFinite() && cached_prior_jacobian.allFinite();
        const Eigen::MatrixXd S =
          cached_prior_jacobian * prior_ekf.P * cached_prior_jacobian.transpose() + factor.R;
        if (has_cached_prior && innovation.allFinite() && S.allFinite()) {
          const Eigen::LDLT<Eigen::MatrixXd> ldlt(S);
          if (ldlt.info() == Eigen::Success && ldlt.isPositive()) {
            const double nis = innovation.dot(ldlt.solve(innovation));
            if (std::isfinite(nis) && nis >= 0.0) {
              for (Eigen::Index component = 0; component < 4; ++component) {
                factor_trace.innovation[static_cast<std::size_t>(component)] =
                  innovation[component];
              }
              factor_trace.nis = nis;
              factor_trace.valid = true;
            }
          }
        }
      } catch (const std::exception &) {
        // 投影或雅可比诊断失败时保留因子，不能因门控计算失败静默丢观测。
      }
    }
    if (enable_vertical_robust_weight && has_cached_prior && std::isfinite(prior_v_innovation)) {
      // 云台 Pitch 抖动会带来纯竖直 v 离群残差；按未放大的几何像素标准差判断离群程度，
      // 对 R(2,2) 做 Huber 平方膨胀，切断单轴俯仰冲击向水平位置、速度、偏航与车体倾角的耦合。
      const double sigma_v_base = std::max(1e-3, sigma_px * 0.7071067811865475);
      const double abs_v_sigma = std::abs(prior_v_innovation) / sigma_v_base;
      if (abs_v_sigma > uvl_vertical_robust_threshold_sigma_) {
        const double ratio = abs_v_sigma / uvl_vertical_robust_threshold_sigma_;
        factor.R(2, 2) *= std::min(ratio * ratio, 100.0);
      }
    }
    if (has_cached_prior) {
      factor.predict = [eval_predict, prior_x = prior_ekf.x,
                        cached = std::move(cached_prior_predicted)](
          const Eigen::VectorXd & state) -> Eigen::VectorXd {
        if (state == prior_x) return cached;
        return eval_predict(state);
      };
      factor.jacobian = [eval_jacobian, prior_x = prior_ekf.x,
                         cached = std::move(cached_prior_jacobian)](
          const Eigen::VectorXd & state) -> Eigen::MatrixXd {
        if (state == prior_x) return cached;
        return eval_jacobian(state);
      };
    } else {
      factor.predict = eval_predict;
      factor.jacobian = eval_jacobian;
    }
    const bool rejected_by_independent_nis = observation.independent &&
      independent_factor_nis_gate > 0.0 && factor_trace.valid &&
      factor_trace.nis > independent_factor_nis_gate;
    const bool rejected_by_outpost_nis = outpost_converged && factor_trace.valid &&
      factor_trace.nis > kOutpostFactorNisGate;
    const bool rejected_by_nis_gate = rejected_by_independent_nis || rejected_by_outpost_nis;
    if (rejected_by_nis_gate) {
      factor_trace.rejected_by_nis_gate = true;
      factor_trace.reject_reason = rejected_by_outpost_nis
        ? "outpost_factor_nis" : "independent_factor_nis";
    }
    if (update_trace != nullptr) update_trace->uvl_factors.push_back(factor_trace);
    included_factors.push_back(!rejected_by_nis_gate);
    if (!rejected_by_nis_gate) factors.push_back(std::move(factor));
  }

  if (update_trace != nullptr) update_trace->attempted = true;
  if (factors.empty()) {
    if (update_trace != nullptr) {
      update_trace->reject_reason = "all_factors_rejected_by_nis_gate";
    }
    return false;
  }
  if (freeze_eccentricity && ekf_.P.rows() >= kStateSize && ekf_.P.cols() >= kStateSize) {
    // 严格 SPD 块解耦：清除 {ox, oy} 与其余状态的互协方差并保留 2x2 对角块；
    // 配合 H[:, ox/oy] = 0，本帧保证 (ox, oy) 状态与方差精确不变且不破坏 P 的正定性。
    for (const Eigen::Index ecc_idx : {kOffsetX, kOffsetY}) {
      for (Eigen::Index other = 0; other < kStateSize; ++other) {
        if (other == kOffsetX || other == kOffsetY) continue;
        ekf_.P(ecc_idx, other) = 0.0;
        ekf_.P(other, ecc_idx) = 0.0;
      }
    }
  }
  try {
    ekf_.update_iterated_multi(factors, iteration_num);
  } catch (const std::exception &) {
    ekf_ = prior_ekf;
    if (update_trace != nullptr) update_trace->reject_reason = "filter_exception";
    return false;
  }
  apply_geometry_constraint();
  const bool angular_velocity_limit_exceeded = max_abs_angular_velocity &&
    (!std::isfinite(ekf_.x[kYawRate]) ||
     std::abs(ekf_.x[kYawRate]) > *max_abs_angular_velocity);
  const bool outpost_heights_ok =
    (name == ArmorName::outpost && armor_num_ == 3)
      ? (std::abs(ekf_.x[9]) < 0.35 && std::abs(ekf_.x[10]) < 0.35)
      : (ekf_.x[8] + ekf_.x[9] > 0.05 && ekf_.x[8] + ekf_.x[9] < 0.5 &&
         ekf_.x[8] + ekf_.x[kRadiusDelta2] > 0.05 && ekf_.x[8] + ekf_.x[kRadiusDelta2] < 0.5 &&
         ekf_.x[8] + ekf_.x[9] + ekf_.x[kRadiusDelta3] > 0.05 &&
         ekf_.x[8] + ekf_.x[9] + ekf_.x[kRadiusDelta3] < 0.5 &&
         std::abs(ekf_.x[kOffsetX]) < 0.25 && std::abs(ekf_.x[kOffsetY]) < 0.25 &&
         std::abs(ekf_.x[kHeightDelta]) < 0.35 &&
         std::abs(ekf_.x[kHeightDelta2]) < 0.35 &&
         std::abs(ekf_.x[kHeightDelta3]) < 0.35);
  const bool geometry_limit_exceeded =
    !(ekf_.x[8] > 0.05 && ekf_.x[8] < 0.5 && outpost_heights_ok);
  if (!ekf_.x.allFinite() || !ekf_.P.allFinite() ||
      angular_velocity_limit_exceeded || geometry_limit_exceeded) {
    // 拒绝联合 UVL 更新时同时恢复状态与协方差，不能让越界几何污染下一帧。
    ekf_ = prior_ekf;
    if (update_trace != nullptr) {
      update_trace->reject_reason = angular_velocity_limit_exceeded
        ? "angular_velocity_limit"
        : (geometry_limit_exceeded ? "geometry_limit" : "nonfinite_posterior");
    }
    return false;
  }

  // 持续机动自适应水平过程噪声（Fading-Memory Q）：
  // 静止或匀速小陀螺的像素残差呈零均值白噪声，仅偶发单帧跳变；而往返折返等高加速度机动会产生
  // 连续多帧同向的 (u, v, L, width) 残差偏置或持续高先验 NIS。其中左右灯条水平宽度残差
  // (res_u_right - res_u_left) 对远端径向深度变化灵敏度比单灯条长度高 ~2.5 倍，可提前捕捉远端折返。
  const bool has_full_armor_factor = std::any_of(
    observations.begin(), observations.end(),
    [](const UVLBarObservation & obs) { return !obs.independent; });
  if (awakening_process_noise_enabled_ && has_full_armor_factor && update_count_ >= 5) {
    double length_sum = 0.0;
    int full_bar_count = 0;
    // 记录同一块整板已纳入更新的左右灯条在 ekf_.last_innovation 中的索引，提取水平宽度残差。
    std::vector<std::tuple<int, bool, Eigen::Index>> included_full_bars;
    Eigen::Index factor_cursor = 0;
    for (std::size_t idx = 0; idx < observations.size() && idx < included_factors.size(); ++idx) {
      if (!included_factors[idx]) continue;
      const auto & obs = observations[idx];
      if (!obs.independent) {
        length_sum += cv::norm(obs.top - obs.bottom);
        ++full_bar_count;
        included_full_bars.emplace_back(obs.armor_id, obs.is_left, factor_cursor);
      }
      ++factor_cursor;
    }
    double width_res_sum = 0.0;
    int width_pair_count = 0;
    for (std::size_t a = 0; a < included_full_bars.size(); ++a) {
      const auto [id_a, is_left_a, idx_a] = included_full_bars[a];
      if (!is_left_a) continue;
      for (std::size_t b = 0; b < included_full_bars.size(); ++b) {
        const auto [id_b, is_left_b, idx_b] = included_full_bars[b];
        if (id_b == id_a && !is_left_b &&
            4 * idx_a + 1 < ekf_.last_innovation.size() &&
            4 * idx_b + 1 < ekf_.last_innovation.size()) {
          width_res_sum += ekf_.last_innovation[4 * idx_b + 1] -
            ekf_.last_innovation[4 * idx_a + 1];
          ++width_pair_count;
          break;
        }
      }
    }
    const double mean_length = full_bar_count > 0 ? length_sum / full_bar_count : 0.0;
    const double mean_width_res = width_pair_count > 0 ? width_res_sum / width_pair_count : 0.0;
    const auto nis_it = ekf_.data.find("nis_prior_joint");
    if (mean_length > 1e-3 && nis_it != ekf_.data.end() &&
        std::isfinite(nis_it->second) && nis_it->second >= 0.0) {
      const double dof = static_cast<double>(factors.size() * 4);
      const double approx =
        1.0 - 2.0 / (9.0 * dof) + 1.6448536269514722 * std::sqrt(2.0 / (9.0 * dof));
      const double chi2_95 = dof * approx * approx * approx;
      const double inv_sqrt2 = 0.7071067811865475;
      const double sigma_px =
        std::max(1e-3, uvl_sigma_px_by_length_ratio_ * mean_length * inv_sqrt2);
      const double sigma_len =
        std::max(1e-3, uvl_sigma_length_by_length_ratio_ * mean_length * inv_sqrt2);
      const double sigma_width =
        std::max(1e-3, uvl_sigma_px_by_length_ratio_ * mean_length);  // sqrt(2) * sigma_px
      const auto read_data = [this](const char * key) -> double {
        const auto it = ekf_.data.find(key);
        return (it != ekf_.data.end() && std::isfinite(it->second)) ? it->second : 0.0;
      };
      // 地面目标的平面平移与旋转机动体现在水平 u、灯条长度 L 与双灯条宽度；
      // 开启竖直隔离时，将竖直残差 v 从机动检测与联合 NIS 能量中剥离，防止纯 Pitch 抖动误触发 Q 爆炸。
      // 同时按云台运动附加标准差放宽水平 u 的标准化分母，防止切板甩头扭振误触发 40x 机动 Q 放大。
      const double sigma_u_maneuver = std::hypot(sigma_px, extra_sigma_u_px);
      const double standardized_v = uvl_maneuver_ignore_vertical_
        ? 0.0
        : std::clamp(read_data("residual_uvl_center_v") / std::hypot(sigma_px, extra_sigma_v_px), -3.0, 3.0);
      const Eigen::Vector4d standardized_residual(
        std::clamp(read_data("residual_uvl_center_u") / sigma_u_maneuver, -3.0, 3.0),
        standardized_v,
        std::clamp(read_data("residual_uvl_length") / sigma_len, -3.0, 3.0),
        std::clamp(mean_width_res / sigma_width, -3.0, 3.0));
      const double joint_nis_ratio = chi2_95 > 0.0 ? nis_it->second / chi2_95 : 0.0;
      double normalized_nis = std::clamp(joint_nis_ratio, 0.0, 5.0);
      if (uvl_maneuver_ignore_vertical_) {
        double non_vertical_energy = 0.0;
        for (std::size_t fi = 0; fi < factors.size() &&
             4 * static_cast<Eigen::Index>(fi) + 3 < ekf_.last_innovation.size(); ++fi) {
          const Eigen::Index base = 4 * static_cast<Eigen::Index>(fi);
          const auto & R_f = factors[fi].R;
          const double ra = ekf_.last_innovation[base + 0];
          const double ru = ekf_.last_innovation[base + 1];
          const double rl = ekf_.last_innovation[base + 3];
          if (R_f(0, 0) > 1e-12) non_vertical_energy += (ra * ra) / R_f(0, 0);
          if (R_f(1, 1) > 1e-12) non_vertical_energy += (ru * ru) / R_f(1, 1);
          if (R_f(3, 3) > 1e-12) non_vertical_energy += (rl * rl) / R_f(3, 3);
        }
        const double dof_3d = static_cast<double>(factors.size() * 3);
        const double approx_3d =
          1.0 - 2.0 / (9.0 * dof_3d) + 1.6448536269514722 * std::sqrt(2.0 / (9.0 * dof_3d));
        const double chi2_95_3d = dof_3d * approx_3d * approx_3d * approx_3d;
        const double non_vertical_nis_ratio =
          chi2_95_3d > 0.0 ? non_vertical_energy / chi2_95_3d : 0.0;
        normalized_nis =
          std::clamp(std::min(joint_nis_ratio, non_vertical_nis_ratio), 0.0, 5.0);
      }
      // 按时间常数 40 ms 计算 dt-aware 衰减系数，使 60/90 Hz 仿真与 150 Hz 真机具有一致的抗噪时间窗。
      constexpr double kManeuverEmaTauSeconds = 0.04;
      const double ema_alpha =
        1.0 - std::exp(-std::clamp(last_positive_predict_dt_s_, 0.001, 0.15) /
                       kManeuverEmaTauSeconds);
      uvl_innovation_bias_ema_ =
        (1.0 - ema_alpha) * uvl_innovation_bias_ema_ +
        ema_alpha * standardized_residual;
      uvl_normalized_nis_ema_ =
        (1.0 - ema_alpha) * uvl_normalized_nis_ema_ +
        ema_alpha * normalized_nis;

      constexpr double kManeuverGate = 1.00;
      constexpr double kMaxPlanarQScale = 40.0;
      constexpr double kMaxSpinningPlanarQScale = 3.0;
      constexpr double kMaxYawQScale = 20.0;
      const double severity = std::max(
        uvl_innovation_bias_ema_.norm(), uvl_normalized_nis_ema_);
      // 前哨站为固定匀速旋转体，不触发平面平移或角速度机动 Q 放大。
      if (this->name != ArmorName::outpost && severity > kManeuverGate) {
        const double excess = severity / kManeuverGate - 1.0;
        const double yaw_target_scale = std::clamp(
          1.0 + 20.0 * excess, 1.0, kMaxYawQScale);
        yaw_q_scale_ = std::max(yaw_q_scale_, yaw_target_scale);

        // 高速旋转目标（|ω| > 2.5 rad/s）在原地变速时，宽度/相位残差会抬高 severity；
        // 若盲目把 planar_q_scale_ 放到 40x，EKF 会把转速变化泄成 ±1~3 m/s 虚假平移速度引起跳变。
        // 仅当目标确实在平移或位置残差显著主导宽度残差时，才放开 40x 平移 Q 放大。
        const double abs_omega = std::abs(ekf_.x[kYawRate]);
        const double planar_speed = std::hypot(ekf_.x[kVcx], ekf_.x[kVcy]);
        const double pos_bias = uvl_innovation_bias_ema_.head<3>().norm();
        const double width_bias = std::abs(uvl_innovation_bias_ema_[3]);
        const bool translation_dominated =
          abs_omega <= 2.5 || planar_speed > 0.6 ||
          (pos_bias > 1.5 * width_bias && pos_bias > 1.2);
        const double planar_cap =
          translation_dominated ? kMaxPlanarQScale : kMaxSpinningPlanarQScale;
        const double target_scale = std::clamp(
          1.0 + (translation_dominated ? 40.0 : 3.0) * excess, 1.0, planar_cap);
        planar_q_scale_ = std::max(planar_q_scale_, target_scale);
      }
    }
  }

  if (update_trace != nullptr) {
    update_trace->attempted = true;
    update_trace->accepted = true;
    for (std::size_t index = 0; index < update_trace->uvl_factors.size() &&
         index < included_factors.size(); ++index) {
      update_trace->uvl_factors[index].contributed_to_accepted_update =
        included_factors[index];
    }
    const Eigen::Index residual_count =
      std::min<Eigen::Index>(6, ekf_.last_innovation.size());
    for (Eigen::Index index = 0; index < residual_count; ++index) {
      update_trace->innovation[static_cast<std::size_t>(index)] =
        ekf_.last_innovation[index];
    }
    update_trace->center_after_attempt = {ekf_.x[kCx], ekf_.x[kCy], ekf_.x[kCz]};
    update_trace->center_after_commit = update_trace->center_after_attempt;
    for (Eigen::Index row = 0; row < 3; ++row) {
      const Eigen::Index state_index =
        row == 0 ? kCx : (row == 1 ? kCy : kCz);
      for (Eigen::Index column = 0; column < residual_count; ++column) {
        if (state_index < ekf_.last_kalman_gain.rows() &&
            column < ekf_.last_kalman_gain.cols()) {
          update_trace->center_gain[static_cast<std::size_t>(row)]
            [static_cast<std::size_t>(column)] = ekf_.last_kalman_gain(state_index, column);
        }
      }
    }
  }

  if (update_count_ >= 10) {
    const double dt_acc = std::clamp(last_positive_predict_dt_s_, 0.005, 0.2);
    Eigen::Vector2d inst_accel(
      (ekf_.x[kVcx] - prior_ekf.x[kVcx]) / dt_acc,
      (ekf_.x[kVcy] - prior_ekf.x[kVcy]) / dt_acc);
    if (inst_accel.allFinite()) {
      constexpr double kMaxInstAccelMps2 = 20.0;
      const double inst_norm = inst_accel.norm();
      if (inst_norm > kMaxInstAccelMps2) {
        inst_accel *= (kMaxInstAccelMps2 / inst_norm);
      }
      constexpr double kPlanarAccelEmaTauSeconds = 0.20;
      const double alpha = 1.0 - std::exp(-dt_acc / kPlanarAccelEmaTauSeconds);
      planar_accel_ema_ = (1.0 - alpha) * planar_accel_ema_ + alpha * inst_accel;
    }
  }

  int representative_id = observations.back().armor_id;
  for (const auto & observation : observations) {
    if (observation.armor_id != 0) jumped = true;
  }
  is_switch_ = representative_id != last_id;
  if (is_switch_) ++switch_count_;
  last_id = representative_id;
  ++update_count_;
  return true;
}

void Target::set_geometry_constraint(
  double radius, double radius_delta, double radius_variance,
  double radius_delta_variance)
{
  if (radius <= 0.0 || radius_variance <= 0.0 || radius_delta_variance <= 0.0) {
    throw std::invalid_argument("Invalid target geometry constraint");
  }

  geometry_constraint_ =
    GeometryConstraint{radius, radius_delta, radius_variance, radius_delta_variance};
  apply_geometry_constraint();
}

void Target::set_radius_delta_constraint(double radius_delta, double variance)
{
  if (!std::isfinite(radius_delta) || !std::isfinite(variance) || variance <= 0.0) {
    throw std::invalid_argument("Invalid target radius delta constraint");
  }
  radius_delta_constraint_ = std::make_pair(radius_delta, variance);
  apply_geometry_constraint();
}

void Target::set_measurement_bearing_variance(double variance)
{
  if (!std::isfinite(variance) || variance <= 0.0) {
    throw std::invalid_argument("Invalid measurement bearing variance");
  }
  measurement_bearing_variance_ = variance;
}

void Target::set_translation_acceleration_variance(double variance)
{
  set_process_noise_variances(variance, angular_acceleration_variance_);
}

void Target::set_process_noise_variances(double translation_variance, double angular_variance)
{
  if (!std::isfinite(translation_variance) || translation_variance <= 0.0 ||
      !std::isfinite(angular_variance) || angular_variance <= 0.0) {
    throw std::invalid_argument("Invalid process noise variance");
  }
  translation_acceleration_variance_ = translation_variance;
  angular_acceleration_variance_ = angular_variance;
  awakening_process_noise_enabled_ = false;
}

void Target::set_awakening_process_noise(
  const Eigen::Vector3d & q_xyz_body, double q_yaw, double q_radius,
  double q_height, double q_wpr)
{
  if (!q_xyz_body.allFinite() || (q_xyz_body.array() <= 0.0).any() ||
      !std::isfinite(q_yaw) || q_yaw <= 0.0 ||
      !std::isfinite(q_radius) || q_radius <= 0.0 ||
      !std::isfinite(q_height) || q_height <= 0.0 ||
      !std::isfinite(q_wpr) || q_wpr <= 0.0) {
    throw std::invalid_argument("Invalid AWAKENING process noise configuration");
  }
  q_xyz_body_ = q_xyz_body;
  q_yaw_ = q_yaw;
  q_radius_ = q_radius;
  q_height_ = q_height;
  q_wpr_ = q_wpr;
  awakening_process_noise_enabled_ = true;
}

void Target::set_uvl_noise_model(
  double sigma_angle, double sigma_px_by_length_ratio,
  double sigma_length_by_length_ratio)
{
  if (!std::isfinite(sigma_angle) || sigma_angle <= 0.0 ||
      !std::isfinite(sigma_px_by_length_ratio) || sigma_px_by_length_ratio <= 0.0 ||
      !std::isfinite(sigma_length_by_length_ratio) || sigma_length_by_length_ratio <= 0.0) {
    throw std::invalid_argument("Invalid UVL measurement noise configuration");
  }
  uvl_sigma_angle_ = sigma_angle;
  uvl_sigma_px_by_length_ratio_ = sigma_px_by_length_ratio;
  uvl_sigma_length_by_length_ratio_ = sigma_length_by_length_ratio;
}

void Target::set_uvl_vertical_robustness(
  double vertical_r_scale, double huber_threshold_sigma,
  bool ignore_vertical_in_maneuver)
{
  if (!std::isfinite(vertical_r_scale) || vertical_r_scale < 1.0 || vertical_r_scale > 1e4 ||
      !std::isfinite(huber_threshold_sigma) || huber_threshold_sigma < 0.0) {
    throw std::invalid_argument("Invalid UVL vertical robustness configuration");
  }
  uvl_vertical_r_scale_ = vertical_r_scale;
  uvl_vertical_robust_threshold_sigma_ = huber_threshold_sigma;
  uvl_maneuver_ignore_vertical_ = ignore_vertical_in_maneuver;
}

void Target::set_measurement_noise_model(
  double elevation_variance, double distance_log_scale, double distance_offset,
  double armor_yaw_log_scale, double armor_yaw_offset)
{
  if (!std::isfinite(elevation_variance) || elevation_variance <= 0.0 ||
      !std::isfinite(distance_log_scale) || distance_log_scale < 0.0 ||
      !std::isfinite(distance_offset) || distance_offset <= 0.0 ||
      !std::isfinite(armor_yaw_log_scale) || armor_yaw_log_scale < 0.0 ||
      !std::isfinite(armor_yaw_offset) || armor_yaw_offset <= 0.0) {
    throw std::invalid_argument("Invalid measurement noise model");
  }
  measurement_elevation_variance_ = elevation_variance;
  measurement_distance_variance_log_scale_ = distance_log_scale;
  measurement_distance_variance_offset_ = distance_offset;
  measurement_armor_yaw_variance_log_scale_ = armor_yaw_log_scale;
  measurement_armor_yaw_variance_offset_ = armor_yaw_offset;
}

void Target::set_measurement_armor_tilt_variance(double variance)
{
  if (!std::isfinite(variance) || variance <= 0.0) {
    throw std::invalid_argument("Invalid armor tilt measurement variance");
  }
  measurement_armor_tilt_variance_ = variance;
}

void Target::apply_geometry_constraint()
{
  // RM 2027 S121 限制单装甲中心相对几何中心偏移 <= 50 mm；留 15 mm 裕量硬限幅，
  // 彻底杜绝建轨首圈或远距突发噪声把 (ox, oy) 甩到 10 cm+ 的虚假偏心。
  if (eccentricity_enabled_ && armor_num_ == 4 && ekf_.x.size() >= kStateSize) {
    constexpr double kMaxEccentricityM = 0.065;
    ekf_.x[kOffsetX] = std::clamp(ekf_.x[kOffsetX], -kMaxEccentricityM, kMaxEccentricityM);
    ekf_.x[kOffsetY] = std::clamp(ekf_.x[kOffsetY], -kMaxEccentricityM, kMaxEccentricityM);
  }
  if (!geometry_constraint_.has_value() && !radius_delta_constraint_.has_value()) return;

  auto constrain_state = [&](Eigen::Index index, double value, double variance) {
    ekf_.x[index] = value;
    // 已知机械尺寸不应继续与中心、速度和角速度共同漂移，因此同时清除互协方差。
    ekf_.P.row(index).setZero();
    ekf_.P.col(index).setZero();
    ekf_.P(index, index) = variance;
  };

  if (geometry_constraint_) {
    const auto & constraint = geometry_constraint_.value();
    constrain_state(8, constraint.radius, constraint.radius_variance);
    constrain_state(9, constraint.radius_delta, constraint.radius_delta_variance);
  }
  if (radius_delta_constraint_) {
    constrain_state(9, radius_delta_constraint_->first, radius_delta_constraint_->second);
  }
}

bool Target::update_ypda(
  const Armor & armor, int id, std::optional<double> max_posterior_distance_error,
  std::optional<double> max_abs_angular_velocity,
  const Armor * measurement_noise_reference, double distance_update_r_scale,
  TargetUpdateTrace * update_trace, double yaw_update_sigma_deg,
  std::optional<double> distance_variance_override_m2)
{
  const auto center_from_state = [](const Eigen::VectorXd & state) {
    return std::array<double, 3>{state[0], state[2], state[4]};
  };
  if (update_trace != nullptr) {
    *update_trace = TargetUpdateTrace{};
    update_trace->center_before = center_from_state(ekf_.x);
    update_trace->center_after_attempt = update_trace->center_before;
    update_trace->center_after_commit = update_trace->center_before;
  }
  const double prior_error =
    (armor.xyz_in_world - h_armor_xyz(ekf_.x, id)).norm();
  if (!std::isfinite(prior_error)) return false;

  // EKF 的 x/P、NIS 历史和内部计数一起保存，避免后验失败时只恢复位置。
  const auto prior_ekf = ekf_;
  //观测jacobi
  Eigen::MatrixXd H = h_jacobian(ekf_.x, id);
    // 关联和 NIS 使用基准噪声；离线降权只改变更新 R，避免同时放宽检验标尺。
  // 影子试验替换观测值时可沿用原始观测完整 R，保持方位、俯仰和 yaw 权重不变。
  const Eigen::MatrixXd R_base = measurement_noise_reference != nullptr
    ? measurement_noise(*measurement_noise_reference) : measurement_noise(armor);
  Eigen::MatrixXd R_update = R_base;
  R_update(2, 2) *= distance_update_r_scale;
  // 几何尺度模式：距离方差由本次观测的 s_d 与 σ_px 直接合成，覆盖倍率结果。
  if (distance_variance_override_m2.has_value()) {
    R_update(2, 2) = *distance_variance_override_m2;
  }
  if (yaw_update_sigma_deg > 0.0) {
    const double sigma_rad = yaw_update_sigma_deg * CV_PI / 180.0;
    R_update(5, 5) = sigma_rad * sigma_rad;
  }
  // R_base 仍用于关联、NIS 标尺和后验距离容限；实验只改更新权重。
    if (update_trace != nullptr) {
        update_trace->distance_r_base_m2 = R_base(2, 2);
        update_trace->distance_r_used_m2 = R_update(2, 2);
    }

  auto h = [this, id](const Eigen::VectorXd & x) { return h_measurement(x, id); };

  const Eigen::VectorXd & ypd = armor.ypd_in_world;
  const Eigen::VectorXd & ypr = armor.ypr_in_world;
  Eigen::VectorXd z(kMeasurementSize);
  z.head<3>() = ypd;
  z.tail<3>() = so3_log(rotation_from_ypr(ypr));

  ekf_.update(z, H, R_update, h, observation_boxminus, &R_base);
  if (ekf_.last_innovation.size() == kMeasurementSize) {
    ekf_.data["residual_armor_roll"] = ekf_.last_innovation[3];
    ekf_.data["residual_armor_pitch"] = ekf_.last_innovation[4];
    ekf_.data["residual_armor_yaw"] = ekf_.last_innovation[5];
    // 保留旧日志键的“装甲板角度残差”含义；index 3 现在是 SO(3) roll。
    ekf_.data["residual_angle"] = ekf_.last_innovation[5];
  }
  if (update_trace != nullptr) {
    update_trace->attempted = true;
    if (ekf_.last_innovation.size() == kMeasurementSize &&
        ekf_.last_kalman_gain.rows() > 4 &&
        ekf_.last_kalman_gain.cols() == kMeasurementSize) {
      for (Eigen::Index column = 0; column < kMeasurementSize; ++column) {
        update_trace->innovation[static_cast<std::size_t>(column)] =
          ekf_.last_innovation[column];
      }
      const auto record_yaw_scale = [&](const Eigen::MatrixXd & covariance,
                                        bool & valid, double & variance,
                                        double & normalized) {
        if (covariance.rows() <= 5 || covariance.cols() <= 5) return;
        const double value = covariance(5, 5);
        if (!std::isfinite(value) || value <= 0.0) return;
        valid = true;
        variance = value;
        normalized = ekf_.last_innovation[5] / std::sqrt(value);
      };
      record_yaw_scale(ekf_.last_innovation_covariance,
                       update_trace->yaw_update_scale_valid,
                       update_trace->yaw_update_variance_rad2,
                       update_trace->yaw_update_standardized_innovation);
      record_yaw_scale(ekf_.last_nis_innovation_covariance,
                       update_trace->yaw_base_scale_valid,
                       update_trace->yaw_base_variance_rad2,
                       update_trace->yaw_base_standardized_innovation);
      constexpr std::array<Eigen::Index, 3> center_rows{0, 2, 4};
      for (std::size_t row = 0; row < center_rows.size(); ++row) {
        for (Eigen::Index column = 0; column < kMeasurementSize; ++column) {
          update_trace->center_gain[row][static_cast<std::size_t>(column)] =
            ekf_.last_kalman_gain(center_rows[row], column);
        }
      }
    }
  }
  // 观测更新可能再次把不可观测半径拉向发散下限，更新后恢复已知机械尺寸。
  apply_geometry_constraint();
  if (update_trace != nullptr) {
    update_trace->center_after_attempt = center_from_state(ekf_.x);
  }
  const double posterior_error =
    (armor.xyz_in_world - h_armor_xyz(ekf_.x, id)).norm();
  // 关联前后的距离必须服从同一门限；仅靠三维残差增长检查会放过
  // 后验距离已经越界的更新。此检查不约束纯切向中心移动。
  bool posterior_distance_limit_exceeded = false;
  if (max_posterior_distance_error) {
    const double posterior_distance_error = std::abs(
      armor.ypd_in_world[2] - tools::xyz2ypd(h_armor_xyz(ekf_.x, id))[2]);
    posterior_distance_limit_exceeded =
      !std::isfinite(posterior_distance_error) ||
      posterior_distance_error > *max_posterior_distance_error;
  }
  // 仿真车辆的物理转速有已知上限；拒绝超限后验，避免错误 ID 将角速度状态推高。
  const bool angular_velocity_limit_exceeded = max_abs_angular_velocity &&
    (!std::isfinite(ekf_.x[7]) || std::abs(ekf_.x[7]) > *max_abs_angular_velocity);
  // 仿真中机械尺寸已知时，一次更新若让三维残差恶化超过整个装甲旋转直径，
  // 就不能再用相邻装甲切换解释；其他目标保持原距离观测噪声判据。
  const double allowed_growth = geometry_constraint_
                                  ? 2.0 * std::max(
                                      std::abs(geometry_constraint_->radius),
                                      std::abs(
                                        geometry_constraint_->radius +
                                        geometry_constraint_->radius_delta))
                                  : std::sqrt(R_base(2, 2));
  if (
    !ekf_.x.allFinite() || !ekf_.P.allFinite() || !std::isfinite(posterior_error) ||
    posterior_distance_limit_exceeded || angular_velocity_limit_exceeded ||
    posterior_error > prior_error + allowed_growth)
  {
    ekf_ = prior_ekf;
    if (update_trace != nullptr) {
      update_trace->accepted = false;
      update_trace->center_after_commit = center_from_state(ekf_.x);
    }
    return false;
  }
  if (update_trace != nullptr) {
    update_trace->accepted = true;
    update_trace->center_after_commit = center_from_state(ekf_.x);
  }
  return true;
}

Eigen::Matrix<double, Target::kMeasurementSize, Target::kMeasurementSize>
Target::measurement_noise(const Armor & armor) const
{
  const auto center_yaw = std::atan2(armor.xyz_in_world[1], armor.xyz_in_world[0]);
  const auto delta_angle = tools::limit_rad(armor.ypr_in_world[0] - center_yaw);
  Eigen::Matrix<double, kMeasurementSize, kMeasurementSize> R =
    Eigen::Matrix<double, kMeasurementSize, kMeasurementSize>::Zero();
  R.diagonal() << measurement_bearing_variance_, measurement_elevation_variance_,
    measurement_distance_variance_log_scale_ * std::log(std::abs(delta_angle) + 1) +
      measurement_distance_variance_offset_,
    measurement_armor_tilt_variance_, measurement_armor_tilt_variance_,
    measurement_armor_yaw_variance_log_scale_ *
      std::log(std::abs(armor.ypd_in_world[2]) + 1) +
      measurement_armor_yaw_variance_offset_;
  return R;
}

Eigen::VectorXd Target::ekf_x() const { return ekf_.x; }

Target Target::with_prediction_planar_velocity(double vx, double vy) const
{
    if (!std::isfinite(vx) || !std::isfinite(vy)) {
        throw std::invalid_argument("Non-finite aim prediction velocity");
    }
    Target copy = *this;
    copy.ekf_.x[kVcx] = vx;
    copy.ekf_.x[kVcy] = vy;
    return copy;
}

Target Target::with_prediction_motion(double vx, double vy, double omega) const
{
    if (!std::isfinite(vx) || !std::isfinite(vy) || !std::isfinite(omega)) {
        throw std::invalid_argument("Non-finite aim prediction motion");
    }
    Target copy = *this;
    copy.ekf_.x[kVcx] = vx;
    copy.ekf_.x[kVcy] = vy;
    copy.ekf_.x[kYawRate] = omega;
    return copy;
}

Eigen::Vector3d Target::center_ypr() const
{
  return tools::eulers(so3_exp(rotation_vector(ekf_.x)), 2, 1, 0);
}

const tools::ExtendedKalmanFilter & Target::ekf() const { return ekf_; }

Eigen::Matrix3d Target::armor_rotation_matrix(int id) const
{
    if (id < 0 || id >= armor_num_) throw std::out_of_range("Invalid armor id");
    return h_armor_rotation_matrix(ekf_.x, id);
}

Eigen::Vector4d Target::armor_xyza(int id) const
{
  if (id < 0 || id >= armor_num_) throw std::out_of_range("Invalid armor id");
  const Eigen::Matrix3d car_rotation = so3_exp(rotation_vector(ekf_.x));
  const double local_yaw = id * 2.0 * CV_PI / armor_num_;
  const double cos_yaw = std::cos(local_yaw);
  const double sin_yaw = std::sin(local_yaw);
  const Eigen::Vector3d xyz =
    Eigen::Vector3d(ekf_.x[0], ekf_.x[2], ekf_.x[4]) +
    car_rotation * armor_local_position(ekf_.x, armor_num_, name, id);
  Eigen::Matrix3d local_z_rot;
  local_z_rot << cos_yaw, -sin_yaw, 0.0,
                 sin_yaw,  cos_yaw, 0.0,
                 0.0,      0.0,     1.0;
  const Eigen::Matrix3d armor_rotation = car_rotation * (local_z_rot * armor_mount_rotation(name));
  const double yaw = tools::eulers(armor_rotation, 2, 1, 0)[0];
  return {xyz[0], xyz[1], xyz[2], yaw};
}

std::vector<Eigen::Vector4d> Target::armor_xyza_list() const
{
  std::vector<Eigen::Vector4d> _armor_xyza_list;
  _armor_xyza_list.reserve(static_cast<std::size_t>(armor_num_));
  const Eigen::Matrix3d car_rotation = so3_exp(rotation_vector(ekf_.x));
  const Eigen::Vector3d center(ekf_.x[0], ekf_.x[2], ekf_.x[4]);
  const Eigen::Matrix3d mount_rotation = armor_mount_rotation(name);
  const double step_yaw = 2.0 * CV_PI / armor_num_;

  for (int i = 0; i < armor_num_; i++) {
    const double local_yaw = i * step_yaw;
    const double cos_yaw = std::cos(local_yaw);
    const double sin_yaw = std::sin(local_yaw);
    const Eigen::Vector3d xyz =
      center + car_rotation * armor_local_position(ekf_.x, armor_num_, name, i);
    Eigen::Matrix3d local_z_rot;
    local_z_rot << cos_yaw, -sin_yaw, 0.0,
                   sin_yaw,  cos_yaw, 0.0,
                   0.0,      0.0,     1.0;
    const Eigen::Matrix3d armor_rotation = car_rotation * (local_z_rot * mount_rotation);
    const double yaw = tools::eulers(armor_rotation, 2, 1, 0)[0];
    _armor_xyza_list.push_back({xyz[0], xyz[1], xyz[2], yaw});
  }
  return _armor_xyza_list;//返回装甲板中心坐标
}//一辆车的所有装甲板中心坐标

bool Target::diverged() const
{
  auto r_ok = ekf_.x[8] > 0.05 && ekf_.x[8] < 0.5;//判断r是否在合理范围内
  auto l_ok = (name == ArmorName::outpost && armor_num_ == 3)
    ? (std::abs(ekf_.x[9]) < 0.35 && std::abs(ekf_.x[10]) < 0.35)
    : (ekf_.x[8] + ekf_.x[9] > 0.05 && ekf_.x[8] + ekf_.x[9] < 0.5 &&
       ekf_.x[8] + ekf_.x[kRadiusDelta2] > 0.05 && ekf_.x[8] + ekf_.x[kRadiusDelta2] < 0.5 &&
       ekf_.x[8] + ekf_.x[9] + ekf_.x[kRadiusDelta3] > 0.05 &&
       ekf_.x[8] + ekf_.x[9] + ekf_.x[kRadiusDelta3] < 0.5 &&
       std::abs(ekf_.x[kOffsetX]) < 0.25 && std::abs(ekf_.x[kOffsetY]) < 0.25 &&
       std::abs(ekf_.x[kHeightDelta]) < 0.35 &&
       std::abs(ekf_.x[kHeightDelta2]) < 0.35 &&
       std::abs(ekf_.x[kHeightDelta3]) < 0.35);

  if (r_ok && l_ok) return false;

  tools::logger()->debug("[Target] r={:.3f}, l={:.3f}", ekf_.x[8], ekf_.x[9]);
  return true;
}//判断是否发散

bool Target::convergened()
{
  if (this->name != ArmorName::outpost && update_count_ > 3 && !this->diverged()) {
    is_converged_ = true;
  }

  //前哨站特殊判断
  if (this->name == ArmorName::outpost && update_count_ > 10 && !this->diverged()) {
    is_converged_ = true;
  }

  return is_converged_;
}//收敛条件：普通装甲板连续更新3次且不发散，前哨站连续更新10次且不发散

// 计算出装甲板中心的坐标（考虑长短轴、偏心与四板独立高度）
Eigen::Vector3d Target::h_armor_xyz(const Eigen::VectorXd & x, int id) const
{
  const Eigen::Vector3d local_position = armor_local_position(x, armor_num_, name, id);
  return Eigen::Vector3d(x[0], x[2], x[4]) + so3_exp(rotation_vector(x)) * local_position;
}

Eigen::Vector3d Target::h_armor_rotation_vector(const Eigen::VectorXd & x, int id) const
{
  return so3_log(h_armor_rotation_matrix(x, id));
}

Eigen::Matrix3d Target::h_armor_rotation_matrix(const Eigen::VectorXd & x, int id) const
{
  const double local_yaw = id * 2.0 * CV_PI / armor_num_;
  const Eigen::Matrix3d local_rotation =
    Eigen::AngleAxisd(local_yaw, Eigen::Vector3d::UnitZ()).toRotationMatrix() *
    armor_mount_rotation(name);
  return so3_exp(rotation_vector(x)) * local_rotation;
}

Eigen::VectorXd Target::h_measurement(const Eigen::VectorXd & x, int id) const
{
  Eigen::VectorXd measurement(kMeasurementSize);
  measurement.head<3>() = tools::xyz2ypd(h_armor_xyz(x, id));
  measurement.tail<3>() = h_armor_rotation_vector(x, id);
  return measurement;
}

Eigen::MatrixXd Target::h_jacobian(const Eigen::VectorXd & x, int id) const
{
  // 速度列恒为零；姿态残差对旋转列的右切雅可比解析等于 local_rotation^T，
  // 仅对有效列的球坐标 ypd 求中心差分，消除循环内的 SO(3) exp/log 往返。
  Eigen::MatrixXd jacobian = Eigen::MatrixXd::Zero(kMeasurementSize, kStateSize);
  const Eigen::Matrix3d car_rot = so3_exp(rotation_vector(x));
  const Eigen::Vector3d center(x[kCx], x[kCy], x[kCz]);
  const double local_yaw = id * 2.0 * CV_PI / armor_num_;
  const double cos_yaw = std::cos(local_yaw);
  const double sin_yaw = std::sin(local_yaw);
  const bool use_l_h = (armor_num_ == 4) && (id == 1 || id == 3);
  const Eigen::Vector3d local_pos = armor_local_position(x, armor_num_, name, id);
  const Eigen::Vector3d nominal_xyz = center + car_rot * local_pos;
  const Eigen::Vector3d nominal_ypd = tools::xyz2ypd(nominal_xyz);
  Eigen::Matrix3d local_z_rot;
  local_z_rot << cos_yaw, -sin_yaw, 0.0,
                 sin_yaw,  cos_yaw, 0.0,
                 0.0,      0.0,     1.0;
  const Eigen::Matrix3d local_rotation = local_z_rot * armor_mount_rotation(name);

  constexpr double epsilon = 1e-6;
  constexpr double inv_two_epsilon = 0.5 / epsilon;
  const auto ypd_diff = [&](const Eigen::Vector3d & xyz_plus, const Eigen::Vector3d & xyz_minus) {
    Eigen::Vector3d dp = tools::xyz2ypd(xyz_plus) - nominal_ypd;
    dp[0] = tools::limit_rad(dp[0]);
    dp[1] = tools::limit_rad(dp[1]);
    Eigen::Vector3d dm = tools::xyz2ypd(xyz_minus) - nominal_ypd;
    dm[0] = tools::limit_rad(dm[0]);
    dm[1] = tools::limit_rad(dm[1]);
    return Eigen::Vector3d((dp - dm) * inv_two_epsilon);
  };

  constexpr std::array<Eigen::Index, 3> center_cols{kCx, kCy, kCz};
  for (int axis = 0; axis < 3; ++axis) {
    Eigen::Vector3d xyz_plus = nominal_xyz;
    Eigen::Vector3d xyz_minus = nominal_xyz;
    xyz_plus[axis] += epsilon;
    xyz_minus[axis] -= epsilon;
    jacobian.block<3, 1>(0, center_cols[static_cast<std::size_t>(axis)]) =
      ypd_diff(xyz_plus, xyz_minus);
  }

  const Eigen::Vector3d dr_world =
    car_rot * Eigen::Vector3d(-epsilon * cos_yaw, -epsilon * sin_yaw, 0.0);
  jacobian.block<3, 1>(0, kRadius) = ypd_diff(nominal_xyz + dr_world, nominal_xyz - dr_world);
  if (use_l_h) {
    jacobian.block<3, 1>(0, kRadiusDelta) = jacobian.block<3, 1>(0, kRadius);
  }
  if (asymmetric_radius_enabled_ && armor_num_ == 4) {
    if (id == 2) jacobian.block<3, 1>(0, kRadiusDelta2) = jacobian.block<3, 1>(0, kRadius);
    if (id == 3) jacobian.block<3, 1>(0, kRadiusDelta3) = jacobian.block<3, 1>(0, kRadius);
  }
  if (eccentricity_enabled_ && armor_num_ == 4) {
    const Eigen::Vector3d dox_world = car_rot * Eigen::Vector3d(epsilon, 0.0, 0.0);
    jacobian.block<3, 1>(0, kOffsetX) = ypd_diff(nominal_xyz + dox_world, nominal_xyz - dox_world);
    const Eigen::Vector3d doy_world = car_rot * Eigen::Vector3d(0.0, epsilon, 0.0);
    jacobian.block<3, 1>(0, kOffsetY) = ypd_diff(nominal_xyz + doy_world, nominal_xyz - doy_world);
  }
  const Eigen::Index local_z_col = armor_local_z_col(armor_num_, name, id);
  const bool need_z_col =
    (local_z_col >= 0 && (local_z_col != kHeightDelta2 || asymmetric_height_enabled_));
  if (need_z_col) {
    const Eigen::Vector3d dh_world = car_rot * Eigen::Vector3d(0.0, 0.0, epsilon);
    jacobian.block<3, 1>(0, local_z_col) = ypd_diff(nominal_xyz + dh_world, nominal_xyz - dh_world);
    if (asymmetric_height_enabled_ && armor_num_ == 4 && id == 3) {
      jacobian.block<3, 1>(0, kHeightDelta3) = jacobian.block<3, 1>(0, kHeightDelta);
    }
  }

  const double cos_eps = std::cos(epsilon);
  const double sin_eps = std::sin(epsilon);
  Eigen::Matrix3d rx_p, rx_m, ry_p, ry_m, rz_p, rz_m;
  rx_p << 1.0, 0.0, 0.0,  0.0, cos_eps, -sin_eps,  0.0, sin_eps, cos_eps;
  rx_m << 1.0, 0.0, 0.0,  0.0, cos_eps,  sin_eps,  0.0, -sin_eps, cos_eps;
  ry_p << cos_eps, 0.0, sin_eps,  0.0, 1.0, 0.0,  -sin_eps, 0.0, cos_eps;
  ry_m << cos_eps, 0.0, -sin_eps,  0.0, 1.0, 0.0,  sin_eps, 0.0, cos_eps;
  rz_p << cos_eps, -sin_eps, 0.0,  sin_eps, cos_eps, 0.0,  0.0, 0.0, 1.0;
  rz_m << cos_eps,  sin_eps, 0.0,  -sin_eps, cos_eps, 0.0,  0.0, 0.0, 1.0;
  jacobian.block<3, 1>(0, kRotX) =
    ypd_diff(center + (car_rot * rx_p) * local_pos, center + (car_rot * rx_m) * local_pos);
  jacobian.block<3, 1>(0, kRotY) =
    ypd_diff(center + (car_rot * ry_p) * local_pos, center + (car_rot * ry_m) * local_pos);
  jacobian.block<3, 1>(0, kRotZ) =
    ypd_diff(center + (car_rot * rz_p) * local_pos, center + (car_rot * rz_m) * local_pos);

  // R_armor(x ⊞ δφ) = R_car * exp(δφ) * R_local = R_armor * exp(R_local^T * δφ)。
  const Eigen::Matrix3d local_rotation_T = local_rotation.transpose();
  jacobian.block<3, 1>(3, kRotX) = local_rotation_T.col(0);
  jacobian.block<3, 1>(3, kRotY) = local_rotation_T.col(1);
  jacobian.block<3, 1>(3, kRotZ) = local_rotation_T.col(2);
  return jacobian;
}

bool Target::checkinit() { return isinit; }

}  // namespace auto_aim
