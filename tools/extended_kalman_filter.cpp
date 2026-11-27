#include "extended_kalman_filter.hpp"

#include <array>
#include <cmath>
#include <limits>
#include <numeric>
#include <stdexcept>
#include <string>

namespace
{
double chi_square_95_threshold(Eigen::Index degrees_of_freedom)
{
  // 常用自由度采用精确表值；更高维度使用 Wilson-Hilferty 近似。
  // NIS 的自由度等于观测维数，不能把四维自瞄观测的阈值硬编码给所有 EKF。
  constexpr std::array<double, 11> thresholds{
    0.0, 3.841, 5.991, 7.815, 9.488, 11.070,
    12.592, 14.067, 15.507, 16.919, 18.307};
  if (degrees_of_freedom <= 0) {
    throw std::invalid_argument("NIS requires a positive measurement dimension");
  }
  if (degrees_of_freedom < static_cast<Eigen::Index>(thresholds.size())) {
    return thresholds[degrees_of_freedom];
  }

  constexpr double normal_95_quantile = 1.6448536269514722;
  const double dof = static_cast<double>(degrees_of_freedom);
  const double approximation =
    1.0 - 2.0 / (9.0 * dof) + normal_95_quantile * std::sqrt(2.0 / (9.0 * dof));
  return dof * std::pow(approximation, 3);
}
}  // namespace

namespace tools
{
ExtendedKalmanFilter::ExtendedKalmanFilter(
  const Eigen::VectorXd & x0, const Eigen::MatrixXd & P0,
  std::function<Eigen::VectorXd(const Eigen::VectorXd &, const Eigen::VectorXd &)> x_add)
: x(x0), P(P0), I(Eigen::MatrixXd::Identity(x0.rows(), x0.rows())), x_add(x_add)
{
  data["residual_yaw"] = 0.0;
  data["residual_pitch"] = 0.0;
  data["residual_distance"] = 0.0;
  data["residual_angle"] = 0.0;
  data["residual_armor_roll"] = 0.0;
  data["residual_armor_pitch"] = 0.0;
  data["residual_armor_yaw"] = 0.0;
  data["residual_uvl_angle"] = 0.0;
  data["residual_uvl_center_u"] = 0.0;
  data["residual_uvl_center_v"] = 0.0;
  data["residual_uvl_length"] = 0.0;
  data["residual_observation_0"] = 0.0;
  data["residual_observation_1"] = 0.0;
  data["residual_observation_2"] = 0.0;
  data["residual_observation_3"] = 0.0;
  data["nis"] = 0.0;
  data["nis_prior_joint"] = 0.0;
  data["nis_prior_joint_fail"] = 0.0;
  data["nees"] = 0.0;
  data["nis_fail"] = 0.0;
  data["nees_fail"] = 0.0;
  data["recent_nis_failures"] = 0.0;
}

Eigen::VectorXd ExtendedKalmanFilter::predict(const Eigen::MatrixXd & F, const Eigen::MatrixXd & Q)
{
  return predict(F, Q, [&](const Eigen::VectorXd & x) { return F * x; });
}

Eigen::VectorXd ExtendedKalmanFilter::predict(
  const Eigen::MatrixXd & F, const Eigen::MatrixXd & Q,
  std::function<Eigen::VectorXd(const Eigen::VectorXd &)> f)
{
  P = F * P * F.transpose() + Q;
  x = f(x);
  return x;
}// 预测步骤：更新协方差矩阵P和状态向量x

Eigen::VectorXd ExtendedKalmanFilter::update(
  const Eigen::VectorXd & z, const Eigen::MatrixXd & H, const Eigen::MatrixXd & R,
  std::function<Eigen::VectorXd(const Eigen::VectorXd &, const Eigen::VectorXd &)> z_subtract,
  const Eigen::MatrixXd * nis_measurement_noise)
{
  return update(
    z, H, R, [&](const Eigen::VectorXd & x) { return H * x; }, z_subtract,
    nis_measurement_noise);
}

Eigen::VectorXd ExtendedKalmanFilter::update(
  const Eigen::VectorXd & z, const Eigen::MatrixXd & H, const Eigen::MatrixXd & R,
  std::function<Eigen::VectorXd(const Eigen::VectorXd &)> h,
  std::function<Eigen::VectorXd(const Eigen::VectorXd &, const Eigen::VectorXd &)> z_subtract,
  const Eigen::MatrixXd * nis_measurement_noise)
{
  const Eigen::VectorXd x_prior = x;
  const Eigen::MatrixXd P_prior = P;

  // 调整状态增益时仍用基准观测噪声评估 NIS，避免权重倍率顺带放宽丢失判据。
  const Eigen::MatrixXd & R_nis = nis_measurement_noise != nullptr
    ? *nis_measurement_noise : R;
  if (R_nis.rows() != R.rows() || R_nis.cols() != R.cols()) {
    throw std::invalid_argument("NIS measurement noise dimension does not match update R");
  }

  // NIS 必须基于更新前的创新计算；使用后验残差会低估观测与预测的不一致程度。
  const Eigen::VectorXd residual = z_subtract(z, h(x_prior));
  const Eigen::MatrixXd S = H * P_prior * H.transpose() + R;
  const Eigen::MatrixXd S_nis = H * P_prior * H.transpose() + R_nis;
  last_nis_innovation_covariance = S_nis;
  const Eigen::MatrixXd K = P_prior * H.transpose() * S.inverse();

  last_innovation = residual;
  last_measurement_noise = R;
  last_nis_measurement_noise = R_nis;
  last_innovation_covariance = S;
  last_kalman_gain = K;

  // Stable Compution of the Posterior Covariance
  // https://github.com/rlabbe/Kalman-and-Bayesian-Filters-in-Python/blob/master/07-Kalman-Filter-Math.ipynb
  P =
    (I - K * H) * P_prior * (I - K * H).transpose() + K * R * K.transpose();//鲁棒性更高
  //约瑟夫稳定化形式

  x = x_add(x_prior, K * residual);

  /// 卡方检验
  double nis = residual.transpose() * S_nis.inverse() * residual;
  double nees = (x - x_prior).transpose() * P.inverse() * (x - x_prior);

  // 按观测维度选 95% 卡方上分位点；加入 SO(3) 姿态后自瞄观测为六维。
  const double nis_threshold = chi_square_95_threshold(residual.size());
  constexpr double nees_threshold = 0.711;

  const bool nis_failed = nis > nis_threshold;
  data["nis_fail"] = nis_failed ? 1.0 : 0.0;
  if (nis_failed) nis_count_++;
  if (nees > nees_threshold) {
    nees_count_++;
    data["nees_fail"] = 1.0;
  } else {
    data["nees_fail"] = 0.0;
  }
  total_count_++;
  last_nis = nis;

  recent_nis_failures.push_back(nis_failed ? 1 : 0);

  if (recent_nis_failures.size() > window_size) {
    recent_nis_failures.pop_front();
  }

  int recent_failures = std::accumulate(recent_nis_failures.begin(), recent_nis_failures.end(), 0);
  double recent_rate = static_cast<double>(recent_failures) / recent_nis_failures.size();

  // 该 EKF 也被一维、三维观测复用，缺失的调试分量统一记为零。
  auto residual_at = [&](Eigen::Index index) {
    return index < residual.size() ? residual[index] : 0.0;
  };
  data["residual_yaw"] = residual_at(0);
  data["residual_pitch"] = residual_at(1);
  data["residual_distance"] = residual_at(2);
  data["residual_angle"] = residual_at(3);
  data["nis"] = nis;
  data["nees"] = nees;
  data["recent_nis_failures"] = recent_rate;

  return x;
}

Eigen::VectorXd ExtendedKalmanFilter::update_iterated_multi(
  const std::vector<ErrorStateObservation> & observations, int iteration_num)
{
  if (observations.empty()) {
    throw std::invalid_argument("Iterated ESEKF update requires at least one observation");
  }
  if (iteration_num < 1) {
    throw std::invalid_argument("Iterated ESEKF update requires a positive iteration count");
  }

  Eigen::Index total_measurement_size = 0;
  for (const auto & observation : observations) {
    const auto dimension = observation.z.size();
    if (dimension <= 0 || observation.R.rows() != dimension ||
        observation.R.cols() != dimension || !observation.predict ||
        !observation.residual || !observation.jacobian) {
      throw std::invalid_argument("Invalid iterated ESEKF observation factor");
    }
    total_measurement_size += dimension;
  }

  const Eigen::VectorXd x_prior = x;
  const Eigen::MatrixXd P_prior = P;
  Eigen::VectorXd delta_iter = Eigen::VectorXd::Zero(x_prior.size());
  Eigen::MatrixXd H = Eigen::MatrixXd::Zero(total_measurement_size, x_prior.size());
  Eigen::MatrixXd R = Eigen::MatrixXd::Zero(total_measurement_size, total_measurement_size);
  Eigen::VectorXd residual = Eigen::VectorXd::Zero(total_measurement_size);
  Eigen::MatrixXd K = Eigen::MatrixXd::Zero(x_prior.size(), total_measurement_size);
  Eigen::MatrixXd S;
  Eigen::LDLT<Eigen::MatrixXd> ldlt;
  double prior_joint_nis = std::numeric_limits<double>::infinity();

  for (int iteration = 0; iteration < iteration_num; ++iteration) {
    const Eigen::VectorXd x_iter = x_add(x_prior, delta_iter);
    Eigen::Index offset = 0;
    for (const auto & observation : observations) {
      const Eigen::Index dimension = observation.z.size();
      const Eigen::VectorXd predicted = observation.predict(x_iter);
      const Eigen::VectorXd factor_residual = observation.residual(predicted, observation.z);
      const Eigen::MatrixXd factor_jacobian = observation.jacobian(x_iter);
      if (predicted.size() != dimension || factor_residual.size() != dimension ||
          factor_jacobian.rows() != dimension || factor_jacobian.cols() != x_prior.size() ||
          !predicted.allFinite() || !factor_residual.allFinite() ||
          !factor_jacobian.allFinite() || !observation.R.allFinite()) {
        throw std::runtime_error("Non-finite or dimensionally invalid ESEKF observation");
      }
      H.block(offset, 0, dimension, x_prior.size()) = factor_jacobian;
      residual.segment(offset, dimension) = factor_residual;
      R.block(offset, offset, dimension, dimension) = observation.R;
      offset += dimension;
    }

    S = H * P_prior * H.transpose() + R;
    ldlt.compute(S);
    if (ldlt.info() != Eigen::Success) {
      throw std::runtime_error("ESEKF innovation covariance factorization failed");
    }
    // 首轮线性化点就是更新前状态；后续迭代残差不能作为先验 NIS。
    if (iteration == 0 && ldlt.isPositive()) {
      const Eigen::VectorXd weighted = ldlt.solve(residual);
      if (weighted.allFinite()) prior_joint_nis = residual.dot(weighted);
    }
    K = P_prior * H.transpose() * ldlt.solve(
      Eigen::MatrixXd::Identity(total_measurement_size, total_measurement_size));
    if (!K.allFinite()) {
      throw std::runtime_error("ESEKF gain is non-finite");
    }
    // 加回当前线性化点到先验的误差项，保持线性观测下与一次 EKF 后验一致。
    delta_iter = K * (residual + H * delta_iter);
  }

  x = x_add(x_prior, delta_iter);
  P = (I - K * H) * P_prior * (I - K * H).transpose() + K * R * K.transpose();
  P = 0.5 * (P + P.transpose());

  last_innovation = residual;
  last_measurement_noise = R;
  last_nis_measurement_noise = R;
  last_innovation_covariance = S;
  last_nis_innovation_covariance = S;
  last_kalman_gain = K;
  const double nis = residual.dot(ldlt.solve(residual));
  Eigen::LDLT<Eigen::MatrixXd> posterior_ldlt(P);
  const double nees = posterior_ldlt.info() == Eigen::Success
    ? delta_iter.dot(posterior_ldlt.solve(delta_iter))
    : std::numeric_limits<double>::infinity();
  const double nis_threshold = chi_square_95_threshold(total_measurement_size);
  data["nis_prior_joint"] = prior_joint_nis;
  data["nis_prior_joint_fail"] =
    !std::isfinite(prior_joint_nis) || prior_joint_nis < 0.0 ||
      prior_joint_nis > nis_threshold
    ? 1.0 : 0.0;
  const bool nis_failed = !std::isfinite(nis) || nis > nis_threshold;
  data["nis_fail"] = nis_failed ? 1.0 : 0.0;
  data["nees_fail"] = nees > 0.711 ? 1.0 : 0.0;
  if (nis_failed) ++nis_count_;
  if (nees > 0.711) ++nees_count_;
  ++total_count_;
  last_nis = nis;
  recent_nis_failures.push_back(nis_failed ? 1 : 0);
  if (recent_nis_failures.size() > window_size) recent_nis_failures.pop_front();
  const int recent_failures =
    std::accumulate(recent_nis_failures.begin(), recent_nis_failures.end(), 0);
  const double recent_rate =
    static_cast<double>(recent_failures) / recent_nis_failures.size();

  for (Eigen::Index component = 0; component < 4; ++component) {
    double mean_residual = 0.0;
    Eigen::Index count = 0;
    for (Eigen::Index index = component; index < residual.size(); index += 4) {
      mean_residual += residual[index];
      ++count;
    }
    data["residual_observation_" + std::to_string(component)] =
      count > 0 ? mean_residual / static_cast<double>(count) : 0.0;
  }
  data["residual_uvl_angle"] = data["residual_observation_0"];
  data["residual_uvl_center_u"] = data["residual_observation_1"];
  data["residual_uvl_center_v"] = data["residual_observation_2"];
  data["residual_uvl_length"] = data["residual_observation_3"];
  data["residual_yaw"] = 0.0;
  data["residual_pitch"] = 0.0;
  data["residual_distance"] = 0.0;
  data["residual_angle"] = 0.0;
  data["nis"] = nis;
  data["nees"] = nees;
  data["recent_nis_failures"] = recent_rate;
  return x;
}

}  // namespace tools
