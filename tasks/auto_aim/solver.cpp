#include "solver.hpp"

#include <yaml-cpp/yaml.h>

#include <algorithm>
#include <cmath>
#include <limits>
#include <stdexcept>
#include <vector>

#include "tools/logger.hpp"
#include "tools/math_tools.hpp"

namespace auto_aim
{
constexpr double DEFAULT_LIGHTBAR_LENGTH = 56e-3;  // m
constexpr double BIG_ARMOR_WIDTH = 230e-3;    // m
constexpr double SMALL_ARMOR_WIDTH = 135e-3;  // m

Solver::Solver(const std::string & config_path)
: R_gimbal2world_(Eigen::Matrix3d::Identity()),
  lightbar_length_(DEFAULT_LIGHTBAR_LENGTH),
  small_armor_width_(SMALL_ARMOR_WIDTH),
  big_armor_width_(BIG_ARMOR_WIDTH)
{
  auto yaml = YAML::LoadFile(config_path);

  if (yaml["pnp_lightbar_length"].IsDefined()) {
    lightbar_length_ = yaml["pnp_lightbar_length"].as<double>();
  }
  if (yaml["pnp_small_armor_width"].IsDefined()) {
    small_armor_width_ = yaml["pnp_small_armor_width"].as<double>();
  }
  if (yaml["pnp_big_armor_width"].IsDefined()) {
    big_armor_width_ = yaml["pnp_big_armor_width"].as<double>();
  }
  if (
    !std::isfinite(lightbar_length_) || lightbar_length_ < 0.02 ||
    lightbar_length_ > 0.15)
  {
    throw std::runtime_error("Invalid pnp_lightbar_length configuration");
  }
  if (
    !std::isfinite(small_armor_width_) || small_armor_width_ < 0.05 ||
    small_armor_width_ > 0.35 || !std::isfinite(big_armor_width_) ||
    big_armor_width_ < 0.05 || big_armor_width_ > 0.35)
  {
    throw std::runtime_error("Invalid pnp armor width configuration");
  }

  // 物点顺序必须与检测器输出的四个角点顺序一致（TL, TR, BR, BL）。
  big_armor_points_ = {
    {0, static_cast<float>(big_armor_width_ / 2), static_cast<float>(lightbar_length_ / 2)},
    {0, static_cast<float>(-big_armor_width_ / 2), static_cast<float>(lightbar_length_ / 2)},
    {0, static_cast<float>(-big_armor_width_ / 2), static_cast<float>(-lightbar_length_ / 2)},
    {0, static_cast<float>(big_armor_width_ / 2), static_cast<float>(-lightbar_length_ / 2)}};

  small_armor_points_ = {
    {0, static_cast<float>(small_armor_width_ / 2), static_cast<float>(lightbar_length_ / 2)},
    {0, static_cast<float>(-small_armor_width_ / 2), static_cast<float>(lightbar_length_ / 2)},
    {0, static_cast<float>(-small_armor_width_ / 2), static_cast<float>(-lightbar_length_ / 2)},
    {0, static_cast<float>(small_armor_width_ / 2), static_cast<float>(-lightbar_length_ / 2)}};

  for (std::size_t i = 0; i < 4; ++i) {
    big_armor_points_eigen_[i] = Eigen::Vector3d(
      big_armor_points_[i].x, big_armor_points_[i].y, big_armor_points_[i].z);
    small_armor_points_eigen_[i] = Eigen::Vector3d(
      small_armor_points_[i].x, small_armor_points_[i].y, small_armor_points_[i].z);
  }

  auto R_gimbal2imubody_data = yaml["R_gimbal2imubody"].as<std::vector<double>>();//gimbal坐标系到imu坐标系的旋转矩阵
  auto R_camera2gimbal_data = yaml["R_camera2gimbal"].as<std::vector<double>>();//camera坐标系到gimbal坐标系的旋转矩阵
  auto t_camera2gimbal_data = yaml["t_camera2gimbal"].as<std::vector<double>>();//camera坐标系到gimbal坐标系的平移向量
  R_gimbal2imubody_ = Eigen::Matrix<double, 3, 3, Eigen::RowMajor>(R_gimbal2imubody_data.data());//将旋转矩阵转换为Eigen矩阵
  R_camera2gimbal_ = Eigen::Matrix<double, 3, 3, Eigen::RowMajor>(R_camera2gimbal_data.data());//将旋转矩阵转换为Eigen矩阵
  R_camera2gimbal_T_ = R_camera2gimbal_.transpose();
  t_camera2gimbal_ = Eigen::Matrix<double, 3, 1>(t_camera2gimbal_data.data());//将平移向量转换为Eigen矩阵
  t_gimbal2camera_ = -R_camera2gimbal_T_ * t_camera2gimbal_;
  update_world2camera_cache();

  auto camera_matrix_data = yaml["camera_matrix"].as<std::vector<double>>();
  auto distort_coeffs_data = yaml["distort_coeffs"].as<std::vector<double>>();
  Eigen::Matrix<double, 3, 3, Eigen::RowMajor> camera_matrix(camera_matrix_data.data());
  Eigen::Matrix<double, 1, 5> distort_coeffs(distort_coeffs_data.data());
  fx_ = camera_matrix(0, 0);
  fy_ = camera_matrix(1, 1);
  cx_ = camera_matrix(0, 2);
  cy_ = camera_matrix(1, 2);
  k1_ = distort_coeffs(0, 0);
  k2_ = distort_coeffs(0, 1);
  p1_ = distort_coeffs(0, 2);
  p2_ = distort_coeffs(0, 3);
  k3_ = distort_coeffs(0, 4);
  cv::eigen2cv(camera_matrix, camera_matrix_);//将Eigen矩阵转换为cv::Mat
  cv::eigen2cv(distort_coeffs, distort_coeffs_);//将Eigen矩阵转换为cv::Mat

  max_yaw_optimization_correction_ = yaml["max_yaw_optimization_correction"].IsDefined()
                                       ? yaml["max_yaw_optimization_correction"].as<double>()
                                       : std::numeric_limits<double>::infinity();
  yaw_optimization_enabled_ = yaml["yaw_optimization_enabled"].IsDefined()
                                ? yaml["yaw_optimization_enabled"].as<bool>()
                                : true;
  pnp_physical_branch_selection_enabled_ =
    yaml["pnp_physical_branch_selection_enabled"].IsDefined()
      ? yaml["pnp_physical_branch_selection_enabled"].as<bool>() : false;
  if (yaml["pnp_reprojection_max_px"].IsDefined()) {
    pnp_reprojection_max_px_ = yaml["pnp_reprojection_max_px"].as<double>();
  }
  if (yaml["pnp_gravity_sigma_deg"].IsDefined()) {
    pnp_gravity_sigma_rad_ = yaml["pnp_gravity_sigma_deg"].as<double>() * CV_PI / 180.0;
  }
  if (yaml["pnp_gravity_weight"].IsDefined()) {
    pnp_gravity_weight_ = yaml["pnp_gravity_weight"].as<double>();
  }
  if (yaml["pnp_rotation_sigma_deg"].IsDefined()) {
    pnp_rotation_sigma_rad_ = yaml["pnp_rotation_sigma_deg"].as<double>() * CV_PI / 180.0;
  }
  if (yaml["pnp_branch_hysteresis_cost"].IsDefined()) {
    pnp_branch_hysteresis_cost_ = yaml["pnp_branch_hysteresis_cost"].as<double>();
  }
  if (!std::isfinite(pnp_reprojection_max_px_) || pnp_reprojection_max_px_ <= 0.0 ||
      !std::isfinite(pnp_gravity_sigma_rad_) || pnp_gravity_sigma_rad_ <= 0.0 ||
      pnp_gravity_sigma_rad_ > CV_PI || !std::isfinite(pnp_gravity_weight_) ||
      pnp_gravity_weight_ < 0.0 || !std::isfinite(pnp_rotation_sigma_rad_) ||
      pnp_rotation_sigma_rad_ <= 0.0 || pnp_rotation_sigma_rad_ > CV_PI ||
      !std::isfinite(pnp_branch_hysteresis_cost_) || pnp_branch_hysteresis_cost_ < 0.0) {
    throw std::runtime_error("Invalid PnP physical branch selection configuration");
  }
  if (
    !std::isinf(max_yaw_optimization_correction_) &&
    (!std::isfinite(max_yaw_optimization_correction_) ||
     max_yaw_optimization_correction_ <= 0.0 ||
     max_yaw_optimization_correction_ > CV_PI))
  {
    throw std::runtime_error("Invalid max_yaw_optimization_correction configuration");
  }
}

const std::vector<cv::Point3f> & Solver::armor_points(ArmorType type) const
{
  return type == ArmorType::big ? big_armor_points_ : small_armor_points_;
}

const std::array<Eigen::Vector3d, 4> & Solver::armor_points_eigen(ArmorType type) const noexcept
{
  return type == ArmorType::big ? big_armor_points_eigen_ : small_armor_points_eigen_;
}

void Solver::update_world2camera_cache() noexcept
{
  R_world2camera_ = R_camera2gimbal_T_ * R_gimbal2world_.transpose();
}

Eigen::Vector2d Solver::project_camera_point_double(
  const Eigen::Vector3d & point_in_camera) const noexcept
{
  // 与 OpenCV 5 参数 Brown-Conrady 针孔畸变模型保持一致，省去每次调用的 cv::Rodrigues 与 Mat 分配。
  const double z = point_in_camera.z();
  const double inv_z = std::abs(z) > 1e-12 ? (1.0 / z) : 1.0;
  const double x = point_in_camera.x() * inv_z;
  const double y = point_in_camera.y() * inv_z;
  const double x2 = x * x;
  const double y2 = y * y;
  const double r2 = x2 + y2;
  const double radial = 1.0 + r2 * (k1_ + r2 * (k2_ + r2 * k3_));
  const double two_xy = 2.0 * x * y;
  const double xd = x * radial + p1_ * two_xy + p2_ * (r2 + 2.0 * x2);
  const double yd = y * radial + p1_ * (r2 + 2.0 * y2) + p2_ * two_xy;
  return {fx_ * xd + cx_, fy_ * yd + cy_};
}

cv::Point2f Solver::project_camera_point(const Eigen::Vector3d & point_in_camera) const noexcept
{
  const Eigen::Vector2d uv = project_camera_point_double(point_in_camera);
  return {static_cast<float>(uv.x()), static_cast<float>(uv.y())};
}

Eigen::Matrix3d Solver::R_gimbal2world() const { return R_gimbal2world_; }

void Solver::set_R_gimbal2world(const Eigen::Quaterniond & q)
{
  Eigen::Matrix3d R_imubody2imuabs = q.toRotationMatrix();//将四元数转换为旋转矩阵，表示imu坐标系到imu绝对坐标系的旋转
  R_gimbal2world_ = R_gimbal2imubody_.transpose() * R_imubody2imuabs * R_gimbal2imubody_;
  update_world2camera_cache();
}

void Solver::set_gimbal_to_world(const Eigen::Quaterniond & q)
{
    if (!q.coeffs().allFinite() || std::abs(q.norm() - 1.0) > 0.01) {
        throw std::invalid_argument("Invalid gimbal-to-world quaternion");
    }
    R_gimbal2world_ = q.normalized().toRotationMatrix();
    update_world2camera_cache();
}

std::vector<PnpCandidateDebug> Solver::pnp_candidates(const Armor & armor) const
{
  if (armor.points.size() != 4) {
    return {};
  }

  const auto & object_points = armor_points(armor.type);

  std::vector<cv::Mat> rvecs;
  std::vector<cv::Mat> tvecs;
  const bool solved = cv::solvePnPGeneric(
    object_points,
    armor.points,
    camera_matrix_,
    distort_coeffs_,
    rvecs,
    tvecs,
    false,
    cv::SOLVEPNP_IPPE);
  if (!solved || rvecs.empty() || rvecs.size() != tvecs.size()) {
    return {};
  }

  std::vector<PnpCandidateDebug> candidates;
  candidates.reserve(rvecs.size());
  for (std::size_t i = 0; i < rvecs.size(); ++i) {
    cv::Mat rotation_matrix;
    cv::Rodrigues(rvecs[i], rotation_matrix);

    Eigen::Matrix3d R_armor2camera;
    Eigen::Vector3d xyz_in_camera;
    cv::cv2eigen(rotation_matrix, R_armor2camera);
    cv::cv2eigen(tvecs[i], xyz_in_camera);

    const Eigen::Vector3d xyz_in_gimbal =
      R_camera2gimbal_ * xyz_in_camera + t_camera2gimbal_;
    const Eigen::Vector3d xyz_in_world =
      R_gimbal2world_ * xyz_in_gimbal;
    const Eigen::Matrix3d R_armor2world =
      R_gimbal2world_ * R_camera2gimbal_ * R_armor2camera;

    const auto & object_points_eigen = armor_points_eigen(armor.type);
    double reprojection_error = 0.0;
    bool all_in_front = true;
    for (std::size_t point_id = 0; point_id < 4; ++point_id) {
      const Eigen::Vector3d point_in_camera =
        R_armor2camera * object_points_eigen[point_id] + xyz_in_camera;
      if (point_in_camera.z() <= 0.0) all_in_front = false;
      const cv::Point2f projected = project_camera_point(point_in_camera);
      reprojection_error += cv::norm(armor.points[point_id] - projected);
    }
    reprojection_error *= 0.25;

    PnpCandidateDebug candidate;
    candidate.branch_index = static_cast<int>(i);
    // 装甲板局部 -X 是朝外法线；要求朝向相机且四个物点都在镜头前方。
    candidate.physically_valid = all_in_front && xyz_in_camera.allFinite() &&
      R_armor2camera.allFinite() && R_armor2camera.col(0).dot(xyz_in_camera) > 0.0;
    // 先消去装甲板相对车体的 15 度安装角，并保留竖直方向符号区分物理姿态分支。
    const Eigen::Matrix3d R_car2world =
      R_armor2world * armor_mount_rotation(armor.name).transpose();
    candidate.car_tilt_rad = std::acos(std::clamp(
      R_car2world.col(2).z(), -1.0, 1.0));
    candidate.reprojection_gate_passed = std::isfinite(reprojection_error) &&
      reprojection_error <= pnp_reprojection_max_px_;
    const double normalized_tilt = candidate.car_tilt_rad / pnp_gravity_sigma_rad_;
    candidate.gravity_cost = std::isfinite(normalized_tilt)
      ? pnp_gravity_weight_ * normalized_tilt * normalized_tilt
      : std::numeric_limits<double>::infinity();
    candidate.yaw_in_world = tools::eulers(R_armor2world, 2, 1, 0)[0];
    candidate.reprojection_error = reprojection_error;
    candidate.xyz_in_camera = xyz_in_camera;
    candidate.xyz_in_world = xyz_in_world;
    candidate.R_armor2world = R_armor2world;
    candidates.push_back(candidate);
  }
  return candidates;
}

void Solver::apply_pnp_candidate(
  Armor & armor, const PnpCandidateDebug & candidate) const
{
  // 双板建轨要保留选中的完整姿态，重新调用单板 solvePnP 会再次选回最低误差分支。
  armor.xyz_in_world = candidate.xyz_in_world;
  armor.xyz_in_gimbal = R_gimbal2world_.transpose() * candidate.xyz_in_world;
  armor.ypr_in_world = tools::eulers(candidate.R_armor2world, 2, 1, 0);
  armor.ypr_in_gimbal = tools::eulers(
    R_gimbal2world_.transpose() * candidate.R_armor2world, 2, 1, 0);
  armor.ypd_in_world = tools::xyz2ypd(candidate.xyz_in_world);
  armor.yaw_raw = armor.ypr_in_world[0];
  armor.pnp_branch_index = candidate.branch_index;
  armor.pnp_car_tilt_deg = candidate.car_tilt_rad * 180.0 / CV_PI;
  armor.pnp_rotation_world = candidate.R_armor2world;
}

bool Solver::solve_from_candidates(
  Armor & armor,
  const std::vector<PnpCandidateDebug> & candidates,
  std::optional<Eigen::Vector4d> predicted_armor,
  std::optional<Eigen::Matrix3d> predicted_rotation,
  std::optional<Eigen::Matrix3d> previous_pnp_rotation) const
{
  armor.pnp_branch_index = -1;
  armor.pnp_car_tilt_deg = -1.0;
  armor.pnp_score_margin = -1.0;
  armor.pnp_rotation_world.setIdentity();
  if (armor.points.size() != 4 || candidates.empty()) return false;

  std::vector<std::size_t> eligible;
  eligible.reserve(candidates.size());
  for (std::size_t i = 0; i < candidates.size(); ++i) {
    const auto & candidate = candidates[i];
    // 只硬拒绝几何或重投影无效的解；重力偏差进入评分，不再因固定倾角被拒绝。
    if (candidate.physically_valid && candidate.reprojection_gate_passed &&
        std::isfinite(candidate.gravity_cost) && candidate.R_armor2world.allFinite()) {
      eligible.push_back(i);
    }
  }
  if (eligible.empty()) return false;

  const auto rotation_distance = [](
    const Eigen::Matrix3d & lhs, const Eigen::Matrix3d & rhs) {
      return Eigen::AngleAxisd(lhs.transpose() * rhs).angle();
    };
  const bool has_prediction = predicted_rotation && predicted_rotation->allFinite();
  const bool has_previous = previous_pnp_rotation && previous_pnp_rotation->allFinite();
  const auto selection_cost = [&](std::size_t index) {
    const auto & candidate = candidates[index];
    double motion_or_geometry_cost = 0.0;
    if (has_prediction) {
      const double normalized_distance =
        rotation_distance(*predicted_rotation, candidate.R_armor2world) /
        pnp_rotation_sigma_rad_;
      motion_or_geometry_cost = normalized_distance * normalized_distance;
    } else if (has_previous) {
      const double normalized_distance =
        rotation_distance(*previous_pnp_rotation, candidate.R_armor2world) /
        pnp_rotation_sigma_rad_;
      motion_or_geometry_cost = normalized_distance * normalized_distance;
    } else {
      const double normalized_error =
        candidate.reprojection_error / pnp_reprojection_max_px_;
      motion_or_geometry_cost = normalized_error * normalized_error;
    }
    return candidate.gravity_cost + motion_or_geometry_cost;
  };
  const auto best_it = std::min_element(eligible.begin(), eligible.end(),
    [&](std::size_t lhs, std::size_t rhs) {
      return selection_cost(lhs) < selection_cost(rhs);
    });
  std::size_t selected_index = *best_it;
  const double best_cost = selection_cost(selected_index);

  // 预测姿态是主判据；上次已接受姿态只在预测距离差进入迟滞带时稳定候选身份。
  if (has_prediction && has_previous) {
    const auto previous_it = std::min_element(eligible.begin(), eligible.end(),
      [&](std::size_t lhs, std::size_t rhs) {
        return rotation_distance(*previous_pnp_rotation, candidates[lhs].R_armor2world) <
               rotation_distance(*previous_pnp_rotation, candidates[rhs].R_armor2world);
      });
    if (selection_cost(*previous_it) <= best_cost + pnp_branch_hysteresis_cost_) {
      selected_index = *previous_it;
    }
  }
  std::vector<double> costs;
  costs.reserve(eligible.size());
  for (const auto index : eligible) costs.push_back(selection_cost(index));
  std::sort(costs.begin(), costs.end());
  if (costs.size() > 1) armor.pnp_score_margin = costs[1] - costs[0];

  apply_pnp_candidate(armor, candidates[selected_index]);
  const bool is_balance = armor.type == ArmorType::big &&
    (armor.name == ArmorName::three || armor.name == ArmorName::four ||
     armor.name == ArmorName::five);
  if (yaw_optimization_enabled_ && !is_balance) {
    const auto reference_yaw = predicted_armor
      ? std::optional<double>((*predicted_armor)[3]) : std::nullopt;
    optimize_yaw(armor, reference_yaw);
  }
  return true;
}

//solvePnP（获得姿态）
bool Solver::solve(
  Armor & armor, std::optional<Eigen::Vector4d> predicted_armor,
  std::optional<Eigen::Matrix3d> predicted_rotation,
  std::optional<Eigen::Matrix3d> previous_pnp_rotation) const
{
  if (pnp_physical_branch_selection_enabled_) {
    if (armor.points.size() != 4) {
      armor.pnp_branch_index = -1;
      armor.pnp_car_tilt_deg = -1.0;
      armor.pnp_score_margin = -1.0;
      armor.pnp_rotation_world.setIdentity();
      return false;
    }
    return solve_from_candidates(
      armor, pnp_candidates(armor), predicted_armor, predicted_rotation, previous_pnp_rotation);
  }
  armor.pnp_branch_index = -1;
  armor.pnp_car_tilt_deg = -1.0;
  armor.pnp_score_margin = -1.0;
  armor.pnp_rotation_world.setIdentity();
  const auto & object_points = armor_points(armor.type);

  cv::Mat rvec, tvec;
  if (!predicted_armor.has_value()) {
    cv::solvePnP(
      object_points, armor.points, camera_matrix_, distort_coeffs_, rvec, tvec, false,
      cv::SOLVEPNP_IPPE);
  } else {
    std::vector<cv::Mat> candidate_rvecs;
    std::vector<cv::Mat> candidate_tvecs;
    const bool solved = cv::solvePnPGeneric(
      object_points,
      armor.points,
      camera_matrix_,
      distort_coeffs_,
      candidate_rvecs,
      candidate_tvecs,
      false,
      cv::SOLVEPNP_IPPE);

    if (!solved || candidate_rvecs.empty() ||
        candidate_rvecs.size() != candidate_tvecs.size()) {
      cv::solvePnP(
        object_points, armor.points, camera_matrix_, distort_coeffs_, rvec, tvec, false,
        cv::SOLVEPNP_IPPE);
    } else {
      std::size_t selected_index = 0;
      auto selected_error = std::numeric_limits<double>::infinity();
      for (std::size_t i = 0; i < candidate_rvecs.size(); ++i) {
        cv::Mat candidate_rotation;
        cv::Rodrigues(candidate_rvecs[i], candidate_rotation);
        Eigen::Matrix3d R_armor2camera;
        cv::cv2eigen(candidate_rotation, R_armor2camera);

        const auto R_armor2world =
          R_gimbal2world_ * R_camera2gimbal_ * R_armor2camera;
        const auto candidate_yaw = tools::eulers(R_armor2world, 2, 1, 0)[0];
        const auto yaw_error = std::abs(tools::limit_rad(
          candidate_yaw - (*predicted_armor)[3]));
        if (yaw_error < selected_error) {
          selected_error = yaw_error;
          selected_index = i;
        }
      }
      rvec = candidate_rvecs[selected_index];
      tvec = candidate_tvecs[selected_index];
    }
  }

  Eigen::Vector3d xyz_in_camera;
  cv::cv2eigen(tvec, xyz_in_camera);
  armor.xyz_in_gimbal = R_camera2gimbal_ * xyz_in_camera + t_camera2gimbal_;
  armor.xyz_in_world = R_gimbal2world_ * armor.xyz_in_gimbal;

  cv::Mat rmat;
  cv::Rodrigues(rvec, rmat);//将旋转向量转换为旋转矩阵
  Eigen::Matrix3d R_armor2camera;
  cv::cv2eigen(rmat, R_armor2camera);//将旋转矩阵转换为Eigen矩阵
  Eigen::Matrix3d R_armor2gimbal = R_camera2gimbal_ * R_armor2camera;
  Eigen::Matrix3d R_armor2world = R_gimbal2world_ * R_armor2gimbal;
  armor.ypr_in_gimbal = tools::eulers(R_armor2gimbal, 2, 1, 0);//将旋转矩阵转换为欧拉角
  armor.ypr_in_world = tools::eulers(R_armor2world, 2, 1, 0);//将旋转矩阵转换为欧拉角
  armor.pnp_rotation_world = R_armor2world;

  armor.ypd_in_world = tools::xyz2ypd(armor.xyz_in_world);//转换为平面坐标系下的yaw、pitch、distance

  // 平衡不做yaw优化，因为pitch假设不成立
  auto is_balance = (armor.type == ArmorType::big) &&
                    (armor.name == ArmorName::three || armor.name == ArmorName::four ||
                     armor.name == ArmorName::five);//判断是否为平衡步兵
  if (is_balance) return true;

  if (!yaw_optimization_enabled_) {
    // PnP 已用完整姿态拟合角点；不要再用零滚转的简化模型覆盖原始姿态。
    armor.yaw_raw = armor.ypr_in_world[0];
    return true;
  }

  const auto reference_yaw =
    predicted_armor ? std::optional<double>((*predicted_armor)[3]) : std::nullopt;
  optimize_yaw(armor, reference_yaw);
  return true;
}

std::vector<cv::Point2f> Solver::reproject_pnp(const Armor & armor) const
{
  if (armor.points.size() != 4) {
    return {};
  }

  const auto & object_points = armor_points(armor.type);

  cv::Vec3d rvec, tvec;
  const bool solved = cv::solvePnP(
    object_points, armor.points, camera_matrix_, distort_coeffs_, rvec, tvec, false,
    cv::SOLVEPNP_IPPE);
  if (!solved) {
    return {};
  }

  std::vector<cv::Point2f> image_points;
  cv::projectPoints(
    object_points, rvec, tvec, camera_matrix_, distort_coeffs_, image_points);
  return image_points;
}

std::vector<cv::Point2f> Solver::reproject_armor(
  const Eigen::Vector3d & xyz_in_world, double yaw, ArmorType type, ArmorName name) const
{
  const auto sin_yaw = std::sin(yaw);
  const auto cos_yaw = std::cos(yaw);

  const auto pitch = (name == ArmorName::outpost) ? -15.0 * CV_PI / 180.0 : 15.0 * CV_PI / 180.0;
  const auto sin_pitch = std::sin(pitch);
  const auto cos_pitch = std::cos(pitch);

  // clang-format off
  const Eigen::Matrix3d R_armor2world {
    {cos_yaw * cos_pitch, -sin_yaw, cos_yaw * sin_pitch},
    {sin_yaw * cos_pitch,  cos_yaw, sin_yaw * sin_pitch},
    {         -sin_pitch,        0,           cos_pitch}
  };
  // clang-format on

  return reproject_armor_pose(xyz_in_world, R_armor2world, type);
}//重投影装甲板的四个角点到图像平面上，返回图像坐标系下的四个点

std::vector<cv::Point2f> Solver::reproject_armor_pose(
  const Eigen::Vector3d & xyz_in_world,
  const Eigen::Matrix3d & R_armor2world,
  ArmorType type) const
{
  // 这里直接使用 TF 的完整姿态，避免用固定俯仰角或仅 yaw 重建真值角点，
  // 从而把姿态误差、角点点序和 PnP 尺寸误差分开观察。
  const Eigen::Matrix3d R_armor2camera = R_world2camera_ * R_armor2world;
  const Eigen::Vector3d t_armor2camera = R_world2camera_ * xyz_in_world + t_gimbal2camera_;
  const auto & object_points = armor_points_eigen(type);

  std::vector<cv::Point2f> image_points(4);
  for (std::size_t i = 0; i < 4; ++i) {
    image_points[i] = project_camera_point(R_armor2camera * object_points[i] + t_armor2camera);
  }
  return image_points;
}

std::pair<Eigen::Vector2d, Eigen::Vector2d> Solver::reproject_armor_bar_pose(
  const Eigen::Vector3d & xyz_in_world,
  const Eigen::Matrix3d & R_armor2world,
  ArmorType type,
  bool is_left) const
{
  const Eigen::Matrix3d R_armor2camera = R_world2camera_ * R_armor2world;
  const Eigen::Vector3d t_armor2camera = R_world2camera_ * xyz_in_world + t_gimbal2camera_;
  const auto & object_points = armor_points_eigen(type);
  const std::size_t top_index = is_left ? 0 : 1;
  const std::size_t bottom_index = is_left ? 3 : 2;
  return {
    project_camera_point_double(R_armor2camera * object_points[top_index] + t_armor2camera),
    project_camera_point_double(R_armor2camera * object_points[bottom_index] + t_armor2camera)};
}

double Solver::oupost_reprojection_error(Armor armor, const double & pitch)
{
  // solve
  const auto & object_points = armor_points(armor.type);

  cv::Vec3d rvec, tvec;
  cv::solvePnP(
    object_points, armor.points, camera_matrix_, distort_coeffs_, rvec, tvec, false,
    cv::SOLVEPNP_IPPE);

  Eigen::Vector3d xyz_in_camera;
  cv::cv2eigen(tvec, xyz_in_camera);
  armor.xyz_in_gimbal = R_camera2gimbal_ * xyz_in_camera + t_camera2gimbal_;
  armor.xyz_in_world = R_gimbal2world_ * armor.xyz_in_gimbal;

  cv::Mat rmat;
  cv::Rodrigues(rvec, rmat);
  Eigen::Matrix3d R_armor2camera;
  cv::cv2eigen(rmat, R_armor2camera);
  Eigen::Matrix3d R_armor2gimbal = R_camera2gimbal_ * R_armor2camera;
  Eigen::Matrix3d R_armor2world = R_gimbal2world_ * R_armor2gimbal;
  armor.ypr_in_gimbal = tools::eulers(R_armor2gimbal, 2, 1, 0);
  armor.ypr_in_world = tools::eulers(R_armor2world, 2, 1, 0);

  armor.ypd_in_world = tools::xyz2ypd(armor.xyz_in_world);

  auto yaw = armor.ypr_in_world[0];
  auto xyz_in_world = armor.xyz_in_world;

  auto sin_yaw = std::sin(yaw);
  auto cos_yaw = std::cos(yaw);

  auto sin_pitch = std::sin(pitch);
  auto cos_pitch = std::cos(pitch);

  // clang-format off
  const Eigen::Matrix3d _R_armor2world {
    {cos_yaw * cos_pitch, -sin_yaw, cos_yaw * sin_pitch},
    {sin_yaw * cos_pitch,  cos_yaw, sin_yaw * sin_pitch},
    {         -sin_pitch,        0,           cos_pitch}
  };
  // clang-format on

  // get R_armor2camera t_armor2camera
  const Eigen::Vector3d & t_armor2world = xyz_in_world;
  Eigen::Matrix3d _R_armor2camera =
    R_camera2gimbal_.transpose() * R_gimbal2world_.transpose() * _R_armor2world;
  Eigen::Vector3d t_armor2camera =
    R_camera2gimbal_.transpose() * (R_gimbal2world_.transpose() * t_armor2world - t_camera2gimbal_);

  // get rvec tvec
  cv::Vec3d _rvec;
  cv::Mat R_armor2camera_cv;
  cv::eigen2cv(_R_armor2camera, R_armor2camera_cv);
  cv::Rodrigues(R_armor2camera_cv, _rvec);
  cv::Vec3d _tvec(t_armor2camera[0], t_armor2camera[1], t_armor2camera[2]);

  // reproject
  std::vector<cv::Point2f> image_points;
  cv::projectPoints(object_points, _rvec, _tvec, camera_matrix_, distort_coeffs_, image_points);

  auto error = 0.0;
  for (int i = 0; i < 4; i++) error += cv::norm(armor.points[i] - image_points[i]);
  return error;
}

void Solver::optimize_yaw(
  Armor & armor, std::optional<double> reference_yaw) const
{
  Eigen::Vector3d gimbal_ypr = tools::eulers(R_gimbal2world_, 2, 1, 0);

  constexpr double SEARCH_RANGE = 140;  // degree
  auto yaw0 = tools::limit_rad(gimbal_ypr[0] - SEARCH_RANGE / 2 * CV_PI / 180.0);

  auto min_error = 1e10;
  auto best_yaw = armor.ypr_in_world[0];

  for (int i = 0; i < SEARCH_RANGE; i++) {
    double yaw = tools::limit_rad(yaw0 + i * CV_PI / 180.0);
    auto error = armor_reprojection_error(armor, yaw, (i - SEARCH_RANGE / 2) * CV_PI / 180.0);

    if (error < min_error) {
      min_error = error;
      best_yaw = yaw;
    }
  }

  armor.yaw_raw = armor.ypr_in_world[0];//把原始yaw赋值给armor.yaw_raw
  const auto correction = std::abs(tools::limit_rad(best_yaw - armor.yaw_raw));
  const auto raw_reference_error = reference_yaw
    ? std::abs(tools::limit_rad(armor.yaw_raw - *reference_yaw))
    : std::numeric_limits<double>::infinity();
  const auto optimized_reference_error = reference_yaw
    ? std::abs(tools::limit_rad(best_yaw - *reference_yaw))
    : 0.0;
  const auto preserves_prediction_continuity =
    optimized_reference_error <= raw_reference_error;
  // 仿真中的矩形对称性可能让重投影优化落入约 ±90° 的错误分支。
  // 修正量异常时保留原始 PnP yaw，避免车辆中心和装甲板模型 ID 被整体旋错。
  armor.ypr_in_world[0] =
    correction <= max_yaw_optimization_correction_ && preserves_prediction_continuity
      ? best_yaw
      : armor.yaw_raw;
}

double Solver::SJTU_cost(
  const std::vector<cv::Point2f> & cv_refs, const std::vector<cv::Point2f> & cv_pts,
  const double & inclined) const
{
  std::size_t size = cv_refs.size();
  std::vector<Eigen::Vector2d> refs;
  std::vector<Eigen::Vector2d> pts;
  for (std::size_t i = 0u; i < size; ++i) {
    refs.emplace_back(cv_refs[i].x, cv_refs[i].y);
    pts.emplace_back(cv_pts[i].x, cv_pts[i].y);
  }
  double cost = 0.;
  for (std::size_t i = 0u; i < size; ++i) {
    std::size_t p = (i + 1u) % size;
    // i - p 构成线段。过程：先移动起点，再补长度，再旋转
    Eigen::Vector2d ref_d = refs[p] - refs[i];  // 标准
    Eigen::Vector2d pt_d = pts[p] - pts[i];
    // 长度差代价 + 起点差代价(1 / 2)（0 度左右应该抛弃)
    double pixel_dis =  // dis 是指方差平面内到原点的距离
      (0.5 * ((refs[i] - pts[i]).norm() + (refs[p] - pts[p]).norm()) +
       std::fabs(ref_d.norm() - pt_d.norm())) /
      ref_d.norm();
    double angular_dis = ref_d.norm() * tools::get_abs_angle(ref_d, pt_d) / ref_d.norm();
    // 平方可能是为了配合 sin 和 cos
    // 弧度差代价（0 度左右占比应该大）
    double cost_i =
      tools::square(pixel_dis * std::sin(inclined)) +
      tools::square(angular_dis * std::cos(inclined)) * 2.0;  // DETECTOR_ERROR_PIXEL_BY_SLOPE
    // 重投影像素误差越大，越相信斜率
    cost += std::sqrt(cost_i);
  }
  return cost;
}

double Solver::armor_reprojection_error(
  const Armor & armor, double yaw, const double & inclined) const
{
  auto image_points = reproject_armor(armor.xyz_in_world, yaw, armor.type, armor.name);
  auto error = 0.0;
  for (int i = 0; i < 4; i++) error += cv::norm(armor.points[i] - image_points[i]);
  // auto error = SJTU_cost(image_points, armor.points, inclined);

  return error;
}

// 世界坐标到像素坐标的转换
std::optional<cv::Point2f> Solver::project_world_point(
  const Eigen::Vector3d & xyz_in_world,
  const Eigen::Quaterniond & q_imubody2imuabs) const
{
  if (!xyz_in_world.allFinite() || !q_imubody2imuabs.coeffs().allFinite()) {
    return std::nullopt;
  }
  const Eigen::Matrix3d R_imubody2imuabs = q_imubody2imuabs.normalized().toRotationMatrix();
  const Eigen::Matrix3d R_gimbal2world =
    R_gimbal2imubody_.transpose() * R_imubody2imuabs * R_gimbal2imubody_;
  const Eigen::Matrix3d R_world2camera = R_camera2gimbal_T_ * R_gimbal2world.transpose();
  const Eigen::Vector3d p_cam = R_world2camera * xyz_in_world + t_gimbal2camera_;
  if (!p_cam.allFinite() || p_cam.z() <= 0.15) return std::nullopt;
  return project_camera_point(p_cam);
}

std::vector<cv::Point2f> Solver::world2pixel(const std::vector<cv::Point3f> & worldPoints)
{
  Eigen::Matrix3d R_world2camera = R_camera2gimbal_.transpose() * R_gimbal2world_.transpose();
  Eigen::Vector3d t_world2camera = -R_camera2gimbal_.transpose() * t_camera2gimbal_;

  cv::Mat rvec;
  cv::Mat tvec;
  cv::eigen2cv(R_world2camera, rvec);
  cv::eigen2cv(t_world2camera, tvec);

  std::vector<cv::Point3f> valid_world_points;
  for (const auto & world_point : worldPoints) {
    Eigen::Vector3d world_point_eigen(world_point.x, world_point.y, world_point.z);
    Eigen::Vector3d camera_point = R_world2camera * world_point_eigen + t_world2camera;

    if (camera_point.z() > 0) {
      valid_world_points.push_back(world_point);
    }
  }
  // 如果没有有效点，返回空vector
  if (valid_world_points.empty()) {
    return std::vector<cv::Point2f>();
  }
  std::vector<cv::Point2f> pixelPoints;
  cv::projectPoints(valid_world_points, rvec, tvec, camera_matrix_, distort_coeffs_, pixelPoints);
  return pixelPoints;
}
}  // namespace auto_aim
