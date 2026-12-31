#ifndef AUTO_AIM__SOLVER_HPP
#define AUTO_AIM__SOLVER_HPP

#include <Eigen/Dense>  // 必须在opencv2/core/eigen.hpp上面
#include <Eigen/Geometry>
#include <opencv2/core/eigen.hpp>
#include <array>
#include <optional>
#include <utility>
#include <vector>

#include "armor.hpp"

namespace auto_aim
{
// 平面装甲板 IPPE 可能返回多个姿态候选；Tracker 可用多板几何判别初始分支。
struct PnpCandidateDebug
{
  int branch_index = -1;
  bool physically_valid = false;
  bool reprojection_gate_passed = false;
  double car_tilt_rad = 0.0;
  double gravity_cost = 0.0;
  double yaw_in_world = 0.0;
  double reprojection_error = 0.0;  // 四个角点平均像素误差
  Eigen::Vector3d xyz_in_camera = Eigen::Vector3d::Zero();  // solvePnP 的相机系 tvec，单位 m
  Eigen::Vector3d xyz_in_world = Eigen::Vector3d::Zero();
  // 保留完整姿态，供同帧多装甲板联合拟合时重建各板的真实倾斜。
  Eigen::Matrix3d R_armor2world = Eigen::Matrix3d::Identity();
};

class Solver
{
public:
  explicit Solver(const std::string & config_path);

  Eigen::Matrix3d R_gimbal2world() const;
  double fx() const noexcept { return fx_; }
  double fy() const noexcept { return fy_; }

  void set_R_gimbal2world(const Eigen::Quaterniond & q);

  // 串口反馈已经是云台到世界系的姿态；此入口不再应用 IMU 安装轴变换。
  void set_gimbal_to_world(const Eigen::Quaterniond & q);

  // 几何和重投影硬筛后，以重力软先验和 SO(3) 运动连续性评分，并用上一分支迟滞。
  bool solve(
    Armor & armor,
    std::optional<Eigen::Vector4d> predicted_armor = std::nullopt,
    std::optional<Eigen::Matrix3d> predicted_rotation = std::nullopt,
    std::optional<Eigen::Matrix3d> previous_pnp_rotation = std::nullopt) const;

  // 复用同一检测已求得的 IPPE 候选分支，避免同帧多模型板关联重复运行 solvePnPGeneric。
  bool solve_from_candidates(
    Armor & armor,
    const std::vector<PnpCandidateDebug> & candidates,
    std::optional<Eigen::Vector4d> predicted_armor = std::nullopt,
    std::optional<Eigen::Matrix3d> predicted_rotation = std::nullopt,
    std::optional<Eigen::Matrix3d> previous_pnp_rotation = std::nullopt) const;

  bool pnp_physical_branch_selection_enabled() const noexcept
  {
    return pnp_physical_branch_selection_enabled_;
  }

  // 返回当前角点对应的全部 IPPE 候选，不改变 Armor 和 Tracker 状态。
  std::vector<PnpCandidateDebug> pnp_candidates(const Armor & armor) const;

  // 将已求得的 IPPE 分支写回装甲板的世界系和云台系姿态，不重新运行 PnP。
  void apply_pnp_candidate(Armor & armor, const PnpCandidateDebug & candidate) const;

  // 使用原始装甲板四点执行一次 IPPE PnP，并将同一姿态回投影到图像。
  // 该误差用于隔离检测点、装甲板尺寸和 PnP 点序问题。
  std::vector<cv::Point2f> reproject_pnp(const Armor & armor) const;

  std::vector<cv::Point2f> reproject_armor(
    const Eigen::Vector3d & xyz_in_world, double yaw, ArmorType type, ArmorName name) const;

  // 使用世界系完整姿态和当前云台变换投影装甲板四角；Tracker 的 UVL 观测模型复用此接口。
  std::vector<cv::Point2f> reproject_armor_pose(
    const Eigen::Vector3d & xyz_in_world,
    const Eigen::Matrix3d & R_armor2world,
    ArmorType type) const;

  // 仅投影单侧灯条上下端点（左：0/3，右：1/2）并保留双精度，
  // 既避免 UVL 雅可比热点产生容器/OpenCV 分配，又消除 float32 量化在 eps=1e-6 差分中的阶梯误差。
  std::pair<Eigen::Vector2d, Eigen::Vector2d> reproject_armor_bar_pose(
    const Eigen::Vector3d & xyz_in_world,
    const Eigen::Matrix3d & R_armor2world,
    ArmorType type,
    bool is_left) const;

  double oupost_reprojection_error(Armor armor, const double & picth);

  std::vector<cv::Point2f> world2pixel(const std::vector<cv::Point3f> & worldPoints);

  // 无副作用地按指定云台 IMU 四元数将世界系 3D 点投影到图像像素坐标（供动态跟踪 ROI 计算使用）。
  std::optional<cv::Point2f> project_world_point(
    const Eigen::Vector3d & xyz_in_world,
    const Eigen::Quaterniond & q_imubody2imuabs) const;

private:
  cv::Mat camera_matrix_;
  cv::Mat distort_coeffs_;
  double fx_ = 0.0;
  double fy_ = 0.0;
  double cx_ = 0.0;
  double cy_ = 0.0;
  double k1_ = 0.0;
  double k2_ = 0.0;
  double p1_ = 0.0;
  double p2_ = 0.0;
  double k3_ = 0.0;
  Eigen::Matrix3d R_gimbal2imubody_;
  Eigen::Matrix3d R_camera2gimbal_;
  Eigen::Matrix3d R_camera2gimbal_T_;
  Eigen::Vector3d t_camera2gimbal_;
  Eigen::Vector3d t_gimbal2camera_;
  Eigen::Matrix3d R_gimbal2world_;
  Eigen::Matrix3d R_world2camera_;
  // PnP 角点对应的装甲板宽高（灯条有效长度与间距），单位为 m；
  // 默认兼容旧版大小装甲板，配置中可覆盖为 RMUC 2027 统一外框灯环中心距（0.106 x 0.091 m）。
  double lightbar_length_;
  double small_armor_width_;
  double big_armor_width_;
  std::vector<cv::Point3f> big_armor_points_;
  std::vector<cv::Point3f> small_armor_points_;
  std::array<Eigen::Vector3d, 4> big_armor_points_eigen_;
  std::array<Eigen::Vector3d, 4> small_armor_points_eigen_;

  void update_world2camera_cache() noexcept;
  Eigen::Vector2d project_camera_point_double(
    const Eigen::Vector3d & point_in_camera) const noexcept;
  cv::Point2f project_camera_point(const Eigen::Vector3d & point_in_camera) const noexcept;
  const std::array<Eigen::Vector3d, 4> & armor_points_eigen(ArmorType type) const noexcept;
  const std::vector<cv::Point3f> & armor_points(ArmorType type) const;
  // yaw 优化相对原始 PnP yaw 的最大允许修正，单位为 rad。
  double max_yaw_optimization_correction_;
  // 关闭简化 yaw 优化时保留完整姿态 PnP 结果，避免简化模型覆盖原始姿态。
  bool yaw_optimization_enabled_;
  bool pnp_physical_branch_selection_enabled_ = false;
  double pnp_reprojection_max_px_ = 1.0;
  double pnp_gravity_sigma_rad_ = 15.0 * CV_PI / 180.0;
  double pnp_gravity_weight_ = 1.0;
  double pnp_rotation_sigma_rad_ = 20.0 * CV_PI / 180.0;
  double pnp_branch_hysteresis_cost_ = 0.05;

  // 有预测姿态时，优化结果不能破坏与预测 yaw 的连续性。
  void optimize_yaw(
    Armor & armor, std::optional<double> reference_yaw = std::nullopt) const;

  double armor_reprojection_error(const Armor & armor, double yaw, const double & inclined) const;
  double SJTU_cost(
    const std::vector<cv::Point2f> & cv_refs, const std::vector<cv::Point2f> & cv_pts,
    const double & inclined) const;
};

}  // namespace auto_aim

#endif  // AUTO_AIM__SOLVER_HPP
