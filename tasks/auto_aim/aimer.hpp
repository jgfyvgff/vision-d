#ifndef AUTO_AIM__AIMER_HPP
#define AUTO_AIM__AIMER_HPP

#include <Eigen/Dense>
#include <array>
#include <chrono>
#include <cstddef>
#include <list>

#include "io/command.hpp"
#include "io/shoot_mode.hpp"
#include "target.hpp"
#include "yaw_center_filter.hpp"

namespace auto_aim
{

struct AimPoint
{
  bool valid;
  Eigen::Vector4d xyza;
  // 对应 Target::armor_xyza_list() 的下标，用于调试装甲板切换。
  int armor_id = -1;
};

// 单帧 Aimer 飞行时间迭代的记录；iteration=0 表示初始飞行时间种子。
struct AimerIterationTrace
{
  int iteration = -1;
  int armor_id = -1;
  int candidate_lock_id = -1;
  double prediction_dt_ms = -1.0;
  double input_fly_time_ms = -1.0;
  double output_fly_time_ms = -1.0;
  double delta_fly_time_ms = -1.0;
  double selected_point_yaw_rad = 0.0;
  double selected_point_distance_m = 0.0;
  bool converged = false;
};

class Aimer
{
public:
  AimPoint debug_aim_point;
  // Aimer 最终瞄准点相对于当前检测时刻的预测时间，单位：秒。
  double debug_prediction_dt = -1.0;
  // 记录本帧是否进入小陀螺/高速选板分支，避免将分析器的 spin 分类与 Aimer 模式混淆。
  bool debug_high_speed_mode = false;
  // 从观测时间到 Aimer 开始计算的实测延迟，单位：秒。
  // 该值不再来自高低速固定配置。
  double debug_delay_time = 0.0;
  double debug_base_prediction_dt = -1.0;
  double debug_fly_time = -1.0;
  // 固定容量覆盖初始种子和最多 10 次迭代，避免实时瞄准路径动态分配。
  std::array<AimerIterationTrace, 11> debug_iteration_trace{};
  std::size_t debug_iteration_trace_size = 0;
  bool debug_fly_time_converged = false;

  explicit Aimer(const std::string & config_path);
  io::Command aim(
    std::list<Target> targets, std::chrono::steady_clock::time_point timestamp, double bullet_speed,
    bool to_now = true);

  // 真机入口使用此接口，按传入弹速计算，不触发旧调用路径的默认弹速替换。
  // bullet_speed 必须是有限且大于 0 的速度，单位为 m/s。
  io::Command aim_with_explicit_speed(
    std::list<Target> targets, std::chrono::steady_clock::time_point timestamp, double bullet_speed,
    bool to_now = true);
  // 仅更新调用方持有的预测锁；规划未来选板时不会改变真实 Aimer 的跨帧锁。
  AimPoint preview_aim_point(const Target & target, int & preview_lock_id) const;

  io::Command aim(
    std::list<Target> targets, std::chrono::steady_clock::time_point timestamp, double bullet_speed,
    io::ShootMode shoot_mode, bool to_now = true);

private:
  io::Command aim_impl(
    std::list<Target> targets, std::chrono::steady_clock::time_point timestamp, double bullet_speed,
    bool to_now, bool allow_legacy_speed_fallback);

  double yaw_offset_;
  std::optional<double> left_yaw_offset_, right_yaw_offset_;
  double pitch_offset_;
  double comming_angle_;
  double leaving_angle_;
  // 二次空气阻力系数 k（1/m）与重力加速度（m/s²），与弹道反解使用同一配置。
  double ballistic_resistance_ = 0.092;
  double ballistic_gravity_ = 9.7833;
  // 跨帧选板锁只由本帧最终有效的预测结果更新。
  int lock_id_ = -1;
  bool high_speed_mode_ = false;
  double decision_speed_;

  // 重装：yaw 对准整车旋转中心，pitch 仍使用装甲板瞄准点。
  bool yaw_to_center_ = false;
  double yaw_center_tau_ = 0.03;
  double yaw_center_max_rate_ = 120.0 / 57.3;
  YawCenterFilter yaw_center_filter_;

  AimPoint choose_aim_point(
    const Target & target, int & lock_id, bool use_high_speed_mode) const;
};

}  // namespace auto_aim

#endif  // AUTO_AIM__AIMER_HPP
