#include "aimer.hpp"

#include <yaml-cpp/yaml.h>

#include <cmath>
#include <stdexcept>
#include <utility>
#include <vector>

#include "tools/logger.hpp"
#include "tools/math_tools.hpp"
#include "tools/trajectory.hpp"

namespace auto_aim
{
Aimer::Aimer(const std::string & config_path)
: left_yaw_offset_(std::nullopt), right_yaw_offset_(std::nullopt)
{
  auto yaml = YAML::LoadFile(config_path);
  yaw_offset_ = yaml["yaw_offset"].as<double>() / 57.3;        // degree to rad
  pitch_offset_ = yaml["pitch_offset"].as<double>() / 57.3;    // degree to rad
  comming_angle_ = yaml["comming_angle"].as<double>() / 57.3;  // degree to rad
  leaving_angle_ = yaml["leaving_angle"].as<double>() / 57.3;  // degree to rad
  decision_speed_ = yaml["decision_speed"].as<double>();
  ballistic_resistance_ = yaml["ballistic_resistance"].IsDefined()
                            ? yaml["ballistic_resistance"].as<double>()
                            : 0.092;
  ballistic_gravity_ = yaml["ballistic_gravity"].IsDefined()
                         ? yaml["ballistic_gravity"].as<double>()
                         : 9.7833;
  if (!std::isfinite(ballistic_resistance_) || ballistic_resistance_ < 0.0 ||
      !std::isfinite(ballistic_gravity_) || ballistic_gravity_ <= 0.0) {
    throw std::invalid_argument("Invalid ballistic resistance or gravity configuration");
  }
  if (yaml["left_yaw_offset"].IsDefined() && yaml["right_yaw_offset"].IsDefined()) {
    left_yaw_offset_ = yaml["left_yaw_offset"].as<double>() / 57.3;    // degree to rad
    right_yaw_offset_ = yaml["right_yaw_offset"].as<double>() / 57.3;  // degree to rad
    tools::logger()->info("[Aimer] successfully loading shootmode");
  }
}

io::Command Aimer::aim(
  std::list<Target> targets, std::chrono::steady_clock::time_point timestamp, double bullet_speed,
  bool to_now)
{
  return aim_impl(std::move(targets), timestamp, bullet_speed, to_now, true);
}

io::Command Aimer::aim_with_explicit_speed(
  std::list<Target> targets, std::chrono::steady_clock::time_point timestamp, double bullet_speed,
  bool to_now)
{
  return aim_impl(std::move(targets), timestamp, bullet_speed, to_now, false);
}

io::Command Aimer::aim_impl(
  std::list<Target> targets, std::chrono::steady_clock::time_point timestamp, double bullet_speed,
  bool to_now, bool allow_legacy_speed_fallback)
{
  debug_prediction_dt = -1.0;
  debug_high_speed_mode = false;
  debug_delay_time = 0.0;
  debug_base_prediction_dt = -1.0;
  debug_fly_time = -1.0;
  debug_iteration_trace_size = 0;
  debug_fly_time_converged = false;
  if (targets.empty()) {
    // 目标丢失后清除旧锁，避免下一辆车继承上一次的选板 ID。
    lock_id_ = -1;
    return {false, false, 0, 0};
  }
  if (!allow_legacy_speed_fallback &&
      (!std::isfinite(bullet_speed) || bullet_speed <= 0.0)) {
    debug_aim_point.valid = false;
    return {false, false, 0, 0};
  }
  auto target = targets.front();

  // 高速标记只服务于选板策略；它不再决定一个人为指定的预测延迟。
  const auto angular_speed = std::abs(target.ekf_x()[7]);
  debug_high_speed_mode = angular_speed > decision_speed_;
  const auto aim_start = std::chrono::steady_clock::now();
  debug_delay_time = to_now ? tools::delta_time(aim_start, timestamp) : 0.0;

  // 旧调用者保留历史行为；真机显式弹速接口不会把有效低速反馈替换成 23 m/s。
  if (allow_legacy_speed_fallback && bullet_speed < 14) bullet_speed = 23;

  // timestamp 是观测时间；to_now 模式直接预测到当前实际计算时刻。
  // 不再叠加高低速固定延迟，也不在离线模式中伪造 5ms 算法耗时。
  auto future = timestamp;
  if (to_now) {
    future = aim_start;
    target.predict(future);
  }
  else {
    // 离线测试由调用方决定 timestamp 的语义，不擅自增加固定耗时。
    target.predict(future);
  }

  debug_base_prediction_dt =
    std::chrono::duration<double>(future - timestamp).count();

  // 当前时刻的瞄点仅用于估算飞行时间，不改变跨帧选板锁。
  int preview_lock_id = lock_id_;
  auto aim_point0 = choose_aim_point(target, preview_lock_id);
  debug_aim_point = aim_point0;
  if (!aim_point0.valid) {
    // tools::logger()->debug("Invalid aim_point0.");
    return {false, false, 0, 0};
  }

  Eigen::Vector3d xyz0 = aim_point0.xyza.head(3);//head(3)取前三个元素
  auto d0 = std::sqrt(xyz0[0] * xyz0[0] + xyz0[1] * xyz0[1]);//计算距离
  tools::Trajectory trajectory0(
    bullet_speed, d0, xyz0[2], ballistic_resistance_, ballistic_gravity_);
  if (trajectory0.unsolvable) {
    tools::logger()->debug(
      "[Aimer] Unsolvable trajectory0: {:.2f} {:.2f} {:.2f}", bullet_speed, d0, xyz0[2]);
    debug_aim_point.valid = false;
    return {false, false, 0, 0};
  }

  // 迭代求解飞行时间 (最多10次，收敛条件：相邻两次fly_time差 <0.001)
  bool converged = false;
  double prev_fly_time = trajectory0.fly_time;
  double final_prediction_dt = -1.0;
  tools::Trajectory current_traj = trajectory0;
  int final_lock_id = lock_id_;
  int fixed_armor_id = -1;
  int fixed_candidate_lock_id = lock_id_;
  std::vector<Target> iteration_target(10, target);  // 创建10个目标副本用于迭代预测

  // 每帧最多记录一个初始种子和十次试算；该固定缓冲只供 JSONL 诊断读取。
  const auto append_iteration_trace = [this](
      int iteration, int armor_id, int candidate_lock_id, double prediction_dt_s,
      double input_fly_time_s, double output_fly_time_s, double selected_yaw_rad,
      double selected_distance_m, bool iteration_converged) {
    if (debug_iteration_trace_size >= debug_iteration_trace.size()) return;
    auto & trace = debug_iteration_trace[debug_iteration_trace_size++];
    trace.iteration = iteration;
    trace.armor_id = armor_id;
    trace.candidate_lock_id = candidate_lock_id;
    trace.prediction_dt_ms = prediction_dt_s * 1000.0;
    trace.input_fly_time_ms = iteration == 0 ? -1.0 : input_fly_time_s * 1000.0;
    trace.output_fly_time_ms = output_fly_time_s * 1000.0;
    trace.delta_fly_time_ms = iteration == 0
      ? -1.0 : (output_fly_time_s - input_fly_time_s) * 1000.0;
    trace.selected_point_yaw_rad = selected_yaw_rad;
    trace.selected_point_distance_m = selected_distance_m;
    trace.converged = iteration_converged;
  };
  append_iteration_trace(
    0, aim_point0.armor_id, preview_lock_id, debug_base_prediction_dt, -1.0,
    trajectory0.fly_time, std::atan2(xyz0.y(), xyz0.x()) + yaw_offset_, d0, false);

  for (int iter = 0; iter < 10; ++iter) {
    const double input_fly_time = prev_fly_time;
    // 预测目标在 future + prev_fly_time 时刻的位置
    auto predict_time =
      future + std::chrono::microseconds(static_cast<int>(input_fly_time * 1e6));
    final_prediction_dt =
      std::chrono::duration<double>(predict_time - timestamp).count();
    iteration_target[iter].predict(predict_time);

    // 首轮按预测命中时刻选板；同一次飞行时间求解固定板号，
    // 只更新该板的预测位置，避免迭代中的板号变化破坏飞行时间收敛。
    AimPoint aim_point;
    if (fixed_armor_id < 0) {
      int candidate_lock_id = lock_id_;
      aim_point = choose_aim_point(iteration_target[iter], candidate_lock_id);
      if (!aim_point.valid || aim_point.armor_id < 0) {
        debug_aim_point = aim_point;
        return {false, false, 0, 0};
      }
      fixed_armor_id = aim_point.armor_id;
      fixed_candidate_lock_id = candidate_lock_id;
    } else {
      const auto predicted_armors = iteration_target[iter].armor_xyza_list();
      const auto fixed_index = static_cast<std::size_t>(fixed_armor_id);
      if (fixed_index >= predicted_armors.size()) {
        debug_aim_point.valid = false;
        return {false, false, 0, 0};
      }
      aim_point = {true, predicted_armors[fixed_index], fixed_armor_id};
    }
    debug_aim_point = aim_point;

    // 计算新弹道
    Eigen::Vector3d xyz = aim_point.xyza.head(3);
    double d = std::sqrt(xyz.x() * xyz.x() + xyz.y() * xyz.y());
    current_traj = tools::Trajectory(
      bullet_speed, d, xyz.z(), ballistic_resistance_, ballistic_gravity_);

    // 检查弹道是否可解
    if (current_traj.unsolvable) {
      tools::logger()->debug(
        "[Aimer] Unsolvable trajectory in iter {}: speed={:.2f}, d={:.2f}, z={:.2f}", iter + 1,
        bullet_speed, d, xyz.z());
      debug_aim_point.valid = false;
      return {false, false, 0, 0};
    }
    final_lock_id = fixed_candidate_lock_id;

    // 检查收敛条件
    const bool iteration_converged =
      std::abs(current_traj.fly_time - input_fly_time) < 0.001;
    append_iteration_trace(
      iter + 1, aim_point.armor_id, fixed_candidate_lock_id, final_prediction_dt,
      input_fly_time, current_traj.fly_time,
      std::atan2(xyz.y(), xyz.x()) + yaw_offset_, d, iteration_converged);
    if (iteration_converged) {
      converged = true;
      break;
    }
    prev_fly_time = current_traj.fly_time;
  }

  // 计算最终角度
  Eigen::Vector3d final_xyz = debug_aim_point.xyza.head(3);
  double yaw = std::atan2(final_xyz.y(), final_xyz.x()) + yaw_offset_;
  double pitch = -(current_traj.pitch + pitch_offset_);  //世界坐标系下pitch向上为负
  debug_prediction_dt = final_prediction_dt;
  debug_fly_time = current_traj.fly_time;
  debug_fly_time_converged = converged;
  lock_id_ = final_lock_id;
  return {true, false, yaw, pitch};
}

io::Command Aimer::aim(
  std::list<Target> targets, std::chrono::steady_clock::time_point timestamp, double bullet_speed,
  io::ShootMode shoot_mode, bool to_now)
{
  double yaw_offset;
  if (shoot_mode == io::left_shoot && left_yaw_offset_.has_value()) {
    yaw_offset = left_yaw_offset_.value();
  } else if (shoot_mode == io::right_shoot && right_yaw_offset_.has_value()) {
    yaw_offset = right_yaw_offset_.value();
  } else {
    yaw_offset = yaw_offset_;
  }//判断左右侧射击，设置偏移量

  auto command = aim(targets, timestamp, bullet_speed, to_now);
  command.yaw = command.yaw - yaw_offset_ + yaw_offset;

  return command;
}

AimPoint Aimer::preview_aim_point(const Target & target, int & preview_lock_id) const
{
  return choose_aim_point(target, preview_lock_id);
}

AimPoint Aimer::choose_aim_point(const Target & target, int & lock_id) const
{
  Eigen::VectorXd ekf_x = target.ekf_x();
  std::vector<Eigen::Vector4d> armor_xyza_list = target.armor_xyza_list();
  auto armor_num = armor_xyza_list.size();
  // 同济原版在首次捕获时直接瞄准当前观测板，但不提前建立低速跨帧锁。
  if (!target.jumped) {
    return {true, armor_xyza_list[0], 0};
  }

  // 整车旋转中心的球坐标yaw
  auto center_yaw = std::atan2(ekf_x[2], ekf_x[0]);

  // 如果delta_angle为0，则该装甲板中心和整车中心的连线在世界坐标系的xy平面过原点
  std::vector<double> delta_angle_list;
  for (int i = 0; i < armor_num; i++) {
    auto delta_angle = tools::limit_rad(armor_xyza_list[i][3] - center_yaw);
    delta_angle_list.emplace_back(delta_angle);
  }

  // 不考虑小陀螺
  // x[7] 是角速度，x[8] 是旋转半径；低速时使用普通装甲板选择策略。
  if (std::abs(ekf_x[7]) <= decision_speed_ && target.name != ArmorName::outpost) {
    // 选择在可射击范围内的装甲板
    std::vector<int> id_list;
    for (int i = 0; i < armor_num; i++) {
      if (std::abs(delta_angle_list[i]) > 60 / 57.3) continue;
      id_list.push_back(i);
    }
    // 绝无可能
    if (id_list.empty()) {
      tools::logger()->warn("Empty id list!");
      return {false, armor_xyza_list[0], -1};
    }

    // 锁定模式：防止在两个都呈45度的装甲板之间来回切换
    if (id_list.size() > 1) {
      int id0 = id_list[0], id1 = id_list[1];

      // 未处于锁定模式时，选择delta_angle绝对值较小的装甲板，进入锁定模式
      if (lock_id != id0 && lock_id != id1)
        lock_id = (std::abs(delta_angle_list[id0]) < std::abs(delta_angle_list[id1])) ? id0 : id1;

      return {true, armor_xyza_list[lock_id], lock_id};
    }

    // 只有一块板可选时退出双板锁；再次出现两块候选时按角度重新选择。
    lock_id = -1;
    return {true, armor_xyza_list[id_list[0]], id_list[0]};
  }

  double coming_angle, leaving_angle;
  if (target.name == ArmorName::outpost) {
    coming_angle = 70 / 57.3;
    leaving_angle = 30 / 57.3;
  } else {
    coming_angle = comming_angle_;
    leaving_angle = leaving_angle_;
  }

  // 在小陀螺时，一侧的装甲板不断出现，另一侧的装甲板不断消失，显然前者被打中的概率更高
  for (int i = 0; i < armor_num; i++) {
    if (std::abs(delta_angle_list[i]) > coming_angle) continue;
    if (ekf_x[7] > 0 && delta_angle_list[i] < leaving_angle)
      return {true, armor_xyza_list[i], i};
    if (ekf_x[7] < 0 && delta_angle_list[i] > -leaving_angle)
      return {true, armor_xyza_list[i], i};
  }

  return {false, armor_xyza_list[0], -1};
}

}  // namespace auto_aim
