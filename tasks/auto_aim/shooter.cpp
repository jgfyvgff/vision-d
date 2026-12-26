#include "shooter.hpp"

#include <yaml-cpp/yaml.h>

#include "tools/logger.hpp"
#include "tools/math_tools.hpp"

namespace auto_aim
{
Shooter::Shooter(
  const std::string & config_path, std::optional<bool> auto_fire_override)
: last_command_{false, false, 0, 0}
{
  auto yaml = YAML::LoadFile(config_path);
  first_tolerance_ = yaml["first_tolerance"].as<double>() / 57.3;    // degree to rad
  second_tolerance_ = yaml["second_tolerance"].as<double>() / 57.3;  // degree to rad
  judge_distance_ = yaml["judge_distance"].as<double>();
  auto_fire_ = auto_fire_override.has_value()
                 ? *auto_fire_override
                 : yaml["auto_fire"].as<bool>();
  feedback_alignment_enabled_ =
    yaml["planner_fire_feedback_alignment_enabled"].IsDefined()
      ? yaml["planner_fire_feedback_alignment_enabled"].as<bool>() : true;
}

bool Shooter::shoot(
  const io::Command & command, const auto_aim::Aimer & aimer,
  const std::list<auto_aim::Target> & targets, const Eigen::Vector3d & gimbal_pos)
{
  if (!command.control || targets.empty() || !auto_fire_) return false;

  auto target_x = targets.front().ekf_x()[0];
  auto target_y = targets.front().ekf_x()[2];
  auto tolerance = std::sqrt(tools::square(target_x) + tools::square(target_y)) > judge_distance_
                     ? second_tolerance_
                     : first_tolerance_;
  const double cmd_step_yaw =
    std::abs(tools::limit_rad(command.yaw - last_command_.yaw));
  const double tx_rx_yaw_err =
    std::abs(tools::limit_rad(gimbal_pos[0] - command.yaw));
  if (
    aimer.debug_aim_point.valid &&
    (!feedback_alignment_enabled_ ||
     (cmd_step_yaw < tolerance * 2 &&  // 此时认为 command 突变不应该射击
      tx_rx_yaw_err < tolerance)))     // 当前发送角与最新云台反馈角对准检查
  {
    last_command_ = command;
    return true;
  }

  last_command_ = command;
  return false;
}

}  // namespace auto_aim