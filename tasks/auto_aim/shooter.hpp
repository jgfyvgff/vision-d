#ifndef AUTO_AIM__SHOOTER_HPP
#define AUTO_AIM__SHOOTER_HPP

#include <optional>
#include <string>

#include "io/command.hpp"
#include "tasks/auto_aim/aimer.hpp"

namespace auto_aim
{
class Shooter
{
public:
  // 有命令行覆盖值时优先使用；未提供时沿用 YAML，兼容其他旧入口。
  Shooter(
    const std::string & config_path,
    std::optional<bool> auto_fire_override = std::nullopt);

  bool shoot(
    const io::Command & command, const auto_aim::Aimer & aimer,
    const std::list<auto_aim::Target> & targets, const Eigen::Vector3d & gimbal_pos);

private:
  io::Command last_command_;
  double judge_distance_;
  double first_tolerance_;
  double second_tolerance_;
  bool auto_fire_;
  bool feedback_alignment_enabled_ = true;
};
}  // namespace auto_aim

#endif  // AUTO_AIM__SHOOTER_HPP