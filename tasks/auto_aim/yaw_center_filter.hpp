#ifndef AUTO_AIM__YAW_CENTER_FILTER_HPP
#define AUTO_AIM__YAW_CENTER_FILTER_HPP

#include <algorithm>
#include <chrono>
#include <cmath>

#include "tools/math_tools.hpp"

namespace auto_aim
{
// 跨帧平滑 yaw_to_center 的输出，状态在首次调用时以当前观测初始化。
class YawCenterFilter
{
public:
  double apply(
    double observed_yaw, std::chrono::steady_clock::time_point now, double tau_s,
    double max_rate_rad_s, double feedforward_rate_rad_s = 0.0,
    double * output_rate_rad_s = nullptr)
  {
    if (!valid_) {
      valid_ = true;
      filtered_yaw_ = observed_yaw;
      filtered_rate_ = 0.0;
      time_ = now;
      if (output_rate_rad_s) *output_rate_rad_s = filtered_rate_;
      return filtered_yaw_;
    }

    const double dt = tools::delta_time(now, time_);
    time_ = now;
    if (dt <= 0.0) {
      if (output_rate_rad_s) *output_rate_rad_s = filtered_rate_;
      return filtered_yaw_;
    }

    double target_yaw = observed_yaw;
    if (tau_s > 0.0)
      target_yaw = tools::limit_rad(target_yaw + feedforward_rate_rad_s * tau_s);

    if (
      tau_s > 0.0 && dt <= 0.15 &&
      std::abs(tools::limit_rad(target_yaw - filtered_yaw_)) <= 0.5) {
      const double alpha = 1.0 - std::exp(-dt / tau_s);
      target_yaw = tools::limit_rad(
        filtered_yaw_ + alpha * tools::limit_rad(target_yaw - filtered_yaw_));
    }

    if (max_rate_rad_s > 0.0) {
      const double max_step = max_rate_rad_s * std::min(dt, 0.05);
      const double delta = tools::limit_rad(target_yaw - filtered_yaw_);
      target_yaw = tools::limit_rad(
        filtered_yaw_ + std::clamp(delta, -max_step, max_step));
    }

    const double rate = tools::limit_rad(target_yaw - filtered_yaw_) / dt;
    filtered_yaw_ = target_yaw;
    filtered_rate_ = std::isfinite(rate) ? rate : 0.0;
    if (output_rate_rad_s) *output_rate_rad_s = filtered_rate_;
    return filtered_yaw_;
  }

private:
  bool valid_ = false;
  double filtered_yaw_ = 0.0;
  double filtered_rate_ = 0.0;
  std::chrono::steady_clock::time_point time_{};
};

}  // namespace auto_aim

#endif  // AUTO_AIM__YAW_CENTER_FILTER_HPP
