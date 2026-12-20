#ifndef AUTO_AIM__COMMAND_POLICY_HPP
#define AUTO_AIM__COMMAND_POLICY_HPP

#include <algorithm>
#include <chrono>
#include <cmath>

namespace auto_aim
{
// 角速度单位 rad/s、角加速度单位 rad/s²；缩放仅作用于最终 TX 前馈。
struct CommandFeedforward
{
    double yaw_velocity = 0.0;
    double yaw_acceleration = 0.0;
    double pitch_velocity = 0.0;
    double pitch_acceleration = 0.0;
};

struct FeedforwardScales
{
    double yaw_velocity = 1.0;
    double yaw_acceleration = 1.0;
    double pitch_velocity = 1.0;
    double pitch_acceleration = 1.0;
};

inline CommandFeedforward scale_feedforward(
    const CommandFeedforward & raw, const FeedforwardScales & scales)
{
    return {
        raw.yaw_velocity * scales.yaw_velocity,
        raw.yaw_acceleration * scales.yaw_acceleration,
        raw.pitch_velocity * scales.pitch_velocity,
        raw.pitch_acceleration * scales.pitch_acceleration};
}

inline bool feedforward_finite(const CommandFeedforward & feedforward)
{
    return std::isfinite(feedforward.yaw_velocity) &&
           std::isfinite(feedforward.yaw_acceleration) &&
           std::isfinite(feedforward.pitch_velocity) &&
           std::isfinite(feedforward.pitch_acceleration);
}

// 保留既有外层开火门的短路条件；Planner、Shooter、距离与帧年龄逐项输入。
struct FireGateInput
{
    bool gimbal_sweep = false;
    bool enable_fire = false;
    bool selected_armor = false;
    bool command_control = false;
    bool planner_control = false;
    bool planner_fire = false;
    bool shooter_fire = false;
    bool distance_ok = false;
    bool frame_fresh_at_tx = false;
};

inline bool request_fire(const FireGateInput & input)
{
    return !input.gimbal_sweep && input.enable_fire && input.selected_armor &&
           input.command_control && input.planner_control && input.planner_fire &&
           input.shooter_fire && input.distance_ok && input.frame_fresh_at_tx;
}

// 视觉侧开火脉冲限频器：按最大频率和单发脉宽切出“开-停”脉冲，兼顾拨弹盘启停延迟；
// 一旦上游门控关火（如换板提前停火或未对准），立即拉低并保留最小冷却间隔防抖动连发。
class FireRateLimiter
{
public:
    FireRateLimiter(double max_rate_hz = 0.0, double pulse_duration_ms = 35.0) noexcept
    : max_rate_hz_(max_rate_hz), pulse_duration_ms_(pulse_duration_ms)
    {
    }

    bool apply(bool raw_fire, std::chrono::steady_clock::time_point now) noexcept
    {
        if (!raw_fire) {
            pulse_active_ = false;
            return false;
        }
        if (!(max_rate_hz_ > 0.0)) return true;

        const double period_ms = 1000.0 / max_rate_hz_;
        const double effective_pulse_ms =
            std::clamp(pulse_duration_ms_, 1.0, period_ms);

        if (pulse_active_) {
            const double elapsed_ms = std::chrono::duration<double, std::milli>(
                now - last_pulse_start_).count();
            if (elapsed_ms < effective_pulse_ms) return true;
            pulse_active_ = false;
        }

        if (!has_pulse_ ||
            std::chrono::duration<double, std::milli>(
                now - last_pulse_start_).count() >= period_ms) {
            last_pulse_start_ = now;
            has_pulse_ = true;
            pulse_active_ = true;
            return true;
        }
        return false;
    }

    void reset() noexcept
    {
        has_pulse_ = false;
        pulse_active_ = false;
    }

private:
    double max_rate_hz_ = 0.0;
    double pulse_duration_ms_ = 35.0;
    bool has_pulse_ = false;
    bool pulse_active_ = false;
    std::chrono::steady_clock::time_point last_pulse_start_{};
};
}  // namespace auto_aim

#endif  // AUTO_AIM__COMMAND_POLICY_HPP
