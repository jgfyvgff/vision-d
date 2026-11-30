#pragma once

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <deque>
#include <iterator>
#include <optional>
#include <random>
#include <stdexcept>

namespace tools
{
// 离线二轴云台对象只拥有仿真状态，不访问设备。
// 角度用 rad，时间沿用日志中的 steady_clock。
class GimbalPlant
{
public:
    using Clock = std::chrono::steady_clock;

    struct Config
    {
        double natural_frequency_rad_s = 14.0;  // wn，rad/s；仿真扫描起点。
        double damping_ratio = 1.0;  // 无量纲阻尼比；允许 0～5。
        double max_acceleration_rad_s2 = 100.0;  // 对称角加速度限幅，rad/s²。
        double yaw_max_rate_rad_s = 2.0 * 3.14159265358979323846;  // yaw 速度上限，rad/s。
        double pitch_max_rate_rad_s = 3.14159265358979323846;  // pitch 速度上限，rad/s。
        double command_delay_s = 0.017;  // TX 发送到 Plant 应用命令的延迟，秒。
        double feedback_delay_s = 0.0;  // 反馈测量的传输延迟，秒。
        double feedback_noise_stddev_rad = 0.0;  // 反馈角高斯噪声标准差，rad。
        // 编码器角度量化步长，rad；0 表示关闭。
        double feedback_quantization_rad = 0.0;
        // 每 N 个反馈样本丢 1 个；0 表示关闭。
        std::uint64_t feedback_drop_every = 0;
        std::uint64_t random_seed = 1;  // 固定随机序列，便于重复噪声回放。
    };

    struct State
    {
        double yaw_rad = 0.0;
        double yaw_velocity_rad_s = 0.0;
        double pitch_rad = 0.0;
        double pitch_velocity_rad_s = 0.0;
    };

    struct Feedback
    {
        double yaw_rad = 0.0;
        double pitch_rad = 0.0;
        Clock::time_point source_at{};
        bool fresh = false;
    };

    explicit GimbalPlant(Config config) : config_(config), random_(config.random_seed)
    {
        validate_config();
    }

    void initialize(double yaw_rad, double pitch_rad, Clock::time_point at)
    {
        if (!std::isfinite(yaw_rad) || !std::isfinite(pitch_rad)) {
            throw std::invalid_argument("GimbalPlant initial angle must be finite");
        }
        state_ = {yaw_rad, 0.0, pitch_rad, 0.0};
        command_yaw_rad_ = yaw_rad;
        command_pitch_rad_ = pitch_rad;
        time_ = at;
        initialized_ = true;
        commands_.clear();
        history_.clear();
        history_.push_back({at, state_});
        last_feedback_.reset();
    }

    // TX 命令在计划发送时刻进入有延迟的保持队列。
    // Plant 再按仿真时间应用，避免回放帧率决定物理响应。
    void enqueue_command(
        Clock::time_point send_at, double yaw_rad, double pitch_rad)
    {
        require_initialized();
        if (!std::isfinite(yaw_rad) || !std::isfinite(pitch_rad)) {
            throw std::invalid_argument("GimbalPlant command must be finite");
        }
        const auto delay = std::chrono::duration_cast<Clock::duration>(
            std::chrono::duration<double>(config_.command_delay_s));
        Command command{send_at + delay, yaw_rad, pitch_rad};
        if (command.apply_at <= time_) {
            command_yaw_rad_ = command.yaw_rad;
            command_pitch_rad_ = command.pitch_rad;
            return;
        }
        if (commands_.size() >= 1024) {
            throw std::overflow_error("GimbalPlant command queue exceeded its bound");
        }
        const auto position = std::upper_bound(
            commands_.begin(), commands_.end(), command.apply_at,
            [](const Clock::time_point & at, const Command & queued) {
                return at < queued.apply_at;
            });
        commands_.insert(position, command);
    }

    void advance_to(Clock::time_point until)
    {
        require_initialized();
        if (until < time_) {
            throw std::invalid_argument("GimbalPlant time must be monotonic");
        }
        apply_due_commands();
        constexpr double kIntegrationStepSeconds = 0.001;
        const auto max_step = std::chrono::duration_cast<Clock::duration>(
            std::chrono::duration<double>(kIntegrationStepSeconds));
        while (time_ < until) {
            apply_due_commands();
            auto step_end = std::min(until, time_ + max_step);
            if (!commands_.empty() && commands_.front().apply_at < step_end) {
                step_end = commands_.front().apply_at;
            }
            if (step_end <= time_) {
                apply_due_commands();
                continue;
            }
            const double dt = std::chrono::duration<double>(step_end - time_).count();
            integrate_axis(
                dt, command_yaw_rad_, true, config_.yaw_max_rate_rad_s,
                state_.yaw_rad, state_.yaw_velocity_rad_s);
            integrate_axis(
                dt, command_pitch_rad_, false, config_.pitch_max_rate_rad_s,
                state_.pitch_rad, state_.pitch_velocity_rad_s);
            time_ = step_end;
            history_.push_back({time_, state_});
            prune_history();
        }
    }

    // 只返回测量角度；Planner 继续用帧间角度和时间估算反馈角速度。
    Feedback feedback_at(Clock::time_point delivered_at, std::uint64_t frame_index)
    {
        require_initialized();
        if (delivered_at > time_) {
            throw std::invalid_argument("GimbalPlant feedback cannot be from the future");
        }
        const bool drop = config_.feedback_drop_every > 0 &&
            frame_index > 1 && frame_index % config_.feedback_drop_every == 0 &&
            last_feedback_.has_value();
        if (drop) {
            auto stale = *last_feedback_;
            stale.fresh = false;
            return stale;
        }

        const auto feedback_delay = std::chrono::duration_cast<Clock::duration>(
            std::chrono::duration<double>(config_.feedback_delay_s));
        const auto source_at = delivered_at - feedback_delay;
        const State sampled = state_at(source_at);
        Feedback feedback;
        feedback.yaw_rad = quantize(add_noise(sampled.yaw_rad));
        feedback.yaw_rad = std::remainder(feedback.yaw_rad, 2.0 * kPi);
        feedback.pitch_rad = quantize(add_noise(sampled.pitch_rad));
        feedback.source_at = source_at;
        feedback.fresh = true;
        last_feedback_ = feedback;
        return feedback;
    }

    const State & state() const
    {
        require_initialized();
        return state_;
    }

    Clock::time_point time() const
    {
        require_initialized();
        return time_;
    }

    static constexpr double kPi = 3.14159265358979323846;

private:
    struct Command
    {
        Clock::time_point apply_at{};
        double yaw_rad = 0.0;
        double pitch_rad = 0.0;
    };

    struct TimedState
    {
        Clock::time_point at{};
        State state{};
    };

    void validate_config() const
    {
        const auto finite_positive = [](double value) {
            return std::isfinite(value) && value > 0.0;
        };
        if (!finite_positive(config_.natural_frequency_rad_s) ||
            config_.natural_frequency_rad_s > 100.0 ||
            !std::isfinite(config_.damping_ratio) || config_.damping_ratio < 0.0 ||
            config_.damping_ratio > 5.0 ||
            !finite_positive(config_.max_acceleration_rad_s2) ||
            !finite_positive(config_.yaw_max_rate_rad_s) ||
            !finite_positive(config_.pitch_max_rate_rad_s) ||
            !std::isfinite(config_.command_delay_s) || config_.command_delay_s < 0.0 ||
            config_.command_delay_s > 1.0 ||
            !std::isfinite(config_.feedback_delay_s) || config_.feedback_delay_s < 0.0 ||
            config_.feedback_delay_s > 1.0 ||
            !std::isfinite(config_.feedback_noise_stddev_rad) ||
            config_.feedback_noise_stddev_rad < 0.0 ||
            !std::isfinite(config_.feedback_quantization_rad) ||
            config_.feedback_quantization_rad < 0.0) {
            throw std::invalid_argument("Invalid GimbalPlant configuration");
        }
    }

    void require_initialized() const
    {
        if (!initialized_) {
            throw std::logic_error("GimbalPlant must be initialized first");
        }
    }

    void apply_due_commands()
    {
        while (!commands_.empty() && commands_.front().apply_at <= time_) {
            command_yaw_rad_ = commands_.front().yaw_rad;
            command_pitch_rad_ = commands_.front().pitch_rad;
            commands_.pop_front();
        }
    }

    void integrate_axis(
        double dt, double reference_rad, bool wrap_error, double max_rate_rad_s,
        double & angle_rad, double & velocity_rad_s) const
    {
        double error = reference_rad - angle_rad;
        if (wrap_error) error = std::remainder(error, 2.0 * kPi);
        const double requested_acceleration =
            config_.natural_frequency_rad_s * config_.natural_frequency_rad_s * error -
            2.0 * config_.damping_ratio * config_.natural_frequency_rad_s *
                velocity_rad_s;
        const double acceleration = std::clamp(
            requested_acceleration, -config_.max_acceleration_rad_s2,
            config_.max_acceleration_rad_s2);
        velocity_rad_s = std::clamp(
            velocity_rad_s + acceleration * dt, -max_rate_rad_s, max_rate_rad_s);
        // 先更新速度再积分角度，半隐式 Euler 可抑制大步长下的数值振荡。
        angle_rad += velocity_rad_s * dt;
    }

    State state_at(Clock::time_point at) const
    {
        if (history_.empty() || at <= history_.front().at) return history_.front().state;
        if (at >= history_.back().at) return history_.back().state;
        const auto next = std::lower_bound(
            history_.begin(), history_.end(), at,
            [](const TimedState & sample, const Clock::time_point & query) {
                return sample.at < query;
            });
        const auto previous = std::prev(next);
        const double span = std::chrono::duration<double>(next->at - previous->at).count();
        const double fraction = span > 0.0
            ? std::chrono::duration<double>(at - previous->at).count() / span : 0.0;
        State result;
        result.yaw_rad = previous->state.yaw_rad + fraction * std::remainder(
            next->state.yaw_rad - previous->state.yaw_rad, 2.0 * kPi);
        result.yaw_velocity_rad_s = previous->state.yaw_velocity_rad_s + fraction *
            (next->state.yaw_velocity_rad_s - previous->state.yaw_velocity_rad_s);
        result.pitch_rad = previous->state.pitch_rad + fraction *
            (next->state.pitch_rad - previous->state.pitch_rad);
        result.pitch_velocity_rad_s = previous->state.pitch_velocity_rad_s + fraction *
            (next->state.pitch_velocity_rad_s - previous->state.pitch_velocity_rad_s);
        return result;
    }

    double add_noise(double value)
    {
        if (config_.feedback_noise_stddev_rad == 0.0) return value;
        std::normal_distribution<double> noise(0.0, config_.feedback_noise_stddev_rad);
        return value + noise(random_);
    }

    double quantize(double value) const
    {
        if (config_.feedback_quantization_rad == 0.0) return value;
        return std::nearbyint(value / config_.feedback_quantization_rad) *
            config_.feedback_quantization_rad;
    }

    void prune_history()
    {
        const auto keep_after = time_ - std::chrono::seconds(2);
        while (history_.size() > 2 && history_[1].at < keep_after) {
            history_.pop_front();
        }
    }

    Config config_;
    std::mt19937_64 random_;
    State state_{};
    Clock::time_point time_{};
    double command_yaw_rad_ = 0.0;
    double command_pitch_rad_ = 0.0;
    bool initialized_ = false;
    std::deque<Command> commands_;
    std::deque<TimedState> history_;
    std::optional<Feedback> last_feedback_;
};
}  // namespace tools
