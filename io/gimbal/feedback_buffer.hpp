#ifndef IO__GIMBAL__FEEDBACK_BUFFER_HPP
#define IO__GIMBAL__FEEDBACK_BUFFER_HPP

#include <Eigen/Geometry>
#include <chrono>
#include <cstddef>
#include <deque>
#include <optional>
#include <stdexcept>

namespace io
{
using FeedbackClock = std::chrono::steady_clock;

// 只表示主机接收时间上的插值结果；串口协议没有下位机采样时间戳。
struct MatchedGimbalPose
{
    Eigen::Quaterniond q;
    Eigen::Quaterniond q_before;
    Eigen::Quaterniond q_after;
    double interpolation_ratio = 0.0;
    double bracket_ms = 0.0;
    FeedbackClock::time_point before_at;
    FeedbackClock::time_point after_at;
};

// 调用方负责同步。容量和间隔同时受限，避免旧反馈被用于新图像。
class FeedbackBuffer
{
public:
    explicit FeedbackBuffer(
        std::size_t capacity = 256,
        std::chrono::milliseconds max_gap = std::chrono::milliseconds(100))
      : capacity_(capacity), max_gap_(max_gap)
    {
        if (capacity_ < 2 || max_gap_.count() <= 0) {
            throw std::invalid_argument("Invalid feedback buffer policy");
        }
    }

    void push(FeedbackClock::time_point received_at, const Eigen::Quaterniond & q)
    {
        if (!samples_.empty() && received_at < samples_.back().received_at) {
            throw std::invalid_argument("Feedback time moved backwards");
        }
        if (!samples_.empty() && received_at == samples_.back().received_at) {
            samples_.back().q = q.normalized();
            return;
        }
        samples_.push_back({received_at, q.normalized()});
        if (samples_.size() > capacity_) samples_.pop_front();
    }

    bool reaches(FeedbackClock::time_point image_time) const
    {
        return !samples_.empty() && samples_.back().received_at >= image_time;
    }

    bool has_sample() const { return !samples_.empty(); }

    std::optional<MatchedGimbalPose> match(
        FeedbackClock::time_point image_time, FeedbackClock::time_point now) const
    {
        if (samples_.size() < 2 || now < image_time ||
            now < samples_.back().received_at ||
            now - samples_.back().received_at > max_gap_) {
            return std::nullopt;
        }
        for (std::size_t i = 1; i < samples_.size(); ++i) {
            const auto & before = samples_[i - 1];
            const auto & after = samples_[i];
            if (!(before.received_at < image_time && image_time <= after.received_at)) {
                continue;
            }
            const auto interval = after.received_at - before.received_at;
            if (interval > max_gap_ || image_time - before.received_at > max_gap_ ||
                after.received_at - image_time > max_gap_) {
                return std::nullopt;
            }
            const double ratio =
                std::chrono::duration<double>(image_time - before.received_at).count() /
                std::chrono::duration<double>(interval).count();
            return MatchedGimbalPose{
                before.q.slerp(ratio, after.q).normalized(),
                before.q,
                after.q,
                ratio,
                std::chrono::duration<double, std::milli>(interval).count(),
                before.received_at,
                after.received_at};
        }
        return std::nullopt;
    }

    void clear() { samples_.clear(); }

private:
    struct Sample
    {
        FeedbackClock::time_point received_at;
        Eigen::Quaterniond q;
    };

    std::size_t capacity_;
    std::chrono::milliseconds max_gap_;
    std::deque<Sample> samples_;
};
}  // namespace io

#endif  // IO__GIMBAL__FEEDBACK_BUFFER_HPP
