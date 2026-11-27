#ifndef AUTO_AIM__AIM_LATERAL_VELOCITY_FILTER_HPP
#define AUTO_AIM__AIM_LATERAL_VELOCITY_FILTER_HPP

#include <Eigen/Core>

#include <chrono>
#include <cmath>
#include <cstdint>
#include <optional>
#include <stdexcept>

#include "target.hpp"

namespace auto_aim
{

// 主线程独占的瞄准预测速度滤波器；仅改变返回副本的水平速度，不触碰 Tracker 后验。
// 时间常数单位 ms，0 表示关闭，合法范围 [0, 500]。板号变化不重置，以覆盖换板后的短时回摆。
class AimLateralVelocityFilter
{
public:
    explicit AimLateralVelocityFilter(double tau_ms) : tau_s_(tau_ms / 1000.0)
    {
        if (!std::isfinite(tau_ms) || tau_ms < 0.0 || tau_ms > 500.0) {
            throw std::invalid_argument("Invalid aim_lateral_velocity_tau_ms configuration");
        }
    }

    Target apply(
        const Target & target, std::chrono::steady_clock::time_point timestamp,
        std::uint64_t generation)
    {
        if (tau_s_ == 0.0) return target;

        const Eigen::VectorXd x = target.ekf_x();
        const Eigen::Vector2d center(x[0], x[2]);
        const Eigen::Vector2d velocity(x[1], x[3]);
        const double distance = center.norm();
        if (!center.allFinite() || !velocity.allFinite() || distance <= 1e-3) {
            reset();
            return target;
        }

        const Eigen::Vector2d radial = center / distance;
        const Eigen::Vector2d tangent(-radial.y(), radial.x());
        const double radial_speed = velocity.dot(radial);
        const double lateral_speed = velocity.dot(tangent);
        const double dt = last_timestamp_
            ? std::chrono::duration<double>(timestamp - *last_timestamp_).count() : 0.0;

        // 新目标、时间倒退或长时间无有效帧时，旧速度不再可用于当前目标。
        if (!last_timestamp_ || generation != last_generation_ || dt <= 0.0 || dt > 0.15) {
            filtered_lateral_speed_ = lateral_speed;
        } else {
            const double alpha = -std::expm1(-dt / tau_s_);
            filtered_lateral_speed_ += alpha * (lateral_speed - filtered_lateral_speed_);
        }
        last_timestamp_ = timestamp;
        last_generation_ = generation;

        // 径向速度保留弹道距离提前量，只抑制由观测更新带来的横向速度短时摆动。
        const Eigen::Vector2d prediction_velocity =
            radial_speed * radial + filtered_lateral_speed_ * tangent;
        return target.with_prediction_planar_velocity(
            prediction_velocity.x(), prediction_velocity.y());
    }

    void reset()
    {
        last_timestamp_.reset();
        filtered_lateral_speed_ = 0.0;
    }

private:
    double tau_s_ = 0.0;
    std::optional<std::chrono::steady_clock::time_point> last_timestamp_;
    std::uint64_t last_generation_ = 0;
    double filtered_lateral_speed_ = 0.0;
};

}  // namespace auto_aim

#endif  // AUTO_AIM__AIM_LATERAL_VELOCITY_FILTER_HPP
