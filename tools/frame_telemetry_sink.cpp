#include "tools/frame_telemetry_sink.hpp"

#include <string>
#include <utility>

#include "tools/jsonl_recorder.hpp"
#include "tools/plotter.hpp"

namespace tools
{
namespace
{
double elapsed_ms(std::chrono::steady_clock::time_point started_at)
{
    return std::chrono::duration<double, std::milli>(
        std::chrono::steady_clock::now() - started_at).count();
}

// UDP 曲线统一按“抬头为正(+)、低头为负(-)”输出，便于在 PlotJuggler 中与 rx_feedback_pitch_deg
// 和 gimbal_pitch_deg 直接叠图对比；JSONL 原始日志字段保持右手系不变以兼容离线回放脚本。
bool should_negate_for_udp_pitch_up(const std::string & key)
{
    return key == "cmd_pitch_deg" ||
           key == "aimer_pitch_deg" ||
           key == "planner_pitch_deg" ||
           key == "planner_pitch_100ms_deg" ||
           key == "planner_target_pitch_deg" ||
           key == "planner_target_pitch_100ms_deg" ||
           key == "planner_command_target_pitch_deg" ||
           key == "cmd_pitch_vel_deg_s" ||
           key == "cmd_pitch_vel_unscaled_deg_s" ||
           key == "cmd_pitch_acc_deg_s2" ||
           key == "cmd_pitch_acc_unscaled_deg_s2" ||
           key == "planner_pitch_vel_rad_s" ||
           key == "planner_pitch_acc_rad_s2" ||
           key == "planner_tx_yaw_to_pitch_ff_deg";
}
}  // namespace

FrameTelemetrySink::FrameTelemetrySink(
    JsonlRecorder * jsonl, Plotter * plotter) noexcept
: jsonl_(jsonl), plotter_(plotter)
{
}

void FrameTelemetrySink::emit(
    nlohmann::json data,
    std::chrono::steady_clock::time_point build_started_at,
    bool record_jsonl)
{
    build_duration_ms_.push_back(elapsed_ms(build_started_at));

    if (plotter_) {
        const auto plotter_started_at = std::chrono::steady_clock::now();
        nlohmann::json curves = nlohmann::json::object();
        for (auto it = data.cbegin(); it != data.cend(); ++it) {
            // 绝对时间和结构化字段留在 JSONL，曲线只发送数值。
            if (it.key().find("_steady_ns") != std::string::npos) continue;
            if (it.value().is_boolean()) {
                curves[it.key()] = it.value().get<bool>() ? 1 : 0;
            } else if (it.value().is_number()) {
                if (should_negate_for_udp_pitch_up(it.key())) {
                    curves[it.key()] = -it.value().get<double>();
                } else {
                    curves[it.key()] = it.value();
                }
            }
        }
        plotter_->plot(std::move(curves));
        plotter_call_duration_ms_.push_back(elapsed_ms(plotter_started_at));
    }

    if (record_jsonl) {
        const auto enqueue_started_at = std::chrono::steady_clock::now();
        jsonl_->write(std::move(data));
        jsonl_enqueue_duration_ms_.push_back(elapsed_ms(enqueue_started_at));
    }
}

const std::vector<double> & FrameTelemetrySink::build_duration_ms() const noexcept
{
    return build_duration_ms_;
}

const std::vector<double> & FrameTelemetrySink::plotter_call_duration_ms() const noexcept
{
    return plotter_call_duration_ms_;
}

const std::vector<double> & FrameTelemetrySink::jsonl_enqueue_duration_ms() const noexcept
{
    return jsonl_enqueue_duration_ms_;
}
}  // namespace tools
