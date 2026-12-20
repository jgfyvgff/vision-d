#ifndef SENTRY_AUTO_AIM__OPTIONS_HPP
#define SENTRY_AUTO_AIM__OPTIONS_HPP

#include <chrono>
#include <string>
#include <yaml-cpp/yaml.h>

namespace auto_aim
{
enum class YoloPerformanceMode;
}

namespace cv
{
class CommandLineParser;
}

namespace sentry
{
inline constexpr double kGimbalSweepYawStepHoldS = 2.0;

// 真机入口的启动配置快照。加载阶段统一校验；运行中只读取，不修改 YAML 或设备参数。
struct Options
{
    Options();

    std::string config_path;
    YAML::Node yaml;
    bool show_requested = false;
    bool debug_udp = false;
    bool enable_tx = false;
    bool enable_fire = false;
    std::string debug_jsonl_path;
    std::string record_video_path;
    int infer_worker_count = 1;
    std::string infer_mode_name;
    auto_aim::YoloPerformanceMode infer_mode;
    bool planner_tx_yaw_solver_enabled = false;

    // 前馈缩放只作用于最终 TX，范围 [0, 1]，缺省 1 保持原发送行为。
    double tx_yaw_velocity_ff_scale = 1.0;
    double tx_pitch_velocity_ff_scale = 1.0;
    double tx_yaw_acceleration_ff_scale = 1.0;
    double tx_pitch_acceleration_ff_scale = 1.0;

    bool gimbal_sweep = false;
    // 扫动幅度单位为度，时间单位为秒；扫动始终禁止开火。
    double sweep_yaw_amplitude_deg = 2.0;
    double sweep_pitch_amplitude_deg = 1.0;
    double sweep_period_s = 8.0;
    double sweep_duration_s = 32.0;
    double sweep_total_duration_s = 0.0;

    // 帧率、曝光和反馈时间偏移共同定义采集到反馈的时间基准。
    double camera_frame_rate_fps = 0.0;
    std::chrono::milliseconds reorder_wait{0};
    double camera_exposure_ms = 0.0;
    long long serial_send_to_image_offset_us = 0;
    double max_shoot_distance = 0.0;
    double fire_max_rate_hz = 0.0;
    double fire_pulse_duration_ms = 35.0;
    bool use_configured_aim_speed = false;
    double configured_aim_speed = 0.0;
    double aim_lateral_velocity_tau_ms = 0.0;
};

// 仅解析并校验启动参数；遇到非法组合时抛异常，设备尚未创建。
Options read_options(
    const cv::CommandLineParser & cli, int argc, char * const argv[]);
}  // namespace sentry

#endif  // SENTRY_AUTO_AIM__OPTIONS_HPP
