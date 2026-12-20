#include "src/sentry_auto_aim/options.hpp"

#include <algorithm>
#include <array>
#include <chrono>
#include <cmath>
#include <opencv2/core/utility.hpp>
#include <stdexcept>
#include <string>

#include "io/camera_config.hpp"
#include "tasks/auto_aim/yolo.hpp"
#include "tools/yaml.hpp"

using namespace std::chrono_literals;

namespace sentry
{
Options::Options()
: infer_mode(auto_aim::YoloPerformanceMode::Latency) {}

Options read_options(
    const cv::CommandLineParser & cli, int argc, char * const argv[])
{
    // OpenCV 参数解析器会忽略未知选项；运行行为统一从 YAML 读取，避免旧参数静默失效。
    constexpr std::array<const char *, 11> runtime_cli_options{
        "--show", "--enable-tx", "--enable-fire", "--debug-udp", "--debug-jsonl",
        "--record-video", "--gimbal-sweep", "--gimbal-sweep-yaw-amplitude-deg",
        "--gimbal-sweep-pitch-amplitude-deg", "--gimbal-sweep-period-s",
        "--gimbal-sweep-duration-s"};
    for (int index = 1; index < argc; ++index) {
        const std::string argument(argv[index]);
        if (argument == "--planner-mode" || argument.rfind("--planner-mode=", 0) == 0) {
            throw std::invalid_argument(
                "--planner-mode is removed; sentry_auto_aim_test uses tx_pitch_only");
        }
        const bool moved_option = std::any_of(
            runtime_cli_options.begin(), runtime_cli_options.end(),
            [&argument](const char * option) {
                const std::string prefix = std::string(option) + "=";
                return argument == option || argument.rfind(prefix, 0) == 0;
            });
        if (moved_option) {
            throw std::invalid_argument(
                "Runtime options moved to runtime.sentry_auto_aim_test in YAML; "
                "--infer-workers and --infer-mode remain available for A/B runs");
        }
    }

    Options options;
    options.config_path = cli.get<std::string>(0);
    options.yaml = tools::load(options.config_path);
    const YAML::Node runtime_root = options.yaml["runtime"];
    if (runtime_root && !runtime_root.IsMap()) {
        throw std::invalid_argument("runtime must be a YAML map");
    }
    YAML::Node runtime(YAML::NodeType::Map);
    if (runtime_root) {
        const auto configured_runtime = runtime_root["sentry_auto_aim_test"];
        if (configured_runtime) runtime = configured_runtime;
    }
    if (runtime && !runtime.IsMap()) {
        throw std::invalid_argument("runtime.sentry_auto_aim_test must be a YAML map");
    }
    const auto read_runtime_bool = [&runtime](const char * key, bool fallback) {
        const auto value = runtime[key];
        return value ? value.as<bool>() : fallback;
    };
    const auto read_runtime_string = [&runtime](const char * key, const char * fallback) {
        const auto value = runtime[key];
        return value ? value.as<std::string>() : std::string(fallback);
    };
    options.show_requested = read_runtime_bool("show", false);
    options.debug_udp = read_runtime_bool("debug_udp", false);
    options.enable_tx = read_runtime_bool("enable_tx", false);
    options.enable_fire = read_runtime_bool("enable_fire", false);
    options.debug_jsonl_path = read_runtime_string("debug_jsonl_path", "");
    options.record_video_path = read_runtime_string("record_video_path", "");
    YAML::Node sweep(YAML::NodeType::Map);
    const auto configured_sweep = runtime["gimbal_sweep"];
    if (configured_sweep) sweep = configured_sweep;
    if (!sweep.IsMap()) {
        throw std::invalid_argument(
            "runtime.sentry_auto_aim_test.gimbal_sweep must be a YAML map");
    }
    options.gimbal_sweep = sweep["enabled"] ? sweep["enabled"].as<bool>() : false;
    options.sweep_yaw_amplitude_deg = sweep["yaw_amplitude_deg"]
        ? sweep["yaw_amplitude_deg"].as<double>() : 2.0;
    options.sweep_pitch_amplitude_deg = sweep["pitch_amplitude_deg"]
        ? sweep["pitch_amplitude_deg"].as<double>() : 1.0;
    options.sweep_period_s = sweep["period_s"] ? sweep["period_s"].as<double>() : 8.0;
    options.sweep_duration_s = sweep["duration_s"]
        ? sweep["duration_s"].as<double>() : 32.0;
    const auto read_tx_ff_scale = [&options](const char * key) {
        const auto node = options.yaml[key];
        const double value = node && !node.IsNull() ? node.as<double>() : 1.0;
        if (!std::isfinite(value) || value < 0.0 || value > 1.0) {
            throw std::invalid_argument(
                std::string(key) + " must be finite and in [0, 1]");
        }
        return value;
    };
    options.tx_yaw_velocity_ff_scale =
        read_tx_ff_scale("planner_tx_yaw_velocity_ff_scale");
    options.tx_pitch_velocity_ff_scale =
        read_tx_ff_scale("planner_tx_pitch_velocity_ff_scale");
    options.tx_yaw_acceleration_ff_scale =
        read_tx_ff_scale("planner_tx_yaw_acceleration_ff_scale");
    options.tx_pitch_acceleration_ff_scale =
        read_tx_ff_scale("planner_tx_pitch_acceleration_ff_scale");
    const int worker_arg = cli.get<int>("infer-workers");
    options.infer_worker_count = worker_arg == 0
        ? (options.yaml["infer_workers"] ? options.yaml["infer_workers"].as<int>() : 1)
        : worker_arg;
    const auto mode_arg = cli.get<std::string>("infer-mode");
    options.infer_mode_name = mode_arg == "config"
        ? (options.yaml["infer_mode"]
            ? options.yaml["infer_mode"].as<std::string>() : "latency")
        : mode_arg;
    if (options.infer_worker_count < 1 || options.infer_worker_count > 3) {
        throw std::invalid_argument("--infer-workers must be in [1, 3]");
    }
    if (options.infer_mode_name == "latency") {
        options.infer_mode = auto_aim::YoloPerformanceMode::Latency;
    } else if (options.infer_mode_name == "throughput") {
        options.infer_mode = auto_aim::YoloPerformanceMode::Throughput;
    } else {
        throw std::invalid_argument("--infer-mode must be latency or throughput");
    }
    if (!options.record_video_path.empty() && options.debug_jsonl_path.empty()) {
        throw std::invalid_argument(
            "runtime.sentry_auto_aim_test.record_video_path requires debug_jsonl_path");
    }
    options.planner_tx_yaw_solver_enabled =
        options.yaml["planner_switch_preview_tx_enabled"].IsDefined() &&
        options.yaml["planner_switch_preview_tx_enabled"].as<bool>();
    options.sweep_total_duration_s = options.sweep_duration_s + kGimbalSweepYawStepHoldS;
    // 火控位依赖控制 TX；扫动仅用于禁火的云台响应观测。
    if (options.enable_fire && !options.enable_tx) {
        throw std::invalid_argument(
            "runtime.sentry_auto_aim_test.enable_fire requires enable_tx");
    }
    if (options.debug_jsonl_path.empty()) {
        throw std::invalid_argument(
            "runtime.sentry_auto_aim_test.debug_jsonl_path must be configured");
    }
    if (options.gimbal_sweep) {
        if (!options.enable_tx) {
            throw std::invalid_argument("gimbal_sweep.enabled requires enable_tx");
        }
        if (options.enable_fire) {
            throw std::invalid_argument("gimbal_sweep.enabled requires enable_fire: false");
        }
        if (options.debug_jsonl_path.empty() || options.record_video_path.empty()) {
            throw std::invalid_argument(
                "gimbal_sweep.enabled requires debug_jsonl_path and record_video_path");
        }
        if (!std::isfinite(options.sweep_yaw_amplitude_deg) ||
            options.sweep_yaw_amplitude_deg < 0.0 ||
            options.sweep_yaw_amplitude_deg > 3.0 ||
            !std::isfinite(options.sweep_pitch_amplitude_deg) ||
            options.sweep_pitch_amplitude_deg < 0.0 ||
            options.sweep_pitch_amplitude_deg > 2.0) {
            throw std::invalid_argument(
                "gimbal sweep amplitudes must be finite, yaw <= 3 deg, pitch <= 2 deg");
        }
        if (!std::isfinite(options.sweep_period_s) || options.sweep_period_s < 4.0 ||
            options.sweep_period_s > 12.0 ||
            !std::isfinite(options.sweep_duration_s) ||
            options.sweep_duration_s < 2.0 * options.sweep_period_s ||
            options.sweep_duration_s > 120.0) {
            throw std::invalid_argument(
                "gimbal sweep period must be 4-12 s and duration 2 periods to 120 s");
        }
    }

    const auto camera_configs = io::load_camera_configs(options.config_path);
    const auto yolo_backend = options.yaml["yolo_name"].as<std::string>();
    if ((options.infer_worker_count > 1 ||
        options.infer_mode == auto_aim::YoloPerformanceMode::Throughput) &&
        yolo_backend != "yolov8") {
        throw std::invalid_argument(
            "Multiple inference workers and throughput mode currently require yolo_name: yolov8");
    }
    options.camera_frame_rate_fps = camera_configs.empty()
        ? (options.yaml["frame_rate_fps"]
            ? options.yaml["frame_rate_fps"].as<double>()
            : io::kDefaultHikRobotFrameRateFps)
        : io::camera_config_for_role(camera_configs, "front").frame_rate_fps;
    if (!std::isfinite(options.camera_frame_rate_fps) ||
        options.camera_frame_rate_fps <= 0.0) {
        throw std::invalid_argument("Front camera frame rate must be positive and finite");
    }
    // 乱序等待最多给一帧名义间隔，并设上限，避免慢推理长期阻塞 Tracker。
    options.reorder_wait = std::clamp(
        std::chrono::milliseconds{static_cast<long long>(
            std::ceil(1000.0 / options.camera_frame_rate_fps))}, 1ms, 25ms);
    options.camera_exposure_ms = camera_configs.empty()
        ? options.yaml["exposure_ms"].as<double>()
        : io::camera_config_for_role(camera_configs, "front").exposure_ms;
    options.serial_send_to_image_offset_us =
        options.yaml["serial_send_to_image_microseconds"]
            ? options.yaml["serial_send_to_image_microseconds"].as<long long>() : 0LL;
    options.max_shoot_distance = options.yaml["max_shoot_distance"]
        ? options.yaml["max_shoot_distance"].as<double>() : 5.0;
    if (!std::isfinite(options.max_shoot_distance) ||
        options.max_shoot_distance <= 0.0) {
        throw std::invalid_argument("max_shoot_distance must be positive and finite");
    }
    options.fire_max_rate_hz = options.yaml["fire_max_rate_hz"]
        ? options.yaml["fire_max_rate_hz"].as<double>() : 0.0;
    options.fire_pulse_duration_ms = options.yaml["fire_pulse_duration_ms"]
        ? options.yaml["fire_pulse_duration_ms"].as<double>() : 35.0;
    if (!std::isfinite(options.fire_max_rate_hz) ||
        options.fire_max_rate_hz < 0.0 || options.fire_max_rate_hz > 30.0) {
        throw std::invalid_argument("fire_max_rate_hz must be in [0, 30]");
    }
    if (!std::isfinite(options.fire_pulse_duration_ms) ||
        options.fire_pulse_duration_ms < 5.0 || options.fire_pulse_duration_ms > 500.0) {
        throw std::invalid_argument("fire_pulse_duration_ms must be in [5, 500]");
    }
    // 固定弹速时，瞄准和规划共用该值；串口反馈仍用于诊断下位机。
    options.use_configured_aim_speed =
        options.yaml["aim_bullet_speed_mps"].IsDefined();
    options.configured_aim_speed = options.use_configured_aim_speed
        ? options.yaml["aim_bullet_speed_mps"].as<double>() : 0.0;
    if (options.use_configured_aim_speed &&
        (!std::isfinite(options.configured_aim_speed) ||
         options.configured_aim_speed < 10.0 ||
         options.configured_aim_speed > 25.0)) {
        throw std::invalid_argument("Invalid aim_bullet_speed_mps configuration");
    }
    options.aim_lateral_velocity_tau_ms =
        options.yaml["aim_lateral_velocity_tau_ms"]
            ? options.yaml["aim_lateral_velocity_tau_ms"].as<double>() : 0.0;
    return options;
}
}  // namespace sentry
