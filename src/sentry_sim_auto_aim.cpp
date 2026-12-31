#include <fmt/core.h>
#include <yaml-cpp/yaml.h>

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdlib>
#include <exception>
#include <memory>
#include <nlohmann/json.hpp>
#include <opencv2/opencv.hpp>
#include <optional>
#include <string>
#include <thread>
#include <utility>

#include "io/talos_sim/talos_sim_client.hpp"
#include "src/sentry_auto_aim/aim_pipeline.hpp"
#include "src/sentry_auto_aim/frame_policy.hpp"
#include "tasks/auto_aim/control/command_policy.hpp"
#include "tasks/auto_aim/debug/debug_view.hpp"
#include "tasks/auto_aim/yolo.hpp"
#include "tools/async_debug_display.hpp"
#include "tools/async_video_recorder.hpp"
#include "tools/clock.hpp"
#include "tools/exiter.hpp"
#include "tools/img_tools.hpp"
#include "tools/jsonl_recorder.hpp"
#include "tools/logger.hpp"
#include "tools/math_tools.hpp"
#include "tools/plotter.hpp"

using namespace std::chrono_literals;

namespace
{
constexpr double kRadToDeg = 180.0 / CV_PI;

const std::string kCliKeys =
  "{help h usage ? |                          | 输出命令行参数说明}"
  "{no-show        | false                    | 关闭 OpenCV 调试可视化窗口}"
  "{no-tx          | false                    | 仅观测，不向模拟器发送云台控制指令}"
  "{no-fire        | false                    | 仅跟瞄，不向模拟器发送开火建议}"
  "{aimer-direct   | false                    | 跳过 Planner TX MPC，直接下发 Aimer 目标角}"
  "{udp            | false                    | 开启 PlotJuggler UDP 9870 曲线推送}"
  "{jsonl          |                          | 可选逐帧诊断 JSONL 输出路径}"
  "{record         |                          | 可选原始画面录制 AVI 输出路径}"
  "{bullet-speed   | 0                        | 覆盖弹速(m/s)，0 表示读取 YAML}"
  "{max-frames     | 0                        | 最大处理帧数，0 表示不限}"
  "{@config-path   | configs/sim_daedalus.yaml | 仿真 YAML 配置路径}";

struct SimRuntimeOptions
{
  std::string config_path;
  bool enable_tx = true;
  bool enable_fire = true;
  bool show_requested = true;
  bool debug_udp = false;
  bool use_aimer_direct = false;
  std::string debug_jsonl_path;
  std::string record_video_path;
  double bullet_speed_mps = 25.0;
  double max_shoot_distance = 8.0;
  double aim_lateral_velocity_tau_ms = 100.0;
  bool use_configured_aim_speed = true;
  double configured_aim_speed = 25.0;
  bool dynamic_roi = false;
  int dynamic_roi_miss_fallback = 2;
  int track_input_size = 416;
  int max_frames = 0;
};

SimRuntimeOptions load_sim_options(const cv::CommandLineParser & cli)
{
  SimRuntimeOptions opts;
  opts.config_path = cli.get<std::string>("@config-path");
  const auto yaml = YAML::LoadFile(opts.config_path);

  if (const auto runtime = yaml["runtime"]; runtime && runtime["sentry_sim_auto_aim"]) {
    const auto sim = runtime["sentry_sim_auto_aim"];
    if (sim["enable_tx"]) opts.enable_tx = sim["enable_tx"].as<bool>();
    if (sim["enable_fire"]) opts.enable_fire = sim["enable_fire"].as<bool>();
    if (sim["show"]) opts.show_requested = sim["show"].as<bool>();
    if (sim["debug_udp"]) opts.debug_udp = sim["debug_udp"].as<bool>();
    if (sim["use_aimer_direct"]) opts.use_aimer_direct = sim["use_aimer_direct"].as<bool>();
    if (sim["debug_jsonl_path"]) opts.debug_jsonl_path = sim["debug_jsonl_path"].as<std::string>();
    if (sim["record_video_path"]) {
      opts.record_video_path = sim["record_video_path"].as<std::string>();
    }
    if (sim["bullet_speed_mps"]) opts.bullet_speed_mps = sim["bullet_speed_mps"].as<double>();
  }

  if (yaml["max_shoot_distance"]) {
    opts.max_shoot_distance = yaml["max_shoot_distance"].as<double>();
  }
  if (yaml["aim_lateral_velocity_tau_ms"]) {
    opts.aim_lateral_velocity_tau_ms = yaml["aim_lateral_velocity_tau_ms"].as<double>();
  }
  if (yaml["aim_bullet_speed_mps"]) {
    opts.use_configured_aim_speed = true;
    opts.configured_aim_speed = yaml["aim_bullet_speed_mps"].as<double>();
    opts.bullet_speed_mps = opts.configured_aim_speed;
  }
  if (yaml["rm2027_pose_dynamic_roi"]) {
    opts.dynamic_roi = yaml["rm2027_pose_dynamic_roi"].as<bool>();
  }
  if (yaml["rm2027_pose_dynamic_roi_miss_fallback"]) {
    opts.dynamic_roi_miss_fallback =
      std::max(1, yaml["rm2027_pose_dynamic_roi_miss_fallback"].as<int>());
  }
  if (yaml["rm2027_pose_input_size"]) {
    opts.track_input_size = std::max(256, yaml["rm2027_pose_input_size"].as<int>());
  }

  if (cli.get<bool>("no-show")) opts.show_requested = false;
  if (cli.get<bool>("no-tx")) opts.enable_tx = false;
  if (cli.get<bool>("no-fire")) opts.enable_fire = false;
  if (cli.get<bool>("aimer-direct")) opts.use_aimer_direct = true;
  if (cli.get<bool>("udp")) opts.debug_udp = true;
  if (const auto jsonl = cli.get<std::string>("jsonl"); !jsonl.empty()) {
    opts.debug_jsonl_path = jsonl;
  }
  if (const auto record = cli.get<std::string>("record"); !record.empty()) {
    opts.record_video_path = record;
  }
  if (const double speed_override = cli.get<double>("bullet-speed"); speed_override > 0.0) {
    opts.bullet_speed_mps = speed_override;
    opts.configured_aim_speed = speed_override;
    opts.use_configured_aim_speed = true;
  }
  opts.max_frames = cli.get<int>("max-frames");
  return opts;
}

void warn_if_camera_matrix_differs(
  const io::talos_sim::CameraInfo & sim_cam, const std::string & config_path)
{
  if (sim_cam.width == 0 || sim_cam.height == 0 || sim_cam.fx <= 0.0) return;
  const auto yaml = YAML::LoadFile(config_path);
  if (!yaml["camera_matrix"]) return;
  const auto mat = yaml["camera_matrix"].as<std::vector<double>>();
  if (mat.size() != 9) return;
  const double dfx = std::abs(mat[0] - sim_cam.fx);
  const double dfy = std::abs(mat[4] - sim_cam.fy);
  const double dcx = std::abs(mat[2] - sim_cam.cx);
  const double dcy = std::abs(mat[5] - sim_cam.cy);
  if (dfx > 2.0 || dfy > 2.0 || dcx > 2.0 || dcy > 2.0) {
    tools::logger()->warn(
      "[SimAutoAim] YAML camera_matrix (fx={:.2f}, fy={:.2f}, cx={:.1f}, cy={:.1f}) "
      "differs from Daedalus CameraInfo ({}x{}, fx={:.2f}, fy={:.2f}, cx={:.1f}, cy={:.1f}).",
      mat[0], mat[4], mat[2], mat[5], sim_cam.width, sim_cam.height,
      sim_cam.fx, sim_cam.fy, sim_cam.cx, sim_cam.cy);
  }
}

void draw_sim_hud(
  cv::Mat & debug_image,
  double fps,
  bool auto_aim_enabled,
  bool enable_tx,
  bool enable_fire,
  bool use_aimer_direct,
  const sentry::TrackingFrame & tracking,
  const io::talos_sim::GimbalAnglesRad & cur_angles,
  const io::Command & command,
  double target_distance)
{
  const double cur_yaw_deg = cur_angles.yaw_rad * kRadToDeg;
  const double cur_pitch_up_deg = cur_angles.pitch_up_rad * kRadToDeg;
  const double cmd_yaw_deg = command.yaw * kRadToDeg;
  const double cmd_pitch_up_deg =
    (command.control ? -command.pitch : command.pitch) * kRadToDeg;
  const double yaw_err_deg =
    command.control ? tools::limit_rad(command.yaw - cur_angles.yaw_rad) * kRadToDeg : 0.0;
  const double pitch_err_deg =
    command.control ? (cmd_pitch_up_deg - cur_pitch_up_deg) : 0.0;

  // render_debug_view 在 (10, 30) 写第一行，这里从 y=56 往下叠仿真状态
  tools::draw_text(
    debug_image,
    fmt::format(
      "FPS={:.1f} F5={} TX={} FIRE={} CTRL={} det(A={},L={}) dist={:.2f}m",
      fps, auto_aim_enabled ? "ON" : "OFF", enable_tx ? "ON" : "OFF",
      enable_fire ? "ON" : "OFF", use_aimer_direct ? "AIMER" : "PLANNER",
      tracking.detected_armor_count, tracking.detected_lightbar_count,
      target_distance >= 0.0 ? target_distance : 0.0),
    {10, 56}, {0, 255, 255}, 0.55, 1);

  tools::draw_text(
    debug_image,
    fmt::format(
      "CUR yaw={:+.2f} pitch={:+.2f} | CMD yaw={:+.2f} pitch={:+.2f} | ERR ({:+.2f}, {:+.2f})deg",
      cur_yaw_deg, cur_pitch_up_deg, cmd_yaw_deg, cmd_pitch_up_deg, yaw_err_deg, pitch_err_deg),
    {10, 80}, {200, 255, 200}, 0.52, 1);

  if (!tracking.targets.empty()) {
    const auto x = tracking.targets.front().ekf_x();
    tools::draw_text(
      debug_image,
      fmt::format(
        "EKF c=({:.2f},{:.2f},{:.2f}) v=({:+.2f},{:+.2f}) wz={:+.2f}rad/s r={:.3f} l={:+.3f} h={:+.3f}",
        x[0], x[2], x[4], x[1], x[3], x[7], x[8], x[9], x[10]),
      {10, 104}, {180, 220, 255}, 0.50, 1);
  }

  tools::draw_text(
    debug_image,
    "Keys: [f] fire  [p] planner/aimer  [q/Esc] quit   (Daedalus: F5 auto-aim)",
    {10, debug_image.rows - 14}, {220, 220, 220}, 0.48, 1);
}

int run(int argc, char * argv[])
{
  tools::Exiter exiter;
  cv::CommandLineParser cli(argc, argv, kCliKeys);
  if (cli.has("help")) {
    cli.printMessage();
    return 0;
  }
  if (!cli.check()) {
    cli.printErrors();
    return 2;
  }

  auto opts = load_sim_options(cli);
  const bool display_available =
    std::getenv("DISPLAY") != nullptr || std::getenv("WAYLAND_DISPLAY") != nullptr;
  const bool show = opts.show_requested && display_available;
  if (opts.show_requested && !display_available) {
    tools::logger()->warn("[SimAutoAim] No display found; OpenCV debug window disabled.");
  }

  tools::logger()->info(
    "[SimAutoAim] Loading config={} bullet_speed={:.1f}m/s tx={} fire={} mode={}",
    opts.config_path, opts.bullet_speed_mps, opts.enable_tx, opts.enable_fire,
    opts.use_aimer_direct ? "aimer_direct" : "planner_tx_mpc");

  auto_aim::YOLO yolo(opts.config_path, false, auto_aim::YoloPerformanceMode::Latency);
  sentry::AimPipeline aim_core(
    opts.config_path, opts.aim_lateral_velocity_tau_ms, true, false,
    opts.debug_udp || !opts.debug_jsonl_path.empty());

  std::unique_ptr<tools::Plotter> plotter;
  if (opts.debug_udp) plotter = std::make_unique<tools::Plotter>();
  std::unique_ptr<tools::JsonlRecorder> jsonl;
  if (!opts.debug_jsonl_path.empty()) {
    jsonl = std::make_unique<tools::JsonlRecorder>(opts.debug_jsonl_path);
  }
  std::unique_ptr<tools::AsyncVideoRecorder> video_recorder;
  std::unique_ptr<tools::AsyncDebugDisplay> debug_display;
  if (show) {
    debug_display = std::make_unique<tools::AsyncDebugDisplay>(33ms);
  }

  tools::logger()->info("[SimAutoAim] Connecting to Daedalus Talos shared memory...");
  std::optional<io::talos_sim::TalosSimClient> client;
  while (!exiter.exit() && !client) {
    std::string err;
    client = io::talos_sim::TalosSimClient::connect(&err);
    if (!client) {
      tools::logger()->warn("[SimAutoAim] Waiting for Daedalus ({})", err);
      std::this_thread::sleep_for(500ms);
    }
  }
  if (!client) return 0;

  const auto sim_cam = client->camera_info();
  tools::logger()->info(
    "[SimAutoAim] Connected to Daedalus ({}x{}, fx={:.2f}, fy={:.2f}, cx={:.1f}, cy={:.1f}). "
    "Press F5 in Daedalus to enable closed-loop auto-aim.",
    sim_cam.width, sim_cam.height, sim_cam.fx, sim_cam.fy, sim_cam.cx, sim_cam.cy);
  warn_if_camera_matrix_differs(sim_cam, opts.config_path);

  // 丢弃建连前残留在共享内存中的陈旧帧，确保从最新同步帧启动。
  (void)client->recv_synchronized_frame();

  io::talos_sim::SimFeedbackEstimator feedback_estimator;
  const sentry::AimingSpeedConfig speed_config{
    opts.use_configured_aim_speed, opts.configured_aim_speed};

  std::uint64_t processed_frames = 0;
  std::uint64_t detected_frames = 0;
  std::uint64_t tracking_frames = 0;
  std::uint64_t fire_frames = 0;
  std::uint64_t frames_in_window = 0;
  double current_fps = 0.0;
  auto last_log_at = std::chrono::steady_clock::now();
  bool prev_auto_aim_enabled = false;
  std::optional<auto_aim::Target> last_track_target;
  int roi_miss_streak = 0;
  std::uint64_t roi_frames = 0;

  while (!exiter.exit()) {
    if (opts.max_frames > 0 && processed_frames >= static_cast<std::uint64_t>(opts.max_frames)) {
      break;
    }

    if (!client->is_producer_alive()) {
      aim_core.reset_tx_yaw();
      feedback_estimator.reset();
      std::this_thread::sleep_for(100ms);
      continue;
    }

    const auto frame_opt = client->recv_synchronized_frame();
    if (!frame_opt) {
      std::this_thread::sleep_for(500us);
      continue;
    }
    const auto & frame = *frame_opt;
    if (frame.bgr.empty()) continue;

    if (!opts.record_video_path.empty() && !video_recorder) {
      video_recorder =
        std::make_unique<tools::AsyncVideoRecorder>(opts.record_video_path, frame.bgr.size());
    }
    if (video_recorder) {
      video_recorder->submit(frame.bgr);
    }

    if (!frame.auto_aim_enabled || !prev_auto_aim_enabled) {
      aim_core.reset_tx_yaw();
    }
    prev_auto_aim_enabled = frame.auto_aim_enabled;

    const auto q_gimbal = io::talos_sim::quaternion_from_pose(frame.gimbal);
    const auto feedback = feedback_estimator.update(
      q_gimbal, frame.received_at, static_cast<float>(opts.bullet_speed_mps), 1,
      frame.sim_timestamp_ns);

    const auto detect_started_at = std::chrono::steady_clock::now();
    std::optional<cv::Rect> active_dynamic_roi;
    if (opts.dynamic_roi && last_track_target &&
        roi_miss_streak < opts.dynamic_roi_miss_fallback) {
      auto pred_target = *last_track_target;
      pred_target.predict(frame.received_at);
      const auto x = pred_target.ekf_x();
      const double pred_dist = std::hypot(x[0], x[2]);
      if (std::isfinite(pred_dist) && pred_dist >= 1.5) {
        const auto uv_opt = aim_core.solver().project_world_point(
          Eigen::Vector3d(x[0], x[2], x[4]), feedback.matched_pose.q);
        if (uv_opt && std::isfinite(uv_opt->x) && std::isfinite(uv_opt->y)) {
          const int crop_side = (pred_dist >= 2.8)
                                  ? opts.track_input_size
                                  : std::max(opts.track_input_size, 544);
          const int w = std::min(crop_side, frame.bgr.cols);
          const int h = std::min(crop_side, frame.bgr.rows);
          const int rx = std::clamp(
            static_cast<int>(std::lround(uv_opt->x)) - w / 2, 0, frame.bgr.cols - w);
          const int ry = std::clamp(
            static_cast<int>(std::lround(uv_opt->y)) - h / 2, 0, frame.bgr.rows - h);
          active_dynamic_roi = cv::Rect(rx, ry, w, h);
        }
      }
    }

    auto detected_armors = active_dynamic_roi
      ? yolo.detect_in_roi(frame.bgr, *active_dynamic_roi, static_cast<int>(frame.seq))
      : yolo.detect(frame.bgr, static_cast<int>(frame.seq));
    if (active_dynamic_roi) {
      ++roi_frames;
      if (detected_armors.empty()) {
        ++roi_miss_streak;
      } else {
        roi_miss_streak = 0;
      }
    } else if (!detected_armors.empty()) {
      roi_miss_streak = 0;
    }
    auto detected_lightbars = yolo.detect_lightbars(frame.bgr);
    const double detect_ms = tools::duration_ms(std::chrono::steady_clock::now() - detect_started_at);

    auto tracking = aim_core.track(
      std::move(detected_armors), std::move(detected_lightbars),
      frame.received_at, feedback.matched_pose);
    if (!tracking.targets.empty() && tracking.tracker_state != "lost") {
      last_track_target = tracking.targets.front();
    } else {
      last_track_target.reset();
      roi_miss_streak = 0;
    }

    auto aiming = aim_core.plan(
      tracking, frame.received_at, feedback.gimbal_state, speed_config);

    double target_distance = -1.0;
    if (!tracking.targets.empty()) {
      const auto x = tracking.targets.front().ekf_x();
      target_distance = std::hypot(x[0], x[2]);
    }

    io::Command final_cmd = aiming.command;
    if (opts.use_aimer_direct && aiming.aimer_command.control) {
      final_cmd = aiming.aimer_command;
    }

    const bool frame_fresh_at_tx =
      std::chrono::steady_clock::now() - frame.received_at <= sentry::kMaxFrameAge;
    if (!frame_fresh_at_tx) {
      final_cmd.control = false;
      final_cmd.shoot = false;
    }

    io::Command shooter_reference = final_cmd;
    if (aiming.aimer_called && aiming.aimer_command.control) {
      shooter_reference.yaw = aiming.aimer_command.yaw;
      shooter_reference.pitch = aiming.aimer_command.pitch;
    }
    const bool shooter_fire = aim_core.shoot(shooter_reference, tracking, feedback.gimbal_state);
    const bool distance_ok = target_distance >= 0.0 && target_distance <= opts.max_shoot_distance;
    const bool allow_fire = opts.enable_fire && frame.auto_aim_enabled;

    if (opts.use_aimer_direct) {
      final_cmd.shoot = allow_fire && final_cmd.control &&
                        aiming.selected_armor_id.has_value() && shooter_fire && distance_ok &&
                        frame_fresh_at_tx;
    } else {
      final_cmd.shoot = auto_aim::request_fire({
        false, allow_fire, aiming.selected_armor_id.has_value(),
        final_cmd.control, aiming.plan.control, aiming.plan.fire,
        shooter_fire, distance_ok, frame_fresh_at_tx});
    }

    if (opts.enable_tx) {
      client->send_gimbal_cmd(io::talos_sim::to_daedalus_gimbal_cmd(final_cmd, target_distance));
    } else {
      client->send_gimbal_cmd({0.0F, 0.0F, -1.0F, false});
    }

    ++processed_frames;
    ++frames_in_window;
    if (tracking.detected_armor_count > 0) ++detected_frames;
    if (tracking.tracker_state == "tracking" || tracking.tracker_state == "temp_lost") {
      ++tracking_frames;
    }
    if (final_cmd.shoot) ++fire_frames;

    if (plotter || (jsonl && jsonl->enabled())) {
      nlohmann::json row{
        {"frame", frame.seq},
        {"gimbal_frame_seq", frame.gimbal.frame_seq},
        {"steady_ns", tools::steady_ns(frame.received_at)},
        {"auto_aim_enabled", frame.auto_aim_enabled ? 1 : 0},
        {"detect_ms", detect_ms},
        {"roi_active", active_dynamic_roi.has_value() ? 1 : 0},
        {"detected_armors", tracking.detected_armor_count},
        {"detected_lightbars", tracking.detected_lightbar_count},
        {"tracker_state", tracking.tracker_state},
        {"selected_armor_id", aiming.selected_armor_id.value_or(-1)},
        {"cur_yaw_deg", feedback.angles.yaw_rad * kRadToDeg},
        {"cur_pitch_up_deg", feedback.angles.pitch_up_rad * kRadToDeg},
        {"rx_yaw_vel_deg_s", feedback.gimbal_state.yaw_vel * kRadToDeg},
        {"cmd_control", final_cmd.control ? 1 : 0},
        {"cmd_fire", final_cmd.shoot ? 1 : 0},
        {"cmd_yaw_deg", final_cmd.yaw * kRadToDeg},
        {"cmd_pitch_up_deg", (final_cmd.control ? -final_cmd.pitch : final_cmd.pitch) * kRadToDeg},
        {"aimer_yaw_deg", aiming.aimer_command.yaw * kRadToDeg},
        {"planner_tx_yaw_deg", aiming.plan.tx_yaw * kRadToDeg},
        {"planner_target_yaw_deg", aiming.plan.target_yaw * kRadToDeg},
        {"planner_tx_vel_deg_s", aiming.plan.tx_yaw_vel_rad_s * kRadToDeg},
        {"planner_target_vel_deg_s", aiming.plan.command_target_yaw_vel * kRadToDeg},
        {"planner_tx_phase", aiming.plan.tx_timeline_phase},
        {"planner_tx_spike_suppressed", aiming.plan.tx_yaw_spike_suppressed ? 1 : 0},
        {"planner_fire", aiming.plan.fire ? 1 : 0},
        {"shooter_fire", shooter_fire ? 1 : 0},
        {"target_distance_m", target_distance},
      };
      if (!tracking.targets.empty()) {
        const auto & target = tracking.targets.front();
        const auto x = target.ekf_x();
        const auto & ekf = target.ekf();
        row["ekf_cx"] = x[0];
        row["ekf_vx"] = x[1];
        row["ekf_cy"] = x[2];
        row["ekf_vy"] = x[3];
        row["ekf_cz"] = x[4];
        row["ekf_vz"] = x[5];
        row["ekf_yaw_deg"] = x[6] * kRadToDeg;
        row["ekf_wz"] = x[7];
        row["ekf_r"] = x[8];
        row["ekf_l"] = x[9];
        row["ekf_h"] = x[10];
        if (x.size() >= 19) {
          row["ekf_ox"] = x[13];
          row["ekf_oy"] = x[14];
          row["ekf_dh20"] = x[15];
          row["ekf_dh31"] = x[16];
          row["ekf_dr20"] = x[17];
          row["ekf_dr31"] = x[18];
        }
        if (ekf.P.rows() >= 4 && ekf.P.cols() >= 4) {
          row["ekf_pvx"] = ekf.P(1, 1);
          row["ekf_pvy"] = ekf.P(3, 3);
        }
        const auto read_ekf_data = [&ekf](const char * key) -> double {
          const auto it = ekf.data.find(key);
          return it != ekf.data.end() ? it->second : 0.0;
        };
        row["ekf_nis"] = read_ekf_data("nis");
        row["ekf_nis_prior"] = read_ekf_data("nis_prior_joint");
        row["ekf_nis_fail_rate"] = read_ekf_data("recent_nis_failures");
        row["ekf_res_u"] = read_ekf_data("residual_uvl_center_u");
        row["ekf_res_v"] = read_ekf_data("residual_uvl_center_v");
        row["ekf_res_l"] = read_ekf_data("residual_uvl_length");
        row["ekf_q_scale"] = target.planar_q_scale();
      }
      if (plotter) plotter->plot(row);
      if (jsonl && jsonl->enabled()) jsonl->write(std::move(row));
    }

    const auto now = std::chrono::steady_clock::now();
    const double elapsed = std::chrono::duration<double>(now - last_log_at).count();
    if (elapsed >= 1.0) {
      current_fps = static_cast<double>(frames_in_window) / elapsed;
      frames_in_window = 0;
      last_log_at = now;
      tools::logger()->info(
        "[SimAutoAim] fps={:.1f} F5={} state={} det(A={},L={}) ctrl={} fire={} "
        "cur=({:+.2f},{:+.2f}) cmd=({:+.2f},{:+.2f}) dist={:.2f}m",
        current_fps, frame.auto_aim_enabled ? "ON" : "OFF", tracking.tracker_state,
        tracking.detected_armor_count, tracking.detected_lightbar_count,
        final_cmd.control ? 1 : 0, final_cmd.shoot ? 1 : 0,
        feedback.angles.yaw_rad * kRadToDeg, feedback.angles.pitch_up_rad * kRadToDeg,
        final_cmd.yaw * kRadToDeg,
        (final_cmd.control ? -final_cmd.pitch : final_cmd.pitch) * kRadToDeg,
        target_distance >= 0.0 ? target_distance : 0.0);
    }

    if (debug_display) {
      if (debug_display->ready_for_frame("vision-d -> Daedalus")) {
        auto frame_bgr = frame.bgr;
        const auto frame_seq = frame.seq;
        const auto auto_aim_on = frame.auto_aim_enabled;
        auto armors_snapshot = tracking.armors;
        auto targets_snapshot = tracking.targets;
        auto tracker_state_snapshot = tracking.tracker_state;
        const auto det_armor_cnt = tracking.detected_armor_count;
        const auto det_lightbar_cnt = tracking.detected_lightbar_count;
        auto solver_snapshot = aim_core.solver();
        const auto aim_point_snapshot = aim_core.aimer().debug_aim_point;
        const auto aimer_called_snapshot = aiming.aimer_called;
        const auto fps_snapshot = current_fps;
        const auto tx_snapshot = opts.enable_tx;
        const auto fire_snapshot = opts.enable_fire;
        const auto direct_snapshot = opts.use_aimer_direct;
        const auto angles_snapshot = feedback.angles;
        const auto cmd_snapshot = final_cmd;
        const auto dist_snapshot = target_distance;
        const auto roi_snapshot = active_dynamic_roi;
        debug_display->submit(
          "vision-d -> Daedalus",
          [frame_bgr = std::move(frame_bgr), frame_seq, auto_aim_on,
           armors_snapshot = std::move(armors_snapshot),
           targets_snapshot = std::move(targets_snapshot),
           tracker_state_snapshot = std::move(tracker_state_snapshot),
           det_armor_cnt, det_lightbar_cnt,
           solver_snapshot = std::move(solver_snapshot), aim_point_snapshot,
           aimer_called_snapshot, fps_snapshot, tx_snapshot, fire_snapshot,
           direct_snapshot, angles_snapshot, cmd_snapshot, dist_snapshot, roi_snapshot]() {
            auto debug_image = auto_aim::render_debug_view(
              frame_bgr, frame_seq, armors_snapshot, targets_snapshot,
              solver_snapshot, aim_point_snapshot, aimer_called_snapshot,
              tracker_state_snapshot, cmd_snapshot);
            if (roi_snapshot && frame_bgr.cols > 0 && frame_bgr.rows > 0) {
              const double sx =
                static_cast<double>(debug_image.cols) / static_cast<double>(frame_bgr.cols);
              const double sy =
                static_cast<double>(debug_image.rows) / static_cast<double>(frame_bgr.rows);
              const cv::Rect scaled_roi(
                static_cast<int>(std::lround(roi_snapshot->x * sx)),
                static_cast<int>(std::lround(roi_snapshot->y * sy)),
                static_cast<int>(std::lround(roi_snapshot->width * sx)),
                static_cast<int>(std::lround(roi_snapshot->height * sy)));
              cv::rectangle(debug_image, scaled_roi, cv::Scalar(255, 220, 0), 1, cv::LINE_AA);
              cv::putText(
                debug_image,
                fmt::format("ROI {}x{}", roi_snapshot->width, roi_snapshot->height),
                cv::Point(scaled_roi.x + 6, std::max(18, scaled_roi.y + 18)),
                cv::FONT_HERSHEY_SIMPLEX, 0.45, cv::Scalar(255, 220, 0), 1, cv::LINE_AA);
            }
            sentry::TrackingFrame hud_tracking;
            hud_tracking.tracker_state = tracker_state_snapshot;
            hud_tracking.detected_armor_count = det_armor_cnt;
            hud_tracking.detected_lightbar_count = det_lightbar_cnt;
            draw_sim_hud(
              debug_image, fps_snapshot, auto_aim_on, tx_snapshot, fire_snapshot,
              direct_snapshot, hud_tracking, angles_snapshot, cmd_snapshot, dist_snapshot);
            return debug_image;
          });
      }
      bool quit_now = debug_display->quit_requested();
      while (const auto key_opt = debug_display->poll_key()) {
        const int key = *key_opt;
        if (key == 'q' || key == 'Q' || key == 27) {
          quit_now = true;
        } else if (key == 'f' || key == 'F') {
          opts.enable_fire = !opts.enable_fire;
          tools::logger()->info("[SimAutoAim] enable_fire={}", opts.enable_fire);
        } else if (key == 'p' || key == 'P') {
          opts.use_aimer_direct = !opts.use_aimer_direct;
          tools::logger()->info(
            "[SimAutoAim] control_mode={}",
            opts.use_aimer_direct ? "aimer_direct" : "planner_tx_mpc");
        }
      }
      if (quit_now) break;
    }
  }

  // 退出时通知 Daedalus 释放云台跟踪器，避免残留目标角。
  client->send_gimbal_cmd({0.0F, 0.0F, -1.0F, false});
  if (video_recorder) video_recorder->finish();
  if (jsonl) {
    jsonl->drain();
    jsonl->stop();
  }
  if (debug_display) debug_display->stop();

  tools::logger()->info(
    "[SimAutoAim] Summary: frames={} detected={} tracking={} fire_cmds={} roi_frames={}",
    processed_frames, detected_frames, tracking_frames, fire_frames, roi_frames);
  return 0;
}
}  // namespace

int main(int argc, char * argv[])
{
  try {
    return run(argc, argv);
  } catch (const std::exception & error) {
    tools::logger()->error("[SimAutoAim] {}", error.what());
    return 1;
  }
}
