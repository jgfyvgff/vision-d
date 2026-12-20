#include <fmt/core.h>

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdlib>
#include <exception>
#include <iostream>
#include <list>
#include <memory>
#include <optional>
#include <nlohmann/json.hpp>
#include <opencv2/opencv.hpp>
#include <yaml-cpp/yaml.h>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

#include "io/gimbal/gimbal.hpp"
#include "io/gimbal/gimbal_command_guard.hpp"
#include "io/gimbal/feedback_time.hpp"
#include "src/sentry_auto_aim/frame_capture_worker.hpp"
#include "src/sentry_auto_aim/aim_pipeline.hpp"
#include "tasks/auto_aim/debug/debug_view.hpp"
#include "tasks/auto_aim/control/command_policy.hpp"
#include "tools/clock.hpp"
#include "tools/gimbal_sweep_trajectory.hpp"
#include "src/sentry_auto_aim/options.hpp"
#include "src/sentry_auto_aim/run_summary.hpp"
#include "src/sentry_auto_aim/frame_telemetry.hpp"
#include "tasks/auto_aim/aim_lateral_velocity_filter.hpp"
#include "tasks/auto_aim/aimer.hpp"
#include "tasks/auto_aim/planner/planner.hpp"
#include "tasks/auto_aim/shooter.hpp"
#include "tasks/auto_aim/solver.hpp"
#include "tasks/auto_aim/tracker.hpp"
#include "tasks/auto_aim/yolo.hpp"
#include "tools/async_debug_display.hpp"
#include "tools/async_video_recorder.hpp"
#include "tools/exiter.hpp"
#include "tools/frame_telemetry_sink.hpp"
#include "tools/img_tools.hpp"
#include "tools/jsonl_recorder.hpp"
#include "tools/logger.hpp"
#include "tools/math_tools.hpp"
#include "tools/plotter.hpp"
#include "tools/tx_command_rate_window.hpp"

using namespace std::chrono_literals;

namespace
{
constexpr double RAD_TO_DEG = 180.0 / CV_PI;

using tools::kGimbalSweepYawStepDeg;

const std::string keys =
  "{help h usage ? |                     | 输出命令行参数说明}"
  "{infer-workers  | 0                   | 独立推理通道数，0 表示读取 YAML，范围 1 到 3}"
  "{infer-mode     | config              | config 表示读取 YAML，也可指定 latency 或 throughput}"
  "{@config-path   | configs/sentry.yaml | 哨兵 YAML 配置路径}";

using tools::duration_ms;
using tools::steady_ns;
using sentry::wire_event_json;

int run(int argc, char * argv[])
{
  tools::Exiter exiter;
  cv::CommandLineParser cli(argc, argv, keys);
  if (cli.has("help")) {
    cli.printMessage();
    return 0;
  }
  if (!cli.check()) {
    cli.printErrors();
    return 2;
  }
  const auto options = sentry::read_options(cli, argc, argv);
  const auto & config_path = options.config_path;
  const auto & yaml = options.yaml;
  const auto & debug_jsonl_path = options.debug_jsonl_path;
  const auto & record_video_path = options.record_video_path;
  const auto & infer_mode_name = options.infer_mode_name;
  const auto infer_worker_count = options.infer_worker_count;
  const auto infer_mode = options.infer_mode;
  const auto show_requested = options.show_requested;
  const auto debug_udp = options.debug_udp;
  const auto enable_tx = options.enable_tx;
  const auto enable_fire = options.enable_fire;
  const auto planner_tx_yaw_solver_enabled = options.planner_tx_yaw_solver_enabled;
  const auto tx_yaw_velocity_ff_scale = options.tx_yaw_velocity_ff_scale;
  const auto tx_pitch_velocity_ff_scale = options.tx_pitch_velocity_ff_scale;
  const auto tx_yaw_acceleration_ff_scale = options.tx_yaw_acceleration_ff_scale;
  const auto tx_pitch_acceleration_ff_scale = options.tx_pitch_acceleration_ff_scale;
  const auto gimbal_sweep = options.gimbal_sweep;
  const auto sweep_yaw_amplitude_deg = options.sweep_yaw_amplitude_deg;
  const auto sweep_pitch_amplitude_deg = options.sweep_pitch_amplitude_deg;
  const auto sweep_period_s = options.sweep_period_s;
  const auto sweep_duration_s = options.sweep_duration_s;
  const auto sweep_total_duration_s = options.sweep_total_duration_s;
  const tools::GimbalSweepConfig sweep_config{
      sweep_yaw_amplitude_deg, sweep_pitch_amplitude_deg,
      sweep_period_s, sweep_duration_s, sweep_total_duration_s};
  const auto camera_frame_rate_fps = options.camera_frame_rate_fps;
  const auto reorder_wait = options.reorder_wait;
  const auto camera_exposure_ms = options.camera_exposure_ms;
  const auto serial_send_to_image_offset_us = options.serial_send_to_image_offset_us;
  const auto max_shoot_distance = options.max_shoot_distance;
  const auto use_configured_aim_speed = options.use_configured_aim_speed;
  const auto configured_aim_speed = options.configured_aim_speed;
  const auto aim_lateral_velocity_tau_ms = options.aim_lateral_velocity_tau_ms;
  // 真机测试入口固定使用两求解器；其他 Planner 入口仍保留兼容布局。
  constexpr auto planner_mode = auto_aim::PlannerMode::tx_pitch_only;
  constexpr const char * planner_mode_name = "tx_pitch_only";

  std::unique_ptr<tools::JsonlRecorder> jsonl;
  if (!debug_jsonl_path.empty()) {
    jsonl = std::make_unique<tools::JsonlRecorder>(debug_jsonl_path);
    jsonl->write(sentry::build_run_config_telemetry(
        options, std::chrono::steady_clock::now()));
  }

  const auto display_available =
    std::getenv("DISPLAY") != nullptr || std::getenv("WAYLAND_DISPLAY") != nullptr;
  const auto show = show_requested && display_available;
  if (show_requested && !display_available) {
    tools::logger()->warn("[Display] No display found; image window is disabled.");
  }
  if (!enable_tx) {
    tools::logger()->warn("[Gimbal] Command output disabled; set runtime.sentry_auto_aim_test.enable_tx in YAML.");
  }

  std::unique_ptr<tools::Plotter> plotter;
  if (debug_udp) plotter = std::make_unique<tools::Plotter>();
  tools::FrameTelemetrySink telemetry(jsonl.get(), plotter.get());

  io::Gimbal gimbal(config_path);
  io::GimbalCommandGuard command_guard(gimbal, enable_tx);
  io::GimbalState sweep_center = gimbal.state();
  std::optional<std::chrono::steady_clock::time_point> sweep_started_at;
  std::string sweep_stop_reason;
  if (gimbal_sweep) {
    if (gimbal.mode() != io::GimbalMode::AUTO_AIM) {
      throw std::runtime_error("gimbal sweep requires AUTO_AIM mode");
    }
    std::cout
      << "确认云台周围无人员和障碍、行程两侧留有余量，并将云台置于安全中心附近。"
      << std::endl
      << "本次扫动会保持禁火；输入 SWEEP 开始：";
    std::string confirmation;
    if (!std::getline(std::cin, confirmation) || confirmation != "SWEEP") {
      tools::logger()->info("[GimbalSweep] Cancelled; no sweep command was sent.");
      return 0;
    }
    // 用确认时的 RX 姿态作扫动中心；RX pitch 使用固件符号，命令使用视觉符号。
    sweep_center = gimbal.state();
    sweep_center.pitch = -sweep_center.pitch;
  }
  sentry::AimPipeline aim_core(
      config_path, aim_lateral_velocity_tau_ms, enable_fire,
      gimbal_sweep, plotter || (jsonl && jsonl->enabled()));
  sentry::FrameCaptureWorker capture(
    config_path, static_cast<std::size_t>(infer_worker_count), infer_mode, reorder_wait);
  capture.start();
  const auto pipeline_run_started_at = std::chrono::steady_clock::now();
  if (gimbal_sweep) {
    // 把时长起点放在相机与检测线程启动后，避免初始化耗时挤占有效扫动窗口。
    sweep_started_at = std::chrono::steady_clock::now();
    if (jsonl && jsonl->enabled()) {
      jsonl->write({
        {"event", "gimbal_sweep_start"},
        {"steady_ns", steady_ns(*sweep_started_at)},
        {"center_yaw_deg", sweep_center.yaw * RAD_TO_DEG},
        {"center_pitch_deg", sweep_center.pitch * RAD_TO_DEG}});
    }
  }
  std::unique_ptr<tools::AsyncVideoRecorder> video_recorder;
  std::unique_ptr<tools::AsyncDebugDisplay> debug_display;
  if (show) {
    // 实时调试画面放进独占后台线程并限频 30 Hz，避免 clone/resize/imshow/waitKey 阻塞 150 FPS 控制链路。
    debug_display = std::make_unique<tools::AsyncDebugDisplay>(33ms);
  }
  tools::TxCommandRateWindow tx_rate_window;
  auto_aim::FireRateLimiter fire_rate_limiter(
      options.fire_max_rate_hz, options.fire_pulse_duration_ms);

  auto last_status_log = std::chrono::steady_clock::now();
  std::optional<std::chrono::steady_clock::time_point> previous_process_started_at;
  sentry::RunMetrics run_metrics;
  while (!exiter.exit()) {
    if (debug_display && debug_display->quit_requested()) break;
    if (gimbal_sweep && sweep_started_at) {
      const auto now = std::chrono::steady_clock::now();
      if (now - *sweep_started_at >=
          std::chrono::duration<double>(sweep_total_duration_s)) {
        sweep_stop_reason = "duration_complete";
        command_guard.stop();
        break;
      }
      if (gimbal.mode() != io::GimbalMode::AUTO_AIM) {
        sweep_stop_reason = "gimbal_mode_changed";
        command_guard.stop();
        break;
      }
    }
    sentry::CapturedFrame frame;
    if (!capture.wait_for_next(frame, 50ms)) {
      capture.rethrow_if_failed();
      if (capture.finished()) break;
      continue;
    }

    if (!record_video_path.empty() && !video_recorder) {
      video_recorder = std::make_unique<tools::AsyncVideoRecorder>(record_video_path, frame.image.size());
    }
    const auto video_submission = video_recorder
      ? video_recorder->submit(frame.image) : tools::VideoRecordSubmission{};

    const auto process_started_at = std::chrono::steady_clock::now();
    std::optional<double> loop_start_interval_ms;
    if (previous_process_started_at) {
      loop_start_interval_ms =
        duration_ms(process_started_at - *previous_process_started_at);
    }
    previous_process_started_at = process_started_at;

    const auto feedback_wait_started_at = std::chrono::steady_clock::now();
    const auto age_at_process_start = process_started_at - frame.timestamp;
    const bool valid_age_at_start = age_at_process_start >= 0ms &&
      age_at_process_start <= sentry::kMaxFrameAge;
    const auto gimbal_pose_query_at = io::gimbal_feedback_query_time(
      frame.timestamp, camera_exposure_ms,
      std::chrono::microseconds{serial_send_to_image_offset_us});
    const auto feedback = valid_age_at_start
      ? gimbal.sample_at(gimbal_pose_query_at)
      : std::optional<io::MatchedGimbalPose>{};
    const auto feedback_wait_duration =
      std::chrono::steady_clock::now() - feedback_wait_started_at;
    if (!feedback) {
      // 缺少图像时间两侧的有效姿态时不能让这帧进入 Tracker，也不能沿用上一帧火控。
      aim_core.reset_tx_yaw();
      const auto state = gimbal.state();
      const bool hold_sent = gimbal_sweep
        ? command_guard.stop()
        : enable_tx && gimbal.send(
            false, false, state.yaw, 0.0F, 0.0F, state.pitch, 0.0F, 0.0F);
      const auto tx_rates = tx_rate_window.observe(
        std::chrono::steady_clock::now(), hold_sent, false);
      const auto wire_events = gimbal.take_wire_events();
      const bool record_jsonl = jsonl && jsonl->enabled();
      if (plotter || record_jsonl) {
        const auto pipeline_stats = capture.stats();
        const auto telemetry_build_started_at = std::chrono::steady_clock::now();
        const sentry::SkipTelemetryInput skip_input{
            frame, pipeline_stats, video_submission, wire_events,
            gimbal_pose_query_at, feedback_wait_duration, tx_rates,
            valid_age_at_start, hold_sent, video_recorder != nullptr,
            record_jsonl, gimbal.dropped_wire_events()};
        auto data = sentry::build_skip_telemetry(skip_input);
        telemetry.emit(std::move(data), telemetry_build_started_at, record_jsonl);
      }
      if (gimbal_sweep) {
        sweep_stop_reason = valid_age_at_start
          ? "no_fresh_feedback_bracket" : "stale_before_tracking";
        tools::logger()->warn("[GimbalSweep] Stopping: {}", sweep_stop_reason);
        break;
      }
      continue;
    }

    // 跟踪前仅做极轻量的原始观测列表拷贝；PnP 候选求解与 JSON 组装推迟到下发 TX 之后，不挤占控制延迟。
    std::list<auto_aim::Armor> raw_armors_before_tracking;
    std::list<auto_aim::Lightbar> raw_lightbars_before_tracking;
    const bool need_raw_observations = jsonl && jsonl->enabled();
    const sentry::RawFrameObserver raw_observer =
        need_raw_observations
        ? sentry::RawFrameObserver{[&raw_armors_before_tracking, &raw_lightbars_before_tracking](
              const auto & armors, const auto & lightbars, const auto &) {
              raw_armors_before_tracking = armors;
              raw_lightbars_before_tracking = lightbars;
          }}
        : sentry::RawFrameObserver{};
    auto tracking = aim_core.track(
        std::move(frame.armors), std::move(frame.lightbars),
        frame.timestamp, *feedback, raw_observer);
    ++run_metrics.tracker_update_count;
    // 跟踪完成后再取一次完整 RX，保持规划与开火的反馈采样时序。
    const auto gimbal_state = gimbal.state();
    auto aiming = aim_core.plan(
        tracking, frame.timestamp, gimbal_state,
        {use_configured_aim_speed, configured_aim_speed});
    auto & armors = tracking.armors;
    auto & targets = tracking.targets;
    const auto & gimbal_pos = tracking.gimbal_pos;
    const auto & tracker_state = tracking.tracker_state;
    const auto detected_armor_count = tracking.detected_armor_count;
    const auto detected_lightbar_count = tracking.detected_lightbar_count;
    const auto pose_duration = tracking.pose_duration;
    const auto tracker_duration = tracking.tracker_duration;
    auto & command = aiming.command;
    auto & command_source = aiming.command_source;
    const auto & aimer_command = aiming.aimer_command;
    const auto & aim_prediction_velocity = aiming.aim_prediction_velocity;
    const auto & plan = aiming.plan;
    const auto & switch_preview = aiming.switch_preview;
    const auto & selected_armor_id = aiming.selected_armor_id;
    const auto & aimer_called = aiming.aimer_called;
    const auto & planner_attempted = aiming.planner_attempted;
    const auto & aimer_duration = aiming.aimer_duration;
    const auto & planner_duration = aiming.planner_duration;
    const auto & planner_start_steady_ns = aiming.planner_start_steady_ns;
    const auto & planner_tx_prepare_steady_ns = aiming.planner_tx_prepare_steady_ns;
    const auto & rx_bullet_speed_valid = aiming.rx_bullet_speed_valid;
    const auto & aim_bullet_speed = aiming.aim_bullet_speed;
    const auto & valid_bullet_speed = aiming.valid_bullet_speed;
    const auto & frame_age = aiming.frame_age;
    const auto & solver = aim_core.solver();
    const auto & tracker = aim_core.tracker();
    const auto & aimer = aim_core.aimer();
    double tx_yaw_vel = plan.tx_yaw_vel_rad_s;
    double tx_yaw_acc = plan.tx_yaw_acc_rad_s2;
    double tx_pitch_vel = plan.pitch_vel;
    double tx_pitch_acc = plan.pitch_acc;
    double sweep_elapsed_s = 0.0;
    std::string sweep_phase = "inactive";
    std::string sweep_frame_abort_reason;
    if (gimbal_sweep && sweep_started_at) {
      const auto sweep_now = std::chrono::steady_clock::now();
      const auto sweep_mode = gimbal.mode();
      const auto sample = tools::sample_gimbal_sweep(
          sweep_config, sweep_center.yaw, sweep_center.pitch,
          *sweep_started_at, sweep_now,
          sweep_mode == io::GimbalMode::AUTO_AIM);
      sweep_elapsed_s = sample.elapsed_s;
      sweep_frame_abort_reason = sample.abort_reason;
      if (sweep_frame_abort_reason.empty()) {
        command = {true, false, sample.yaw_rad, sample.pitch_rad};
        tx_yaw_vel = sample.yaw_velocity_rad_s;
        tx_yaw_acc = sample.yaw_acceleration_rad_s2;
        tx_pitch_vel = sample.pitch_velocity_rad_s;
        tx_pitch_acc = sample.pitch_acceleration_rad_s2;
        sweep_phase = sample.phase;
        command_source = sample.command_source;
      }
    }

    // 同时保留缩放前后值，JSONL 的 cmd_* 字段始终表示真正交给协议层的前馈。
    const double tx_yaw_vel_unscaled = tx_yaw_vel;
    const double tx_yaw_acc_unscaled = tx_yaw_acc;
    const double tx_pitch_vel_unscaled = tx_pitch_vel;
    const double tx_pitch_acc_unscaled = tx_pitch_acc;
    const auto scaled_feedforward = auto_aim::scale_feedforward(
        {tx_yaw_vel, tx_yaw_acc, tx_pitch_vel, tx_pitch_acc},
        {tx_yaw_velocity_ff_scale, tx_yaw_acceleration_ff_scale,
         tx_pitch_velocity_ff_scale, tx_pitch_acceleration_ff_scale});
    tx_yaw_vel = scaled_feedforward.yaw_velocity;
    tx_yaw_acc = scaled_feedforward.yaw_acceleration;
    tx_pitch_vel = scaled_feedforward.pitch_velocity;
    tx_pitch_acc = scaled_feedforward.pitch_acceleration;
    if (!auto_aim::feedforward_finite(scaled_feedforward)) {
      command = {false, false, gimbal_state.yaw, gimbal_state.pitch};
      command_source = "invalid_scaled_feedforward";
    }

    const bool frame_fresh_at_tx =
      std::chrono::steady_clock::now() - frame.timestamp <= sentry::kMaxFrameAge;
    if (!frame_fresh_at_tx) {
      // 推理/规划耗时也算在图像年龄内；过期时只下发最新反馈保持角。
      command = {false, false, gimbal_state.yaw, gimbal_state.pitch};
      command_source = "stale_hold";
      if (gimbal_sweep) sweep_frame_abort_reason = "stale_frame_before_tx";
    }

    double target_distance = -1.0;
    if (!targets.empty()) {
      const auto x = targets.front().ekf_x();
      target_distance = std::hypot(x[0], x[2]);
    }
    // Shooter 比对当前无响应提前量的 Aimer 弹道角与最新 RX yaw，避免 40~55 ms TX 提前量在高速陀螺中段误掐火。
    io::Command shooter_reference = command;
    if (aimer_called && aimer_command.control) {
      shooter_reference.yaw = aimer_command.yaw;
      shooter_reference.pitch = aimer_command.pitch;
    }
    const auto shooter_started_at = std::chrono::steady_clock::now();
    const bool shooter_fire = aim_core.shoot(shooter_reference, tracking, gimbal_state);
    const auto shooter_duration = std::chrono::steady_clock::now() - shooter_started_at;
    const bool distance_ok = target_distance >= 0.0 && target_distance <= max_shoot_distance;
    const bool raw_fire_request = auto_aim::request_fire({
        gimbal_sweep, enable_fire, selected_armor_id.has_value(),
        command.control, plan.control, plan.fire, shooter_fire,
        distance_ok, frame_fresh_at_tx});
    command.shoot = fire_rate_limiter.apply(
        raw_fire_request, std::chrono::steady_clock::now());

    if (gimbal_sweep && !sweep_frame_abort_reason.empty()) {
      command = {false, false, gimbal_state.yaw, gimbal_state.pitch};
      command_source = "gimbal_sweep_stopped";
    }
    const auto command_ready_at = std::chrono::steady_clock::now();
    bool tx_sent = false;
    const auto tx_started_at = std::chrono::steady_clock::now();
    if (gimbal_sweep && !sweep_frame_abort_reason.empty()) {
      sweep_stop_reason = sweep_frame_abort_reason;
      tx_sent = command_guard.stop();
    } else if (enable_tx) {
      tx_sent = gimbal.send(
        command.control, command.shoot, command.yaw,
        tx_yaw_vel, tx_yaw_acc, command.pitch,
        tx_pitch_vel, tx_pitch_acc);
    }
    const auto tx_returned_at = std::chrono::steady_clock::now();
    run_metrics.capture_to_command_ready_ms.push_back(duration_ms(command_ready_at - frame.timestamp));
    if (enable_tx) {
      run_metrics.capture_to_tx_return_ms.push_back(duration_ms(tx_returned_at - frame.timestamp));
    }
    run_metrics.feedback_bracket_ms_samples.push_back(feedback->bracket_ms);
    const auto tx_rates = tx_rate_window.observe(
      tx_returned_at, tx_sent, command.control);
    const auto wire_events = gimbal.take_wire_events();
    aim_core.track_counterfactual(tracking, *feedback, frame.timestamp);
    const auto & no_independent_lightbar_targets = tracking.counterfactual_targets;
    const auto no_independent_lightbar_tracker_duration_ms =
        tracking.counterfactual_tracker_duration_ms;

    if (plotter || (jsonl && jsonl->enabled())) {
      const auto pipeline_stats = capture.stats();
      const auto telemetry_build_started_at = std::chrono::steady_clock::now();
      const bool record_jsonl = jsonl && jsonl->enabled();
      sentry::RawObservationSnapshot raw_observations;
      if (record_jsonl) {
        raw_observations = sentry::capture_raw_observations(
            raw_armors_before_tracking, raw_lightbars_before_tracking, solver);
      }
      sentry::FrameTelemetryInput telemetry_input{
          options, frame, pipeline_stats, video_submission,
          video_recorder != nullptr, armors, targets,
          no_independent_lightbar_targets, aim_core.counterfactual_tracking_enabled(),
          no_independent_lightbar_tracker_duration_ms, detected_armor_count,
          detected_lightbar_count, *feedback, gimbal_state, gimbal_pos,
          command, command_source, aimer_command, plan, switch_preview, solver, tracker,
          tracker_state, aimer,
          tx_rates, wire_events, raw_observations,
          aim_prediction_velocity, loop_start_interval_ms, gimbal_pose_query_at,
          process_started_at, command_ready_at, tx_started_at, tx_returned_at,
          frame_age, feedback_wait_duration, pose_duration, tracker_duration,
          aimer_duration, planner_duration, shooter_duration,
          planner_start_steady_ns, planner_tx_prepare_steady_ns,
          tx_yaw_vel, tx_yaw_acc, tx_pitch_vel, tx_pitch_acc,
          tx_yaw_vel_unscaled, tx_yaw_acc_unscaled,
          tx_pitch_vel_unscaled, tx_pitch_acc_unscaled,
          sweep_elapsed_s, sweep_phase, sweep_center, target_distance,
          aim_bullet_speed, rx_bullet_speed_valid, valid_bullet_speed,
          frame_fresh_at_tx, shooter_fire, distance_ok, aimer_called,
          planner_attempted, tx_sent, record_jsonl,
          gimbal.dropped_wire_events()};
      auto data = sentry::build_frame_telemetry(telemetry_input);
      telemetry.emit(std::move(data), telemetry_build_started_at, record_jsonl);
    }

    if (debug_display) {
      if (debug_display->ready_for_frame("sentry_auto_aim_test")) {
        // 仅在 30 Hz 刷新拍按值快照只读状态；frame.image 通过 cv::Mat 引用计数零拷贝交给显示线程渲染。
        auto frame_image = frame.image;
        const auto frame_sequence = frame.sequence;
        auto armors_snapshot = armors;
        auto targets_snapshot = targets;
        auto solver_snapshot = solver;
        const auto aim_point_snapshot = aimer.debug_aim_point;
        const auto aimer_called_snapshot = aimer_called;
        auto tracker_state_snapshot = tracker_state;
        const auto command_snapshot = command;
        debug_display->submit(
          "sentry_auto_aim_test",
          [frame_image = std::move(frame_image), frame_sequence,
           armors_snapshot = std::move(armors_snapshot),
           targets_snapshot = std::move(targets_snapshot),
           solver_snapshot = std::move(solver_snapshot),
           aim_point_snapshot, aimer_called_snapshot,
           tracker_state_snapshot = std::move(tracker_state_snapshot),
           command_snapshot]() {
            return auto_aim::render_debug_view(
              frame_image, frame_sequence, armors_snapshot, targets_snapshot,
              solver_snapshot, aim_point_snapshot, aimer_called_snapshot,
              tracker_state_snapshot, command_snapshot);
          });
      }
      if (debug_display->quit_requested()) break;
    }

    if (gimbal_sweep && !sweep_frame_abort_reason.empty()) {
      tools::logger()->warn("[GimbalSweep] Stopping: {}", sweep_stop_reason);
      break;
    }

    const auto now = std::chrono::steady_clock::now();
    if (now - last_status_log >= 1s) {
      tools::logger()->info(
        "[SentryAutoAim] state={} frame={} detections={} targets={} capture_drops={} "
        "control={} fire={} yaw={:.2f}deg pitch={:.2f}deg",
        tracker_state, frame.sequence, armors.size(), targets.size(),
        capture.stats().capture_queue_drops,
        command.control, command.shoot, command.yaw * RAD_TO_DEG, command.pitch * RAD_TO_DEG);
      last_status_log = now;
    }
  }

  if (gimbal_sweep) {
    if (sweep_stop_reason.empty()) {
      sweep_stop_reason = exiter.exit() ? "operator_exit" : "capture_stopped";
    }
    // 先撤销设备控制，再等待采集线程退出，避免清理耗时期间继续扫动。
    command_guard.stop();
  }
  capture.request_stop();
  capture.join();
  capture.rethrow_if_failed();
  const auto pipeline_run_finished_at = std::chrono::steady_clock::now();
  const auto pipeline_stats = capture.stats();
  // 只在采集和控制循环结束后等待日志排空，避免将磁盘 I/O 放回实时路径。
  if (jsonl && jsonl->enabled()) jsonl->drain();
  const auto jsonl_stats = jsonl ? jsonl->stats() : tools::JsonlRecorder::Stats{};
  command_guard.stop();
  tools::VideoRecordStats video_stats;
  if (video_recorder) {
    video_recorder->finish();
    video_stats = video_recorder->stats();
    tools::logger()->info(
      "[VideoRecorder] queued={} written={} queue_drops={} error={}",
      video_stats.queued_frames, video_stats.written_frames,
      video_stats.queue_drops, video_stats.error.empty() ? "none" : video_stats.error);
  }
  sentry::emit_run_summary(
    options, run_metrics, pipeline_stats, telemetry, jsonl_stats,
    pipeline_run_started_at, pipeline_run_finished_at, jsonl.get());
  if (jsonl && jsonl->enabled()) {
    jsonl->write(sentry::build_shutdown_telemetry(
        gimbal_sweep, sweep_stop_reason, video_recorder != nullptr,
        video_stats, gimbal.dropped_wire_events(), gimbal.take_wire_events(),
        std::chrono::steady_clock::now()));
  }
  if (jsonl) {
    jsonl->stop();
    const auto final_jsonl_stats = jsonl->stats();
    tools::logger()->info(
      "[JSONL] accepted={} written={} dropped={} queue_peak={}",
      final_jsonl_stats.accepted_samples, final_jsonl_stats.written_samples,
      final_jsonl_stats.dropped_samples, final_jsonl_stats.queue_peak);
    if (!final_jsonl_stats.error.empty()) {
      tools::logger()->error("[JSONL] {}", final_jsonl_stats.error);
    }
  }
  if (debug_display) {
    debug_display->stop();
    const auto display_stats = debug_display->stats();
    tools::logger()->info(
      "[Display] submitted={} displayed={} overwritten={} throttled={} error={}",
      display_stats.submitted_frames, display_stats.displayed_frames,
      display_stats.overwritten_frames, display_stats.throttled_frames,
      display_stats.error.empty() ? "none" : display_stats.error);
  }
  return 0;
}
}  // namespace

int main(int argc, char * argv[])
{
  try {
    return run(argc, argv);
  } catch (const std::exception & error) {
    tools::logger()->error("[SentryAutoAim] {}", error.what());
    return 1;
  }
}
