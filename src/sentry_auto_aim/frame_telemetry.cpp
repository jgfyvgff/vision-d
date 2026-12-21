#include "src/sentry_auto_aim/frame_telemetry.hpp"
#include "tools/clock.hpp"

#include <algorithm>
#include <cmath>
#include <utility>

namespace sentry
{
namespace
{
constexpr double RAD_TO_DEG = 180.0 / CV_PI;

void add_video_record_fields(
    nlohmann::json & data, bool enabled, const tools::VideoRecordSubmission & submission)
{
    data["video_recording_enabled"] = enabled;
    data["video_frame_index"] = submission.frame_index
        ? nlohmann::json(*submission.frame_index) : nlohmann::json(nullptr);
    data["video_record_status"] = submission.status;
}
}  // namespace

nlohmann::json wire_event_json(const io::GimbalWireEvent & event)
{
  nlohmann::json data{
    {"kind", event.kind == io::GimbalWireEvent::Kind::TX_TARGET ? "tx_target" : "rx_feedback"},
    {"steady_ns", tools::steady_ns(event.time)},
    {"yaw_deg", event.yaw_deg},
    {"pitch_deg", event.pitch_deg}};
  if (event.kind == io::GimbalWireEvent::Kind::TX_TARGET) {
    data["fire_flag"] = event.fire_flag;
    data["yaw_vel_deg_s"] = event.yaw_vel_deg_s;
    data["pitch_vel_deg_s"] = event.pitch_vel_deg_s;
    data["yaw_acc_deg_s2"] = event.yaw_acc_deg_s2;
    data["pitch_acc_deg_s2"] = event.pitch_acc_deg_s2;
  } else {
    data["roll_deg"] = event.roll_deg;
    data["bullet_speed_mps"] = event.bullet_speed_mps;
    data["mode"] = event.mode;
    data["robot_id"] = event.robot_id;
    data["color"] = event.color;
    data["read_started_steady_ns"] = tools::steady_ns(event.read_started_at);
    data["read_completed_steady_ns"] = tools::steady_ns(event.time);
    data["batch_index"] = event.batch_index;
    data["batch_frames"] = event.batch_frames;
  }
  return data;
}

nlohmann::json build_run_config_telemetry(
    const Options & options,
    std::chrono::steady_clock::time_point now)
{
    return nlohmann::json{
      {"event", "run_config"},
      {"program", "sentry_auto_aim_test"},
      {"config_path", options.config_path},
      {"config_yaml", YAML::Dump(options.yaml)},
      {"infer_mode", options.infer_mode_name},
      {"infer_workers", options.infer_worker_count},
      {"capture_queue_capacity", 1},
      {"completed_result_queue_capacity", 3},
      {"reorder_wait_ms", options.reorder_wait.count()},
      {"camera_requested_frame_rate_fps", options.camera_frame_rate_fps},
      {"image_timestamp_source", "host_steady_clock_in_camera_capture_adapter"},
      {"hardware_exposure_timestamp_available", false},
      {"image_timestamp_accuracy_status", "absolute_accuracy_unavailable_without_hardware_timestamp"},
      {"camera_exposure_ms", options.camera_exposure_ms},
      {"serial_send_to_image_microseconds", options.serial_send_to_image_offset_us},
      {"enable_tx", options.enable_tx},
      {"enable_fire", options.enable_fire},
      {"planner_mode", "tx_pitch_only"},
      {"planner_main_yaw_solver_allocated",
        false},
      {"planner_tx_yaw_solver_allocated", options.planner_tx_yaw_solver_enabled},
      {"planner_pitch_solver_allocated", true},
      {"planner_tx_yaw_velocity_ff_scale", options.tx_yaw_velocity_ff_scale},
      {"planner_tx_pitch_velocity_ff_scale", options.tx_pitch_velocity_ff_scale},
      {"planner_tx_yaw_acceleration_ff_scale", options.tx_yaw_acceleration_ff_scale},
      {"planner_tx_pitch_acceleration_ff_scale", options.tx_pitch_acceleration_ff_scale},
      {"gimbal_sweep_enabled", options.gimbal_sweep},
      {"gimbal_sweep_yaw_amplitude_deg", options.sweep_yaw_amplitude_deg},
      {"gimbal_sweep_pitch_amplitude_deg", options.sweep_pitch_amplitude_deg},
      {"gimbal_sweep_period_s", options.sweep_period_s},
      {"gimbal_sweep_duration_s", options.sweep_duration_s},
      {"gimbal_sweep_yaw_step_deg", tools::kGimbalSweepYawStepDeg},
      {"gimbal_sweep_yaw_step_hold_s", sentry::kGimbalSweepYawStepHoldS},
      {"gimbal_sweep_total_duration_s", options.gimbal_sweep
        ? nlohmann::json(options.sweep_total_duration_s) : nlohmann::json(nullptr)},
      {"tracker_no_independent_lightbar_counterfactual", options.gimbal_sweep},
      {"actual_shot_count_available", false},
      {"actual_shot_count_source", "unavailable_in_current_serial_protocol"},
      {"video_recording_enabled", !options.record_video_path.empty()},
      {"video_path", options.record_video_path.empty()
        ? nlohmann::json(nullptr) : nlohmann::json(options.record_video_path)},
      {"video_playback_fps", options.record_video_path.empty()
        ? nlohmann::json(nullptr) : nlohmann::json(30.0)},
      {"steady_ns", tools::steady_ns(now)}};
}

nlohmann::json build_shutdown_telemetry(
    bool gimbal_sweep,
    const std::string & sweep_stop_reason,
    bool video_recording_enabled,
    const tools::VideoRecordStats & video_stats,
    std::uint64_t wire_events_dropped,
    const std::vector<io::GimbalWireEvent> & wire_events,
    std::chrono::steady_clock::time_point now)
{
    nlohmann::json shutdown{{"event", "shutdown"},
                            {"steady_ns", tools::steady_ns(now)},
                            {"wire_trace_events", nlohmann::json::array()},
                            {"wire_events_dropped", wire_events_dropped},
                            {"gimbal_sweep_enabled", gimbal_sweep},
                            {"gimbal_sweep_stop_reason", gimbal_sweep
                                ? nlohmann::json(sweep_stop_reason) : nlohmann::json(nullptr)},
                            {"video_recording_enabled", video_recording_enabled},
                            {"video_frames_queued", video_stats.queued_frames},
                            {"video_frames_written", video_stats.written_frames},
                            {"video_record_queue_drops", video_stats.queue_drops},
                            {"video_record_error", video_stats.error.empty()
                                ? nlohmann::json(nullptr) : nlohmann::json(video_stats.error)}};
    for (const auto & event : wire_events) {
        shutdown["wire_trace_events"].push_back(wire_event_json(event));
    }
    return shutdown;
}

RawObservationSnapshot capture_raw_observations(
    const std::list<auto_aim::Armor> & armors,
    const std::list<auto_aim::Lightbar> & lightbars,
    const auto_aim::Solver & solver)
{
    RawObservationSnapshot result;
    auto & detected_armor_observations = result.armors;
    auto & detected_lightbar_observations = result.lightbars;
    auto & pnp_candidate_branches = result.pnp_candidates;
    detected_armor_observations = nlohmann::json::array();
    pnp_candidate_branches = nlohmann::json::array();
    std::size_t detection_index = 0;
    for (const auto & armor : armors) {
      nlohmann::json keypoints = nlohmann::json::array();
      for (const auto & point : armor.points) {
        keypoints.push_back({point.x, point.y});
      }
      detected_armor_observations.push_back({
        {"index", detection_index++},
        {"class_id", armor.class_id},
        {"confidence", armor.confidence},
        {"box_xywh_px", {
          armor.box.x, armor.box.y, armor.box.width, armor.box.height}},
        {"keypoints_px", std::move(keypoints)}});

      // 在 Tracker 修改装甲板状态前记录 IPPE 的全部分支，隔离 PnP 分支跳变与滤波后验。
      const auto candidates = solver.pnp_candidates(armor);
      for (const auto & candidate : candidates) {
        const Eigen::Vector3d xyz_in_gimbal =
          solver.R_gimbal2world().transpose() * candidate.xyz_in_world;
        const Eigen::Vector3d outward_normal_world =
          -candidate.R_armor2world.col(0);
        nlohmann::json rotation_world = nlohmann::json::array();
        for (int row = 0; row < 3; ++row) {
          rotation_world.push_back({
            candidate.R_armor2world(row, 0),
            candidate.R_armor2world(row, 1),
            candidate.R_armor2world(row, 2)});
        }
        pnp_candidate_branches.push_back({
          {"detection_index", detection_index - 1},
          {"class_id", armor.class_id},
          {"center_px", {armor.center.x, armor.center.y}},
          {"branch_index", candidate.branch_index},
          {"physically_valid", candidate.physically_valid},
          {"reprojection_gate_passed", candidate.reprojection_gate_passed},
          {"gravity_cost", candidate.gravity_cost},
          {"reprojection_error_px", candidate.reprojection_error},
          {"car_tilt_deg", candidate.car_tilt_rad * RAD_TO_DEG},
          {"yaw_in_world_deg", candidate.yaw_in_world * RAD_TO_DEG},
          {"xyz_in_camera_m", {
            candidate.xyz_in_camera.x(),
            candidate.xyz_in_camera.y(),
            candidate.xyz_in_camera.z()}},
          {"xyz_in_gimbal_m", {
            xyz_in_gimbal.x(), xyz_in_gimbal.y(), xyz_in_gimbal.z()}},
          {"xyz_in_world_m", {
            candidate.xyz_in_world.x(),
            candidate.xyz_in_world.y(),
            candidate.xyz_in_world.z()}},
          {"outward_normal_world", {
            outward_normal_world.x(),
            outward_normal_world.y(),
            outward_normal_world.z()}},
          {"R_armor2world", std::move(rotation_world)}});
      }
    }

    detected_lightbar_observations = nlohmann::json::array();
    for (const auto & lightbar : lightbars) {
      detected_lightbar_observations.push_back({
        {"id", lightbar.id},
        {"color_id", static_cast<int>(lightbar.color)},
        {"center_px", {lightbar.center.x, lightbar.center.y}},
        {"top_px", {lightbar.top.x, lightbar.top.y}},
        {"bottom_px", {lightbar.bottom.x, lightbar.bottom.y}},
        {"length_px", lightbar.length},
        {"angle_rad", lightbar.angle}});
    }
    return result;
}

nlohmann::json build_frame_telemetry(FrameTelemetryInput & input)
{
    const auto & options = input.options;
    const auto & frame = input.frame;
    const auto & pipeline_stats = input.pipeline_stats;
    const auto & video_submission = input.video_submission;
    const auto video_recording_enabled = input.video_recording_enabled;
    const auto & armors = input.armors;
    const auto & targets = input.targets;
    const auto & no_independent_lightbar_targets = input.no_independent_lightbar_targets;
    const auto no_independent_lightbar_tracker_enabled = input.no_independent_lightbar_tracker_enabled;
    const auto no_independent_lightbar_tracker_duration_ms =
        input.no_independent_lightbar_tracker_duration_ms;
    const auto detected_armor_count = input.detected_armor_count;
    const auto detected_lightbar_count = input.detected_lightbar_count;
    const auto * feedback = &input.feedback;
    const auto & gimbal_state = input.gimbal_state;
    const auto & gimbal_pos = input.gimbal_pos;
    const auto & command = input.command;
    const auto & command_source = input.command_source;
    const auto & aimer_command = input.aimer_command;
    const auto & plan = input.plan;
    const auto & switch_preview = input.switch_preview;
    const auto & solver = input.solver;
    const auto & tracker = input.tracker;
    const auto & tracker_state = input.tracker_state;
    const auto & aimer = input.aimer;
    const auto & tx_rates = input.tx_rates;
    const auto & wire_events = input.wire_events;
    auto & detected_armor_observations = input.raw_observations.armors;
    auto & pnp_candidate_branches = input.raw_observations.pnp_candidates;
    auto & detected_lightbar_observations = input.raw_observations.lightbars;
    const auto & aim_prediction_velocity = input.aim_prediction_velocity;
    const auto & loop_start_interval_ms = input.loop_start_interval_ms;
    const auto gimbal_pose_query_at = input.gimbal_pose_query_at;
    const auto process_started_at = input.process_started_at;
    const auto command_ready_at = input.command_ready_at;
    const auto tx_started_at = input.tx_started_at;
    const auto tx_returned_at = input.tx_returned_at;
    const auto frame_age = input.frame_age;
    const auto feedback_wait_duration = input.feedback_wait_duration;
    const auto pose_duration = input.pose_duration;
    const auto armor_detection_duration = frame.armor_detection_duration;
    const auto lightbar_detection_duration = frame.lightbar_detection_duration;
    const auto tracker_duration = input.tracker_duration;
    const auto aimer_duration = input.aimer_duration;
    const auto planner_duration = input.planner_duration;
    const auto shooter_duration = input.shooter_duration;
    const auto planner_start_steady_ns = input.planner_start_steady_ns;
    const auto planner_tx_prepare_steady_ns = input.planner_tx_prepare_steady_ns;
    const auto tx_yaw_vel = input.tx_yaw_vel;
    const auto tx_yaw_acc = input.tx_yaw_acc;
    const auto tx_pitch_vel = input.tx_pitch_vel;
    const auto tx_pitch_acc = input.tx_pitch_acc;
    const auto tx_yaw_vel_unscaled = input.tx_yaw_vel_unscaled;
    const auto tx_yaw_acc_unscaled = input.tx_yaw_acc_unscaled;
    const auto tx_pitch_vel_unscaled = input.tx_pitch_vel_unscaled;
    const auto tx_pitch_acc_unscaled = input.tx_pitch_acc_unscaled;
    const auto sweep_elapsed_s = input.sweep_elapsed_s;
    const auto & sweep_phase = input.sweep_phase;
    const auto & sweep_center = input.sweep_center;
    const auto target_distance = input.target_distance;
    const auto aim_bullet_speed = input.aim_bullet_speed;
    const auto rx_bullet_speed_valid = input.rx_bullet_speed_valid;
    const auto valid_bullet_speed = input.valid_bullet_speed;
    const auto frame_fresh_at_tx = input.frame_fresh_at_tx;
    const auto shooter_fire = input.shooter_fire;
    const auto distance_ok = input.distance_ok;
    const auto aimer_called = input.aimer_called;
    const auto planner_attempted = input.planner_attempted;
    const auto tx_sent = input.tx_sent;
    const auto record_jsonl = input.record_jsonl;
    const auto wire_events_dropped = input.wire_events_dropped;
    const auto enable_tx = options.enable_tx;
    const auto enable_fire = options.enable_fire;
    const auto gimbal_sweep = options.gimbal_sweep;
    const auto tx_yaw_velocity_ff_scale = options.tx_yaw_velocity_ff_scale;
    const auto tx_yaw_acceleration_ff_scale = options.tx_yaw_acceleration_ff_scale;
    const auto tx_pitch_velocity_ff_scale = options.tx_pitch_velocity_ff_scale;
    const auto tx_pitch_acceleration_ff_scale = options.tx_pitch_acceleration_ff_scale;
    const auto use_configured_aim_speed = options.use_configured_aim_speed;
    const auto aim_lateral_velocity_tau_ms = options.aim_lateral_velocity_tau_ms;
    constexpr auto planner_mode = auto_aim::PlannerMode::tx_pitch_only;
    constexpr const char * planner_mode_name = "tx_pitch_only";

    nlohmann::json data;
    data["frame"] = frame.sequence;
    add_video_record_fields(data, video_recording_enabled, video_submission);
    data["frame_skipped"] = 0;
    data["skip_reason_code"] = 0;
    data["pipeline_capture_queue_drops"] = pipeline_stats.capture_queue_drops;
    data["pipeline_result_queue_drops"] = pipeline_stats.result_queue_drops;
    data["pipeline_known_drop_skips"] = pipeline_stats.known_drop_skips;
    data["pipeline_reorder_skips"] = pipeline_stats.reorder_skips;
    data["pipeline_late_result_drops"] = pipeline_stats.late_result_drops;
    data["pipeline_timestamp_order_drops"] = pipeline_stats.timestamp_order_drops;
    data["pipeline_backpressure_events"] = 0;
    data["detection_count"] = armors.size();
    data["detected_armor_count"] = detected_armor_count;
    data["detected_lightbar_count"] = detected_lightbar_count;
    data["pipeline_frame_status"] = detected_armor_count == 0 &&
      detected_lightbar_count == 0 ? "no_detection" : "detected";
    data["target_count"] = targets.size();
    data["gimbal_command_enabled"] = enable_tx ? 1 : 0;
    data["enable_fire"] = enable_fire ? 1 : 0;
    data["cmd_control"] = command.control ? 1 : 0;
    data["cmd_fire"] = command.shoot ? 1 : 0;
    data["tx_fire"] = tx_sent && command.control && command.shoot ? 1 : 0;
    data["tx_command_rate_hz"] = tx_rates.command_hz;
    data["tx_control_rate_hz"] = tx_rates.control_hz;
    // 当前 RX 协议不含累计发弹计数；不得把 TX 开火请求冒充实际发弹。
    data["actual_shot_count"] = nullptr;
    data["gimbal_yaw_deg"] = gimbal_pos[0] * RAD_TO_DEG;
    data["gimbal_pitch_deg"] = -gimbal_pos[1] * RAD_TO_DEG;
    data["rx_feedback_yaw_deg"] = gimbal_state.yaw * RAD_TO_DEG;
    data["rx_feedback_pitch_deg"] = gimbal_state.pitch * RAD_TO_DEG;
    data["rx_feedback_yaw_vel_deg_s"] = gimbal_state.velocity_valid
      ? nlohmann::json(gimbal_state.yaw_vel * RAD_TO_DEG) : nlohmann::json(nullptr);
    data["rx_feedback_pitch_vel_deg_s"] = gimbal_state.velocity_valid
      ? nlohmann::json(gimbal_state.pitch_vel * RAD_TO_DEG) : nlohmann::json(nullptr);
    data["rx_feedback_velocity_valid"] = gimbal_state.velocity_valid ? 1 : 0;
    data["rx_feedback_age_ms"] = gimbal_state.received_at.time_since_epoch().count() > 0
      ? nlohmann::json(tools::duration_ms(command_ready_at - gimbal_state.received_at))
      : nlohmann::json(nullptr);
    data["cmd_yaw_deg"] = command.yaw * RAD_TO_DEG;
    data["cmd_pitch_deg"] = command.pitch * RAD_TO_DEG;
    data["cmd_yaw_vel_unscaled_deg_s"] = command.control
      ? tx_yaw_vel_unscaled * RAD_TO_DEG : 0.0;
    data["cmd_yaw_acc_unscaled_deg_s2"] = command.control
      ? tx_yaw_acc_unscaled * RAD_TO_DEG : 0.0;
    data["cmd_pitch_vel_unscaled_deg_s"] = command.control
      ? tx_pitch_vel_unscaled * RAD_TO_DEG : 0.0;
    data["cmd_pitch_acc_unscaled_deg_s2"] = command.control
      ? tx_pitch_acc_unscaled * RAD_TO_DEG : 0.0;
    data["cmd_yaw_vel_deg_s"] = command.control
      ? tx_yaw_vel * RAD_TO_DEG : 0.0;
    data["cmd_yaw_acc_deg_s2"] = command.control
      ? tx_yaw_acc * RAD_TO_DEG : 0.0;
    data["cmd_pitch_vel_deg_s"] = command.control
      ? tx_pitch_vel * RAD_TO_DEG : 0.0;
    data["cmd_pitch_acc_deg_s2"] = command.control
      ? tx_pitch_acc * RAD_TO_DEG : 0.0;
    data["tx_yaw_velocity_ff_scale"] = tx_yaw_velocity_ff_scale;
    data["tx_yaw_acceleration_ff_scale"] = tx_yaw_acceleration_ff_scale;
    data["tx_pitch_velocity_ff_scale"] = tx_pitch_velocity_ff_scale;
    data["tx_pitch_acceleration_ff_scale"] = tx_pitch_acceleration_ff_scale;
    data["gimbal_sweep_active"] =
      gimbal_sweep && command.control ? 1 : 0;
    data["gimbal_sweep_elapsed_s"] = gimbal_sweep
      ? nlohmann::json(sweep_elapsed_s) : nlohmann::json(nullptr);
    data["gimbal_sweep_phase"] = sweep_phase;
    data["gimbal_sweep_yaw_step_deg"] = gimbal_sweep
      ? nlohmann::json(tools::kGimbalSweepYawStepDeg) : nlohmann::json(nullptr);
    data["gimbal_sweep_center_yaw_deg"] = gimbal_sweep
      ? nlohmann::json(sweep_center.yaw * RAD_TO_DEG) : nlohmann::json(nullptr);
    data["gimbal_sweep_center_pitch_deg"] = gimbal_sweep
      ? nlohmann::json(sweep_center.pitch * RAD_TO_DEG) : nlohmann::json(nullptr);
    data["target_distance_m"] = target_distance;
    data["frame_age_ms"] =
      std::chrono::duration<double, std::milli>(frame_age).count();
    data["frame_fresh"] = frame_fresh_at_tx ? 1 : 0;
    data["bullet_speed_valid"] = rx_bullet_speed_valid ? 1 : 0;
    data["bullet_speed_mps"] = gimbal_state.bullet_speed;
    data["aim_bullet_speed_valid"] = valid_bullet_speed ? 1 : 0;
    data["aim_bullet_speed_mps"] = aim_bullet_speed;
    data["aim_bullet_speed_from_config"] = use_configured_aim_speed ? 1 : 0;
    data["aim_lateral_velocity_tau_ms"] = aim_lateral_velocity_tau_ms;
    if (aim_prediction_velocity) {
      data["aim_prediction_vx_mps"] = aim_prediction_velocity->x();
      data["aim_prediction_vy_mps"] = aim_prediction_velocity->y();
    }
    data["shooter_fire"] = shooter_fire ? 1 : 0;
    data["distance_ok"] = distance_ok ? 1 : 0;
    data["planner_control"] = plan.control ? 1 : 0;
    data["planner_fire"] = plan.fire ? 1 : 0;
    data["planner_fire_pitch_output_valid"] =
      plan.fire_pitch_output_valid ? 1 : 0;
    data["planner_fire_tx_execution_valid"] =
      plan.fire_tx_execution_valid ? 1 : 0;
    data["planner_fire_tx_reference_clear"] =
      plan.fire_tx_reference_clear ? 1 : 0;
    data["planner_fire_feedback_aligned"] =
      plan.fire_feedback_aligned ? 1 : 0;
    data["planner_fire_feedback_yaw_tolerance_deg"] =
      plan.fire_feedback_yaw_tolerance_rad * RAD_TO_DEG;
    data["planner_fire_pre_switch_clear"] =
      plan.fire_pre_switch_clear ? 1 : 0;
    data["planner_solver_converged"] = plan.solver_converged ? 1 : 0;
    data["planner_mode"] = planner_mode_name;
    data["planner_main_yaw_solver_present"] = plan.main_yaw_solver_present;
    data["planner_main_yaw_solver_skipped"] = plan.main_yaw_solver_skipped;
    data["planner_yaw_solver_iterations"] = plan.yaw_solver_iterations;
    data["planner_pitch_solver_iterations"] = plan.pitch_solver_iterations;
    data["planner_preview_switch_step"] = plan.preview_switch_step;
    data["planner_feedback_alignment_valid"] =
      plan.feedback_alignment_valid ? 1 : 0;
    data["planner_feedback_yaw_error_deg"] = plan.feedback_alignment_valid
      ? nlohmann::json(plan.feedback_yaw_error_rad * RAD_TO_DEG)
      : nlohmann::json(nullptr);
    data["planner_feedback_pitch_error_deg"] = plan.feedback_alignment_valid
      ? nlohmann::json(plan.feedback_pitch_error_rad * RAD_TO_DEG)
      : nlohmann::json(nullptr);
    data["planner_tx_yaw_to_pitch_ff_deg"] =
      plan.tx_yaw_to_pitch_ff_rad * RAD_TO_DEG;
    data["planner_fire_alignment_error_deg"] = plan.feedback_alignment_valid
      ? nlohmann::json(plan.fire_alignment_error_rad * RAD_TO_DEG)
      : nlohmann::json(nullptr);
    if (!targets.empty()) {
      const auto & target = targets.front();
      const auto x = target.ekf_x();
      const auto center_ypr = target.center_ypr();
      data["tracker_center_yaw_deg"] = center_ypr[0] * RAD_TO_DEG;
      data["tracker_center_pitch_deg"] = center_ypr[1] * RAD_TO_DEG;
      data["tracker_center_roll_deg"] = center_ypr[2] * RAD_TO_DEG;
      data["tracker_angular_velocity_rad_s"] = x[7];
    }
    const bool no_independent_lightbar_target_valid =
      !no_independent_lightbar_targets.empty();
    data["tracker_center_yaw_no_independent_lightbar_valid"] =
      no_independent_lightbar_target_valid ? 1 : 0;
    data["tracker_center_yaw_no_independent_lightbar_deg"] =
      no_independent_lightbar_target_valid
      ? nlohmann::json(
          no_independent_lightbar_targets.front().center_ypr()[0] * RAD_TO_DEG)
      : nlohmann::json(nullptr);
    data["tracker_no_independent_lightbar_duration_ms"] =
      no_independent_lightbar_tracker_enabled
      ? nlohmann::json(no_independent_lightbar_tracker_duration_ms)
      : nlohmann::json(nullptr);
    if (aimer_called && aimer.debug_aim_point.valid) {
      data["aim_armor_id"] = aimer.debug_aim_point.armor_id;
      data["aimer_yaw_deg"] = aimer_command.yaw * RAD_TO_DEG;
      data["aimer_pitch_deg"] = aimer_command.pitch * RAD_TO_DEG;
    }
    if (plan.diagnostic_valid) {
      data["planner_target_yaw_deg"] = plan.target_yaw * RAD_TO_DEG;
      data["planner_target_pitch_deg"] = plan.target_pitch * RAD_TO_DEG;
      data["planner_command_target_yaw_deg"] = plan.command_target_yaw * RAD_TO_DEG;
      data["planner_command_target_pitch_deg"] = plan.command_target_pitch * RAD_TO_DEG;
      data["planner_yaw_deg"] = plan.yaw * RAD_TO_DEG;
      data["planner_pitch_deg"] = plan.pitch * RAD_TO_DEG;
      data["planner_tx_raw_yaw_deg"] = plan.tx_yaw_valid
        ? nlohmann::json(plan.tx_raw_yaw * RAD_TO_DEG) : nlohmann::json(nullptr);
      if (plan.tx_yaw_valid) {
        data["planner_tx_yaw_deg"] = plan.tx_yaw * RAD_TO_DEG;
      } else {
        data["planner_tx_yaw_deg"] = nullptr;
      }
      data["planner_fire_reference_error_deg"] =
        plan.fire_reference_error_rad * RAD_TO_DEG;
    }
    if (record_jsonl) {
      data["event"] = "frame";
      data["pnp_selected_branches"] = nlohmann::json::array();
      for (const auto & armor : armors) {
        if (armor.pnp_branch_index < 0) continue;
        // 只记录实际进入 Tracker 的已选分支，便于与原始角点逐帧对照。
        const auto branches = solver.pnp_candidates(armor);
        const auto selected = std::find_if(
          branches.begin(), branches.end(),
          [&armor](const auto & candidate) {
            return candidate.branch_index == armor.pnp_branch_index;
          });
        nlohmann::json branch_log{
          {"class_id", armor.class_id},
          {"center_px", {armor.center.x, armor.center.y}},
          {"branch_index", armor.pnp_branch_index},
          {"car_tilt_deg", armor.pnp_car_tilt_deg},
          {"score_margin", armor.pnp_score_margin},
          {"raw_pnp_xyz_in_camera_m", nullptr},
          {"raw_pnp_xyz_in_gimbal_m", nullptr},
          {"raw_pnp_xyz_in_world_m", nullptr}};
        if (selected != branches.end()) {
          // 原始 PnP 坐标用于隔离坐标变换误差与 Tracker 后验变化。
          const auto xyz_in_gimbal =
            solver.R_gimbal2world().transpose() * selected->xyz_in_world;
          branch_log["raw_pnp_xyz_in_camera_m"] = nlohmann::json::array({
            selected->xyz_in_camera.x(),
            selected->xyz_in_camera.y(),
            selected->xyz_in_camera.z()});
          branch_log["raw_pnp_xyz_in_gimbal_m"] = nlohmann::json::array({
            xyz_in_gimbal.x(), xyz_in_gimbal.y(), xyz_in_gimbal.z()});
          branch_log["raw_pnp_xyz_in_world_m"] = nlohmann::json::array({
            selected->xyz_in_world.x(),
            selected->xyz_in_world.y(),
            selected->xyz_in_world.z()});
        }
        data["pnp_selected_branches"].push_back(std::move(branch_log));
      }
      data["detected_armor_observations"] =
        std::move(detected_armor_observations);
      data["pnp_candidate_branches"] = std::move(pnp_candidate_branches);
      data["detected_lightbar_observations"] =
        std::move(detected_lightbar_observations);
    }
    data["capture_steady_ns"] = tools::steady_ns(frame.timestamp);
    data["gimbal_pose_query_steady_ns"] = tools::steady_ns(gimbal_pose_query_at);
    data["log_steady_ns"] = tools::steady_ns(std::chrono::steady_clock::now());
    // 计时从主机收到 SDK 图像的时间戳开始，不代表传感器曝光时刻。
    data["latency_loop_start_interval_ms"] = loop_start_interval_ms
      ? nlohmann::json(*loop_start_interval_ms) : nlohmann::json(nullptr);
    data["latency_capture_to_process_start_ms"] =
      tools::duration_ms(process_started_at - frame.timestamp);
    data["latency_pipeline_backpressure_ms"] = 0.0;
    data["latency_inference_queue_wait_ms"] = tools::duration_ms(frame.inference_queue_wait);
    data["latency_inference_result_wait_ms"] = tools::duration_ms(frame.result_queue_wait);
    data["latency_pipeline_queue_wait_ms"] = tools::duration_ms(frame.result_queue_wait);
    data["latency_feedback_wait_ms"] = tools::duration_ms(feedback_wait_duration);
    data["feedback_bracket_ms"] = feedback->bracket_ms;
    data["feedback_interpolation_ratio"] = feedback->interpolation_ratio;
    if (record_jsonl) {
      const auto quaternion_json = [](const Eigen::Quaterniond & q) {
        return nlohmann::json::array({q.x(), q.y(), q.z(), q.w()});
      };
      data["feedback_q_xyzw"] = quaternion_json(feedback->q);
      data["feedback_q_before_xyzw"] = quaternion_json(feedback->q_before);
      data["feedback_q_after_xyzw"] = quaternion_json(feedback->q_after);
      data["feedback_before_steady_ns"] = tools::steady_ns(feedback->before_at);
      data["feedback_after_steady_ns"] = tools::steady_ns(feedback->after_at);
      const Eigen::Matrix3d R_gimbal2world = solver.R_gimbal2world();
      data["R_gimbal2world"] = nlohmann::json::array();
      for (int row = 0; row < 3; ++row) {
        data["R_gimbal2world"].push_back({
          R_gimbal2world(row, 0),
          R_gimbal2world(row, 1),
          R_gimbal2world(row, 2)});
      }
    }
    data["latency_pose_ms"] = tools::duration_ms(pose_duration);
    data["latency_armor_detection_ms"] = tools::duration_ms(armor_detection_duration);
    data["latency_lightbar_detection_ms"] = tools::duration_ms(lightbar_detection_duration);
    data["latency_tracker_ms"] = tools::duration_ms(tracker_duration);
    data["latency_aimer_ms"] = tools::duration_ms(aimer_duration);
    data["latency_planner_ms"] = tools::duration_ms(planner_duration);
    data["latency_shooter_ms"] = tools::duration_ms(shooter_duration);
    data["latency_process_start_to_command_ready_ms"] =
      tools::duration_ms(command_ready_at - process_started_at);
    data["latency_capture_to_command_ready_ms"] =
      tools::duration_ms(command_ready_at - frame.timestamp);
    data["latency_tx_call_ms"] = enable_tx
      ? nlohmann::json(tools::duration_ms(tx_returned_at - tx_started_at))
      : nlohmann::json(nullptr);
    data["latency_capture_to_tx_return_ms"] = enable_tx
      ? nlohmann::json(tools::duration_ms(tx_returned_at - frame.timestamp))
      : nlohmann::json(nullptr);
    data["aimer_called"] = aimer_called;
    data["tracker_state"] = tracker_state;
    data["tracker_generation"] = tracker.target_generation();
    data["tracker_observation_accepted"] = tracker.observation_accepted();
    const auto & uvl_trace = tracker.uvl_frame_trace();
    data["uvl_trace_generation"] = uvl_trace.prediction_valid
      ? nlohmann::json(uvl_trace.target_generation) : nlohmann::json(nullptr);
    data["uvl_update_attempted"] = uvl_trace.update_attempted;
    data["uvl_update_accepted"] = uvl_trace.update_accepted;
    data["uvl_full_armor_factor_count"] = uvl_trace.full_armor_factor_count;
    data["uvl_eligible_lightbar_count"] = uvl_trace.eligible_lightbar_count;
    data["uvl_duplicate_lightbar_count"] = uvl_trace.duplicate_lightbar_count;
    data["uvl_independent_factor_count"] = uvl_trace.independent_factor_count;
    const auto & association = tracker.association_debug();
    data["association_assignment_mode"] = association.assignment_mode;
    if (record_jsonl) {
      data["association_model_candidates"] = nlohmann::json::array();
      for (int index = 0; index < association.model_candidate_count; ++index) {
        const auto & candidate =
          association.model_candidates[static_cast<std::size_t>(index)];
        data["association_model_candidates"].push_back({
          {"detection_index", candidate.detection_index},
          {"model_id", candidate.model_id},
          {"selected", candidate.selected},
          {"gate_passed", candidate.gate_passed},
          {"physical_feasible", candidate.physical_feasible},
          {"image_cost", candidate.image_ranking_cost},
          {"corner_rms_px", candidate.image_min_corner_rms_px},
          {"mahalanobis_distance", candidate.mahalanobis_distance}});
      }
      data["uvl_bar_observations"] = nlohmann::json::array();
      for (const auto & bar : uvl_trace.observed_bars) {
        data["uvl_bar_observations"].push_back({
          {"source", bar.independent ? "independent_lightbar" : "full_armor"},
          {"armor_id", bar.armor_id},
          {"side", bar.is_left ? "left" : "right"},
          {"top_px", nlohmann::json::array({bar.top.x, bar.top.y})},
          {"bottom_px", nlohmann::json::array({bar.bottom.x, bar.bottom.y})}});
      }
    }
    data["observation_type"] = uvl_trace.full_armor_factor_count > 0
      ? (uvl_trace.independent_factor_count > 0 ? "mixed" : "full_armor")
      : (uvl_trace.independent_factor_count > 0 ? "single_lightbar" : "none");
    data["update_reject_reason"] = uvl_trace.reject_reason.empty()
      ? nlohmann::json(nullptr) : nlohmann::json(uvl_trace.reject_reason);
    if (record_jsonl) {
      data["aimer_fly_time_converged"] = aimer_called
        ? nlohmann::json(aimer.debug_fly_time_converged) : nlohmann::json(nullptr);
      data["aimer_iteration_trace"] = nlohmann::json::array();
      if (aimer_called) {
        for (std::size_t i = 0; i < aimer.debug_iteration_trace_size; ++i) {
          const auto & trace = aimer.debug_iteration_trace[i];
          data["aimer_iteration_trace"].push_back({
            {"iteration", trace.iteration},
            {"armor_id", trace.armor_id},
            {"candidate_lock_id", trace.candidate_lock_id},
            {"prediction_dt_ms", trace.prediction_dt_ms},
            {"input_fly_time_ms", trace.input_fly_time_ms},
            {"output_fly_time_ms", trace.output_fly_time_ms},
            {"delta_fly_time_ms", trace.delta_fly_time_ms},
            {"selected_point_yaw_deg", trace.selected_point_yaw_rad * RAD_TO_DEG},
            {"selected_point_distance_m", trace.selected_point_distance_m},
            {"converged", trace.converged}});
        }
      }
      data["tracker_x_pred_before_update"] = uvl_trace.prediction_valid
        ? nlohmann::json(uvl_trace.state_before) : nlohmann::json(nullptr);
      data["tracker_x_after_update"] = uvl_trace.prediction_valid
        ? nlohmann::json(uvl_trace.state_after) : nlohmann::json(nullptr);
      data["tracker_P_pred_before_update"] =
        uvl_trace.prediction_valid && uvl_trace.update_attempted
        ? nlohmann::json(uvl_trace.covariance_before) : nlohmann::json(nullptr);
      data["uvl_factor_trace"] = nlohmann::json::array();
      for (const auto & factor : uvl_trace.factors) {
        // 每根灯条保留独立诊断，避免同帧整板和额外灯条混合时平均残差掩盖异常。
        data["uvl_factor_trace"].push_back({
          {"source", factor.independent ? "independent_lightbar" : "full_armor"},
          {"armor_id", factor.armor_id},
          {"side", factor.is_left ? "left" : "right"},
          {"residual_uvl", factor.valid
            ? nlohmann::json(factor.innovation) : nlohmann::json(nullptr)},
          {"nis_prior", factor.valid
            ? nlohmann::json(factor.nis) : nlohmann::json(nullptr)},
          {"rejected_by_nis_gate", factor.rejected_by_nis_gate},
          {"factor_reject_reason", factor.reject_reason.empty()
            ? nlohmann::json(nullptr) : nlohmann::json(factor.reject_reason)},
          {"contributed_to_accepted_update", factor.contributed_to_accepted_update}});
      }
    }
    data["aimer_control"] = aimer_command.control;
    if (aimer_called) {
      data["aimer_prediction_dt_ms"] = aimer.debug_prediction_dt * 1000.0;
      data["aimer_base_prediction_dt_ms"] = aimer.debug_base_prediction_dt * 1000.0;
      data["aimer_delay_ms"] = aimer.debug_delay_time * 1000.0;
      data["aimer_fly_time_ms"] = aimer.debug_fly_time * 1000.0;
      data["aimer_high_speed_mode"] = aimer.debug_high_speed_mode;
    }
    if (!targets.empty()) {
      const auto & target = targets.front();
      const auto x = target.ekf_x();
      data["tracker_x_m"] = x[0];
      data["tracker_vx_mps"] = x[1];
      data["tracker_y_m"] = x[2];
      data["tracker_vy_mps"] = x[3];
      data["tracker_z_m"] = x[4];
      data["tracker_vz_mps"] = x[5];
      const auto center_ypr = target.center_ypr();
      data["tracker_yaw_rad"] = center_ypr[0];
      data["tracker_pitch_rad"] = center_ypr[1];
      data["tracker_roll_rad"] = center_ypr[2];
      data["tracker_angular_velocity_rad_s"] = x[7];
      data["tracker_r1_m"] = x[8];
      data["tracker_r2_m"] = x[9];
      data["tracker_dz_m"] = x[10];
      data["tracker_rot_y_component_rad"] = x[11];
      data["tracker_rot_x_component_rad"] = x[12];
      data["tracker_offset_x_m"] = x.size() > 13 ? x[13] : 0.0;
      data["tracker_offset_y_m"] = x.size() > 14 ? x[14] : 0.0;
      data["tracker_dz2_m"] = x.size() > 15 ? x[15] : 0.0;
      data["tracker_dz3_m"] = x.size() > 16 ? x[16] : 0.0;
      data["tracker_dr20_m"] = x.size() > 17 ? x[17] : 0.0;
      data["tracker_dr31_m"] = x.size() > 18 ? x[18] : 0.0;
      data["tracker_last_armor_id"] = target.last_id;
      const auto & metrics = target.ekf().data;
      for (const char * key : {
             "residual_yaw", "residual_pitch", "residual_distance", "residual_angle",
             "residual_armor_roll", "residual_armor_pitch", "residual_armor_yaw",
             "residual_uvl_angle", "residual_uvl_center_u", "residual_uvl_center_v",
             "residual_uvl_length",
             "nis", "nis_prior_joint", "nis_prior_joint_fail", "nees", "nis_fail",
             "nees_fail", "recent_nis_failures"}) {
        const auto it = metrics.find(key);
        if (it != metrics.end()) data[key] = it->second;
      }
    }
    data["planner_attempted"] = planner_attempted;
    data["planner_diagnostic_valid"] = plan.diagnostic_valid;
    data["planner_status"] = !planner_attempted ? "not_run" :
      !plan.diagnostic_valid ? "invalid" :
      planner_mode == auto_aim::PlannerMode::tx_pitch_only
        ? "tx_pitch_only_main_yaw_skipped" :
      plan.solver_converged ? "ok" : "unconverged_reference";
    data["planner_yaw_solver_status"] = plan.yaw_solver_status;
    data["planner_pitch_solver_status"] = plan.pitch_solver_status;
    data["planner_yaw_primal_residual_max"] = plan.yaw_primal_residual_max;
    data["planner_yaw_dual_residual_max"] = plan.yaw_dual_residual_max;
    data["planner_pitch_primal_residual_max"] = plan.pitch_primal_residual_max;
    data["planner_pitch_dual_residual_max"] = plan.pitch_dual_residual_max;
    data["planner_preview_switch_id"] = plan.preview_switch_id;
    data["planner_target_armor_id"] = plan.diagnostic_valid
      ? nlohmann::json(plan.planner_target_armor_id) : nlohmann::json(nullptr);
    data["planner_switch_accel_limit_bypassed"] =
      plan.planner_switch_accel_limit_bypassed ? 1 : 0;
    data["planner_gimbal_response_delay_ms"] = plan.gimbal_response_delay_ms;
    data["planner_target_lead_compensation_ms"] = plan.target_lead_compensation_ms;
    data["planner_tx_phase"] = plan.tx_timeline_phase;
    data["planner_tx_armor_switch"] = plan.tx_armor_switch ? 1 : 0;
    data["planner_tx_preview_active"] = plan.tx_switch_preview_active ? 1 : 0;
    data["planner_tx_step_yaw_deg"] = plan.tx_step_yaw_rad * RAD_TO_DEG;
    data["planner_tx_to_raw_error_deg"] = plan.tx_to_raw_error_rad * RAD_TO_DEG;
    data["planner_tx_mpc_action_finite"] = plan.tx_mpc_action_finite ? 1 : 0;
    data["planner_tx_mpc_solver_status"] = plan.tx_mpc_solver_status;
    data["planner_tx_mpc_iterations"] = plan.tx_mpc_iterations;
    data["planner_tx_mpc_primal_residual_max"] = plan.tx_mpc_primal_residual_max;
    data["planner_tx_mpc_dual_residual_max"] = plan.tx_mpc_dual_residual_max;
    if (plan.diagnostic_valid) {
      data["planner_yaw_vel_rad_s"] = plan.yaw_vel;
      data["planner_pitch_vel_rad_s"] = plan.pitch_vel;
      data["planner_yaw_acc_rad_s2"] = plan.yaw_acc;
      data["planner_pitch_acc_rad_s2"] = plan.pitch_acc;
      data["planner_target_yaw_100ms_deg"] = plan.target_yaw_100ms * RAD_TO_DEG;
      data["planner_yaw_100ms_deg"] = plan.yaw_100ms * RAD_TO_DEG;
      data["planner_target_pitch_100ms_deg"] = plan.target_pitch_100ms * RAD_TO_DEG;
      data["planner_pitch_100ms_deg"] = plan.pitch_100ms * RAD_TO_DEG;
      data["planner_command_target_yaw_vel_rad_s"] =
        plan.command_target_yaw_vel;
    }
    data["tx_command_source"] = command_source;
    data["tx_command_sent"] = tx_sent;
    data["tx_command_fire_flag"] = tx_sent
      ? nlohmann::json(command.control && command.shoot ? 1 : 0)
      : nlohmann::json(nullptr);
    if (record_jsonl) {
      data["planner_start_steady_ns"] = planner_start_steady_ns > 0
        ? nlohmann::json(planner_start_steady_ns) : nlohmann::json(nullptr);
      data["planner_tx_prepare_steady_ns"] = planner_tx_prepare_steady_ns > 0
        ? nlohmann::json(planner_tx_prepare_steady_ns) : nlohmann::json(nullptr);
      data["planner_preview_valid"] = switch_preview.valid;
      data["planner_preview_step_dt_ms"] = auto_aim::DT * 1000.0;
      data["planner_preview_base_offset_ms"] = switch_preview.valid
        ? nlohmann::json(switch_preview.trajectory_base_offset_ms)
        : nlohmann::json(nullptr);
      data["planner_preview_yaw_sequence_deg"] = nlohmann::json::array();
      data["planner_preview_yaw_velocity_sequence_rad_s"] =
        nlohmann::json::array();
      data["planner_preview_armor_id_sequence"] = nlohmann::json::array();
      data["planner_target_armor_id_sequence"] = nlohmann::json::array();
      if (plan.diagnostic_valid) {
        for (const int id : plan.planner_target_armor_id_sequence) {
          data["planner_target_armor_id_sequence"].push_back(id);
        }
      }
      if (switch_preview.valid) {
        for (std::size_t step = 0; step < auto_aim::HORIZON; ++step) {
          data["planner_preview_yaw_sequence_deg"].push_back(
            switch_preview.yaw_rad[step] * RAD_TO_DEG);
          data["planner_preview_yaw_velocity_sequence_rad_s"].push_back(
            switch_preview.yaw_vel_rad_s[step]);
          data["planner_preview_armor_id_sequence"].push_back(
            switch_preview.armor_id[step]);
        }
      }
      const int switch_step = switch_preview.switch_step;
      const bool switch_sample_valid =
        switch_preview.valid && switch_preview.switch_id >= 0 &&
        switch_step >= 0 && switch_step < auto_aim::HORIZON &&
        switch_preview.armor_id[static_cast<std::size_t>(switch_step)] ==
          switch_preview.switch_id;
      if (switch_sample_valid) {
        const auto switch_index = static_cast<std::size_t>(switch_step);
        data["planner_preview_switch_yaw_deg"] =
          switch_preview.yaw_rad[switch_index] * RAD_TO_DEG;
        data["planner_preview_switch_yaw_vel_rad_s"] =
          switch_preview.yaw_vel_rad_s[switch_index];
        if (planner_start_steady_ns > 0) {
          const auto base_ns = planner_start_steady_ns +
            static_cast<std::int64_t>(
              switch_preview.trajectory_base_offset_ms * 1e6);
          data["planner_preview_base_steady_ns"] = base_ns;
          data["planner_preview_switch_steady_ns"] = base_ns +
            static_cast<std::int64_t>(switch_step * auto_aim::DT * 1e9);
        } else {
          data["planner_preview_base_steady_ns"] = nullptr;
          data["planner_preview_switch_steady_ns"] = nullptr;
        }
      } else {
        data["planner_preview_switch_yaw_deg"] = nullptr;
        data["planner_preview_switch_yaw_vel_rad_s"] = nullptr;
        data["planner_preview_base_steady_ns"] = nullptr;
        data["planner_preview_switch_steady_ns"] = nullptr;
      }
      data["wire_trace_events"] = nlohmann::json::array();
      for (const auto & event : wire_events) {
        data["wire_trace_events"].push_back(wire_event_json(event));
      }
    }
    data["wire_events_dropped"] = wire_events_dropped;
    return data;
}

nlohmann::json build_skip_telemetry(const SkipTelemetryInput & input)
{
    const auto & frame = input.frame;
    const auto & pipeline_stats = input.pipeline_stats;
    const auto & tx_rates = input.tx_rates;
    const auto valid_age_at_start = input.valid_age_at_start;
    const auto hold_sent = input.hold_sent;
    const auto gimbal_pose_query_at = input.gimbal_pose_query_at;
    const auto feedback_wait_duration = input.feedback_wait_duration;
    nlohmann::json data{
        {"event", "skip"},
        {"frame", frame.sequence},
        {"frame_skipped", 1},
        {"skip_reason_code", valid_age_at_start ? 1 : 2},
        {"capture_steady_ns", tools::steady_ns(frame.timestamp)},
        {"gimbal_pose_query_steady_ns", tools::steady_ns(gimbal_pose_query_at)},
        {"skip_reason", valid_age_at_start
            ? "no_fresh_feedback_bracket" : "stale_before_tracking"},
        {"detected_armor_count", frame.armors.size()},
        {"detected_lightbar_count", frame.lightbars.size()},
        {"pipeline_frame_status", frame.armors.empty() && frame.lightbars.empty()
            ? "no_detection" : "detected"},
        {"latency_armor_detection_ms", tools::duration_ms(frame.armor_detection_duration)},
        {"latency_lightbar_detection_ms", tools::duration_ms(frame.lightbar_detection_duration)},
        {"latency_pipeline_backpressure_ms", 0.0},
        {"pipeline_backpressure_events", 0},
        {"latency_inference_queue_wait_ms", tools::duration_ms(frame.inference_queue_wait)},
        {"latency_inference_result_wait_ms", tools::duration_ms(frame.result_queue_wait)},
        {"latency_pipeline_queue_wait_ms", tools::duration_ms(frame.result_queue_wait)},
        {"pipeline_capture_queue_drops", pipeline_stats.capture_queue_drops},
        {"pipeline_result_queue_drops", pipeline_stats.result_queue_drops},
        {"pipeline_known_drop_skips", pipeline_stats.known_drop_skips},
        {"pipeline_reorder_skips", pipeline_stats.reorder_skips},
        {"latency_feedback_wait_ms", tools::duration_ms(feedback_wait_duration)},
        {"tx_command_sent", hold_sent},
        {"tx_command_rate_hz", tx_rates.command_hz},
        {"tx_control_rate_hz", tx_rates.control_hz},
        {"tx_command_fire_flag", hold_sent ? nlohmann::json(0) : nlohmann::json(nullptr)},
        {"wire_events_dropped", input.wire_events_dropped}};
    add_video_record_fields(data, input.video_recording_enabled, input.video_submission);
    if (input.record_jsonl) {
        data["wire_trace_events"] = nlohmann::json::array();
        for (const auto & event : input.wire_events) {
            data["wire_trace_events"].push_back(wire_event_json(event));
        }
    }
    return data;
}
}  // namespace sentry
