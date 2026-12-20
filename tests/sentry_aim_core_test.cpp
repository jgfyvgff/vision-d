#include <Eigen/Geometry>
#include <atomic>
#include <chrono>
#include <cmath>
#include <list>
#include <mutex>
#include <stdexcept>
#include <opencv2/core.hpp>
#include <string>
#include <thread>
#include <utility>
#include <vector>

#include "tools/async_debug_display.hpp"
#include "tools/gimbal_sweep_trajectory.hpp"
#include "src/sentry_auto_aim/aim_pipeline.hpp"
#include "tasks/auto_aim/control/command_policy.hpp"
#include "tasks/auto_aim/debug/debug_view.hpp"
#include "src/sentry_auto_aim/frame_telemetry.hpp"

namespace
{
void require(bool condition, const char * message)
{
    if (!condition) throw std::runtime_error(message);
}

void test_sweep_trajectory()
{
    const tools::GimbalSweepConfig config{2.0, 1.0, 8.0, 32.0, 34.0};
    const auto started = std::chrono::steady_clock::time_point{};
    const auto at_start = tools::sample_gimbal_sweep(
        config, 0.3, -0.2, started, started, true);
    require(at_start.abort_reason.empty() && at_start.phase == "slow_sine",
            "sweep must start in the sine phase");
    require(std::abs(at_start.yaw_rad - 0.3) < 1e-12,
            "sweep yaw must start at the RX center");
    require(std::abs(at_start.pitch_rad + 0.2 - CV_PI / 180.0) < 1e-12,
            "sweep pitch must keep its quarter-period phase");
    const auto at_step = tools::sample_gimbal_sweep(
        config, 0.3, -0.2, started, started + std::chrono::seconds(32), true);
    require(at_step.phase == "yaw_step_hold" &&
            std::abs(at_step.yaw_rad - 0.3 - 5.0 * CV_PI / 180.0) < 1e-12,
            "sweep step must start from the sine endpoint");
    require(at_step.yaw_velocity_rad_s == 0.0 && at_step.yaw_acceleration_rad_s2 == 0.0,
            "step hold must send zero feedforward");
    const auto stopped = tools::sample_gimbal_sweep(
        config, 0.3, -0.2, started, started + std::chrono::seconds(34), true);
    require(stopped.abort_reason == "duration_complete", "sweep duration must stop output");
    const auto mode_lost = tools::sample_gimbal_sweep(
        config, 0.3, -0.2, started, started + std::chrono::seconds(1), false);
    require(mode_lost.abort_reason == "gimbal_mode_changed", "mode change must stop output");
}

void test_skip_telemetry()
{
    sentry::CapturedFrame frame;
    frame.sequence = 17;
    frame.timestamp = std::chrono::steady_clock::time_point(std::chrono::milliseconds(100));
    sentry::FrameCaptureWorker::Stats stats;
    stats.capture_queue_drops = 2;
    tools::VideoRecordSubmission video;
    video.status = "disabled";
    std::vector<io::GimbalWireEvent> events;
    sentry::SkipTelemetryInput input{
        frame, stats, video, events, frame.timestamp,
        std::chrono::milliseconds(2), {1.0, 0.0},
        false, true, false, false, 0};
    const auto plot = sentry::build_skip_telemetry(input);
    require(plot.at("frame") == 17 && plot.at("skip_reason_code") == 2,
            "skip frame and stale reason must be retained");
    require(plot.at("pipeline_capture_queue_drops") == 2,
            "skip telemetry must retain queue counters");
    require(plot.at("tx_command_fire_flag") == 0 &&
            !plot.contains("wire_trace_events"),
            "plotter mode must retain zero fire and omit detailed wire trace");
    input.record_jsonl = true;
    const auto jsonl = sentry::build_skip_telemetry(input);
    require(jsonl.at("wire_trace_events").is_array(),
            "JSONL mode must include the wire trace array");
}

void test_command_policy()
{
    const auto_aim::CommandFeedforward raw{0.4, -3.0, -0.2, 1.0};
    const auto scaled = auto_aim::scale_feedforward(raw, {1.0, 0.2, 0.5, 1.0});
    require(std::abs(scaled.yaw_acceleration + 0.6) < 1e-12 &&
            std::abs(scaled.pitch_velocity + 0.1) < 1e-12 &&
            auto_aim::feedforward_finite(scaled),
            "axis-specific feedforward scales must affect only selected TX values");
    auto_aim::FireGateInput gate{false, true, true, true, true, true, true, true, true};
    require(auto_aim::request_fire(gate), "all existing fire conditions must permit request");
    gate.planner_fire = false;
    require(!auto_aim::request_fire(gate), "Planner fire gate must still block request");
    gate.planner_fire = true;
    gate.gimbal_sweep = true;
    require(!auto_aim::request_fire(gate), "sweep must always block fire");

    const auto t0 = std::chrono::steady_clock::time_point{};
    auto_aim::FireRateLimiter unlimited(0.0, 35.0);
    require(unlimited.apply(true, t0) &&
            unlimited.apply(true, t0 + std::chrono::milliseconds(10)) &&
            !unlimited.apply(false, t0 + std::chrono::milliseconds(20)),
            "zero max_rate_hz must pass raw fire through unchanged");

    // 8 Hz -> 125 ms 周期、35 ms 脉宽：首帧立刻击发，35 ms 后拉低休眠，125 ms 后进入下一发。
    auto_aim::FireRateLimiter limited(8.0, 35.0);
    require(limited.apply(true, t0), "first allowed frame must fire immediately");
    require(limited.apply(true, t0 + std::chrono::milliseconds(20)),
            "pulse must remain high within pulse_duration_ms");
    require(!limited.apply(true, t0 + std::chrono::milliseconds(35)),
            "pulse must drop after pulse_duration_ms for feeder coast-down");
    require(!limited.apply(true, t0 + std::chrono::milliseconds(110)),
            "cooldown must hold fire low until next period");
    require(limited.apply(true, t0 + std::chrono::milliseconds(125)),
            "next pulse must start once period elapses");
    // 脉冲中途上游关火必须立即截断，且短时间抖动恢复不得突破冷却周期连发。
    require(!limited.apply(false, t0 + std::chrono::milliseconds(135)),
            "raw_fire=false must immediately cut an active pulse");
    require(!limited.apply(true, t0 + std::chrono::milliseconds(150)),
            "brief re-enable within period must respect cooldown");
    require(limited.apply(true, t0 + std::chrono::milliseconds(250)),
            "fire must resume cleanly once full period elapses");
}

void test_shutdown_telemetry()
{
    tools::VideoRecordStats video;
    video.queued_frames = 4;
    video.written_frames = 3;
    std::vector<io::GimbalWireEvent> events;
    const auto data = sentry::build_shutdown_telemetry(
        true, "duration_complete", true, video, 2, events,
        std::chrono::steady_clock::time_point{});
    require(data.at("gimbal_sweep_stop_reason") == "duration_complete" &&
            data.at("video_frames_written") == 3 &&
            data.at("wire_events_dropped") == 2,
            "shutdown event must retain sweep, video, and wire statistics");
}

void test_empty_target_core(const std::string & config_path)
{
    sentry::AimPipeline core(
        config_path, 20.0, false, false, false);
    const auto frame_timestamp = std::chrono::steady_clock::now();
    io::MatchedGimbalPose feedback;
    feedback.q = Eigen::Quaterniond::Identity();
    bool observed_before_tracking = false;
    const auto tracking = core.track(
        {}, {}, frame_timestamp, feedback,
        [&observed_before_tracking](const auto & armors, const auto & lightbars,
                                    const auto &) {
            require(armors.empty() && lightbars.empty(),
                    "raw observer must see observations before Tracker mutation");
            observed_before_tracking = true;
        });
    require(observed_before_tracking, "raw observer must run synchronously");
    require(tracking.targets.empty() && tracking.tracker_state == core.tracker().state(),
            "empty observation must pass through Tracker without fabricating a target");
    io::GimbalState state;
    state.yaw = 0.2F;
    state.pitch = -0.1F;
    state.bullet_speed = 16.0F;
    const auto aiming = core.plan(tracking, frame_timestamp, state, {false, 0.0});
    require(!aiming.command.control && !aiming.command.shoot &&
            std::abs(aiming.command.yaw - state.yaw) < 1e-12 &&
            std::abs(aiming.command.pitch - state.pitch) < 1e-12,
            "no target must keep the latest RX command and disable fire");
    require(!aiming.planner_attempted && !aiming.selected_armor_id,
            "no target must not enter Planner");
    cv::Mat image(480, 640, CV_8UC3, cv::Scalar(0, 0, 0));
    const auto debug_image = auto_aim::render_debug_view(
        image, 1, tracking.armors, tracking.targets, core.solver(), core.aimer(),
        false, tracking.tracker_state, aiming.command);
    require(debug_image.cols == 320 && debug_image.rows == 240,
            "debug view must keep the original half-size display contract");
    core.reset_tx_yaw();
}

void test_tracking_matches_reference(const std::string & config_path)
{
    sentry::AimPipeline core(config_path, 20.0, false, false, false);
    auto_aim::Solver reference_solver(config_path);
    auto_aim::Tracker reference_tracker(config_path, reference_solver);
    io::MatchedGimbalPose feedback;
    feedback.q = Eigen::Quaterniond(
        0.4976096812197345, 0.012762641984074065,
        0.009238304336140073, -0.8672579626956294);
    const auto base_time = std::chrono::steady_clock::now();
    bool saw_target = false;
    for (int frame_index = 0; frame_index < 20; ++frame_index) {
        const auto timestamp = base_time + std::chrono::milliseconds(10 * frame_index);
        const std::vector<cv::Point2f> points{
            {641.6827F, 591.0577F}, {691.0096F, 589.3269F},
            {691.8750F, 609.6635F}, {642.5481F, 611.3942F}};
        // 两条链各自构造观测，防止 Tracker 对输入的就地修改互相影响。
        std::list<auto_aim::Armor> core_armors;
        std::list<auto_aim::Armor> reference_armors;
        core_armors.emplace_back(0, 0.999F, cv::Rect(641, 575, 54, 43), points);
        reference_armors.emplace_back(0, 0.999F, cv::Rect(641, 575, 54, 43), points);
        const auto tracking = core.track(
            std::move(core_armors), {}, timestamp, feedback);
        reference_solver.set_R_gimbal2world(feedback.q);
        std::list<auto_aim::Lightbar> reference_lightbars;
        const auto expected_targets = reference_tracker.track(
            reference_armors, reference_lightbars, timestamp);
        require(tracking.tracker_state == reference_tracker.state(),
                "extracted tracking must preserve Tracker state transitions");
        require(tracking.targets.size() == expected_targets.size(),
                "extracted tracking must preserve selected target count");
        if (!tracking.targets.empty()) {
            saw_target = true;
            require((tracking.targets.front().ekf_x() -
                     expected_targets.front().ekf_x()).norm() < 1e-9,
                    "extracted tracking must preserve target state");
        }
    }
    require(saw_target, "tracking fixture must exercise a nonempty target");
}

void test_async_debug_display_nonblocking_and_keys()
{
    std::mutex state_mutex;
    std::vector<int> shown_ids;
    std::vector<std::string> destroyed_windows;
    std::thread::id gui_thread_id;
    bool gui_thread_consistent = true;
    std::atomic<int> next_key{-1};

    auto record_thread = [&]() {
        std::lock_guard<std::mutex> lock(state_mutex);
        const auto current = std::this_thread::get_id();
        if (gui_thread_id == std::thread::id{}) {
            gui_thread_id = current;
        } else if (gui_thread_id != current) {
            gui_thread_consistent = false;
        }
    };

    tools::AsyncDebugDisplay::Backend slow_backend{
        [&](const std::string &, const cv::Mat & frame) {
            record_thread();
            // 模拟 X11 / 远程桌面刷新阻塞 25 ms，验证提交线程绝不等待。
            std::this_thread::sleep_for(std::chrono::milliseconds(25));
            std::lock_guard<std::mutex> lock(state_mutex);
            shown_ids.push_back(static_cast<int>(frame.at<std::uint8_t>(0, 0)));
        },
        [&](int) {
            record_thread();
            return next_key.exchange(-1);
        },
        [&](const std::string & name) {
            record_thread();
            std::lock_guard<std::mutex> lock(state_mutex);
            destroyed_windows.push_back(name);
        }};

    {
        tools::AsyncDebugDisplay display(std::chrono::milliseconds(0), slow_backend);
        const auto submit_started = std::chrono::steady_clock::now();
        for (int i = 1; i <= 30; ++i) {
            require(
                display.submit("win_a", [i]() {
                    return cv::Mat(4, 4, CV_8UC1, cv::Scalar(i));
                }),
                "zero-interval async display must accept every submission");
        }
        const auto submit_elapsed_ms = std::chrono::duration<double, std::milli>(
            std::chrono::steady_clock::now() - submit_started).count();
        require(submit_elapsed_ms < 20.0,
                "30 submissions must not block on slow 25ms/frame display backend");

        // 等待最新帧展示完成并验证单槽覆盖语义。
        const auto wait_deadline = std::chrono::steady_clock::now() + std::chrono::seconds(2);
        while (std::chrono::steady_clock::now() < wait_deadline) {
            {
                std::lock_guard<std::mutex> lock(state_mutex);
                if (!shown_ids.empty() && shown_ids.back() == 30) break;
            }
            std::this_thread::sleep_for(std::chrono::milliseconds(5));
        }
        {
            std::lock_guard<std::mutex> lock(state_mutex);
            require(!shown_ids.empty() && shown_ids.back() == 30,
                    "single-slot overwrite must display the latest submitted frame");
        }
        const auto stats = display.stats();
        require(stats.submitted_frames == 30 && stats.overwritten_frames > 0 &&
                stats.displayed_frames < 30,
                "slow backend must drop intermediate frames via single-slot overwrite");

        // 测试自定义按键转发与 'q' 退出标记。
        next_key.store('f');
        const auto key_deadline = std::chrono::steady_clock::now() + std::chrono::seconds(1);
        std::optional<int> polled;
        while (std::chrono::steady_clock::now() < key_deadline) {
            polled = display.poll_key();
            if (polled) break;
            std::this_thread::sleep_for(std::chrono::milliseconds(5));
        }
        require(polled && *polled == 'f' && !display.quit_requested(),
                "non-quit key must be forwarded without triggering quit");

        next_key.store('q');
        const auto quit_deadline = std::chrono::steady_clock::now() + std::chrono::seconds(1);
        while (std::chrono::steady_clock::now() < quit_deadline && !display.quit_requested()) {
            std::this_thread::sleep_for(std::chrono::milliseconds(5));
        }
        require(display.quit_requested(), "'q' key must set quit_requested");
        display.stop();
    }
    require(gui_thread_consistent &&
            destroyed_windows.size() == 1 && destroyed_windows.front() == "win_a",
            "all HighGUI operations including destroyWindow must run on one dedicated thread");

    // 测试节流逻辑：min_interval 内跳过重复提交。
    tools::AsyncDebugDisplay throttled_display(
        std::chrono::milliseconds(200),
        tools::AsyncDebugDisplay::Backend{
            [](const std::string &, const cv::Mat &) {},
            [](int) { return -1; },
            [](const std::string &) {}});
    require(throttled_display.ready_for_frame("win_t"),
            "first frame must pass rate limit");
    require(throttled_display.submit_image("win_t", cv::Mat(4, 4, CV_8UC1, cv::Scalar(1))),
            "first submission must succeed");
    require(!throttled_display.ready_for_frame("win_t"),
            "immediate next frame must be throttled");
    require(!throttled_display.submit_image("win_t", cv::Mat(4, 4, CV_8UC1, cv::Scalar(2))),
            "throttled submission must be ignored");
    require(throttled_display.stats().throttled_frames == 1,
            "throttled submission must increment throttled counter");
    throttled_display.stop();
}

void test_lateral_accel_feedforward()
{
    auto_aim::LateralAccelFeedforwardConfig cfg{};
    cfg.gain = 1.0;
    cfg.tau_ms = 80.0;
    cfg.deadband_mps2 = 0.3;
    cfg.max_accel_mps2 = 5.0;
    cfg.max_shift_m = 0.04;
    auto_aim::AimLateralVelocityFilter filter(25.0, cfg);

    // 构造位于 (4, 0) 的目标，切向为单位 +y 方向。
    const auto base_t = std::chrono::steady_clock::now();
    auto make_target = [&](double vy) {
        auto_aim::Target t(4.0, 0.0, 0.22, 0.0);
        return t.with_prediction_planar_velocity(0.0, vy);
    };

    // 1. 匀速巡航：加速度在死区内，前馈位移必须为 0。
    for (int i = 0; i < 30; ++i) {
        const auto ts = base_t + std::chrono::milliseconds(10 * i);
        const auto out = filter.apply(make_target(1.2), ts, 1, 22.0);
        require(std::abs(filter.last_accel_shift_m()) < 1e-12,
                "constant lateral velocity must not trigger accel feedforward");
        require(std::abs(out.ekf_x()[3] - 1.2) < 1e-6,
                "constant velocity must preserve lateral velocity");
    }

    // 2. 折返匀加速（a = -2.0 m/s²）：t_fly = 4/22 ≈ 0.1818s，
    // 期望产生负向（加速方向）前馈位移，且被限幅在 [-0.04, 0.04]。
    auto ts_acc = base_t + std::chrono::milliseconds(300);
    for (int i = 1; i <= 40; ++i) {
        ts_acc = base_t + std::chrono::milliseconds(300 + 10 * i);
        const double vy = 1.2 - 2.0 * (0.01 * i);
        (void)filter.apply(make_target(vy), ts_acc, 1, 22.0);
    }
    require(filter.last_lateral_accel_mps2() < -1.2 &&
            filter.last_accel_shift_m() < -0.015 &&
            filter.last_accel_shift_m() >= -0.04 - 1e-12,
            "turnaround deceleration must produce bounded negative shift");

    // 3. 极大跳变必须被硬限幅在 ±max_shift_m（±4 cm），且换目标 generation 时清零。
    const auto ts_spike = ts_acc + std::chrono::milliseconds(10);
    (void)filter.apply(make_target(-50.0), ts_spike, 1, 10.0);
    require(std::abs(filter.last_accel_shift_m()) <= 0.04 + 1e-12,
            "accel feedforward shift must respect max_shift_m clamp");

    const auto ts_new_gen = ts_spike + std::chrono::milliseconds(10);
    (void)filter.apply(make_target(0.5), ts_new_gen, 2, 22.0);
    require(std::abs(filter.last_lateral_accel_mps2()) < 1e-12 &&
            std::abs(filter.last_accel_shift_m()) < 1e-12,
            "new target generation must reset lateral accel estimator");
}

void test_angular_accel_feedforward()
{
    auto_aim::LateralAccelFeedforwardConfig lat_cfg{};
    auto_aim::AngularAccelFeedforwardConfig ang_cfg{};
    ang_cfg.gain = 1.0;
    ang_cfg.tau_ms = 80.0;
    ang_cfg.deadband_rad_s2 = 2.5;
    ang_cfg.max_accel_rad_s2 = 40.0;
    ang_cfg.max_shift_deg = 12.0;
    auto_aim::AimLateralVelocityFilter filter(25.0, lat_cfg, ang_cfg);

    const auto base_t = std::chrono::steady_clock::now();
    auto make_spin_target = [&](double omega, auto_aim::ArmorName name = auto_aim::ArmorName::three) {
        auto_aim::Target t(4.0, 0.0, 0.22, 0.0);
        t.name = name;
        return t.with_prediction_motion(0.0, 0.0, omega);
    };

    // 1. 匀速小陀螺：角加速度为 0，前馈相位必须为 0，预测 ω 保持原值。
    for (int i = 0; i < 30; ++i) {
        const auto ts = base_t + std::chrono::milliseconds(10 * i);
        const auto out = filter.apply(make_spin_target(6.5), ts, 1, 22.0);
        require(std::abs(filter.last_angular_shift_deg()) < 1e-12 &&
                std::abs(out.ekf_x()[7] - 6.5) < 1e-9,
                "constant spin must not trigger angular accel feedforward");
    }

    // 2. 变速小陀螺（α = +20 rad/s²）：t_fly = 4/22 ≈ 0.1818s，
    // 期望产生正向角加速度前馈，且限幅在 (0, 12°]。
    auto ts_acc = base_t + std::chrono::milliseconds(300);
    auto_aim::Target last_out = make_spin_target(6.5);
    double last_omega = 6.5;
    for (int i = 1; i <= 40; ++i) {
        ts_acc = base_t + std::chrono::milliseconds(300 + 10 * i);
        last_omega = 6.5 + 20.0 * (0.01 * i);
        last_out = filter.apply(make_spin_target(last_omega), ts_acc, 1, 22.0);
    }
    require(filter.last_angular_accel_rad_s2() > 12.0 &&
            filter.last_angular_shift_deg() > 5.0 &&
            filter.last_angular_shift_deg() <= 12.0 + 1e-9 &&
            last_out.ekf_x()[7] > last_omega,
            "accelerating spin must produce bounded positive phase lead");

    // 3. 极大角速度跳变必须被硬限幅在 ±12°。
    const auto ts_spike = ts_acc + std::chrono::milliseconds(10);
    (void)filter.apply(make_spin_target(200.0), ts_spike, 1, 10.0);
    require(std::abs(filter.last_angular_shift_deg()) <= 12.0 + 1e-9,
            "angular accel feedforward must respect max_shift_deg clamp");

    // 4. 前哨站目标禁用角加速度前馈。
    const auto ts_outpost = ts_spike + std::chrono::milliseconds(10);
    const auto outpost_out = filter.apply(
        make_spin_target(2.51, auto_aim::ArmorName::outpost), ts_outpost, 1, 22.0);
    require(std::abs(filter.last_angular_shift_deg()) < 1e-12 &&
            std::abs(outpost_out.ekf_x()[7] - 2.51) < 1e-9,
            "outpost must disable angular accel feedforward");

    // 5. 换目标 generation 必须重置角加速度估计。
    const auto ts_new_gen = ts_outpost + std::chrono::milliseconds(10);
    (void)filter.apply(make_spin_target(5.0), ts_new_gen, 2, 22.0);
    require(std::abs(filter.last_angular_accel_rad_s2()) < 1e-12 &&
            std::abs(filter.last_angular_shift_deg()) < 1e-12,
            "new target generation must reset angular accel estimator");
}

void test_uvl_full_armor_snaps_to_lightbars(const std::string & config_path)
{
    auto_aim::Solver solver(config_path);
    auto_aim::Tracker tracker(config_path, solver);
    tracker.set_enemy_color(auto_aim::Color::blue);
    tracker.set_uvl_jsonl_diagnostics_enabled(true);
    const Eigen::Quaterniond q(
        0.4976096812197345, 0.012762641984074065,
        0.009238304336140073, -0.8672579626956294);
    solver.set_R_gimbal2world(q);

    const std::vector<cv::Point2f> true_points{
        {641.6827F, 591.0577F}, {691.0096F, 589.3269F},
        {691.8750F, 609.6635F}, {642.5481F, 611.3942F}};
    const auto base_time = std::chrono::steady_clock::now();

    // 先用 10 帧无灯条建立稳定 tracking 状态。
    for (int i = 0; i < 10; ++i) {
        std::list<auto_aim::Armor> armors;
        armors.emplace_back(0, 0.999F, cv::Rect(641, 575, 54, 43), true_points);
        std::list<auto_aim::Lightbar> empty_lbs;
        tracker.track(armors, empty_lbs, base_time + std::chrono::milliseconds(10 * i));
    }
    require(tracker.state() == "tracking",
            "snap test fixture must enter tracking state");

    auto make_lb = [](std::size_t id, cv::Point2f top, cv::Point2f bottom) {
        auto_aim::Lightbar lb;
        lb.id = id;
        lb.color = auto_aim::Color::blue;
        lb.top = top;
        lb.bottom = bottom;
        lb.center = 0.5F * (top + bottom);
        lb.top2bottom = bottom - top;
        lb.length = cv::norm(lb.top2bottom);
        lb.width = 4.0;
        lb.ratio = lb.length / lb.width;
        return lb;
    };

    // 1. 模拟 YOLO 角点整体偏左偏上（左灯条偏 (-1.8, -1.4) px，右灯条偏 (-0.6, -0.3) px），
    //    同帧传入精确亚像素灯条（右灯条故意反向 top/bottom 验证端点保序）。
    const std::vector<cv::Point2f> shifted_yolo{
        true_points[0] + cv::Point2f(-1.8F, -1.4F),
        true_points[1] + cv::Point2f(-0.6F, -0.3F),
        true_points[2] + cv::Point2f(-0.6F, -0.3F),
        true_points[3] + cv::Point2f(-1.8F, -1.4F)};
    std::list<auto_aim::Armor> snap_armors;
    snap_armors.emplace_back(0, 0.999F, cv::Rect(639, 574, 54, 43), shifted_yolo);
    std::list<auto_aim::Lightbar> snap_lbs;
    snap_lbs.push_back(make_lb(0, true_points[0], true_points[3]));
    snap_lbs.push_back(make_lb(1, true_points[2], true_points[1]));  // 故意反序
    snap_lbs.push_back(make_lb(2, cv::Point2f(400.0F, 590.0F), cv::Point2f(401.0F, 610.0F)));

    tracker.track(snap_armors, snap_lbs, base_time + std::chrono::milliseconds(110));
    const auto & trace = tracker.uvl_frame_trace();
    require(trace.full_armor_factor_count == 2 &&
            trace.independent_factor_count == 0 &&
            trace.duplicate_lightbar_count == 2 &&
            trace.observed_bars.size() == 2,
            "snapped lightbars must replace full_armor bars and be counted as duplicates");
    const auto & left_bar = trace.observed_bars[0];
    const auto & right_bar = trace.observed_bars[1];
    require(cv::norm(left_bar.top - true_points[0]) < 1e-4 &&
            cv::norm(left_bar.bottom - true_points[3]) < 1e-4 &&
            cv::norm(right_bar.top - true_points[1]) < 1e-4 &&
            cv::norm(right_bar.bottom - true_points[2]) < 1e-4,
            "snapped full_armor endpoints must match sub-pixel lightbar with preserved top/bottom order");

    // 2. 超出门限（+15 px）的灯条不得误吸附，应保持原整板角点。
    std::list<auto_aim::Armor> far_armors;
    far_armors.emplace_back(0, 0.999F, cv::Rect(639, 574, 54, 43), shifted_yolo);
    std::list<auto_aim::Lightbar> far_lbs;
    far_lbs.push_back(make_lb(
        0, true_points[0] + cv::Point2f(15.0F, 0.0F), true_points[3] + cv::Point2f(15.0F, 0.0F)));
    tracker.track(far_armors, far_lbs, base_time + std::chrono::milliseconds(120));
    const auto & far_trace = tracker.uvl_frame_trace();
    require(far_trace.observed_bars.size() >= 2 &&
            cv::norm(far_trace.observed_bars[0].top - shifted_yolo[0]) < 1e-4 &&
            cv::norm(far_trace.observed_bars[0].bottom - shifted_yolo[3]) < 1e-4,
            "out-of-gate lightbar must not snap full_armor endpoints");
}

void test_tx_pitch_smoother()
{
    constexpr double kDegToRad = 3.14159265358979323846 / 180.0;
    const auto t0 = std::chrono::steady_clock::now();

    // 1. 默认（tau=0, max_rate=0）必须完全透传，不改变既有配置行为。
    sentry::TxPitchSmoother passthrough({0.0, 0.0});
    require(std::abs(passthrough.update(0.1, t0) - 0.1) < 1e-12 &&
            std::abs(passthrough.update(0.3, t0 + std::chrono::milliseconds(10)) - 0.3) < 1e-12,
            "disabled TxPitchSmoother must pass through untouched");

    // 2. 限速 25 deg/s + 一阶低通 80 ms：大阶跃单步变化不得超过 0.25 deg/10ms。
    sentry::TxPitchSmoother smoother({80.0, 25.0});
    require(std::abs(smoother.update(0.0, t0)) < 1e-12,
            "first sample must initialize directly");
    const double step1 = smoother.update(5.0 * kDegToRad, t0 + std::chrono::milliseconds(10));
    require(step1 > 0.0 && step1 <= 0.25 * kDegToRad + 1e-9,
            "TxPitchSmoother must clamp step delta to max_rate_deg_s * dt");

    // 3. 6 Hz 俯仰抖动（±0.5 deg）在 80 ms 低通下峰峰值必须显著衰减（< 45%）。
    smoother.reset();
    double max_abs = 0.0;
    for (int i = 0; i < 120; ++i) {
        const double t_s = 0.01 * i;
        const double raw = 0.5 * kDegToRad * std::sin(2.0 * 3.14159265358979323846 * 6.0 * t_s);
        const double out = smoother.update(raw, t0 + std::chrono::milliseconds(10 * i));
        if (i >= 40) max_abs = std::max(max_abs, std::abs(out));
    }
    require(max_abs < 0.22 * kDegToRad,
            "TxPitchSmoother must strongly attenuate 6 Hz pitch jitter");

    // 4. 超过 250 ms 断档后必须直接重置到新目标 pitch，不带历史残余。
    const double after_gap = smoother.update(
        -3.0 * kDegToRad, t0 + std::chrono::milliseconds(2000));
    require(std::abs(after_gap - (-3.0 * kDegToRad)) < 1e-12,
            "TxPitchSmoother must reset directly after >250ms tracking gap");
}
}  // namespace

int main(int argc, char ** argv)
{
    require(argc == 2, "absolute test config path is required");
    test_sweep_trajectory();
    test_skip_telemetry();
    test_command_policy();
    test_shutdown_telemetry();
    test_empty_target_core(argv[1]);
    test_tracking_matches_reference(argv[1]);
    test_async_debug_display_nonblocking_and_keys();
    test_lateral_accel_feedforward();
    test_angular_accel_feedforward();
    test_uvl_full_armor_snaps_to_lightbars(argv[1]);
    test_tx_pitch_smoother();
    return 0;
}
