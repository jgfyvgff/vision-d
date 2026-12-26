#include <algorithm>
#include <chrono>
#include <cstddef>
#include <cmath>
#include <cstdint>
#include <fstream>
#include <stdexcept>

#include "tasks/auto_aim/aimer.hpp"
#include "tasks/auto_aim/planner/planner.hpp"
#include "tasks/auto_aim/shooter.hpp"
#include "tools/yaml.hpp"

namespace
{
constexpr double kRadPerDegree = 3.14159265358979323846 / 180.0;

void require(bool condition, const char * message)
{
    if (!condition) throw std::runtime_error(message);
}

double degrees(double radians)
{
    return radians / kRadPerDegree;
}

auto_aim::Plan prepare(
    auto_aim::Planner & planner, int elapsed_ms, double yaw_deg,
    int armor_id = 0, std::uint64_t generation = 1,
    const auto_aim::SwitchPreview * preview = nullptr,
    int preview_origin_ms = 0)
{
    auto_aim::Plan plan{};
    plan.control = true;
    plan.fire = true;
    plan.diagnostic_valid = true;
    plan.yaw = static_cast<float>(yaw_deg * kRadPerDegree);
    plan.yaw_vel = 0.0F;
    plan.command_target_yaw_vel = 0.0F;
    // 使用确定性时钟验证按实际 dt 推进的 TX 状态，避免依赖真实调度与相机。
    const auto timestamp = std::chrono::steady_clock::time_point{} +
        std::chrono::milliseconds(elapsed_ms);
    planner.prepare_tx_yaw(
        plan, generation, armor_id, timestamp, preview,
        std::chrono::steady_clock::time_point{} +
            std::chrono::milliseconds(preview_origin_ms));
    return plan;
}

void test_single_frame_and_continuous_follow()
{
    auto_aim::Planner planner("configs/sentry_srm.yaml");
    require(prepare(planner, 0, 0.0).tx_yaw_valid, "initial TX yaw must be valid");

    const auto spike = prepare(planner, 10, 1.0);
    require(spike.tx_yaw_spike_suppressed, "isolated spike must be rejected");
    require(!spike.fire, "isolated spike must close fire gate");
    require(std::abs(degrees(spike.tx_yaw)) < 1e-4, "isolated spike must not move TX yaw");

    const auto recovery = prepare(planner, 20, 0.0);
    require(!recovery.tx_yaw_spike_suppressed, "return to baseline must clear spike state");

    require(prepare(planner, 30, 1.0).tx_yaw_spike_suppressed,
        "first sample of new trend must remain protected");
    const auto second = prepare(planner, 40, 1.1);
    require(!second.tx_yaw_spike_suppressed, "second consistent sample must confirm trend");
    require(std::abs(degrees(second.tx_yaw) - 0.35) < 1e-3,
        "confirmed trend must follow at 35 degrees per second");
    require(!second.fire, "TX angle far from raw aim must still block fire");

    const auto third = prepare(planner, 50, 1.2);
    require(std::abs(degrees(third.tx_yaw - second.tx_yaw) - 0.35) < 1e-3,
        "continued trend must obey dt rate limit");

    const auto switched = prepare(planner, 60, 4.0, 1);
    require(switched.tx_armor_switch && switched.tx_cross_board_follow,
        "same-generation armor switch must retain TX continuity");
    require(switched.tx_timeline_phase == 2,
        "switch without preview must start a timed settling segment");
    require(std::abs(switched.tx_mpc_acceleration_rad_s2) <= 50.001,
        "switch without preview must obey the TX acceleration limit");
    require(!switched.fire, "cross-board TX error must close the fire gate");

    const auto gap = prepare(planner, 260, 5.0, 1);
    require(!gap.tx_yaw_spike_suppressed, "long frame gap must reset spike history");
    require(std::abs(degrees(gap.tx_yaw) - 5.0) < 1e-3,
        "long frame gap must reinitialize TX yaw");

    const auto regenerated = prepare(planner, 270, 6.0, 1, 2);
    require(!regenerated.tx_yaw_spike_suppressed, "new target generation must reset history");
}

void test_committed_preview_crosses_armor_switch()
{
    auto_aim::Planner planner("configs/sentry_srm.yaml");
    auto_aim::SwitchPreview preview{};
    preview.valid = true;
    preview.switch_step = 5;
    preview.switch_id = 1;
    for (int index = 0; index < auto_aim::HORIZON; ++index) {
        preview.armor_id[static_cast<std::size_t>(index)] = index < 5 ? 0 : 1;
        preview.yaw_rad[static_cast<std::size_t>(index)] =
            std::min(40.0, 0.4 * index) * kRadPerDegree;
    }

    prepare(planner, 0, 0.0, 0, 1, &preview);
    prepare(planner, 10, 0.0, 0, 1, &preview);
    const auto before = prepare(planner, 20, 0.0, 0, 1, &preview);
    require(before.tx_switch_preview_active,
        "two matching forecasts must commit the MPC switch trajectory");
    require(before.tx_timeline_phase == 1,
        "committed trajectory must enter the switching phase");
    require(before.tx_mpc_action_finite,
        "committed switch preview must produce a finite MPC action");
    require(std::abs(before.tx_mpc_acceleration_rad_s2) <= 50.001,
        "MPC preview acceleration must respect the configured yaw acceleration limit");
    require(degrees(before.tx_yaw) > 0.0,
        "committed preview must start the crossing before the armor ID changes");

    const auto during_preview = prepare(planner, 30, 0.0, 0, 1, &preview);
    require(std::abs(degrees(during_preview.tx_step_yaw_rad)) / 0.01 > 35.0,
        "MPC preview must be able to exceed the former 35 degree/s cap");
    require(std::abs(during_preview.tx_mpc_acceleration_rad_s2) <= 50.001,
        "MPC preview acceleration must remain bounded without a speed cap");

    const auto after = prepare(planner, 40, 4.0, 1, 1);
    require(after.tx_armor_switch && after.tx_cross_board_follow,
        "first new-armor TX must keep a continuous MPC handoff");
    require(after.tx_timeline_phase == 2,
        "observed armor switch must hand off from preview to current-board settling");
    require(std::abs(after.tx_mpc_acceleration_rad_s2) <= 50.001,
        "preview handoff must obey the TX acceleration limit");
    require(std::abs(degrees(after.tx_yaw) - 4.0) > 0.172,
        "first new-armor TX must not jump directly to raw yaw");
    require(!after.fire, "new armor cannot fire until TX reaches its aim gate");

    const auto handoff = prepare(planner, 90, 4.0, 1, 1);
    require(handoff.tx_cross_board_follow && handoff.tx_timeline_phase != 0,
        "actual armor switch must remain on the MPC trajectory through handoff");
    require(std::abs(handoff.tx_mpc_acceleration_rad_s2) <= 50.001,
        "continued timed trajectory must obey the TX acceleration limit");
    require(!handoff.fire, "cross-board trajectory cannot fire while out of the aim gate");
    auto aligned = handoff;
    for (int elapsed_ms = 100; elapsed_ms <= 600; elapsed_ms += 10) {
        aligned = prepare(planner, elapsed_ms, 4.0, 1, 1);
        if (aligned.tx_to_raw_error_rad < 0.003 && aligned.fire) break;
    }
    require(aligned.tx_to_raw_error_rad < 0.003 && aligned.fire,
        "new armor may fire only after the continuous settling segment reaches its target");
}

// 固定时钟与板号序列，分别验证扩大窗口、锚定过渡及速度权重只在离线选项生效。
void test_offline_replay_variants()
{
    auto_aim::SwitchPreview preview{};
    preview.valid = true;
    preview.switch_step = 12;
    preview.switch_id = 1;
    for (int index = 0; index < auto_aim::HORIZON; ++index) {
        preview.armor_id[static_cast<std::size_t>(index)] = index < 12 ? 0 : 1;
        preview.yaw_rad[static_cast<std::size_t>(index)] =
            index < 12 ? 0.0 : 5.0 * kRadPerDegree;
        preview.yaw_vel_rad_s[static_cast<std::size_t>(index)] = 0.0;
    }

    auto_aim::TxReplayOptions original_options;
    original_options.preview_window_steps = 10;
    auto_aim::Planner original("configs/sentry_srm.yaml", original_options);
    prepare(original, 0, 0.0, 0, 1, &preview);
    prepare(original, 10, 0.0, 0, 1, &preview);
    require(prepare(original, 20, 0.0, 0, 1, &preview).tx_timeline_phase == 0,
        "A must retain the 100 ms preview window");

    auto_aim::SwitchPreview configured_preview = preview;
    configured_preview.switch_step = 8;
    for (int index = 0; index < auto_aim::HORIZON; ++index) {
        configured_preview.armor_id[static_cast<std::size_t>(index)] =
            index < 8 ? 0 : 1;
        configured_preview.yaw_rad[static_cast<std::size_t>(index)] =
            index < 8 ? 0.0 : 5.0 * kRadPerDegree;
    }
    auto_aim::Planner configured("configs/sentry_srm.yaml");
    prepare(configured, 0, 0.0, 0, 1, &configured_preview);
    prepare(configured, 10, 0.0, 0, 1, &configured_preview);
    require(prepare(configured, 20, 0.0, 0, 1, &configured_preview)
          .tx_timeline_phase == 1,
        "the configured eight-step preview must commit");

    auto_aim::SwitchPreview early_preview = preview;
    early_preview.switch_step = 5;
    for (int index = 0; index < auto_aim::HORIZON; ++index) {
        early_preview.armor_id[static_cast<std::size_t>(index)] =
            index < 5 ? 0 : 1;
        early_preview.yaw_rad[static_cast<std::size_t>(index)] =
            index < 5 ? 0.0 : 5.0 * kRadPerDegree;
    }
    auto_aim::TxReplayOptions five_step_options;
    five_step_options.preview_window_steps = 5;
    auto_aim::Planner five_step("configs/sentry_srm.yaml", five_step_options);
    prepare(five_step, 0, 0.0, 0, 1, &early_preview);
    prepare(five_step, 10, 0.0, 0, 1, &early_preview);
    require(prepare(five_step, 20, 0.0, 0, 1, &early_preview).tx_timeline_phase == 1,
        "a five-step timing option must commit a five-step preview");

    auto_aim::TxReplayOptions b_options;
    b_options.preview_window_steps = 14;
    b_options.yaw_velocity_weight = 0.0;
    auto_aim::Planner wider("configs/sentry_srm.yaml", b_options);
    prepare(wider, 0, 0.0, 0, 1, &preview);
    prepare(wider, 10, 0.0, 0, 1, &preview);
    const auto b = prepare(wider, 20, 0.0, 0, 1, &preview);
    require(b.tx_timeline_phase == 1 && !b.tx_blend_active,
        "B must commit the wider preview without blending");

    b_options.blend_duration_ms = 120.0;
    auto_aim::Planner blended("configs/sentry_srm.yaml", b_options);
    prepare(blended, 0, 0.0, 0, 1, &preview);
    prepare(blended, 10, 0.0, 0, 1, &preview);
    const auto c = prepare(blended, 20, 0.0, 0, 1, &preview);
    require(c.tx_timeline_phase == 1 && c.tx_blend_active,
        "C must enter the anchored blend");
    require(std::abs(degrees(c.tx_reference_yaw_rad)) < 1e-6,
        "C reference must start from the confirmed TX angle");
    require(std::abs(c.tx_blend_duration_ms - 90.0) < 1e-6,
        "C must shorten the actual blend to the available preview time");
    require(prepare(blended, 30, 0.0, 0, 1, &preview).tx_blend_active,
        "C must retain the frozen reference after confirmation");

    b_options.yaw_velocity_weight = 5000.0;
    auto_aim::Planner weighted("configs/sentry_srm.yaml", b_options);
    prepare(weighted, 0, 0.0, 0, 1, &preview);
    prepare(weighted, 10, 0.0, 0, 1, &preview);
    const auto d = prepare(weighted, 20, 0.0, 0, 1, &preview);
    require(d.tx_blend_active && d.tx_mpc_action_finite,
        "D must keep the same blend with a finite weighted TX action");
}

void test_planner_solver_layout_modes()
{
    auto_aim::Planner three_solver("configs/sentry_srm.yaml");
    require(three_solver.mode() == auto_aim::PlannerMode::three_solver,
        "the default Planner layout must remain three_solver");
    require(three_solver.has_main_yaw_solver() &&
            three_solver.has_tx_yaw_solver() && three_solver.has_pitch_solver(),
        "three_solver must allocate all three MPC solvers");

    auto_aim::Planner tx_pitch_only(
        "configs/sentry_srm.yaml", {}, auto_aim::PlannerMode::tx_pitch_only);
    require(tx_pitch_only.mode() == auto_aim::PlannerMode::tx_pitch_only,
        "the explicit two-solver layout must be retained");
    require(!tx_pitch_only.has_main_yaw_solver() &&
            tx_pitch_only.has_tx_yaw_solver() && tx_pitch_only.has_pitch_solver(),
        "tx_pitch_only must allocate only TX Yaw and Pitch solvers");

    bool legacy_config_rejected = false;
    try {
        auto_aim::Planner invalid(
            "configs/sentry.yaml", {}, auto_aim::PlannerMode::tx_pitch_only);
    } catch (const std::invalid_argument &) {
        legacy_config_rejected = true;
    }
    require(legacy_config_rejected,
        "tx_pitch_only must reject configs without switch-preview TX MPC");

    bool yaw_trace_rejected = false;
    try {
        tx_pitch_only.set_main_mpc_iteration_trace_enabled(true);
    } catch (const std::logic_error &) {
        yaw_trace_rejected = true;
    }
    require(yaw_trace_rejected,
        "main Yaw tracing must report that its solver is absent");
}

void test_opposite_direction_and_legacy_config()
{
    auto_aim::Planner follow("configs/sentry_srm.yaml");
    prepare(follow, 0, 0.0);
    require(prepare(follow, 10, 1.0).tx_yaw_spike_suppressed,
        "first positive spike must be rejected");
    require(prepare(follow, 20, -1.0).tx_yaw_spike_suppressed,
        "opposite spike must not confirm previous direction");
    const auto negative = prepare(follow, 30, -1.1);
    require(!negative.tx_yaw_spike_suppressed,
        "second consistent negative sample must confirm new trend");
    require(std::abs(degrees(negative.tx_yaw) + 0.35) < 1e-3,
        "negative trend must use the same rate limit");

    auto_aim::Planner legacy("configs/sentry.yaml");
    prepare(legacy, 0, 0.0);
    require(prepare(legacy, 10, 1.0).tx_yaw_spike_suppressed,
        "legacy first spike must be suppressed");
    require(prepare(legacy, 20, 1.1).tx_yaw_spike_suppressed,
        "legacy second spike must be suppressed");
    const auto legacy_third = prepare(legacy, 30, 1.2);
    require(legacy_third.tx_yaw_spike_suppressed,
        "legacy confirmed trend must preserve old fire gate");
    require(std::abs(degrees(legacy_third.tx_yaw) - 0.15) < 1e-3,
        "legacy recovery step must remain 0.15 degrees per frame");
}

void test_settling_velocity_gate_and_reversal_no_runaway()
{
    auto_aim::Planner planner(
        "configs/sentry_srm.yaml", {}, auto_aim::PlannerMode::tx_pitch_only);

    auto step_target = [&](int elapsed_ms, double yaw_deg, double vel_deg_s, int armor_id) {
        auto_aim::Plan plan{};
        plan.control = true;
        plan.fire = true;
        plan.diagnostic_valid = true;
        plan.command_target_yaw = static_cast<float>(yaw_deg * kRadPerDegree);
        plan.command_target_yaw_vel = static_cast<float>(vel_deg_s * kRadPerDegree);
        plan.command_target_yaw_reference_valid = true;
        plan.command_target_pitch = 0.0F;
        plan.command_target_pitch_vel = 0.0F;
        plan.command_target_pitch_acc = 0.0F;
        plan.pitch = 0.0F;
        plan.pitch_vel = 0.0F;
        plan.pitch_acc = 0.0F;
        plan.pitch_solver_status = 0;
        plan.planner_target_armor_id = armor_id;

        const auto now = std::chrono::steady_clock::time_point{} +
            std::chrono::milliseconds(elapsed_ms);
        const auto_aim::PlannerState feedback{yaw_deg * kRadPerDegree, 0.0, 0.0, 0.0};
        planner.prepare_control_yaw(plan, 1, armor_id, feedback, now, nullptr, now);
        return plan;
    };

    // 1. 模拟 60~80 Hz 下近距离小陀螺换板（+11 deg 阶跃到以 -35 deg/s 反向移动的新板），
    //    验证 settling 不会在高速穿越 fire_thresh_ 时提前切入直跟导致飞车。
    step_target(0, 88.0, -15.0, 0);
    step_target(13, 87.8, -15.0, 0);
    double target_yaw_deg = 99.5;
    constexpr double kMovingVelDegS = -35.0;
    bool settled = false;
    double max_overshoot_deg = 0.0;
    for (int step = 1; step <= 45; ++step) {
        const int t_ms = 13 + step * 13;
        target_yaw_deg += kMovingVelDegS * 0.013;
        const auto plan = step_target(t_ms, target_yaw_deg, kMovingVelDegS, 1);
        const double tx_deg = degrees(plan.tx_yaw);
        if (tx_deg > target_yaw_deg) {
            max_overshoot_deg = std::max(max_overshoot_deg, tx_deg - target_yaw_deg);
        }
        if (plan.tx_timeline_phase == 0 && plan.tx_to_raw_error_rad < 0.003) {
            settled = true;
        }
        if (step >= 25) {
            require(std::abs(tx_deg - target_yaw_deg) < 1.0,
                "TX yaw must stay locked after settling instead of running away");
        }
    }
    require(settled, "settling must eventually converge and enter direct tracking");
    require(max_overshoot_deg < 3.0,
        "settling overshoot must remain bounded without runaway");

    // 2. 模拟直跟阶段目标突然反向（如折返平移靶 +45 -> -45 deg/s，60 Hz dt=17ms），
    //    验证不会卡死在 rejected_count=1 沿旧斜率飞车。
    auto_aim::Planner reversal_planner(
        "configs/sentry_srm.yaml", {}, auto_aim::PlannerMode::tx_pitch_only);
    auto step_rev = [&](int elapsed_ms, double yaw_deg, double vel_deg_s) {
        auto_aim::Plan plan{};
        plan.control = true;
        plan.fire = true;
        plan.diagnostic_valid = true;
        plan.command_target_yaw = static_cast<float>(yaw_deg * kRadPerDegree);
        plan.command_target_yaw_vel = static_cast<float>(vel_deg_s * kRadPerDegree);
        plan.command_target_yaw_reference_valid = true;
        plan.pitch_solver_status = 0;
        plan.planner_target_armor_id = 0;
        const auto now = std::chrono::steady_clock::time_point{} +
            std::chrono::milliseconds(elapsed_ms);
        const auto_aim::PlannerState feedback{yaw_deg * kRadPerDegree, vel_deg_s * kRadPerDegree, 0.0, 0.0};
        reversal_planner.prepare_control_yaw(plan, 1, 0, feedback, now, nullptr, now);
        return plan;
    };

    double y = 0.0;
    int t_ms = 0;
    for (int i = 0; i < 15; ++i) {
        step_rev(t_ms, y, 45.0);
        t_ms += 17;
        y += 45.0 * 0.017;
    }
    double max_err_after_reversal = 0.0;
    for (int i = 0; i < 25; ++i) {
        y -= 45.0 * 0.017;
        const auto plan = step_rev(t_ms, y, -45.0);
        t_ms += 17;
        const double err = std::abs(degrees(plan.tx_yaw) - y);
        max_err_after_reversal = std::max(max_err_after_reversal, err);
        if (i >= 15) {
            require(err < 0.5,
                "direct_tracking must converge back after target velocity reversal");
        }
    }
    require(max_err_after_reversal < 4.0,
        "target velocity reversal must not cause unbounded yaw drift");

    // 3. 模拟 60 Hz 下高速小陀螺单板弧线（ω=8 rad/s，幅值 6 deg，二阶角加速度 ~384 deg/s²），
    //    验证解析速度前馈能消除曲率滞后，使直跟段保持在 fire_thresh_ 内高占空比开火。
    auto_aim::Planner curve_planner(
        "configs/sentry_srm.yaml", {}, auto_aim::PlannerMode::tx_pitch_only);
    constexpr double kOmega = 8.0;
    constexpr double kAmpRad = 6.0 * kRadPerDegree;
    int fired_frames = 0;
    int eval_frames = 0;
    for (int step = 0; step < 30; ++step) {
        const double t_s = step * 0.016;
        const double theta = -kAmpRad * std::sin(kOmega * t_s);
        const double theta_dot = -kAmpRad * kOmega * std::cos(kOmega * t_s);
        auto_aim::Plan plan{};
        plan.control = true;
        plan.fire = true;
        plan.diagnostic_valid = true;
        plan.command_target_yaw = static_cast<float>(theta);
        plan.command_target_yaw_vel = static_cast<float>(theta_dot);
        plan.command_target_yaw_reference_valid = true;
        plan.pitch_solver_status = 0;
        plan.planner_target_armor_id = 0;
        const auto now = std::chrono::steady_clock::time_point{} +
            std::chrono::milliseconds(step * 16);
        const auto_aim::PlannerState feedback{theta, theta_dot, 0.0, 0.0};
        curve_planner.prepare_control_yaw(plan, 1, 0, feedback, now, nullptr, now);
        if (step >= 5) {
            ++eval_frames;
            if (plan.fire) ++fired_frames;
        }
    }
    require(fired_frames * 10 >= eval_frames * 8,
        "60 Hz curved spinning plate tracking must sustain >= 80% Planner fire availability");
}

void test_fast_approaching_target_far_horizon_clamped()
{
    auto_aim::Planner planner(
        "configs/sentry_srm.yaml", {}, auto_aim::PlannerMode::tx_pitch_only);
    auto_aim::Aimer aimer("configs/sentry_srm.yaml");
    // 目标在 2.6 m 处以 -3.5 m/s 直冲我方，约 0.74 s 后匀速外推穿身（< 1.0 s HORIZON）。
    // 当前步（next_step=2）仍完全可打，远期外推步应末端保持而不抛 Unsolvable 丢控。
    Eigen::VectorXd state(13);
    state << 2.6, -3.5, 0.0, 0.0, -0.2, 0.0, 0.0, 3.0, 0.22, 0.0, 0.0, 0.0, 0.0;
    const auto now = std::chrono::steady_clock::now();
    auto target = auto_aim::Target::from_prediction_state(
        state, auto_aim::ArmorName::four, 4, now);
    auto_aim::SwitchPreview preview{};
    const auto plan = planner.plan(
        target, 25.0, auto_aim::PlannerState{0.0, 0.0, 0.0, 0.0}, 0, &aimer, &preview);
    require(plan.control && plan.diagnostic_valid && preview.valid,
        "fast approaching target must remain controllable when far-horizon crosses origin");
}

void test_settling_observed_velocity_eliminates_acceleration_lag()
{
    auto_aim::Planner planner(
        "configs/sentry_srm.yaml", {}, auto_aim::PlannerMode::tx_pitch_only);
    auto step = [&](int elapsed_ms, double yaw_deg, double model_vel_deg_s, int armor_id) {
        auto_aim::Plan plan{};
        plan.control = true;
        plan.fire = true;
        plan.diagnostic_valid = true;
        plan.command_target_yaw = static_cast<float>(yaw_deg * kRadPerDegree);
        plan.command_target_yaw_vel = static_cast<float>(model_vel_deg_s * kRadPerDegree);
        plan.command_target_yaw_reference_valid = true;
        plan.pitch_solver_status = 0;
        plan.planner_target_armor_id = armor_id;
        const auto now = std::chrono::steady_clock::time_point{} +
            std::chrono::milliseconds(elapsed_ms);
        const auto_aim::PlannerState feedback{
            yaw_deg * kRadPerDegree, model_vel_deg_s * kRadPerDegree, 0.0, 0.0};
        planner.prepare_control_yaw(plan, 1, armor_id, feedback, now, nullptr, now);
        return plan;
    };

    // 先在 0 号板稳定跟踪 5 帧，然后在近端折返瞬间切到 1 号板：
    // 1 号板实际 raw_yaw 以 -65 deg/s 运动，而常速展开的 command_target_yaw_vel 仅 -35 deg/s。
    // 融合同板实测速率后，settling 应在 <= 10 帧内退出而不是卡滞 25+ 帧。
    for (int i = 0; i < 5; ++i) {
        step(i * 11, -38.0 + i * 0.15, 15.0, 0);
    }

    int settling_frames = 0;
    int exited_step = -1;
    double raw_yaw_deg = -30.0;
    for (int i = 0; i < 25; ++i) {
        const auto plan = step((5 + i) * 11, raw_yaw_deg, -35.0, 1);
        if (plan.tx_timeline_phase == 2) ++settling_frames;
        if (exited_step < 0 && (plan.tx_timeline_phase == 0 || plan.tx_settling_exited)) {
            exited_step = i;
        }
        if (exited_step >= 0 && i > exited_step) {
            const double err_deg = std::abs(degrees(plan.tx_yaw) - raw_yaw_deg);
            require(err_deg < 0.25 && plan.fire,
                "post-settling direct tracking must stay locked and fireable without runaway");
        }
        raw_yaw_deg -= 65.0 * 0.011;
    }
    require(exited_step >= 0 && exited_step <= 10 && settling_frames <= 11,
        "settling must converge within 10 frames even when raw target rate exceeds model velocity");
}

void test_feedback_and_tx_rx_fire_gate()
{
    // 生成独立测试配置副本，避免 NUC 现场调参（如改小 stop_lead_ms）影响单测判定。
    auto yaml = tools::load("configs/standard_srm.yaml");
    yaml["planner_switch_preview_tx_enabled"] = true;
    yaml["planner_switch_preview_window_steps"] = 8;
    yaml["planner_fire_feedback_armor_width_ratio"] = 0.75;
    yaml["planner_fire_feedback_yaw_tolerance_deg"] = 0.0;
    yaml["planner_fire_feedback_pitch_tolerance_deg"] = 0.0;
    yaml["planner_fire_stop_lead_ms"] = 50.0;
    yaml["planner_fire_allow_preview_switch"] = false;
    const std::string test_cfg = "/tmp/vision_d_planner_fire_gate_test.yaml";
    {
        std::ofstream out(test_cfg);
        out << yaml;
    }
    auto_aim::Planner planner(
        test_cfg, {}, auto_aim::PlannerMode::tx_pitch_only);

    auto eval = [&](int elapsed_ms, double tx_yaw_deg, double rx_yaw_deg,
                    double fb_yaw_err_deg, double tx_pitch_deg,
                    double rx_pitch_deg, double fb_pitch_err_deg,
                    double dist_m = 6.2, int preview_switch_step = -1) {
        auto_aim::Plan plan{};
        plan.control = true;
        plan.fire = true;
        plan.diagnostic_valid = true;
        plan.command_target_yaw = static_cast<float>(tx_yaw_deg * kRadPerDegree);
        plan.command_target_yaw_vel = 0.0F;
        plan.command_target_yaw_reference_valid = true;
        plan.command_target_pitch = static_cast<float>(tx_pitch_deg * kRadPerDegree);
        plan.command_target_pitch_vel = 0.0F;
        plan.command_target_pitch_acc = 0.0F;
        plan.pitch = static_cast<float>(tx_pitch_deg * kRadPerDegree);
        plan.pitch_vel = 0.0F;
        plan.pitch_acc = 0.0F;
        plan.pitch_solver_status = 0;
        plan.planner_target_armor_id = 0;
        plan.preview_switch_step = preview_switch_step;
        plan.feedback_alignment_valid = true;
        plan.feedback_yaw_error_rad = fb_yaw_err_deg * kRadPerDegree;
        plan.feedback_pitch_error_rad = fb_pitch_err_deg * kRadPerDegree;
        plan.fire_feedback_armor_half_width_rad = std::atan2(0.0675, dist_m);
        plan.fire_feedback_armor_half_height_rad = std::atan2(0.0625, dist_m);
        const auto now = std::chrono::steady_clock::time_point{} +
            std::chrono::milliseconds(elapsed_ms);
        const auto_aim::PlannerState feedback{
            rx_yaw_deg * kRadPerDegree, 0.0, rx_pitch_deg * kRadPerDegree, 0.0};
        planner.prepare_control_yaw(plan, 1, 0, feedback, now, nullptr, now);
        return plan;
    };

    // 预热首帧初始化 TX 状态（从目标角 10° 起步），后续进入 direct_tracking 后检验按距离自适应门控。
    eval(0, 10.0, 10.0, 0.0, 1.0, 1.0, 0.0, 6.2);

    // 1. 远距 6.2m（半宽 0.62°，0.75x ≈ 0.47°）：|fb_yaw|=0.40° 放行，|fb_yaw|=0.60° 拦截。
    const auto far_ok = eval(10, 10.0, 9.45, 0.40, 1.0, 0.85, 0.15, 6.2);
    require(far_ok.fire_feedback_aligned && far_ok.fire,
        "aligned far tracking within 0.75x armor half-width must pass");
    const auto far_block = eval(20, 10.0, 9.65, 0.60, 1.0, 0.90, 0.10, 6.2);
    require(!far_block.fire_feedback_aligned && !far_block.fire,
        "far tracking outside 0.75x armor half-width must block fire");

    // 2. 近距 3.3m 高速陀螺（半宽 1.17°，0.75x ≈ 0.88°）：即使 |tx-rx|=1.55° 很大、|fb_yaw|=0.60° 仍放行，
    //    但换板未到位 |fb_yaw|=0.95° 必须拦截。
    const auto near_fast_ok = eval(30, 10.0, 8.45, 0.60, 1.0, 0.85, 0.15, 3.3);
    require(near_fast_ok.fire_feedback_aligned && near_fast_ok.fire,
        "near high-speed tracking within 0.75x armor half-width must not choke on TX lead");
    const auto near_switch_block = eval(40, 10.0, 9.65, 0.95, 1.0, 0.90, 0.10, 3.3);
    require(!near_switch_block.fire_feedback_aligned && !near_switch_block.fire,
        "near post-switch frame exceeding 0.75x armor half-width must block fire");

    // 3. Pitch 未到位（6.2m 半高 0.58°，0.75x ≈ 0.43°，|fb_pitch|=0.60°）-> 必须拦截。
    const auto pitch_lag = eval(50, 10.0, 9.8, 0.15, 1.0, 0.40, 0.60, 6.2);
    require(!pitch_lag.fire_feedback_aligned && !pitch_lag.fire,
        "excessive feedback pitch gap must block fire");

    // 4. 换板前拨弹盘停转提前量（window=80ms + lead=50ms = 130ms = 13 步）：
    //    距离换板 200ms (20步) 放行，进入 130ms (13步) 内提前关火。
    const auto far_from_switch = eval(60, 10.0, 9.8, 0.15, 1.0, 0.90, 0.10, 6.2, 20);
    require(far_from_switch.fire_pre_switch_clear && far_from_switch.fire,
        "switch beyond preview window plus stop lead must allow fire");
    const auto pre_switch_stop = eval(70, 10.0, 9.8, 0.15, 1.0, 0.90, 0.10, 6.2, 13);
    require(!pre_switch_stop.fire_pre_switch_clear && !pre_switch_stop.fire,
        "switch within preview window plus stop lead must stop fire early for feeder coast-down");
}

void test_preview_switch_fire_unlock_and_stop_lead()
{
    auto make_planner = [](bool allow_preview, double stop_lead_ms, const std::string & path) {
        auto yaml = tools::load("configs/standard_srm.yaml");
        yaml["planner_switch_preview_tx_enabled"] = true;
        yaml["planner_switch_preview_window_steps"] = 8;
        yaml["planner_fire_feedback_armor_width_ratio"] = 0.75;
        yaml["planner_fire_feedback_yaw_tolerance_deg"] = 0.0;
        yaml["planner_fire_feedback_pitch_tolerance_deg"] = 0.0;
        yaml["planner_fire_allow_preview_switch"] = allow_preview;
        yaml["planner_fire_stop_lead_ms"] = stop_lead_ms;
        {
            std::ofstream out(path);
            out << yaml;
        }
        return auto_aim::Planner(path, {}, auto_aim::PlannerMode::tx_pitch_only);
    };

    auto make_preview = [](int switch_step) {
        auto_aim::SwitchPreview preview{};
        preview.valid = true;
        preview.switch_step = switch_step;
        preview.switch_id = 1;
        for (int i = 0; i < auto_aim::HORIZON; ++i) {
            preview.armor_id[static_cast<std::size_t>(i)] = i < switch_step ? 0 : 1;
            preview.yaw_rad[static_cast<std::size_t>(i)] =
                (i < switch_step ? 10.0 : 18.0) * kRadPerDegree;
            preview.yaw_vel_rad_s[static_cast<std::size_t>(i)] = 0.0;
        }
        return preview;
    };

    auto run_step = [&](auto_aim::Planner & planner, int elapsed_ms,
                        int armor_id, int planner_target_id,
                        double fb_yaw_err_deg, int psw_step,
                        const auto_aim::SwitchPreview * preview) {
        auto_aim::Plan plan{};
        plan.control = true;
        plan.fire = true;
        plan.diagnostic_valid = true;
        plan.command_target_yaw = static_cast<float>(
            (armor_id == 0 ? 10.0 : 18.0) * kRadPerDegree);
        plan.command_target_yaw_vel = 0.0F;
        plan.command_target_yaw_reference_valid = true;
        plan.command_target_pitch = static_cast<float>(1.0 * kRadPerDegree);
        plan.command_target_pitch_vel = 0.0F;
        plan.command_target_pitch_acc = 0.0F;
        plan.pitch = static_cast<float>(1.0 * kRadPerDegree);
        plan.pitch_vel = 0.0F;
        plan.pitch_acc = 0.0F;
        plan.pitch_solver_status = 0;
        plan.planner_target_armor_id = planner_target_id;
        plan.preview_switch_step = psw_step;
        plan.feedback_alignment_valid = true;
        plan.feedback_yaw_error_rad = fb_yaw_err_deg * kRadPerDegree;
        plan.feedback_pitch_error_rad = 0.05 * kRadPerDegree;
        plan.fire_feedback_armor_half_width_rad = std::atan2(0.0675, 3.13);
        plan.fire_feedback_armor_half_height_rad = std::atan2(0.0625, 3.13);
        const auto now = std::chrono::steady_clock::time_point{} +
            std::chrono::milliseconds(elapsed_ms);
        const auto_aim::PlannerState feedback{
            10.0 * kRadPerDegree, 0.0, 1.0 * kRadPerDegree, 0.0};
        planner.prepare_control_yaw(plan, 1, armor_id, feedback, now, preview, now);
        return plan;
    };

    // 1. 开启 allow_preview_switch 且 stop_lead=0：
    //    tx_phase==1 前半段（目标仍为旧板 0 且真实反馈在半宽内）允许开火；
    //    但反馈偏出旧板、目标板已切走(planner_target_armor_id=1)或真实换板(tx_phase==2)均必须停火。
    {
        auto planner = make_planner(true, 0.0, "/tmp/vision_d_preview_fire_on.yaml");
        const auto p7 = make_preview(7);
        const auto p6 = make_preview(6);
        const auto p5 = make_preview(5);
        const auto p4 = make_preview(4);
        const auto p2 = make_preview(2);
        run_step(planner, 0, 0, 0, 0.1, 7, nullptr);   // 初始化
        run_step(planner, 10, 0, 0, 0.1, 7, nullptr);  // settling -> tracking
        run_step(planner, 20, 0, 0, 0.1, 7, &p7);      // preview 候选第 1 帧
        const auto ph1_ok = run_step(planner, 30, 0, 0, 0.25, 6, &p6);  // 提交进入 tx_phase==1
        require(ph1_ok.tx_timeline_phase == 1,
            "committed preview must enter tx_timeline_phase 1");
        require(ph1_ok.fire_feedback_aligned && ph1_ok.fire,
            "preview switch with aligned feedback on old plate must allow fire");

        const auto ph1_fb_bad = run_step(planner, 40, 0, 0, 1.10, 5, &p5);
        require(ph1_fb_bad.tx_timeline_phase == 1 && !ph1_fb_bad.fire,
            "preview switch must stop fire once real barrel leaves adaptive armor gate");

        const auto ph1_pid_switched = run_step(planner, 50, 0, 1, 0.15, 2, &p2);
        require(ph1_pid_switched.tx_timeline_phase == 1 && !ph1_pid_switched.fire,
            "preview switch must stop fire once planner target switches to next armor");

        const auto ph2_switch = run_step(planner, 60, 1, 1, 0.10, -1, nullptr);
        require(ph2_switch.tx_timeline_phase == 2 && !ph2_switch.fire,
            "observed armor switch entering settling phase 2 must block fire");
        (void)p4;
    }

    // 2. 开启 allow_preview_switch 且 stop_lead=10ms（截止=20+10=30ms=3步）：
    //    psw=4 放行，psw=3 提前停火。
    {
        auto planner = make_planner(true, 10.0, "/tmp/vision_d_preview_fire_lead10.yaml");
        const auto p6 = make_preview(6);
        const auto p5 = make_preview(5);
        const auto p4 = make_preview(4);
        const auto p3 = make_preview(3);
        run_step(planner, 0, 0, 0, 0.1, 6, nullptr);
        run_step(planner, 10, 0, 0, 0.1, 6, nullptr);
        run_step(planner, 20, 0, 0, 0.1, 6, &p6);
        run_step(planner, 30, 0, 0, 0.1, 5, &p5);
        const auto psw4_ok = run_step(planner, 40, 0, 0, 0.20, 4, &p4);
        require(psw4_ok.tx_timeline_phase == 1 && psw4_ok.fire_pre_switch_clear && psw4_ok.fire,
            "stop_lead=10ms with preview fire unlock must allow psw_step=4");
        const auto psw3_stop = run_step(planner, 50, 0, 0, 0.20, 3, &p3);
        require(psw3_stop.tx_timeline_phase == 1 && !psw3_stop.fire_pre_switch_clear && !psw3_stop.fire,
            "stop_lead=10ms with preview fire unlock must stop fire at psw_step=3");
    }

    // 3. 关闭 allow_preview_switch：进入 tx_phase==1 立刻停火（保持旧行为）。
    {
        auto planner = make_planner(false, 0.0, "/tmp/vision_d_preview_fire_off.yaml");
        const auto p7 = make_preview(7);
        const auto p6 = make_preview(6);
        run_step(planner, 0, 0, 0, 0.1, 7, nullptr);
        run_step(planner, 10, 0, 0, 0.1, 7, nullptr);
        run_step(planner, 20, 0, 0, 0.1, 7, &p7);
        const auto ph1_blocked = run_step(planner, 30, 0, 0, 0.10, 6, &p6);
        require(ph1_blocked.tx_timeline_phase == 1 && !ph1_blocked.fire,
            "disabled preview fire unlock must block fire during tx_timeline_phase 1");
    }
}

void test_continuous_mpc_no_switch_spike()
{
    auto yaml = tools::load("configs/sim_daedalus.yaml");
    yaml["planner_switch_preview_tx_enabled"] = true;
    yaml["planner_tx_continuous_mpc"] = true;
    yaml["planner_tx_max_yaw_acc_rad_s2"] = 150.0;
    yaml["planner_tx_mpc_rho"] = 3.0;
    yaml["Q_yaw"] = std::vector<double>{2e8, 0.0};
    yaml["R_yaw"] = std::vector<double>{1.0};
    yaml["planner_switch_preview_window_steps"] = 6;
    yaml["planner_fire_feedback_armor_width_ratio"] = 0.75;
    yaml["planner_fire_allow_preview_switch"] = true;
    yaml["planner_fire_stop_lead_ms"] = 20.0;
    const std::string cfg_path = "/tmp/vision_d_continuous_mpc_test.yaml";
    {
        std::ofstream out(cfg_path);
        out << yaml;
    }
    auto_aim::Planner planner(cfg_path, {}, auto_aim::PlannerMode::tx_pitch_only);

    // 构造 12 rad/s 等效锯齿预览（旧板 -35 deg/s，换板 +4.4 deg 阶跃）。
    auto make_sawtooth_preview = [](double base_old_deg, int switch_step, int next_id) {
        auto_aim::SwitchPreview p{};
        p.valid = true;
        p.switch_step = switch_step;
        p.switch_id = next_id;
        for (int i = 0; i < auto_aim::HORIZON; ++i) {
            const bool on_new = (switch_step >= 1 && i >= switch_step);
            p.armor_id[static_cast<std::size_t>(i)] = on_new ? next_id : 0;
            const double yaw_deg = (on_new ? (base_old_deg + 4.4) : base_old_deg) - 0.35 * i;
            p.yaw_rad[static_cast<std::size_t>(i)] = yaw_deg * kRadPerDegree;
            p.yaw_vel_rad_s[static_cast<std::size_t>(i)] = -35.0 * kRadPerDegree;
        }
        return p;
    };

    auto eval = [&](int elapsed_ms, double raw_deg, int armor_id, int pID,
                    int psw_step, const auto_aim::SwitchPreview * preview) {
        auto_aim::Plan plan{};
        plan.control = true;
        plan.fire = true;
        plan.diagnostic_valid = true;
        plan.command_target_yaw = static_cast<float>(raw_deg * kRadPerDegree);
        plan.command_target_yaw_vel = static_cast<float>(-35.0 * kRadPerDegree);
        plan.command_target_yaw_reference_valid = true;
        plan.command_target_pitch = 0.0F;
        plan.command_target_pitch_vel = 0.0F;
        plan.command_target_pitch_acc = 0.0F;
        plan.pitch = 0.0F;
        plan.pitch_vel = 0.0F;
        plan.pitch_acc = 0.0F;
        plan.pitch_solver_status = 0;
        plan.planner_target_armor_id = pID;
        plan.preview_switch_step = psw_step;
        plan.feedback_alignment_valid = true;
        plan.feedback_yaw_error_rad = 0.1 * kRadPerDegree;
        plan.feedback_pitch_error_rad = 0.05 * kRadPerDegree;
        plan.fire_feedback_armor_half_width_rad = std::atan2(0.0675, 3.5);
        plan.fire_feedback_armor_half_height_rad = std::atan2(0.0625, 3.5);
        const auto now = std::chrono::steady_clock::time_point{} +
            std::chrono::milliseconds(elapsed_ms);
        const auto_aim::PlannerState fb{raw_deg * kRadPerDegree, -35.0 * kRadPerDegree, 0.0, 0.0};
        planner.prepare_control_yaw(plan, 1, armor_id, fb, now, preview, now);
        return plan;
    };

    // 0. 首帧初始化后，单帧未确认的假换板（next_id=2 仅出现 1 帧）不得引起大幅加速毛刺。
    const auto steady0 = make_sawtooth_preview(4.50, -1, -1);
    const auto steady1 = make_sawtooth_preview(4.255, -1, -1);
    eval(0, 3.80, 0, 0, -1, &steady0);
    const auto track1 = eval(7, 3.555, 0, 0, -1, &steady1);
    require(track1.tx_execution_path == auto_aim::TxExecutionPath::mpc_converged,
        "continuous MPC must run TX MPC even in steady tracking");
    const auto glitch_preview = make_sawtooth_preview(4.01, 3, 2);
    const auto glitch = eval(14, 3.31, 0, 0, 3, &glitch_preview);
    require(std::abs(glitch.tx_mpc_acceleration_rad_s2) < 30.0,
        "single-frame unconfirmed switch preview must not trigger acceleration spike");

    // 1. 连续确认未来换板（next_id=1，从远步数 8 步开始连续滚动接近），
    //    并在 psw=3 处人为制造一次 14 ms 丢帧 + 离散步长卡在 3->3（原会触发 +150 -> -100 反向突刺）。
    const auto p8 = make_sawtooth_preview(3.8, 8, 1);
    const auto p7 = make_sawtooth_preview(3.55, 7, 1);
    const auto p6 = make_sawtooth_preview(3.30, 6, 1);
    const auto p5 = make_sawtooth_preview(3.05, 5, 1);
    const auto p4 = make_sawtooth_preview(2.80, 4, 1);
    const auto p3a = make_sawtooth_preview(2.55, 3, 1);
    const auto p3_drop = make_sawtooth_preview(2.06, 3, 1);  // 丢帧 14ms 后离散 psw 仍卡 3！
    const auto p2 = make_sawtooth_preview(1.81, 2, 1);

    eval(21, 3.10, 0, 0, 8, &p8);
    eval(28, 2.85, 0, 0, 7, &p7);
    const auto at6 = eval(35, 2.60, 0, 0, 6, &p6);
    require(at6.tx_timeline_phase == 1 && at6.fire,
        "continuous MPC must keep firing at psw=6 with aligned feedback");
    eval(42, 2.35, 0, 0, 5, &p5);
    const auto at4 = eval(49, 2.10, 0, 0, 4, &p4);
    const auto at3a = eval(56, 1.85, 0, 0, 3, &p3a);
    const auto at3_drop = eval(70, 1.36, 0, 0, 3, &p3_drop);  // +14ms 丢帧
    const auto at2 = eval(77, 5.51, 0, 1, 2, &p2);

    require(!at4.fire && !at2.fire,
        "continuous MPC must respect stop_lead=20ms (stop at psw<=4)");
    require(at3a.tx_mpc_acceleration_rad_s2 > 50.0,
        "continuous MPC must smoothly accelerate toward confirmed switch");
    // 关键断言：丢帧卡在 psw=3 时不得反向猛刹（原无单调锚定时会骤降到 -100 rad/s²）。
    require(at3_drop.tx_mpc_acceleration_rad_s2 > -80.0 &&
            degrees(at3_drop.tx_yaw) > degrees(at3a.tx_yaw),
        "monotonic switch-time anchor must prevent drop-frame backward acceleration spike");

    // 2. 整段连续 MPC 板中允许微小未来 TX 追踪误差（如 0.25° <= eff_yaw_tol_rad），
    //    避免高速板中真实枪管正对装甲板时因擦过 0.172° 触发 ph=2 误停火。
    const auto steady_mid = make_sawtooth_preview(6.2, -1, -1);
    const auto mid_slight_lag = eval(84, 5.15, 1, 1, -1, &steady_mid);
    require(mid_slight_lag.tx_timeline_phase == 2 &&
            mid_slight_lag.tx_to_raw_error_rad > 0.003 &&
            mid_slight_lag.tx_to_raw_error_rad <= mid_slight_lag.fire_feedback_yaw_tolerance_rad &&
            mid_slight_lag.fire,
        "continuous MPC must not choke mid-plate fire on minor TX lag within adaptive armor gate");
}

void test_aimer_asymmetric_window_no_tilt_deadzone()
{
    const std::string cfg_path = "/tmp/test_aimer_asymmetric_45_49.yaml";
    {
        std::ofstream out(cfg_path);
        out << "yaw_offset: 0.0\n"
            << "pitch_offset: 0.0\n"
            << "comming_angle: 45\n"
            << "leaving_angle: 49\n"
            << "decision_speed: 2.5\n";
    }
    auto_aim::Aimer aimer(cfg_path);
    const auto now = std::chrono::steady_clock::now();

    // 复现实机 3D 车体倾角（roll≈-2.1°, pitch≈-1.1°）叠加 15° 装甲倾角导致相邻板世界系 yaw 间距
    // 超过 90°（可达 ~91.2°）：在 comming_angle=45 < leaving_angle=49 时，正反旋转 360° 全程不得断控。
    for (double omega : {4.9, -4.9}) {
        int last_id = -1;
        int switch_count = 0;
        for (int step = 0; step < 3600; ++step) {
            const double yaw = static_cast<double>(step) * 0.1 * kRadPerDegree;
            Eigen::VectorXd state(13);
            state << 1.55, 0.0, 3.14, 0.0, -0.14, 0.0, yaw, omega, 0.22, 0.0, 0.0, -0.043, -0.016;
            auto target = auto_aim::Target::from_prediction_state(
                state, auto_aim::ArmorName::four, 4, now);
            target.jumped = true;
            const auto cmd = aimer.aim({target}, now, 22.0, false);
            require(cmd.control && aimer.debug_aim_point.valid && aimer.debug_aim_point.armor_id >= 0,
                "tilted spinning target must never hit Aimer +-45 deg deadzone");
            if (last_id >= 0 && aimer.debug_aim_point.armor_id != last_id) {
                ++switch_count;
            }
            last_id = aimer.debug_aim_point.armor_id;
        }
        require(switch_count == 4,
            "full 360 deg spin must perform exactly 4 clean armor switches without ping-pong");
    }
}

void test_barrel_z_offset_distance_adaptive_pitch()
{
    auto write_cfg = [](const std::string & path, double barrel_z_offset_m) {
        std::ofstream out(path);
        out << "yaw_offset: 0.0\n"
            << "pitch_offset: 0.0\n"
            << "barrel_z_offset_m: " << barrel_z_offset_m << "\n"
            << "comming_angle: 45\n"
            << "leaving_angle: 49\n"
            << "decision_speed: 2.5\n"
            << "fire_thresh: 0.003\n"
            << "planner_tx_follow_rate_deg_s: 35\n"
            << "planner_switch_preview_tx_enabled: true\n"
            << "max_yaw_acc: 150\n"
            << "Q_yaw: [2e8, 0]\n"
            << "R_yaw: [1]\n"
            << "max_pitch_acc: 100\n"
            << "Q_pitch: [9e6, 0]\n"
            << "R_pitch: [1]\n";
    };
    const std::string cfg_zero = "/tmp/test_barrel_z_zero.yaml";
    const std::string cfg_low = "/tmp/test_barrel_z_low.yaml";
    write_cfg(cfg_zero, 0.0);
    write_cfg(cfg_low, -0.05);

    auto_aim::Aimer aimer_zero(cfg_zero);
    auto_aim::Aimer aimer_low(cfg_low);
    auto_aim::Planner planner_zero(cfg_zero, {}, auto_aim::PlannerMode::tx_pitch_only);
    auto_aim::Planner planner_low(cfg_low, {}, auto_aim::PlannerMode::tx_pitch_only);

    const auto now = std::chrono::steady_clock::now();
    auto eval_pitch_up_deg = [&](double center_x, auto_aim::Aimer & aimer, auto_aim::Planner & planner) {
        Eigen::VectorXd state(13);
        state << center_x, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.22, 0.0, 0.0, 0.0, 0.0;
        auto target = auto_aim::Target::from_prediction_state(
            state, auto_aim::ArmorName::four, 4, now);
        const auto cmd = aimer.aim({target}, now, 23.5, false);
        require(cmd.control, "Aimer must control static target");
        const auto plan = planner.plan(
            target, 23.5, auto_aim::PlannerState{0.0, 0.0, 0.0, 0.0}, 0, &aimer);
        require(plan.control, "Planner must control static target");
        // 右手系 pitch 向上为负，取负后为抬头正角。
        const double aimer_up_deg = -degrees(cmd.pitch);
        const double planner_up_deg = -degrees(plan.target_pitch);
        require(std::abs(aimer_up_deg - planner_up_deg) < 0.02,
            "Aimer and Planner must apply identical barrel_z_offset_m pitch compensation");
        return aimer_up_deg;
    };

    // 装甲板在 center_x - 0.22 m 处：center_x=2.22 -> d=2.0m；center_x=6.22 -> d=6.0m。
    const double shift_near =
        eval_pitch_up_deg(2.22, aimer_low, planner_low) -
        eval_pitch_up_deg(2.22, aimer_zero, planner_zero);
    const double shift_far =
        eval_pitch_up_deg(6.22, aimer_low, planner_low) -
        eval_pitch_up_deg(6.22, aimer_zero, planner_zero);

    // 默认二次阻力 k=0.092 下等效水平积分距离 D_eff = expm1(k*d)/k：
    // 2 m 处 D_eff≈2.20 m -> 抬枪增量 ≈ +1.30°；6 m 处 D_eff≈8.00 m -> 抬枪增量 ≈ +0.36°。
    require(shift_near > 1.25 && shift_near < 1.38,
        "2 m barrel_z_offset_m=-0.05 must add ~+1.30 deg upward pitch under default drag");
    require(shift_far > 0.32 && shift_far < 0.42,
        "6 m barrel_z_offset_m=-0.05 must add ~+0.36 deg upward pitch under default drag");
    require(shift_near > shift_far * 3.0,
        "barrel_z_offset_m pitch shift must scale inversely with distance");
}

void test_tx_yaw_to_pitch_open_loop_feedforward()
{
    const std::string cfg_path = "/tmp/test_yaw_to_pitch_ff.yaml";
    {
        std::ofstream out(cfg_path);
        out << "yaw_offset: 0.0\n"
            << "pitch_offset: 0.0\n"
            << "comming_angle: 45\n"
            << "leaving_angle: 49\n"
            << "decision_speed: 2.5\n"
            << "fire_thresh: 0.003\n"
            << "planner_fire_feedback_armor_width_ratio: 0.75\n"
            << "planner_tx_follow_rate_deg_s: 35\n"
            << "planner_switch_preview_tx_enabled: true\n"
            << "planner_tx_continuous_mpc: true\n"
            << "planner_tx_yaw_to_pitch_ff_gain: 0.14\n"
            << "planner_tx_yaw_to_pitch_ff_delay_ms: 15.0\n"
            << "planner_tx_yaw_to_pitch_ff_max_deg: 0.6\n"
            << "max_yaw_acc: 150\n"
            << "Q_yaw: [2e8, 0]\n"
            << "R_yaw: [1]\n"
            << "max_pitch_acc: 100\n"
            << "Q_pitch: [9e6, 0]\n"
            << "R_pitch: [1]\n";
    }
    auto_aim::Planner planner(cfg_path, {}, auto_aim::PlannerMode::tx_pitch_only);

    auto run_step = [&](int elapsed_ms, double cmd_yaw_deg, double fb_yaw_deg, double pitch_deg) {
        auto_aim::Plan plan{};
        plan.control = true;
        plan.fire = true;
        plan.diagnostic_valid = true;
        plan.pitch = static_cast<float>(pitch_deg * kRadPerDegree);
        plan.command_target_pitch = plan.pitch;
        plan.command_target_yaw = static_cast<float>(cmd_yaw_deg * kRadPerDegree);
        plan.command_target_yaw_vel = 0.0F;
        plan.command_target_yaw_reference_valid = true;
        plan.pitch_solver_status = 0;
        plan.planner_target_armor_id = 0;
        plan.feedback_alignment_valid = true;
        plan.feedback_yaw_error_rad = 0.0;
        plan.feedback_pitch_error_rad = 0.0;
        plan.fire_feedback_armor_half_width_rad = 1.2 * kRadPerDegree;
        plan.fire_feedback_armor_half_height_rad = 1.0 * kRadPerDegree;
        const auto now = std::chrono::steady_clock::time_point{} +
            std::chrono::milliseconds(elapsed_ms);
        const auto_aim::PlannerState fb{fb_yaw_deg * kRadPerDegree, 0.0, pitch_deg * kRadPerDegree, 0.0};
        planner.prepare_control_yaw(plan, 1, 0, fb, now, nullptr, now);
        return plan;
    };

    // 前 2 帧未满 15ms 延迟历史窗口：前馈必须平滑保持 0（无首帧突跳）。
    const auto p0 = run_step(0, 23.0, 20.0, -2.0);
    const auto p8 = run_step(8, 23.0, 20.0, -2.0);
    require(std::abs(degrees(p0.tx_yaw_to_pitch_ff_rad)) < 1e-6 &&
            std::abs(degrees(p8.tx_yaw_to_pitch_ff_rad)) < 1e-6,
        "Yaw->Pitch feedforward must wait until delay history is populated");

    // 先让 TX MPC 从初值 20° 收敛到 23°（保持 fb=20°），再持续 2 帧以上让 15ms 延迟窗填满 +3.0° 差值。
    int t_ms = 16;
    auto_aim::Plan p_pos{};
    for (int k = 0; k < 12; ++k, t_ms += 8) {
        p_pos = run_step(t_ms, 23.0, 20.0, -2.0);
    }
    const double ff_pos = degrees(p_pos.tx_yaw_to_pitch_ff_rad);
    require(std::abs(degrees(p_pos.tx_yaw) - 23.0) < 0.1,
        "TX MPC must settle at 23.0 deg before checking steady Yaw->Pitch feedforward");
    require(ff_pos > 0.38 && ff_pos < 0.46,
        "positive tx_yaw - rx_yaw (+3 deg) must produce ~+0.42 deg right-handed downward pitch counter-steer");
    require(std::abs(degrees(p_pos.pitch) - (-2.0 + ff_pos)) < 1e-4,
        "feedforward must be added directly onto final plan.pitch");
    require(p_pos.fire,
        "open-loop Yaw->Pitch feedforward must not falsely break plan.fire");

    // 大误差 +10°（tx=23°, fb=13°）必须触发 ±0.6° 硬限幅。
    auto_aim::Plan p_clamp{};
    for (int k = 0; k < 6; ++k, t_ms += 8) {
        p_clamp = run_step(t_ms, 23.0, 13.0, -2.0);
    }
    require(std::abs(degrees(p_clamp.tx_yaw_to_pitch_ff_rad) - 0.6) < 0.02,
        "large Yaw error must clamp Yaw->Pitch feedforward at +0.6 deg");

    // 反向误差 -3°（tx=23°, fb=26°）应产生负右手系前馈（抬高枪口抵消下压）。
    auto_aim::Plan p_neg{};
    for (int k = 0; k < 6; ++k, t_ms += 8) {
        p_neg = run_step(t_ms, 23.0, 26.0, -2.0);
    }
    const double ff_neg = degrees(p_neg.tx_yaw_to_pitch_ff_rad);
    require(ff_neg < -0.38 && ff_neg > -0.46,
        "negative tx_yaw - rx_yaw (-3 deg) must produce ~-0.42 deg upward pitch counter-steer");

    // 静止零误差归零（tx=23°, fb=23°）。
    auto_aim::Plan p_zero{};
    for (int k = 0; k < 6; ++k, t_ms += 8) {
        p_zero = run_step(t_ms, 23.0, 23.0, -2.0);
    }
    require(std::abs(degrees(p_zero.tx_yaw_to_pitch_ff_rad)) < 0.02,
        "zero Yaw error must produce zero Pitch feedforward");

    // reset_tx_yaw 清空历史后重新进入启动保护期。
    planner.reset_tx_yaw();
    const auto p_reset = run_step(t_ms, 23.0, 20.0, -2.0);
    require(std::abs(degrees(p_reset.tx_yaw_to_pitch_ff_rad)) < 1e-6,
        "reset_tx_yaw must clear Yaw->Pitch feedforward history");
}

void test_tx_pitch_switch_preview_head_start()
{
    const std::string cfg_path = "/tmp/test_tx_pitch_switch_preview.yaml";
    {
        auto yaml = tools::load("configs/sentry_srm.yaml");
        yaml["planner_switch_preview_tx_enabled"] = true;
        yaml["planner_tx_continuous_mpc"] = true;
        yaml["planner_tx_follow_rate_deg_s"] = 35.0;
        yaml["planner_fire_feedback_armor_width_ratio"] = 0.75;
        yaml["planner_fire_stop_lead_ms"] = 20.0;
        yaml["planner_fire_allow_preview_switch"] = true;
        yaml["planner_switch_preview_window_steps"] = 6;
        yaml["planner_tx_pitch_switch_preview_ms"] = 80.0;
        yaml["planner_tx_yaw_to_pitch_ff_gain"] = 0.0;
        std::ofstream out(cfg_path);
        out << yaml;
    }

    auto_aim::Planner planner(cfg_path, {}, auto_aim::PlannerMode::tx_pitch_only);
    const double old_pitch_rad = 1.5 * kRadPerDegree;
    const double new_pitch_rad = -0.2 * kRadPerDegree;

    auto make_preview = [&](int switch_step) {
        auto_aim::SwitchPreview pv{};
        pv.valid = true;
        pv.switch_step = switch_step;
        pv.switch_id = 1;
        for (int s = 0; s < auto_aim::HORIZON; ++s) {
            const bool after = (switch_step >= 0 && s >= switch_step);
            pv.armor_id[static_cast<std::size_t>(s)] = after ? 1 : 0;
            pv.yaw_rad[static_cast<std::size_t>(s)] = (after ? 26.0 : 20.0) * kRadPerDegree;
            pv.yaw_vel_rad_s[static_cast<std::size_t>(s)] = 0.0;
            pv.pitch_rad[static_cast<std::size_t>(s)] = after ? new_pitch_rad : old_pitch_rad;
            pv.pitch_vel_rad_s[static_cast<std::size_t>(s)] = 0.0;
        }
        return pv;
    };

    auto run_frame = [&](int t_ms, int switch_step, bool fb_aligned) {
        auto_aim::Plan plan{};
        plan.control = true;
        plan.fire = true;
        plan.diagnostic_valid = true;
        plan.pitch_solver_status = 0;
        plan.planner_target_armor_id = 0;
        plan.command_target_yaw_reference_valid = true;
        plan.command_target_yaw = static_cast<float>(20.0 * kRadPerDegree);
        plan.command_target_yaw_vel = 0.0F;
        plan.command_target_pitch = static_cast<float>(old_pitch_rad);
        plan.command_target_pitch_vel = 0.0F;
        plan.command_target_pitch_acc = 0.0F;
        plan.yaw = plan.command_target_yaw;
        plan.pitch = static_cast<float>(old_pitch_rad);
        plan.feedback_alignment_valid = true;
        plan.feedback_yaw_error_rad = fb_aligned ? 0.0 : 2.0 * kRadPerDegree;
        plan.feedback_pitch_error_rad = 0.0;
        plan.fire_feedback_armor_half_width_rad = 1.5 * kRadPerDegree;
        plan.fire_feedback_armor_half_height_rad = 1.2 * kRadPerDegree;
        plan.preview_switch_step = switch_step;
        plan.preview_switch_id = 1;

        auto_aim::PlannerState fb{};
        fb.yaw = 20.0 * kRadPerDegree;
        fb.pitch = old_pitch_rad;

        const auto pv = make_preview(switch_step);
        const auto tp = std::chrono::steady_clock::time_point{} + std::chrono::milliseconds(t_ms);
        planner.prepare_control_yaw(plan, 1, 0, fb, tp, &pv, tp);
        return plan;
    };

    // 第 0 帧建线，第 1 帧进入稳态开火（换板在 150 ms 外 -> 不应提前动 Pitch）。
    (void)run_frame(0, 15, true);
    const auto far_fire = run_frame(10, 15, true);
    require(far_fire.fire, "far-from-switch aligned frame must allow firing");
    require(!far_fire.tx_pitch_preview_active,
        "pitch preview must stay inactive when switch is > 80ms away");
    require(std::abs(far_fire.pitch - old_pitch_rad) < 1e-4,
        "pitch must remain on old plate when switch is far away");

    // 换板在 60 ms 内但仍在合法开火（fire == true）-> 绝不能提前拉偏 Pitch。
    const auto near_firing = run_frame(20, 6, true);
    require(near_firing.fire, "aligned frame with switch at 60ms (> 40ms stop window) must keep firing");
    require(!near_firing.tx_pitch_preview_active,
        "pitch preview must NOT activate while still firing at old plate");
    require(std::abs(near_firing.pitch - old_pitch_rad) < 1e-4,
        "pitch must stay on old plate while still firing");

    // 换板进入 40 ms 提前停火窗口（fire == false）-> 立即把 Pitch 提前切向新板高度，且不污染反馈误差。
    const auto pre_switch_stopped = run_frame(30, 4, true);
    require(!pre_switch_stopped.fire, "pre-switch stop lead must stop firing at 40ms before switch");
    require(pre_switch_stopped.tx_pitch_preview_active,
        "pitch preview must activate immediately once fire stops within 80ms of switch");
    require(std::abs(pre_switch_stopped.pitch - new_pitch_rad) < 1e-4,
        "pitch must jump to new plate preview pitch for head start");
    require(std::abs(pre_switch_stopped.feedback_pitch_error_rad) < 1e-6,
        "pitch preview must not corrupt feedback_pitch_error_rad");

    // 回归校验（12 rad/s 高速陀螺）：换板在 70~90 ms 处、尚未进入板尾停火窗口（fire_pre_switch_clear == true）
    // 仅因当前板反馈尚未完全对准或处于刚落地 ph==2 落稳期而停火时，绝不能把 txP 反向抢跳到下下块板。
    planner.reset_tx_yaw();
    (void)run_frame(50, 9, false);
    const auto fast_spin_entry_unaligned = run_frame(60, 8, false);
    require(!fast_spin_entry_unaligned.fire, "unaligned feedback must keep fire off");
    require(fast_spin_entry_unaligned.fire_pre_switch_clear,
        "switch at 80ms must still be before pre-switch stop window");
    require(!fast_spin_entry_unaligned.tx_pitch_preview_active,
        "pitch preview must NOT hijack txP on fast-spin entry before pre-switch stop");
    require(std::abs(fast_spin_entry_unaligned.pitch - old_pitch_rad) < 1e-4,
        "pitch must stay on current plate while settling/aligning before pre-switch stop");
}

void test_feedback_alignment_master_toggle()
{
    const std::string cfg_path = "/tmp/test_feedback_alignment_master_toggle.yaml";
    {
        auto yaml = tools::load("configs/sentry_srm.yaml");
        yaml["planner_switch_preview_tx_enabled"] = true;
        yaml["planner_tx_continuous_mpc"] = true;
        yaml["planner_tx_follow_rate_deg_s"] = 35.0;
        yaml["planner_fire_feedback_alignment_enabled"] = false;
        yaml["planner_fire_feedback_armor_width_ratio"] = 0.75;
        yaml["planner_fire_stop_lead_ms"] = 20.0;
        yaml["planner_fire_allow_preview_switch"] = true;
        yaml["planner_switch_preview_window_steps"] = 6;
        yaml["first_tolerance"] = 1.5;
        yaml["second_tolerance"] = 1.5;
        yaml["auto_fire"] = true;
        std::ofstream out(cfg_path);
        out << yaml;
    }

    auto_aim::Planner planner(cfg_path, {}, auto_aim::PlannerMode::tx_pitch_only);
    auto make_preview = [&](int switch_step) {
        auto_aim::SwitchPreview pv{};
        pv.valid = true;
        pv.switch_step = switch_step;
        pv.switch_id = 1;
        for (int s = 0; s < auto_aim::HORIZON; ++s) {
            const bool after = (switch_step >= 0 && s >= switch_step);
            pv.armor_id[static_cast<std::size_t>(s)] = after ? 1 : 0;
            pv.yaw_rad[static_cast<std::size_t>(s)] = (after ? 26.0 : 20.0) * kRadPerDegree;
            pv.yaw_vel_rad_s[static_cast<std::size_t>(s)] = 0.0;
            pv.pitch_rad[static_cast<std::size_t>(s)] = 0.0;
            pv.pitch_vel_rad_s[static_cast<std::size_t>(s)] = 0.0;
        }
        return pv;
    };

    auto run_frame = [&](int t_ms, int switch_step) {
        auto_aim::Plan plan{};
        plan.control = true;
        plan.fire = true;
        plan.diagnostic_valid = true;
        plan.pitch_solver_status = 0;
        plan.planner_target_armor_id = 0;
        plan.command_target_yaw_reference_valid = true;
        plan.command_target_yaw = static_cast<float>(20.0 * kRadPerDegree);
        plan.command_target_yaw_vel = 0.0F;
        plan.command_target_pitch = 0.0F;
        plan.command_target_pitch_vel = 0.0F;
        plan.command_target_pitch_acc = 0.0F;
        plan.yaw = plan.command_target_yaw;
        plan.pitch = 0.0F;
        plan.feedback_alignment_valid = true;
        // 故意制造 5° 超大反馈偏差，验证总开关关闭后不会被反馈门控掐火。
        plan.feedback_yaw_error_rad = 5.0 * kRadPerDegree;
        plan.feedback_pitch_error_rad = 3.0 * kRadPerDegree;
        plan.fire_feedback_armor_half_width_rad = 1.0 * kRadPerDegree;
        plan.fire_feedback_armor_half_height_rad = 1.0 * kRadPerDegree;
        plan.preview_switch_step = switch_step;
        plan.preview_switch_id = 1;

        auto_aim::PlannerState fb{};
        // 首帧建线与目标对齐，后续帧模拟云台反馈滞后 5°（aimer 与 rx 偏差 5°，tx 仍紧跟目标）。
        fb.yaw = (t_ms == 0 ? 20.0 : 15.0) * kRadPerDegree;
        fb.pitch = (t_ms == 0 ? 0.0 : -3.0) * kRadPerDegree;
        const auto pv = make_preview(switch_step);
        const auto tp = std::chrono::steady_clock::time_point{} + std::chrono::milliseconds(t_ms);
        planner.prepare_control_yaw(plan, 1, 0, fb, tp, &pv, tp);
        return plan;
    };

    (void)run_frame(0, 15);
    const auto steady_bypass = run_frame(10, 15);
    require(steady_bypass.fire_feedback_aligned,
        "master toggle=false must bypass feedback alignment check");
    require(steady_bypass.fire,
        "master toggle=false must allow firing despite 5 deg feedback error");

    const auto preview_bypass = run_frame(20, 6);
    require(preview_bypass.fire,
        "master toggle=false must preserve ph=1 preview switch firing");

    const auto pre_switch_stop = run_frame(30, 4);
    require(!pre_switch_stop.fire,
        "master toggle=false must still honor pre-switch stop lead");

    // 同步验证 Shooter 兜底门控也受同一开关控制。
    auto_aim::Shooter shooter(cfg_path, true);
    auto_aim::Aimer aimer(cfg_path);
    aimer.debug_aim_point.valid = true;
    std::list<auto_aim::Target> targets;
    targets.emplace_back(3.0, 0.0, 0.22, 0.0);
    io::Command cmd{true, false, 20.0 * kRadPerDegree, 0.0};
    const Eigen::Vector3d far_rx(15.0 * kRadPerDegree, 0.0, 0.0);
    require(shooter.shoot(cmd, aimer, targets, far_rx),
        "Shooter must also bypass tx-rx yaw check when planner_fire_feedback_alignment_enabled is false");
}

void test_feedback_velocity_projected_overshoot_gate()
{
    const std::string cfg_path = "/tmp/test_feedback_lead_gate.yaml";
    {
        auto yaml = tools::load("configs/sentry_srm.yaml");
        yaml["planner_switch_preview_tx_enabled"] = true;
        yaml["planner_tx_continuous_mpc"] = true;
        yaml["planner_tx_follow_rate_deg_s"] = 35.0;
        yaml["planner_fire_feedback_alignment_enabled"] = true;
        yaml["planner_fire_feedback_armor_width_ratio"] = 0.75;
        yaml["planner_fire_feedback_lead_ms"] = 20.0;
        yaml["planner_fire_stop_lead_ms"] = 20.0;
        yaml["planner_fire_allow_preview_switch"] = true;
        yaml["planner_switch_preview_window_steps"] = 6;
        std::ofstream out(cfg_path);
        out << yaml;
    }

    auto_aim::Planner planner(cfg_path, {}, auto_aim::PlannerMode::tx_pitch_only);
    auto run_step = [&](int t_ms, double err_deg, double tgt_vel_deg_s, double rx_vel_deg_s) {
        auto_aim::Plan plan{};
        plan.control = true;
        plan.fire = true;
        plan.diagnostic_valid = true;
        plan.pitch_solver_status = 0;
        plan.planner_target_armor_id = 0;
        plan.command_target_yaw_reference_valid = true;
        plan.command_target_yaw = static_cast<float>(20.0 * kRadPerDegree);
        plan.command_target_yaw_vel = static_cast<float>(tgt_vel_deg_s * kRadPerDegree);
        plan.command_target_pitch = 0.0F;
        plan.command_target_pitch_vel = 0.0F;
        plan.command_target_pitch_acc = 0.0F;
        plan.yaw = plan.command_target_yaw;
        plan.pitch = 0.0F;
        plan.feedback_alignment_valid = true;
        plan.feedback_yaw_error_rad = err_deg * kRadPerDegree;
        plan.feedback_pitch_error_rad = 0.0;
        plan.fire_feedback_armor_half_width_rad = 1.18 * kRadPerDegree;  // 0.75x -> 0.885 deg
        plan.fire_feedback_armor_half_height_rad = 1.0 * kRadPerDegree;
        plan.preview_switch_step = 20;
        plan.preview_switch_id = 1;

        auto_aim::PlannerState fb{};
        fb.yaw = (20.0 - err_deg) * kRadPerDegree;
        fb.yaw_vel = rx_vel_deg_s * kRadPerDegree;
        fb.pitch = 0.0;

        auto_aim::SwitchPreview pv{};
        pv.valid = true;
        pv.switch_step = 20;
        pv.switch_id = 1;
        for (int s = 0; s < auto_aim::HORIZON; ++s) {
            pv.armor_id[static_cast<std::size_t>(s)] = 0;
            pv.yaw_rad[static_cast<std::size_t>(s)] = 20.0 * kRadPerDegree;
            pv.yaw_vel_rad_s[static_cast<std::size_t>(s)] = tgt_vel_deg_s * kRadPerDegree;
            pv.pitch_rad[static_cast<std::size_t>(s)] = 0.0;
            pv.pitch_vel_rad_s[static_cast<std::size_t>(s)] = 0.0;
        }
        const auto tp = std::chrono::steady_clock::time_point{} + std::chrono::milliseconds(t_ms);
        planner.prepare_control_yaw(plan, 1, 0, fb, tp, &pv, tp);
        return plan;
    };

    // 第 0 帧稳态建线。
    (void)run_step(0, 0.0, -10.0, -10.0);

    // 慢速靶换板超调飞掠中心：当帧 err=-0.31° 在门限内，但 rxVy=+90°/s 反向狂冲 -> 20ms 后预测误差 -2.31° 必须拦截！
    const auto overshoot_flyby = run_step(10, -0.31, -10.0, +90.0);
    require(!overshoot_flyby.fire_feedback_aligned,
        "overshoot fly-by with +100 deg/s velocity error must be rejected by projected lead gate");
    require(!overshoot_flyby.fire,
        "overshoot fly-by must NOT fire first shot off plate");

    // 12 rad/s 快速靶同向稳态跟板：rxVy=-40°/s, tgtVy=-45°/s, err=+0.20° -> 20ms 后 +0.10° 必须放行！
    const auto fast_spin_follow = run_step(20, +0.20, -45.0, -40.0);
    require(fast_spin_follow.fire_feedback_aligned,
        "fast-spin co-directional follow must pass projected lead gate");
    require(fast_spin_follow.fire,
        "fast-spin co-directional follow must remain fire-eligible");
}
}  // namespace

int main()
{
    test_single_frame_and_continuous_follow();
    test_committed_preview_crosses_armor_switch();
    test_offline_replay_variants();
    test_planner_solver_layout_modes();
    test_opposite_direction_and_legacy_config();
    test_settling_velocity_gate_and_reversal_no_runaway();
    test_fast_approaching_target_far_horizon_clamped();
    test_settling_observed_velocity_eliminates_acceleration_lag();
    test_feedback_and_tx_rx_fire_gate();
    test_preview_switch_fire_unlock_and_stop_lead();
    test_continuous_mpc_no_switch_spike();
    test_aimer_asymmetric_window_no_tilt_deadzone();
    test_barrel_z_offset_distance_adaptive_pitch();
    test_tx_yaw_to_pitch_open_loop_feedforward();
    test_tx_pitch_switch_preview_head_start();
    test_feedback_alignment_master_toggle();
    test_feedback_velocity_projected_overshoot_gate();
    return 0;
}
