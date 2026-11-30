#include <algorithm>
#include <chrono>
#include <cstddef>
#include <cmath>
#include <cstdint>
#include <stdexcept>

#include "tasks/auto_aim/planner/planner.hpp"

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
}  // namespace

int main()
{
    test_single_frame_and_continuous_follow();
    test_committed_preview_crosses_armor_switch();
    test_offline_replay_variants();
    test_planner_solver_layout_modes();
    test_opposite_direction_and_legacy_config();
    return 0;
}
