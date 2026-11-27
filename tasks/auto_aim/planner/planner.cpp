#include "planner.hpp"

#include <algorithm>
#include <array>
#include <cmath>
#include <stdexcept>
#include <vector>

#include "tasks/auto_aim/aimer.hpp"
#include "tools/math_tools.hpp"
#include "tools/trajectory.hpp"
#include "tools/yaml.hpp"

using namespace std::chrono_literals;

namespace auto_aim
{
namespace
{
// TX 过渡只需覆盖约 400 ms，较短时域能减少在线 ADMM 计算并改善约束收敛。
constexpr int TX_MPC_HORIZON = 20;

// 对 wrapped yaw 序列按最短角差展开，供 MPC 在 ±π 附近连续跟踪。
double preview_yaw_unwrapped(const SwitchPreview & preview, double index)
{
  const double last_index = static_cast<double>(HORIZON - 1);
  index = std::max(0.0, index);
  const int whole = std::min(static_cast<int>(std::floor(index)), HORIZON - 1);
  double yaw = preview.yaw_rad[0];
  for (int step = 1; step <= whole; ++step) {
    yaw += tools::limit_rad(
      preview.yaw_rad[static_cast<std::size_t>(step)] -
      preview.yaw_rad[static_cast<std::size_t>(step - 1)]);
  }
  if (index <= last_index) {
    const double fraction = index - whole;
    if (whole < HORIZON - 1) {
      yaw += fraction * tools::limit_rad(
        preview.yaw_rad[static_cast<std::size_t>(whole + 1)] -
        preview.yaw_rad[static_cast<std::size_t>(whole)]);
    }
    return yaw;
  }
  return yaw + (index - last_index) * DT *
    preview.yaw_vel_rad_s[static_cast<std::size_t>(HORIZON - 1)];
}

double preview_yaw_velocity(const SwitchPreview & preview, double index)
{
  index = std::max(0.0, index);
  if (index >= HORIZON - 1) {
    return preview.yaw_vel_rad_s[static_cast<std::size_t>(HORIZON - 1)];
  }
  const int whole = static_cast<int>(std::floor(index));
  const double fraction = index - whole;
  const double first = preview.yaw_vel_rad_s[static_cast<std::size_t>(whole)];
  const double second = preview.yaw_vel_rad_s[static_cast<std::size_t>(whole + 1)];
  return first + fraction * (second - first);
}
}  // namespace

Planner::Planner(const std::string & config_path)
{
  auto yaml = tools::load(config_path);
  yaw_offset_ = tools::read<double>(yaml, "yaw_offset") / 57.3;
  pitch_offset_ = tools::read<double>(yaml, "pitch_offset") / 57.3;
  fire_thresh_ = tools::read<double>(yaml, "fire_thresh");
  const double planner_switch_settle_tolerance_deg =
    yaml["planner_switch_settle_tolerance_deg"].IsDefined()
      ? yaml["planner_switch_settle_tolerance_deg"].as<double>() : 0.4;
  if (!std::isfinite(planner_switch_settle_tolerance_deg) ||
      planner_switch_settle_tolerance_deg <= 0.0 ||
      planner_switch_settle_tolerance_deg > 1.0) {
    throw std::invalid_argument(
      "planner_switch_settle_tolerance_deg must be in (0, 1]");
  }
  planner_switch_settle_tolerance_rad_ =
    planner_switch_settle_tolerance_deg * 3.14159265358979323846 / 180.0;
  // 反馈对准、参考跟踪和 TX 偏差承担不同职责；旧配置仍共用原门限。
  fire_alignment_thresh_rad_ =
    yaml["planner_fire_alignment_thresh_rad"].IsDefined()
      ? yaml["planner_fire_alignment_thresh_rad"].as<double>() : fire_thresh_;
  const double tx_follow_rate_deg_s =
    yaml["planner_tx_follow_rate_deg_s"].IsDefined()
      ? yaml["planner_tx_follow_rate_deg_s"].as<double>() : 0.0;
  if (!std::isfinite(fire_thresh_) || fire_thresh_ <= 0.0 || fire_thresh_ > 0.01 ||
      !std::isfinite(fire_alignment_thresh_rad_) || fire_alignment_thresh_rad_ <= 0.0 ||
      fire_alignment_thresh_rad_ > 0.01 ||
      !std::isfinite(tx_follow_rate_deg_s) || tx_follow_rate_deg_s < 0.0 ||
      tx_follow_rate_deg_s > 100.0) {
    throw std::invalid_argument("invalid Planner fire/TX limits");
  }
  tx_follow_rate_rad_s_ = tx_follow_rate_deg_s * 3.14159265358979323846 / 180.0;
  switch_preview_tx_enabled_ = yaml["planner_switch_preview_tx_enabled"].IsDefined()
    ? yaml["planner_switch_preview_tx_enabled"].as<bool>() : false;
  tx_mpc_rho_ = yaml["planner_tx_mpc_rho"].IsDefined()
    ? yaml["planner_tx_mpc_rho"].as<double>() : 1.0;
  if (switch_preview_tx_enabled_ && tx_follow_rate_rad_s_ <= 0.0) {
    throw std::invalid_argument("switch preview TX requires a positive TX follow rate");
  }
  if (!std::isfinite(tx_mpc_rho_) || tx_mpc_rho_ <= 0.0 || tx_mpc_rho_ > 1e4) {
    throw std::invalid_argument("planner_tx_mpc_rho must be finite and in (0, 10000]");
  }
  ballistic_resistance_ = yaml["ballistic_resistance"].IsDefined()
                            ? yaml["ballistic_resistance"].as<double>()
                            : 0.092;
  ballistic_gravity_ = yaml["ballistic_gravity"].IsDefined()
                         ? yaml["ballistic_gravity"].as<double>()
                         : 9.7833;
  if (!std::isfinite(ballistic_resistance_) || ballistic_resistance_ < 0.0 ||
      !std::isfinite(ballistic_gravity_) || ballistic_gravity_ <= 0.0) {
    throw std::invalid_argument("invalid ballistic resistance or gravity configuration");
  }
  // 主 Planner 可以放宽求解约束；真实 TX 过渡仍需要独立的物理加速度上限。
  switch_max_yaw_acc_ = yaml["planner_tx_max_yaw_acc_rad_s2"].IsDefined()
    ? yaml["planner_tx_max_yaw_acc_rad_s2"].as<double>() : 50.0;
  const double max_pitch_acc = tools::read<double>(yaml, "max_pitch_acc");
  if (!std::isfinite(switch_max_yaw_acc_) || switch_max_yaw_acc_ <= 0.0 ||
      !std::isfinite(max_pitch_acc) || max_pitch_acc <= 0.0) {
    throw std::invalid_argument("planner axis acceleration limits must be positive");
  }
  if (yaml["planner_gimbal_response_delay_ms"].IsDefined()) {
    set_gimbal_response_delay_ms(
      yaml["planner_gimbal_response_delay_ms"].as<double>());
  }
  const double preview_max_deg =
    yaml["planner_preview_max_advance_deg"].IsDefined()
      ? yaml["planner_preview_max_advance_deg"].as<double>() : 0.0;
  const double preview_rate_deg_s =
    yaml["planner_preview_advance_rate_deg_s"].IsDefined()
      ? yaml["planner_preview_advance_rate_deg_s"].as<double>() : 0.0;
  if (!std::isfinite(preview_max_deg) || preview_max_deg < 0.0 ||
      preview_max_deg > 1.0 || !std::isfinite(preview_rate_deg_s) ||
      preview_rate_deg_s < 0.0 || preview_rate_deg_s > 30.0 ||
      (preview_max_deg > 0.0 && preview_rate_deg_s == 0.0)) {
    throw std::invalid_argument("invalid Planner preview transition limits");
  }
  constexpr double kRadPerDegree = 3.14159265358979323846 / 180.0;
  preview_max_advance_rad_ = preview_max_deg * kRadPerDegree;
  preview_advance_rate_rad_s_ = preview_rate_deg_s * kRadPerDegree;
  // 老配置没有这个键时保持原来的 10 次，避免其他入口因缺键起不来；上限小于 1 时
  // TinyMPC 会直接返回"达上限"，等于永不解算，所以这里兜到 1。
  max_iter_ = yaml["planner_max_iter"].IsDefined() ? yaml["planner_max_iter"].as<int>() : 10;
  if (max_iter_ < 1) max_iter_ = 1;

  setup_yaw_solver(config_path);
  setup_pitch_solver(config_path);
  if (switch_preview_tx_enabled_) setup_tx_yaw_solver(config_path);
}

void Planner::set_gimbal_response_delay_ms(double delay_ms)
{
  if (!std::isfinite(delay_ms) || delay_ms < 0.0 || delay_ms > 100.0) {
    throw std::invalid_argument(
      "planner_gimbal_response_delay_ms must be finite and in [0, 100]");
  }
  gimbal_response_delay_ms_ = delay_ms;
}

void Planner::reset_tx_yaw()
{
    tx_yaw_line_ = {};
}

void Planner::prepare_tx_yaw(
    Plan & plan, std::uint64_t target_generation, int armor_id,
    std::chrono::steady_clock::time_point now,
    const SwitchPreview * switch_preview,
    std::chrono::steady_clock::time_point preview_origin,
    const PlannerState * initial_state, bool use_target_reference)
{
    constexpr double kRadPerDegree = 3.14159265358979323846 / 180.0;
    constexpr double kSpikeGate = 0.5 * kRadPerDegree;
    constexpr double kRecoveryStep = 0.15 * kRadPerDegree;
    constexpr double kMaxGapSeconds = 0.15;
    constexpr double kPositionGain = 0.25;
    constexpr double kVelocityGain = 0.10;
    // 禁火阶跃扫动约 90 ms 到达 90% 响应，提前约 100 ms 开始预览，避免过早离开当前板。
    constexpr int kPreviewCommitWindowSteps = 10;
    constexpr double kTimelineLookaheadSeconds = 2.0 * DT;

    // 两种求解状态先统一到同一 20 ms 发送时刻，再检查波形连续性。
    const double raw_yaw = use_target_reference
        ? plan.command_target_yaw
        : (plan.control
            ? tools::limit_rad(plan.yaw + DT * plan.yaw_vel)
            : plan.command_target_yaw);
    if (!plan.diagnostic_valid || armor_id < 0 || !std::isfinite(raw_yaw)) {
        reset_tx_yaw();
        return;
    }
    plan.tx_raw_yaw = static_cast<float>(raw_yaw);

    auto & line = tx_yaw_line_;
    const double dt = line.valid
        ? std::chrono::duration<double>(now - line.time).count()
        : 0.0;
    if (!line.valid || line.target_generation != target_generation ||
        (!switch_preview_tx_enabled_ && line.armor_id != armor_id) ||
        dt <= 0.0 || dt > kMaxGapSeconds) {
        // 新目标或长时间断帧没有可延续的发送状态，按当前物理板重新建线。
        const bool preserve_previous_tx = use_target_reference &&
            switch_preview_tx_enabled_ && line.valid &&
            line.target_generation != target_generation &&
            dt > 0.0 && dt <= kMaxGapSeconds;
        const double previous_yaw = line.yaw;
        const double previous_velocity = line.output_velocity;
        line = {};
        line.valid = true;
        line.target_generation = target_generation;
        line.armor_id = armor_id;
        line.time = now;
        const bool start_from_feedback = use_target_reference &&
            switch_preview_tx_enabled_ && initial_state &&
            std::isfinite(initial_state->yaw) &&
            std::isfinite(initial_state->yaw_vel);
        // Tracker generation 变化时延续上一条实际 TX 状态，避免重置造成角度阶跃。
        // 真正断流后才用反馈重建，避免把旧目标命令延续到新接管时刻。
        line.yaw = preserve_previous_tx ? previous_yaw + previous_velocity * dt
            : (start_from_feedback ? initial_state->yaw : raw_yaw);
        line.velocity = preserve_previous_tx ? previous_velocity
            : start_from_feedback ? initial_state->yaw_vel
            : (std::isfinite(plan.command_target_yaw_vel)
                ? plan.command_target_yaw_vel : 0.0);
        if (switch_preview_tx_enabled_ && !start_from_feedback) {
            line.velocity = std::clamp(
                line.velocity, -tx_follow_rate_rad_s_, tx_follow_rate_rad_s_);
        }
        line.output_velocity = line.velocity;
        if (start_from_feedback) {
            line.phase = TxYawLine::Phase::settling;
            line.trajectory_target_id = armor_id;
            plan.fire = false;
        }
        plan.tx_yaw = static_cast<float>(tools::limit_rad(line.yaw));
        plan.tx_yaw_vel_rad_s = static_cast<float>(line.output_velocity);
        plan.tx_yaw_acc_rad_s2 = 0.0F;
        if (preserve_previous_tx) {
            plan.tx_step_yaw_rad = std::abs(previous_velocity * dt);
        }
        plan.tx_yaw_valid = true;
        return;
    }

    const double previous_tx = tools::limit_rad(line.yaw + line.preview_advance);
    const double previous_output_velocity = line.output_velocity;
    if (switch_preview_tx_enabled_) {
        using Clock = std::chrono::steady_clock;
        const auto lookahead = std::chrono::duration_cast<Clock::duration>(
            std::chrono::duration<double>(kTimelineLookaheadSeconds));
        const auto send_time = now + lookahead;
        const bool armor_switched = line.armor_id != armor_id;
        if (armor_switched) {
            plan.tx_armor_switch = true;
            line.armor_id = armor_id;
            line.preview_candidate_id = -1;
            line.preview_candidate_count = 0;
            // 真实切板后改为 MPC 跟随当前板参考；不把旧板的预测曲线继续外推。
            line.phase = TxYawLine::Phase::settling;
            line.trajectory_target_id = armor_id;
        }

        const bool preview_candidate =
            !armor_switched && line.phase == TxYawLine::Phase::tracking &&
            switch_preview && switch_preview->valid &&
            switch_preview->switch_id >= 0 &&
            switch_preview->switch_id != armor_id &&
            switch_preview->switch_step >= 1 &&
            switch_preview->switch_step <= kPreviewCommitWindowSteps &&
            switch_preview->armor_id[
                static_cast<std::size_t>(switch_preview->switch_step)] ==
                switch_preview->switch_id;
        if (preview_candidate) {
            if (line.preview_candidate_id == switch_preview->switch_id) {
                ++line.preview_candidate_count;
            } else {
                line.preview_candidate_id = switch_preview->switch_id;
                line.preview_candidate_count = 1;
            }
            if (line.preview_candidate_count >= 2) {
                // 两帧确认后锁定目标板；TX MPC 直接跟踪 Planner 的统一时间轴预览。
                line.phase = TxYawLine::Phase::switching;
                line.trajectory_target_id = switch_preview->switch_id;
                line.preview_candidate_id = -1;
                line.preview_candidate_count = 0;
            }
        } else if (line.phase == TxYawLine::Phase::tracking) {
            line.preview_candidate_id = -1;
            line.preview_candidate_count = 0;
        }

        if (line.phase != TxYawLine::Phase::tracking) {
        // 按固定 10 ms 动力学离散化做有限时域跟踪，控制量是角加速度。
        Eigen::Matrix<double, 2, TX_MPC_HORIZON> x_ref;
        Eigen::Matrix<double, 1, TX_MPC_HORIZON - 1> u_ref;
        const auto previous_send_time = line.time + lookahead;
        const double previous_send_index =
            std::chrono::duration<double>(previous_send_time - preview_origin).count() / DT;
        bool has_preview_reference = line.phase == TxYawLine::Phase::switching &&
            switch_preview && switch_preview->valid;
        double previous_wrapped_yaw = 0.0;
        double previous_reference_yaw = line.yaw;
        for (int step = 0; step < TX_MPC_HORIZON; ++step) {
            if (has_preview_reference) {
                const double index = previous_send_index + step;
                const double wrapped_yaw = tools::limit_rad(
                    preview_yaw_unwrapped(*switch_preview, index));
                if (step == 0) {
                    previous_reference_yaw = line.yaw +
                        tools::limit_rad(wrapped_yaw - tools::limit_rad(line.yaw));
                } else {
                    previous_reference_yaw +=
                        tools::limit_rad(wrapped_yaw - previous_wrapped_yaw);
                }
                previous_wrapped_yaw = wrapped_yaw;
                x_ref(0, step) = previous_reference_yaw;
                x_ref(1, step) = preview_yaw_velocity(*switch_preview, index);
            } else if (line.phase == TxYawLine::Phase::switching) {
                // 预览暂缺时先保持已发送角，禁火等待下一帧有效参考，避免追向旧板。
                x_ref(0, step) = line.yaw;
                x_ref(1, step) = 0.0;
            } else {
                // 切板已发生后使用当前板实时参考及其斜率，不再追踪下一次预览切板。
                const double target_velocity = std::isfinite(plan.command_target_yaw_vel)
                    ? plan.command_target_yaw_vel : 0.0;
                const double horizon_from_current = step * DT - dt;
                x_ref(0, step) = line.yaw + tools::limit_rad(
                    raw_yaw + target_velocity * horizon_from_current -
                    tools::limit_rad(line.yaw));
                x_ref(1, step) = target_velocity;
            }
        }
        for (int step = 0; step < TX_MPC_HORIZON - 1; ++step) {
            u_ref(0, step) = std::clamp(
                (x_ref(1, step + 1) - x_ref(1, step)) / DT,
                -switch_max_yaw_acc_, switch_max_yaw_acc_);
        }

        // 从上一帧实际发送角的差分速度起步，确保 MPC 加速度约束连续作用于 TX 输出。
        Eigen::Vector2d x0(line.yaw, line.output_velocity);
        int solver_status = tiny_set_x0(tx_yaw_solver_, x0);
        if (solver_status == 0) {
            solver_status = tiny_set_x_ref(tx_yaw_solver_, x_ref);
        }
        if (solver_status == 0) {
            solver_status = tiny_set_u_ref(tx_yaw_solver_, u_ref);
        }
        if (solver_status == 0) {
            solver_status = tiny_solve(tx_yaw_solver_);
        }
        if (solver_status == 0) {
            // TinyMPC 每次求解末尾才把新 Xref 写入线性项；首轮在零初值上可能
            // 因约束残差为零提前停止，再解一轮才能让新参考影响控制量。
            solver_status = tiny_solve(tx_yaw_solver_);
        }
        plan.tx_mpc_solver_status = solver_status;
        plan.tx_mpc_iterations = tx_yaw_solver_->solution->iter;
        plan.tx_mpc_primal_residual_max = std::max(
            tx_yaw_solver_->work->primal_residual_state,
            tx_yaw_solver_->work->primal_residual_input);
        plan.tx_mpc_dual_residual_max = std::max(
            tx_yaw_solver_->work->dual_residual_state,
            tx_yaw_solver_->work->dual_residual_input);
        const bool action_finite = tx_yaw_solver_->work->u.allFinite() &&
            tx_yaw_solver_->work->x.allFinite();
        const bool solved = solver_status == 0 && action_finite;
        plan.tx_mpc_action_finite = action_finite;
        plan.tx_mpc_valid = solved;
        const double old_velocity = line.output_velocity;
        // 即使迭代未收敛，只要控制量有限也可在硬限幅内继续过渡；非有限时受限减速，
        // 不能沿用旧速度自由漂移。切板阶段始终禁火，收敛状态也会写入诊断。
        const double acceleration = action_finite
            ? std::clamp(tx_yaw_solver_->work->u(0, 0),
                         -switch_max_yaw_acc_, switch_max_yaw_acc_)
            : std::clamp(-old_velocity / dt,
                         -switch_max_yaw_acc_, switch_max_yaw_acc_);
        double output_velocity = old_velocity + acceleration * dt;
        double output = line.yaw + old_velocity * dt + 0.5 * acceleration * dt * dt;
        line.yaw = output;
        line.velocity = output_velocity;
        line.output_velocity = output_velocity;
        line.preview_advance = 0.0;
        line.time = now;
        line.rejected_count = 0;

        plan.tx_yaw = static_cast<float>(tools::limit_rad(output));
        plan.tx_yaw_valid = true;
        plan.tx_cross_board_follow = true;
        plan.tx_switch_preview_active = line.phase == TxYawLine::Phase::switching;
        plan.tx_timeline_phase =
            line.phase == TxYawLine::Phase::switching ? 1 : 2;
        plan.tx_step_yaw_rad = std::abs(tools::limit_rad(output - previous_tx));
        plan.tx_to_raw_error_rad = std::abs(tools::limit_rad(output - raw_yaw));
        plan.tx_mpc_acceleration_rad_s2 = (output_velocity - old_velocity) / dt;
        plan.tx_yaw_vel_rad_s = static_cast<float>(output_velocity);
        plan.tx_yaw_acc_rad_s2 = static_cast<float>(plan.tx_mpc_acceleration_rad_s2);
        // 开火始终按当前物理板的原始目标角校验；预览尚未偏离当前板时保留其资格。
        if (!action_finite || plan.tx_to_raw_error_rad >= fire_thresh_) {
            plan.fire = false;
        }
        if (line.phase == TxYawLine::Phase::settling && action_finite &&
            plan.tx_to_raw_error_rad < fire_thresh_) {
            line.phase = TxYawLine::Phase::tracking;
        }
        return;
        }
    }

    const double candidate =
        line.yaw + tools::limit_rad(raw_yaw - tools::limit_rad(line.yaw));
    const double expected = line.yaw + line.velocity * dt;
    const double residual = candidate - expected;
    double output = expected;
    const bool preview_candidate =
        preview_max_advance_rad_ > 0.0 && !plan.control &&
        plan.preview_switch_step >= 1 && plan.preview_switch_step <= 2 &&
        plan.preview_switch_id >= 0 &&
        plan.preview_switch_id != armor_id &&
        std::abs(residual) > kSpikeGate;
    bool stable_preview = false;

    if (std::abs(residual) > kSpikeGate) {
        // 单帧异常不进入直线状态。新配置连续两帧同向才限速跟随；旧配置保持三帧恢复。
        const bool consistent =
            line.rejected_count > 0 &&
            (tx_follow_rate_rad_s_ == 0.0 ||
             residual * line.last_rejected_residual > 0.0) &&
            std::abs(candidate - line.last_rejected_yaw - line.velocity * dt) <
                kSpikeGate;
        line.rejected_count = consistent ? line.rejected_count + 1 : 1;
        line.last_rejected_yaw = candidate;
        line.last_rejected_residual = residual;
        stable_preview =
            preview_candidate &&
            line.preview_switch_id == plan.preview_switch_id &&
            line.rejected_count >= 2;
        if (tx_follow_rate_rad_s_ > 0.0 && line.rejected_count >= 2) {
            // 首帧异常仍拒绝；持续同向变化按真实帧间隔限速跟随。
            const double max_step = tx_follow_rate_rad_s_ * dt;
            output = line.yaw + std::clamp(
                candidate - line.yaw, -max_step, max_step);
        } else if (tx_follow_rate_rad_s_ == 0.0 && line.rejected_count >= 3) {
            output += std::clamp(residual, -kRecoveryStep, kRecoveryStep);
        }
        plan.tx_yaw_spike_suppressed =
            tx_follow_rate_rad_s_ == 0.0 || line.rejected_count < 2;
    } else {
        line.rejected_count = 0;
        // 小偏差缓慢修正位置和斜率，使斜边接近直线而仍能跟随速度变化。
        output += kPositionGain * residual;
        line.velocity += kVelocityGain * residual / dt;
    }

    // 原突刺保护继续维护旧板直线；确认未来板后，只给发送角叠加有界提前量。
    // 预览撤销时同速退回，避免把错误预览永久写进直线斜率。
    line.preview_switch_id =
        preview_candidate ? plan.preview_switch_id : -1;
    const double advance_target = stable_preview
        ? std::copysign(preview_max_advance_rad_, residual) : 0.0;
    const double advance_step = preview_advance_rate_rad_s_ * dt;
    line.preview_advance += std::clamp(
        advance_target - line.preview_advance, -advance_step, advance_step);
    line.yaw = output;
    line.time = now;
    const double tx_output = output + line.preview_advance;
    line.output_velocity = tools::limit_rad(tx_output - previous_tx) / dt;
    plan.tx_yaw_vel_rad_s = static_cast<float>(line.output_velocity);
    plan.tx_yaw_acc_rad_s2 = static_cast<float>(
        (line.output_velocity - previous_output_velocity) / dt);
    plan.tx_preview_advance_yaw =
        static_cast<float>(line.preview_advance);
    plan.tx_yaw = static_cast<float>(tools::limit_rad(tx_output));
    plan.tx_yaw_valid = true;
    plan.tx_step_yaw_rad = std::abs(tools::limit_rad(tx_output - previous_tx));
    plan.tx_to_raw_error_rad = std::abs(tools::limit_rad(tx_output - raw_yaw));
    // 最终发送角偏离原规划角时，不沿用原角度计算的开火结论。
    if (plan.tx_yaw_spike_suppressed ||
        std::abs(line.preview_advance) > 1e-6 ||
        std::abs(tools::limit_rad(tx_output - raw_yaw)) >= fire_thresh_) {
        plan.fire = false;
    }
}

void Planner::prepare_control_yaw(
    Plan & plan, std::uint64_t target_generation, int armor_id,
    const PlannerState & feedback,
    std::chrono::steady_clock::time_point now,
    const SwitchPreview * switch_preview,
    std::chrono::steady_clock::time_point preview_origin)
{
    prepare_tx_yaw(
        plan, target_generation, armor_id, now, switch_preview,
        preview_origin, &feedback, true);
    plan.control = plan.control && plan.tx_yaw_valid;
    if (!plan.control) {
        plan.fire = false;
        return;
    }
    // 主 MPC 的参考残差只是诊断；控制和开火必须以最终 TX 角为准。
    plan.fire_reference_error_rad = std::hypot(
        tools::limit_rad(plan.command_target_yaw - plan.tx_yaw),
        plan.command_target_pitch - plan.pitch);
    plan.fire = plan.solver_converged && plan.feedback_alignment_valid &&
        plan.planner_target_armor_id == armor_id &&
        plan.tx_timeline_phase == 0 &&
        !plan.tx_yaw_spike_suppressed &&
        std::isfinite(plan.fire_reference_error_rad) &&
        std::isfinite(plan.fire_alignment_error_rad) &&
        plan.fire_reference_error_rad < fire_thresh_ &&
        plan.fire_alignment_error_rad < fire_alignment_thresh_rad_;
}

Plan Planner::plan(Target target, double bullet_speed)
{
  constexpr int kPlannerSwitchSettledFrames = 2;
  std::array<int, HORIZON> selected_armor_ids;
  selected_armor_ids.fill(-1);

  // 0. Check bullet speed
  if (bullet_speed < 10 || bullet_speed > 25) {
    bullet_speed = 22;
  }

    // 先把目标外推到云台响应时刻，再叠加弹丸飞行时间；原版运行入口此前未使用该配置。
    const double response_lead_s = gimbal_response_delay_ms_ / 1000.0;
    target.predict(response_lead_s);

  // 1. Predict fly_time
  Eigen::Vector3d xyz;
  auto min_dist = 1e10;
  for (auto & xyza : target.armor_xyza_list()) {
    auto dist = xyza.head<2>().norm();
    if (dist < min_dist) {
      min_dist = dist;
      xyz = xyza.head<3>();
    }
  }
  auto bullet_traj = tools::Trajectory(
    bullet_speed, min_dist, xyz.z(), ballistic_resistance_, ballistic_gravity_);
  target.predict(bullet_traj.fly_time);

  // 2. Get trajectory
  double yaw0;
  Trajectory traj;
  try {
    yaw0 = aim(target, bullet_speed)(0);
    traj = get_trajectory(
      target, yaw0, bullet_speed, false, std::nullopt, nullptr,
      nullptr, nullptr, &selected_armor_ids);
  } catch (const std::exception & e) {
    tools::logger()->warn("Unsolvable target {:.2f}", bullet_speed);
    return {false};
  }

  const int planner_target_armor_id = selected_armor_ids[HALF_HORIZON];
  const bool planner_target_switched =
    planner_target_armor_id >= 0 &&
    previous_planner_target_armor_id_ >= 0 &&
    planner_target_armor_id != previous_planner_target_armor_id_;
  if (planner_target_switched) {
    planner_switch_retarget_active_ = true;
    planner_switch_settled_frames_ = 0;
  }
  previous_planner_target_armor_id_ = planner_target_armor_id;
  const bool switch_accel_limit_bypassed = planner_switch_retarget_active_;

  // 切板后持续放开 yaw 加速度边界，让 MPC 追上新板参考；追上后再恢复同板约束。
  const double yaw_acc_limit = switch_accel_limit_bypassed
    ? 1e17 : planner_yaw_max_acc_;
  Eigen::MatrixXd yaw_x_min = Eigen::MatrixXd::Constant(2, HORIZON, -1e17);
  Eigen::MatrixXd yaw_x_max = Eigen::MatrixXd::Constant(2, HORIZON, 1e17);
  Eigen::MatrixXd yaw_u_min =
    Eigen::MatrixXd::Constant(1, HORIZON - 1, -yaw_acc_limit);
  Eigen::MatrixXd yaw_u_max =
    Eigen::MatrixXd::Constant(1, HORIZON - 1, yaw_acc_limit);
  if (tiny_set_bound_constraints(
        yaw_solver_, yaw_x_min, yaw_x_max, yaw_u_min, yaw_u_max) != 0) {
    return {false};
  }

  // 3. Solve yaw
  Eigen::VectorXd x0(2);
  x0 << traj(0, 0), traj(1, 0);
  tiny_set_x0(yaw_solver_, x0);

  yaw_solver_->work->Xref = traj.block(0, 0, 2, HORIZON);
  const int yaw_status = tiny_solve(yaw_solver_);

  // 4. Solve pitch
  x0 << traj(2, 0), traj(3, 0);
  tiny_set_x0(pitch_solver_, x0);

  pitch_solver_->work->Xref = traj.block(2, 0, 2, HORIZON);
  const int pitch_status = tiny_solve(pitch_solver_);

  Plan plan{};
    plan.gimbal_response_delay_ms = gimbal_response_delay_ms_;
    plan.target_lead_compensation_ms = gimbal_response_delay_ms_;
  plan.planner_switch_accel_limit_bypassed = switch_accel_limit_bypassed;
  plan.planner_target_armor_id_sequence = selected_armor_ids;
  plan.planner_target_armor_id = selected_armor_ids[HALF_HORIZON];

  plan.target_yaw = tools::limit_rad(traj(0, HALF_HORIZON) + yaw0);
  plan.target_pitch = traj(2, HALF_HORIZON);

  plan.yaw = tools::limit_rad(yaw_solver_->work->x(0, HALF_HORIZON) + yaw0);
  if (switch_accel_limit_bypassed) {
    const double switch_tracking_error_rad =
      std::abs(tools::limit_rad(plan.target_yaw - plan.yaw));
    if (std::isfinite(switch_tracking_error_rad) &&
        switch_tracking_error_rad <= planner_switch_settle_tolerance_rad_) {
      ++planner_switch_settled_frames_;
    } else {
      planner_switch_settled_frames_ = 0;
    }
    if (planner_switch_settled_frames_ >= kPlannerSwitchSettledFrames) {
      planner_switch_retarget_active_ = false;
      planner_switch_settled_frames_ = 0;
    }
  }
  plan.yaw_vel = yaw_solver_->work->x(1, HALF_HORIZON);
  plan.yaw_acc = yaw_solver_->work->u(0, HALF_HORIZON);

  plan.pitch = pitch_solver_->work->x(0, HALF_HORIZON);
  plan.pitch_vel = pitch_solver_->work->x(1, HALF_HORIZON);
  plan.pitch_acc = pitch_solver_->work->u(0, HALF_HORIZON);

  plan.yaw_solver_status = yaw_status;
  plan.pitch_solver_status = pitch_status;
  plan.yaw_solver_iterations = yaw_solver_->solution->iter;
  plan.pitch_solver_iterations = pitch_solver_->solution->iter;
  plan.yaw_primal_residual_max = std::max(
    yaw_solver_->work->primal_residual_state,
    yaw_solver_->work->primal_residual_input);
  plan.yaw_dual_residual_max = std::max(
    yaw_solver_->work->dual_residual_state,
    yaw_solver_->work->dual_residual_input);
  plan.pitch_primal_residual_max = std::max(
    pitch_solver_->work->primal_residual_state,
    pitch_solver_->work->primal_residual_input);
  plan.pitch_dual_residual_max = std::max(
    pitch_solver_->work->dual_residual_state,
    pitch_solver_->work->dual_residual_input);
  plan.diagnostic_valid = std::isfinite(plan.target_yaw) &&
                          std::isfinite(plan.target_pitch) &&
                          std::isfinite(plan.yaw) && std::isfinite(plan.yaw_vel) &&
                          std::isfinite(plan.yaw_acc) && std::isfinite(plan.pitch) &&
                          std::isfinite(plan.pitch_vel) && std::isfinite(plan.pitch_acc);
  plan.solver_converged = yaw_status == 0 && pitch_status == 0;
  // 只要输出有限就继续控制云台；收敛状态单独记录，未收敛时仍禁止开火。
  plan.control = plan.diagnostic_valid;

  constexpr int shoot_offset = 2;
  plan.fire_reference_error_rad = std::hypot(
    tools::limit_rad(
      traj(0, HALF_HORIZON + shoot_offset) -
      yaw_solver_->work->x(0, HALF_HORIZON + shoot_offset)),
    traj(2, HALF_HORIZON + shoot_offset) -
      pitch_solver_->work->x(0, HALF_HORIZON + shoot_offset));
  plan.fire = plan.control && plan.solver_converged &&
              std::isfinite(plan.fire_reference_error_rad) &&
              plan.fire_reference_error_rad < fire_thresh_;
  return plan;
}

Plan Planner::plan(std::optional<Target> target, double bullet_speed)
{
  if (!target.has_value()) return {false};

  // Target 内部保存观测时间；直接预测到当前实际时刻，避免使用固定高低速延迟。
  target->predict(std::chrono::steady_clock::now());

  return plan(*target, bullet_speed);
}

Plan Planner::plan_centered_diagnostic(
  Target target, double bullet_speed, int armor_id, const Aimer & preview_aimer)
{
  if (!std::isfinite(bullet_speed) || bullet_speed < 10.0 || bullet_speed > 25.0) {
    return {false};
  }
  const auto armors = target.armor_xyza_list();
  if (armor_id < 0 || static_cast<std::size_t>(armor_id) >= armors.size()) {
    return {false};
  }

  try {
    const auto & xyz = armors[armor_id];
    const double distance = xyz.head<2>().norm();
    const tools::Trajectory flight(
      bullet_speed, distance, xyz.z(), ballistic_resistance_, ballistic_gravity_);
    if (flight.unsolvable || !std::isfinite(flight.fly_time)) return {false};
    target.predict(flight.fly_time);

    const double yaw0 = aim(target, bullet_speed, armor_id)(0);
    const auto traj = get_centered_trajectory(
      target, yaw0, bullet_speed, armor_id, preview_aimer);
    if (!traj || !traj->allFinite()) return {false};

    Eigen::Vector2d x0((*traj)(0, 0), (*traj)(1, 0));
    if (tiny_set_x0(yaw_solver_, x0) != 0) return {false};
    yaw_solver_->work->Xref = traj->block(0, 0, 2, HORIZON);
    const int yaw_status = tiny_solve(yaw_solver_);

    x0 << (*traj)(2, 0), (*traj)(3, 0);
    if (tiny_set_x0(pitch_solver_, x0) != 0) return {false};
    pitch_solver_->work->Xref = traj->block(2, 0, 2, HORIZON);
    const int pitch_status = tiny_solve(pitch_solver_);

    Plan result{};
    result.target_yaw = tools::limit_rad((*traj)(0, HALF_HORIZON) + yaw0);
    result.target_pitch = (*traj)(2, HALF_HORIZON);
    result.yaw = tools::limit_rad(
      yaw_solver_->work->x(0, HALF_HORIZON) + yaw0);
    result.yaw_vel = yaw_solver_->work->x(1, HALF_HORIZON);
    result.yaw_acc = yaw_solver_->work->u(0, HALF_HORIZON);
    result.pitch = pitch_solver_->work->x(0, HALF_HORIZON);
    result.pitch_vel = pitch_solver_->work->x(1, HALF_HORIZON);
    result.pitch_acc = pitch_solver_->work->u(0, HALF_HORIZON);
    result.yaw_solver_status = yaw_status;
    result.pitch_solver_status = pitch_status;
    result.yaw_solver_iterations = yaw_solver_->solution->iter;
    result.pitch_solver_iterations = pitch_solver_->solution->iter;
    result.diagnostic_valid =
      std::isfinite(result.target_yaw) && std::isfinite(result.target_pitch) &&
      std::isfinite(result.yaw) && std::isfinite(result.pitch) &&
      std::isfinite(result.yaw_vel) && std::isfinite(result.pitch_vel) &&
      std::isfinite(result.yaw_acc) && std::isfinite(result.pitch_acc);
    result.solver_converged = yaw_status == 0 && pitch_status == 0;
    // 此入口只给回放画图；即使收敛也不得作为控制命令。
    result.control = false;
    return result;
  } catch (const std::exception & e) {
    tools::logger()->warn("Centered Planner diagnostic failed: {}", e.what());
    return {false};
  }
}

std::optional<Trajectory> Planner::get_centered_trajectory(
  const Target & target, double yaw0, double bullet_speed,
  int armor_id, const Aimer & preview_aimer)
{
  using IdSequence = std::array<int, HORIZON + 2>;
  std::optional<IdSequence> selected_ids;
  const int armor_count = static_cast<int>(target.armor_xyza_list().size());

  // 低速选板依赖历史锁。枚举可能的起始锁，只接受在当前时刻与真实
  // Aimer ID 一致、且整段窗口选板序列唯一的情况。
  for (int seed = -1; seed < armor_count; ++seed) {
    int preview_lock_id = seed;
    IdSequence candidate_ids{};
    Target cursor = target;
    cursor.predict(-DT * (HALF_HORIZON + 1));
    bool valid = true;
    for (int i = 0; i < HORIZON + 2; ++i) {
      const auto choice = preview_aimer.preview_aim_point(cursor, preview_lock_id);
      if (!choice.valid || choice.armor_id < 0 ||
          choice.armor_id >= armor_count) {
        valid = false;
        break;
      }
      candidate_ids[i] = choice.armor_id;
      cursor.predict(DT);
    }
    if (!valid || candidate_ids[HALF_HORIZON + 1] != armor_id) continue;
    if (selected_ids && *selected_ids != candidate_ids) return std::nullopt;
    selected_ids = candidate_ids;
  }
  if (!selected_ids) return std::nullopt;

  std::array<Eigen::Vector2d, HORIZON + 2> angles;
  Target cursor = target;
  cursor.predict(-DT * (HALF_HORIZON + 1));
  for (int i = 0; i < HORIZON + 2; ++i) {
    angles[i] = aim(cursor, bullet_speed, (*selected_ids)[i]);
    cursor.predict(DT);
  }

  Trajectory traj;
  for (int i = 0; i < HORIZON; ++i) {
    const auto & previous = angles[i];
    const auto & current = angles[i + 1];
    const auto & next = angles[i + 2];
    traj.col(i) <<
      tools::limit_rad(current(0) - yaw0),
      tools::limit_rad(next(0) - previous(0)) / (2 * DT),
      current(1),
      (next(1) - previous(1)) / (2 * DT);
  }
  return traj;
}

Plan Planner::plan(
  Target target, double bullet_speed, const PlannerState & state,
  std::optional<int> armor_id, const Aimer * preview_aimer,
  SwitchPreview * switch_preview)
{
  if (switch_preview) *switch_preview = {};
  // 真机链路只接受调用方明确给出的有效弹速，避免原入口的 22 m/s 隐式回退进入控制准备。
  if (bullet_speed < 10.0 || bullet_speed > 25.0 ||
      !std::isfinite(bullet_speed) || !std::isfinite(state.yaw) ||
      !std::isfinite(state.yaw_vel) || !std::isfinite(state.pitch) ||
      !std::isfinite(state.pitch_vel)) {
    return {false};
  }

  // TX 的命令参考时刻为规划时刻后 20 ms；只补偿实测滞后超出这段前视的部分。
  constexpr double kTxReferenceHorizonMs = 2.0 * DT * 1000.0;
  const double extra_lead_ms =
    std::max(0.0, gimbal_response_delay_ms_ - kTxReferenceHorizonMs);
  // 当前开火角单独保留；云台响应前推只用于未来发送角。
  Target fire_target = target;
  target.predict(extra_lead_ms / 1000.0);

  const auto armors = target.armor_xyza_list();
  if (armors.empty()) return {false};
  if (armor_id &&
      (*armor_id < 0 || static_cast<std::size_t>(*armor_id) >= armors.size())) {
    return {false};
  }
  double min_dist = 1e10;
  Eigen::Vector3d nearest_xyz = Eigen::Vector3d::Zero();
  for (std::size_t id = 0; id < armors.size(); ++id) {
    if (armor_id && id != static_cast<std::size_t>(*armor_id)) continue;
    const auto & xyza = armors[id];
    const double dist = xyza.head<2>().norm();
    if (dist < min_dist) {
      min_dist = dist;
      nearest_xyz = xyza.head<3>();
    }
  }
  const auto flight = tools::Trajectory(
    bullet_speed, min_dist, nearest_xyz.z(), ballistic_resistance_, ballistic_gravity_);
  if (flight.unsolvable || !std::isfinite(flight.fly_time)) return {false};
  target.predict(flight.fly_time);
  fire_target.predict(flight.fly_time);
  const bool reference_mode = preview_aimer != nullptr && armor_id.has_value();

  try {
    Eigen::Vector2d fire_reference = Eigen::Vector2d::Zero();
    if (armor_id) {
      fire_reference = aim(fire_target, bullet_speed, armor_id);
    }
    const double yaw0 = aim(target, bullet_speed, armor_id)(0);
    int preview_switch_step = -1;
    int preview_switch_id = -1;
    std::array<int, HORIZON> local_preview_armor_ids{};
    const auto traj = get_trajectory(
      target, yaw0, bullet_speed, true, armor_id,
      reference_mode ? preview_aimer : nullptr, &preview_switch_step,
      &preview_switch_id, &local_preview_armor_ids);
    if (!std::isfinite(yaw0) || !traj.allFinite()) return {false};
    if (switch_preview && reference_mode) {
      switch_preview->valid = true;
      switch_preview->switch_step = preview_switch_step;
      switch_preview->switch_id = preview_switch_id;
      switch_preview->armor_id = local_preview_armor_ids;
      switch_preview->trajectory_base_offset_ms =
        extra_lead_ms + flight.fly_time * 1000.0;
      for (int step = 0; step < HORIZON; ++step) {
        switch_preview->yaw_rad[step] = tools::limit_rad(traj(0, step) + yaw0);
        switch_preview->yaw_vel_rad_s[step] = traj(1, step);
      }
    }
    Eigen::Vector2d yaw_x0(tools::limit_rad(state.yaw - yaw0), state.yaw_vel);
    Eigen::Vector2d pitch_x0(state.pitch, state.pitch_vel);
    // 规划初态来自实际云台状态；预览只改变参考轨迹，不能偷偷改写物理初态。
    if (tiny_set_x0(yaw_solver_, yaw_x0) != 0) return {false};
    yaw_solver_->work->Xref = traj.block(0, 0, 2, HORIZON);
    const int yaw_status = tiny_solve(yaw_solver_);
    if (tiny_set_x0(pitch_solver_, pitch_x0) != 0) return {false};
    pitch_solver_->work->Xref = traj.block(2, 0, 2, HORIZON);
    const int pitch_status = tiny_solve(pitch_solver_);

    // 第 2 步对应规划后 20 ms；A 的位置更新不含同一步加速度，取第 1 步无法响应新目标。
    constexpr int next_step = 2;
    constexpr int diagnostic_step = 10;
    Plan plan{};
    plan.gimbal_response_delay_ms = gimbal_response_delay_ms_;
    plan.target_lead_compensation_ms = extra_lead_ms;
    plan.planner_target_armor_id_sequence = local_preview_armor_ids;
    plan.planner_target_armor_id = local_preview_armor_ids[next_step];
    // 固定选板入口按当前发射的弹道目标检查反馈；未来 TX 角仍使用响应补偿。
    // 未指定装甲板的入口保留原判据，避免改变其选板行为。
    const double fire_yaw =
      armor_id ? fire_reference(0) : traj(0, 0) + yaw0;
    const double fire_pitch =
      armor_id ? fire_reference(1) : traj(2, 0);
  plan.feedback_yaw_error_rad =
    tools::limit_rad(fire_yaw - state.yaw);
  plan.feedback_pitch_error_rad = fire_pitch - state.pitch;
  plan.feedback_alignment_valid = true;
    plan.preview_switch_step = preview_switch_step;
    plan.preview_switch_id = preview_switch_id;
    plan.yaw_solver_status = yaw_status;
    plan.pitch_solver_status = pitch_status;
    plan.yaw_solver_iterations = yaw_solver_->solution->iter;
    plan.pitch_solver_iterations = pitch_solver_->solution->iter;
    // TinyMPC 的状态/输入残差分别计算，记录较大者，便于定位未收敛的轴。
    plan.yaw_primal_residual_max = std::max(
        yaw_solver_->work->primal_residual_state,
        yaw_solver_->work->primal_residual_input);
    plan.yaw_dual_residual_max = std::max(
        yaw_solver_->work->dual_residual_state,
        yaw_solver_->work->dual_residual_input);
    plan.pitch_primal_residual_max = std::max(
        pitch_solver_->work->primal_residual_state,
        pitch_solver_->work->primal_residual_input);
    plan.pitch_dual_residual_max = std::max(
        pitch_solver_->work->dual_residual_state,
        pitch_solver_->work->dual_residual_input);
    plan.target_yaw = tools::limit_rad(traj(0, next_step) + yaw0);
    plan.target_pitch = traj(2, next_step);
    plan.command_target_yaw = plan.target_yaw;
    plan.command_target_pitch = plan.target_pitch;
    plan.command_target_pitch_vel = traj(3, next_step);
    plan.command_target_pitch_acc =
      (traj(3, next_step + 1) - traj(3, next_step)) / DT;
    plan.command_target_yaw_vel = traj(1, next_step);
    plan.target_yaw_100ms = tools::limit_rad(traj(0, diagnostic_step) + yaw0);
    plan.target_pitch_100ms = traj(2, diagnostic_step);
    plan.yaw = tools::limit_rad(yaw_solver_->work->x(0, next_step) + yaw0);
    plan.yaw_100ms = tools::limit_rad(yaw_solver_->work->x(0, diagnostic_step) + yaw0);
    plan.yaw_vel = yaw_solver_->work->x(1, next_step);
    plan.yaw_acc = yaw_solver_->work->u(0, next_step);
    plan.pitch = pitch_solver_->work->x(0, next_step);
    plan.pitch_100ms = pitch_solver_->work->x(0, diagnostic_step);
    plan.pitch_vel = pitch_solver_->work->x(1, next_step);
    plan.pitch_acc = pitch_solver_->work->u(0, next_step);
    plan.fire = false;
    plan.diagnostic_valid = std::isfinite(plan.yaw) && std::isfinite(plan.pitch) &&
                            std::isfinite(plan.yaw_vel) && std::isfinite(plan.pitch_vel) &&
                            std::isfinite(plan.yaw_acc) && std::isfinite(plan.pitch_acc);
    plan.solver_converged = yaw_status == 0 && pitch_status == 0;
    // 与原版运行入口一致：有限的未收敛解仍可控云台，开火必须收敛。
    plan.control = plan.diagnostic_valid;
    // 当前参考与反馈都要对准；参考轨迹从当前时刻起算，规划误差也应检查
    // 近未来而非旧居中轨迹的第 52 步。参考与反馈各用对应门限，单位 rad。
    constexpr int fire_check_offset = 2;
    constexpr int fire_check_step = next_step + fire_check_offset;
    plan.fire_reference_error_rad = std::hypot(
      tools::limit_rad(traj(0, fire_check_step) -
                       yaw_solver_->work->x(0, fire_check_step)),
      traj(2, fire_check_step) - pitch_solver_->work->x(0, fire_check_step));
    plan.fire_alignment_error_rad = std::hypot(
      plan.feedback_yaw_error_rad, plan.feedback_pitch_error_rad);
    plan.fire = plan.control && plan.solver_converged &&
                std::isfinite(plan.fire_alignment_error_rad) &&
                std::isfinite(plan.fire_reference_error_rad) &&
                plan.fire_alignment_error_rad < fire_alignment_thresh_rad_ &&
                plan.fire_reference_error_rad < fire_thresh_;
    return plan;
  } catch (const std::exception & e) {
    tools::logger()->warn("Planner current-state solve failed: {}", e.what());
    return {false};
  }
}

void Planner::setup_yaw_solver(const std::string & config_path)
{
  auto yaml = tools::load(config_path);
  planner_yaw_max_acc_ = tools::read<double>(yaml, "max_yaw_acc");
  auto Q_yaw = tools::read<std::vector<double>>(yaml, "Q_yaw");
  auto R_yaw = tools::read<std::vector<double>>(yaml, "R_yaw");

  Eigen::MatrixXd A{{1, DT}, {0, 1}};
  Eigen::MatrixXd B{{0}, {DT}};
  Eigen::VectorXd f{{0, 0}};
  Eigen::Matrix<double, 2, 1> Q(Q_yaw.data());
  Eigen::Matrix<double, 1, 1> R(R_yaw.data());
  tiny_setup(&yaw_solver_, A, B, f, Q.asDiagonal(), R.asDiagonal(), 1.0, 2, 1, HORIZON, 0);

  Eigen::MatrixXd x_min = Eigen::MatrixXd::Constant(2, HORIZON, -1e17);
  Eigen::MatrixXd x_max = Eigen::MatrixXd::Constant(2, HORIZON, 1e17);
  Eigen::MatrixXd u_min = Eigen::MatrixXd::Constant(
    1, HORIZON - 1, -planner_yaw_max_acc_);
  Eigen::MatrixXd u_max = Eigen::MatrixXd::Constant(
    1, HORIZON - 1, planner_yaw_max_acc_);
  tiny_set_bound_constraints(yaw_solver_, x_min, x_max, u_min, u_max);

  // 上限可配：写死 10 时 yaw 长期顶在上限，是否收敛取决于运气。
  yaw_solver_->settings->max_iter = max_iter_;
}

void Planner::setup_pitch_solver(const std::string & config_path)
{
  auto yaml = tools::load(config_path);
  auto max_pitch_acc = tools::read<double>(yaml, "max_pitch_acc");
  auto Q_pitch = tools::read<std::vector<double>>(yaml, "Q_pitch");
  auto R_pitch = tools::read<std::vector<double>>(yaml, "R_pitch");

  Eigen::MatrixXd A{{1, DT}, {0, 1}};
  Eigen::MatrixXd B{{0}, {DT}};
  Eigen::VectorXd f{{0, 0}};
  Eigen::Matrix<double, 2, 1> Q(Q_pitch.data());
  Eigen::Matrix<double, 1, 1> R(R_pitch.data());
  tiny_setup(&pitch_solver_, A, B, f, Q.asDiagonal(), R.asDiagonal(), 1.0, 2, 1, HORIZON, 0);

  Eigen::MatrixXd x_min = Eigen::MatrixXd::Constant(2, HORIZON, -1e17);
  Eigen::MatrixXd x_max = Eigen::MatrixXd::Constant(2, HORIZON, 1e17);
  Eigen::MatrixXd u_min = Eigen::MatrixXd::Constant(1, HORIZON - 1, -max_pitch_acc);
  Eigen::MatrixXd u_max = Eigen::MatrixXd::Constant(1, HORIZON - 1, max_pitch_acc);
  tiny_set_bound_constraints(pitch_solver_, x_min, x_max, u_min, u_max);

  // 上限可配：写死 10 时 yaw 长期顶在上限，是否收敛取决于运气。
  pitch_solver_->settings->max_iter = max_iter_;
}

void Planner::setup_tx_yaw_solver(const std::string & config_path)
{
  auto yaml = tools::load(config_path);
  const auto q_yaw = tools::read<std::vector<double>>(yaml, "Q_yaw");
  const auto r_yaw = tools::read<std::vector<double>>(yaml, "R_yaw");

  Eigen::MatrixXd A{{1.0, DT}, {0.0, 1.0}};
  Eigen::MatrixXd B{{0.0}, {DT}};
  Eigen::VectorXd f{{0.0, 0.0}};
  Eigen::Matrix<double, 2, 1> Q(q_yaw.data());
  Eigen::Matrix<double, 1, 1> R(r_yaw.data());
  tiny_setup(
    &tx_yaw_solver_, A, B, f, Q.asDiagonal(), R.asDiagonal(),
    tx_mpc_rho_, 2, 1, TX_MPC_HORIZON, 0);

  // TX MPC 不设状态角速度边界，只限制控制输入对应的角加速度。
  Eigen::MatrixXd x_min = Eigen::MatrixXd::Constant(2, TX_MPC_HORIZON, -1e17);
  Eigen::MatrixXd x_max = Eigen::MatrixXd::Constant(2, TX_MPC_HORIZON, 1e17);
  Eigen::MatrixXd u_min = Eigen::MatrixXd::Constant(
    1, TX_MPC_HORIZON - 1, -switch_max_yaw_acc_);
  Eigen::MatrixXd u_max = Eigen::MatrixXd::Constant(
    1, TX_MPC_HORIZON - 1, switch_max_yaw_acc_);
  tiny_set_bound_constraints(tx_yaw_solver_, x_min, x_max, u_min, u_max);
  tx_yaw_solver_->settings->max_iter = max_iter_;
}

Eigen::Matrix<double, 2, 1> Planner::aim(
  const Target & target, double bullet_speed, std::optional<int> armor_id,
  int * selected_armor_id)
{
  Eigen::Vector3d xyz;
  double yaw;
  auto min_dist = 1e10;

  const auto armors = target.armor_xyza_list();
  bool selected = false;
  int picked_armor_id = -1;
  for (std::size_t id = 0; id < armors.size(); ++id) {
    if (armor_id && id != static_cast<std::size_t>(*armor_id)) continue;
    const auto & xyza = armors[id];
    auto dist = xyza.head<2>().norm();
    if (dist < min_dist) {
      min_dist = dist;
      xyz = xyza.head<3>();
      yaw = xyza[3];
      selected = true;
      picked_armor_id = static_cast<int>(id);
    }
  }
  if (!selected) throw std::out_of_range("Planner armor ID not present");
  if (selected_armor_id) *selected_armor_id = picked_armor_id;
  debug_xyza = Eigen::Vector4d(xyz.x(), xyz.y(), xyz.z(), yaw);

  auto azim = std::atan2(xyz.y(), xyz.x());
  auto bullet_traj = tools::Trajectory(
    bullet_speed, min_dist, xyz.z(), ballistic_resistance_, ballistic_gravity_);
  if (bullet_traj.unsolvable) throw std::runtime_error("Unsolvable bullet trajectory!");

  return {tools::limit_rad(azim + yaw_offset_), -bullet_traj.pitch - pitch_offset_};
}//得到目标的yaw和pitch角度，yaw为世界坐标系下的偏航角，pitch为世界坐标系下的俯仰角

Trajectory Planner::get_trajectory(
  Target & target, double yaw0, double bullet_speed, bool start_at_now,
  std::optional<int> armor_id, const Aimer * preview_aimer,
  int * preview_switch_step, int * preview_switch_id,
  std::array<int, HORIZON> * preview_armor_ids)
{
  Trajectory traj;
  int preview_lock_id = armor_id.value_or(-1);
  std::optional<int> selected_id = armor_id;

  target.predict(-DT * (start_at_now ? 1 : HALF_HORIZON + 1));
  // 旧入口第 50 列对应当前时刻；实测初态入口第 0 列对应当前时刻。
  target.predict(DT);
  int yaw_pitch_armor_id = -1;
  auto yaw_pitch = aim(target, bullet_speed, selected_id, &yaw_pitch_armor_id);
  double previous_yaw_reference = 0.0;
  bool have_previous_yaw_reference = false;

  for (int i = 0; i < HORIZON; i++) {
    target.predict(DT);
    auto next_id = selected_id;
    if (preview_aimer && armor_id) {
      const auto choice = preview_aimer->preview_aim_point(target, preview_lock_id);
      if (choice.valid && choice.armor_id >= 0) next_id = choice.armor_id;
      if (preview_switch_step && *preview_switch_step < 0 && next_id != armor_id) {
        *preview_switch_step = i + 1;
        if (preview_switch_id && next_id) *preview_switch_id = *next_id;
      }
    }
    int next_armor_id = -1;
    const auto yaw_pitch_next = aim(target, bullet_speed, next_id, &next_armor_id);
    // 当前列的速度属于当前物理板；跨板角度阶跃只能作为选板事件，不能当成目标角速度。
    auto same_armor_last = target;
    same_armor_last.predict(-2 * DT);
    const auto yaw_pitch_last_same =
      aim(same_armor_last, bullet_speed, yaw_pitch_armor_id);
    const auto yaw_pitch_next_same =
      aim(target, bullet_speed, yaw_pitch_armor_id);
    const double yaw_velocity = tools::limit_rad(
      yaw_pitch_next_same(0) - yaw_pitch_last_same(0)) / (2 * DT);
    const double pitch_velocity =
      (yaw_pitch_next_same(1) - yaw_pitch_last_same(1)) / (2 * DT);
    double yaw_reference = tools::limit_rad(yaw_pitch(0) - yaw0);
    if (have_previous_yaw_reference) {
      yaw_reference = previous_yaw_reference +
        tools::limit_rad(yaw_reference - previous_yaw_reference);
    }
    traj.col(i) << yaw_reference, yaw_velocity, yaw_pitch(1), pitch_velocity;
    previous_yaw_reference = yaw_reference;
    have_previous_yaw_reference = true;
    // 本列仍属于 selected_id；next_id 从下一列才生效。
    if (preview_armor_ids) (*preview_armor_ids)[i] = yaw_pitch_armor_id;

    yaw_pitch = yaw_pitch_next;
    yaw_pitch_armor_id = next_armor_id;
    selected_id = next_id;
  }

  return traj;
}

}  // namespace auto_aim
