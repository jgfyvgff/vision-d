#include "planner.hpp"

#include <algorithm>
#include <array>
#include <cmath>
#include <chrono>
#include <limits>
#include <stdexcept>
#include <utility>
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
constexpr int kMainYawSkippedStatus = -2;

std::vector<double> matrix_row_major(const tinyMatrix &matrix)
{
  std::vector<double> values;
  values.reserve(static_cast<std::size_t>(matrix.size()));
  for (Eigen::Index row = 0; row < matrix.rows(); ++row) {
    for (Eigen::Index col = 0; col < matrix.cols(); ++col) {
      values.push_back(matrix(row, col));
    }
  }
  return values;
}

std::vector<double> vector_values(const tinyVector &vector);

void clear_admm_warm_state(TinyWorkspace &work, TinySolution &solution)
{
  work.x.setZero(); work.u.setZero(); work.q.setZero(); work.r.setZero();
  work.p.setZero(); work.d.setZero();
  work.v.setZero(); work.vnew.setZero(); work.z.setZero(); work.znew.setZero();
  work.g.setZero(); work.y.setZero();
  work.vc.setZero(); work.vcnew.setZero(); work.zc.setZero(); work.zcnew.setZero();
  work.gc.setZero(); work.yc.setZero();
  work.vl.setZero(); work.vlnew.setZero(); work.zl.setZero(); work.zlnew.setZero();
  work.gl.setZero(); work.yl.setZero(); work.Qu.setZero();
  work.primal_residual_state = 0.0;
  work.primal_residual_input = 0.0;
  work.dual_residual_state = 0.0;
  work.dual_residual_input = 0.0;
  work.status = 11;
  work.iter = 0;
  solution.x.setZero();
  solution.u.setZero();
  solution.iter = 0;
  solution.solved = 0;
}

struct TxAdmmTraceContext
{
  TxAdmmTrialRecord *trial = nullptr;
  int solve_call = 0;
};

void collect_tx_admm_iteration(
    int iteration, tinytype primal_state, tinytype primal_input,
    tinytype dual_state, tinytype dual_input, void *context)
{
  auto *trace = static_cast<TxAdmmTraceContext *>(context);
    trace->trial->iteration_trace.push_back({
    trace->solve_call, iteration, primal_state, primal_input, dual_state, dual_input});
}

struct TxCacheAbTraceContext
{
  TxCacheAbBranchRecord *branch = nullptr;
  int solve_call = 0;
};

void collect_tx_cache_ab_iteration(
    int iteration, tinytype primal_state, tinytype primal_input,
    tinytype dual_state, tinytype dual_input, void *context)
{
  auto *trace = static_cast<TxCacheAbTraceContext *>(context);
  if (!trace || !trace->branch) return;
  trace->branch->iteration_trace.push_back({
    trace->solve_call, iteration, primal_state, primal_input, dual_state, dual_input});
}

template<typename Derived>
void append_matrix_values(
    const Eigen::MatrixBase<Derived> &matrix, std::vector<double> &values)
{
  for (Eigen::Index row = 0; row < matrix.rows(); ++row) {
    for (Eigen::Index col = 0; col < matrix.cols(); ++col) {
      values.push_back(matrix(row, col));
    }
  }
}

void append_warm_state_field(
    const std::string &name, const tinyMatrix &matrix, TxCacheAbRecord &record)
{
  record.warm_state_field_names.push_back(name);
  record.warm_state_field_sizes.push_back(static_cast<int>(matrix.size()));
  append_matrix_values(matrix, record.warm_state_values);
}

void append_warm_state_field(
    const std::string &name, const tinyVector &vector, TxCacheAbRecord &record)
{
  record.warm_state_field_names.push_back(name);
  record.warm_state_field_sizes.push_back(static_cast<int>(vector.size()));
  append_matrix_values(vector, record.warm_state_values);
}

void capture_tx_admm_warm_state(
    const TinyWorkspace &work, const TinySolution &solution,
    TxCacheAbRecord &record)
{
  // 只展平 ADMM 求解变量和上次 solution；问题定义、设置及 Riccati cache 分别记录。
  append_warm_state_field("work.x", work.x, record);
  append_warm_state_field("work.u", work.u, record);
  append_warm_state_field("work.q", work.q, record);
  append_warm_state_field("work.r", work.r, record);
  append_warm_state_field("work.p", work.p, record);
  append_warm_state_field("work.d", work.d, record);
  append_warm_state_field("work.v", work.v, record);
  append_warm_state_field("work.vnew", work.vnew, record);
  append_warm_state_field("work.z", work.z, record);
  append_warm_state_field("work.znew", work.znew, record);
  append_warm_state_field("work.g", work.g, record);
  append_warm_state_field("work.y", work.y, record);
  append_warm_state_field("work.vc", work.vc, record);
  append_warm_state_field("work.vcnew", work.vcnew, record);
  append_warm_state_field("work.zc", work.zc, record);
  append_warm_state_field("work.zcnew", work.zcnew, record);
  append_warm_state_field("work.gc", work.gc, record);
  append_warm_state_field("work.yc", work.yc, record);
  append_warm_state_field("work.vl", work.vl, record);
  append_warm_state_field("work.vlnew", work.vlnew, record);
  append_warm_state_field("work.zl", work.zl, record);
  append_warm_state_field("work.zlnew", work.zlnew, record);
  append_warm_state_field("work.gl", work.gl, record);
  append_warm_state_field("work.yl", work.yl, record);
  append_warm_state_field("work.Qu", work.Qu, record);
  append_warm_state_field("solution.x", solution.x, record);
  append_warm_state_field("solution.u", solution.u, record);
}

TxCacheAbBranchRecord run_tx_cache_ab_branch(
    TinySolver *solver, const TinyWorkspace &initial_work,
    const TinySolution &initial_solution, const TinySettings &initial_settings,
    const TinyCache &branch_cache, double applied_acceleration_limit_rad_s2)
{
  TxCacheAbBranchRecord branch;
  *solver->work = initial_work;
  *solver->solution = initial_solution;
  *solver->settings = initial_settings;
  *solver->cache = branch_cache;

  // 首步缓存依赖固定 Riccati P；两组用各自 cache 重建首步派生矩阵。
  if (solver->work->first_step_model_enabled) {
    tiny_set_first_step_model(
      solver, solver->work->first_step_Adyn, solver->work->first_step_Bdyn);
  }
  branch.cache_Kinf_row_major = matrix_row_major(solver->cache->Kinf);
  branch.cache_Pinf_row_major = matrix_row_major(solver->cache->Pinf);
  branch.cache_Quu_inv_row_major = matrix_row_major(solver->cache->Quu_inv);
  branch.cache_AmBKt_row_major = matrix_row_major(solver->cache->AmBKt);
  branch.cache_APf = vector_values(solver->cache->APf);
  branch.cache_BPf = vector_values(solver->cache->BPf);
  branch.cache_C1_row_major = matrix_row_major(solver->cache->C1);
  branch.cache_C2_row_major = matrix_row_major(solver->cache->C2);
  branch.cache_dKinf_drho_row_major = matrix_row_major(solver->cache->dKinf_drho);
  branch.cache_dPinf_drho_row_major = matrix_row_major(solver->cache->dPinf_drho);
  branch.cache_dC1_drho_row_major = matrix_row_major(solver->cache->dC1_drho);
  branch.cache_dC2_drho_row_major = matrix_row_major(solver->cache->dC2_drho);
  branch.cache_rho = solver->cache->rho;
  branch.first_step_Kinf_row_major = matrix_row_major(solver->work->first_step_Kinf);
  branch.first_step_Quu_inv_row_major =
    matrix_row_major(solver->work->first_step_Quu_inv);
  branch.first_step_AmBKt_row_major =
    matrix_row_major(solver->work->first_step_AmBKt);
  branch.first_step_APf = vector_values(solver->work->first_step_APf);
  branch.first_step_BPf = vector_values(solver->work->first_step_BPf);

  const auto previous_callback = solver->iteration_callback;
  void *const previous_context = solver->iteration_context;
  TxCacheAbTraceContext trace{&branch, 1};
  tiny_set_iteration_callback(solver, collect_tx_cache_ab_iteration, &trace);
  const auto start = std::chrono::steady_clock::now();
  int status = tiny_solve(solver);
  ++branch.solve_calls;
  if (status == 0) {
    trace.solve_call = 2;
    status = tiny_solve(solver);
    ++branch.solve_calls;
  }
  branch.elapsed_us = std::chrono::duration<double, std::micro>(
    std::chrono::steady_clock::now() - start).count();
  tiny_set_iteration_callback(solver, previous_callback, previous_context);

  branch.solver_status = status;
  branch.iterations = solver->solution->iter;
  branch.solved = solver->solution->solved;
  branch.primal_residual_state = solver->work->primal_residual_state;
  branch.primal_residual_input = solver->work->primal_residual_input;
  branch.dual_residual_state = solver->work->dual_residual_state;
  branch.dual_residual_input = solver->work->dual_residual_input;
  if (solver->work->u.cols() > 0 && solver->work->znew.cols() > 0) {
    branch.first_u_raw_rad_s2 = solver->work->u(0, 0);
    branch.first_znew_rad_s2 = solver->work->znew(0, 0);
    branch.applied_acceleration_rad_s2 = std::clamp(
      branch.first_u_raw_rad_s2,
      -applied_acceleration_limit_rad_s2, applied_acceleration_limit_rad_s2);
    branch.first_raw_minus_applied_rad_s2 =
      branch.first_u_raw_rad_s2 - branch.applied_acceleration_rad_s2;
  }
  if (solver->work->u.allFinite() && solver->work->znew.allFinite()) {
    branch.acceleration_sequence_rad_s2 = matrix_row_major(solver->work->u);
    branch.projected_acceleration_sequence_rad_s2 =
      matrix_row_major(solver->work->znew);
    branch.max_abs_u_minus_znew_rad_s2 =
      (solver->work->u - solver->work->znew).cwiseAbs().maxCoeff();
  }
  if (solver->work->x.allFinite()) {
    for (Eigen::Index step = 0; step < solver->work->x.cols(); ++step) {
      branch.predicted_yaw_sequence_rad.push_back(solver->work->x(0, step));
      branch.predicted_velocity_sequence_rad_s.push_back(solver->work->x(1, step));
    }
  }
  if (solver->solution->x.allFinite()) {
    for (Eigen::Index step = 0; step < solver->solution->x.cols(); ++step) {
      branch.solution_yaw_sequence_rad.push_back(solver->solution->x(0, step));
      branch.solution_velocity_sequence_rad_s.push_back(solver->solution->x(1, step));
    }
  }
  if (solver->solution->u.allFinite()) {
    branch.solution_acceleration_sequence_rad_s2 =
      matrix_row_major(solver->solution->u);
  }
  return branch;
}

struct MainMpcAdmmTraceContext
{
    TinySolver *solver = nullptr;
    std::vector<MainMpcAdmmIterationRecord> *records = nullptr;
    bool record_every_iteration = false;
};

void collect_main_mpc_admm_iteration(
    int iteration, tinytype primal_state, tinytype primal_input,
    tinytype dual_state, tinytype dual_input, void *context)
{
    auto *trace = static_cast<MainMpcAdmmTraceContext *>(context);
    if (!trace || !trace->solver || !trace->records) return;
    constexpr std::array<int, 9> kRecordedIterations{
        1, 5, 10, 20, 40, 60, 80, 100, 120};
    if (!trace->record_every_iteration &&
        std::find(kRecordedIterations.begin(), kRecordedIterations.end(), iteration) ==
          kRecordedIterations.end()) return;
    trace->records->push_back({
        iteration,
        primal_state,
        primal_input,
        dual_state,
        dual_input,
        trace->solver->settings->abs_pri_tol,
        trace->solver->settings->abs_dua_tol,
        trace->solver->cache->rho});
}

struct MainYawTinySnapshot
{
    TinyWorkspace work;
    TinySolution solution;
    TinyCache cache;
    TinySettings settings;
    TinyIterationCallback iteration_callback = nullptr;
    void *iteration_context = nullptr;
};

MainYawTinySnapshot snapshot_main_yaw_solver(const TinySolver *solver)
{
    return {
        *solver->work, *solver->solution, *solver->cache, *solver->settings,
        solver->iteration_callback, solver->iteration_context};
}

void restore_main_yaw_solver(TinySolver *solver, const MainYawTinySnapshot &snapshot)
{
    *solver->work = snapshot.work;
    *solver->solution = snapshot.solution;
    *solver->cache = snapshot.cache;
    *solver->settings = snapshot.settings;
    tiny_set_iteration_callback(
        solver, snapshot.iteration_callback, snapshot.iteration_context);
}

void scale_main_yaw_dual_variables(TinyWorkspace &work, double scale)
{
    // TinyMPC stores scaled dual variables and updates them as dual += primal residual.
    work.g *= scale;
    work.y *= scale;
    work.gc *= scale;
    work.yc *= scale;
    work.gl *= scale;
    work.yl *= scale;
}

int rebuild_main_yaw_cache_for_rho(
    TinySolver *solver, const tinyVector &raw_Q, const tinyVector &raw_R,
    double rho)
{
    if (!solver || !solver->work || !solver->cache ||
        raw_Q.size() != solver->work->nx || raw_R.size() != solver->work->nu ||
        !std::isfinite(rho) || rho <= 0.0) {
        return 1;
    }

    auto &work = *solver->work;
    // Workspace and Riccati cache must both use raw cost + exactly one rho term.
    work.Q = (raw_Q.array() + rho).matrix();
    work.R = (raw_R.array() + rho).matrix();
    const tinyMatrix raw_Q_matrix = raw_Q.asDiagonal();
    const tinyMatrix raw_R_matrix = raw_R.asDiagonal();
    return tiny_precompute_and_set_cache(
        solver->cache, work.Adyn, work.Bdyn, work.fdyn,
        raw_Q_matrix, raw_R_matrix, work.nx, work.nu, rho, 0);
}

MainYawMpcInputConstraintTrace capture_main_yaw_input_constraints(
    const TinySolver *solver)
{
    const auto &work = *solver->work;
    MainYawMpcInputConstraintTrace trace;
    const auto count = static_cast<std::size_t>(work.u.cols());
    trace.optimized_input_rad_s2.reserve(count);
    trace.projected_input_rad_s2.reserve(count);
    trace.input_projection_residual_rad_s2.reserve(count);
    trace.lower_bound_rad_s2.reserve(count);
    trace.upper_bound_rad_s2.reserve(count);
    for (Eigen::Index step = 0; step < work.u.cols(); ++step) {
        const double optimized = work.u(0, step);
        const double projected = work.znew(0, step);
        trace.optimized_input_rad_s2.push_back(optimized);
        trace.projected_input_rad_s2.push_back(projected);
        trace.input_projection_residual_rad_s2.push_back(
          std::abs(optimized - projected));
        trace.lower_bound_rad_s2.push_back(work.u_min(0, step));
        trace.upper_bound_rad_s2.push_back(work.u_max(0, step));
    }
    return trace;
}

std::vector<double> vector_values(const tinyVector &vector)
{
  std::vector<double> values;
  values.reserve(static_cast<std::size_t>(vector.size()));
  for (Eigen::Index index = 0; index < vector.size(); ++index) {
    values.push_back(vector(index));
  }
  return values;
}

MainYawMpcProblemSnapshot main_yaw_problem_snapshot(
    const TinySolver *solver, int baseline_max_iterations)
{
    const auto &work = *solver->work;
    const auto &settings = *solver->settings;
    MainYawMpcProblemSnapshot result;
    result.x0 = {work.x(0, 0), work.x(1, 0)};
    result.x_ref = matrix_row_major(work.Xref);
    result.u_ref = matrix_row_major(work.Uref);
    result.A = matrix_row_major(work.Adyn);
    result.B = matrix_row_major(work.Bdyn);
    result.Q = vector_values(work.Q);
    result.R = vector_values(work.R);
    result.x_min = matrix_row_major(work.x_min);
    result.x_max = matrix_row_major(work.x_max);
    result.u_min = matrix_row_major(work.u_min);
    result.u_max = matrix_row_major(work.u_max);
    result.rho = solver->cache->rho;
    result.abs_pri_tol = settings.abs_pri_tol;
    result.abs_dua_tol = settings.abs_dua_tol;
    result.baseline_max_iterations = baseline_max_iterations;
    result.check_termination = settings.check_termination;
    result.en_state_bound = settings.en_state_bound;
    result.en_input_bound = settings.en_input_bound;
    result.en_state_soc = settings.en_state_soc;
    result.en_input_soc = settings.en_input_soc;
    result.en_state_linear = settings.en_state_linear;
    result.en_input_linear = settings.en_input_linear;
    return result;
}

MainYawMpcTrialRecord run_main_yaw_trial(
    TinySolver *solver, int max_iterations, double yaw0,
    TinyIterationCallback previous_callback, void *previous_context)
{
    MainYawMpcTrialRecord result;
    result.max_iterations = max_iterations;
    result.iteration_trace.reserve(static_cast<std::size_t>(max_iterations));
    MainMpcAdmmTraceContext trace_context{
        solver, &result.iteration_trace, true};
    solver->settings->max_iter = max_iterations;
    tiny_set_iteration_callback(
        solver, collect_main_mpc_admm_iteration, &trace_context);
    const auto start = std::chrono::steady_clock::now();
    result.solver_status = tiny_solve(solver);
    result.elapsed_us = std::chrono::duration<double, std::micro>(
        std::chrono::steady_clock::now() - start).count();
    tiny_set_iteration_callback(solver, previous_callback, previous_context);
    result.iterations = solver->solution->iter;
    result.primal_residual_state = solver->work->primal_residual_state;
    result.primal_residual_input = solver->work->primal_residual_input;
    result.dual_residual_state = solver->work->dual_residual_state;
    result.dual_residual_input = solver->work->dual_residual_input;
    result.primal_residual_max = std::max(
        result.primal_residual_state, result.primal_residual_input);
    result.dual_residual_max = std::max(
        result.dual_residual_state, result.dual_residual_input);
    result.yaw_at_next_step_rad = solver->work->x(0, 2) + yaw0;
    result.acceleration_sequence_rad_s2.reserve(
        static_cast<std::size_t>(solver->work->u.cols()));
    for (int step = 0; step < solver->work->u.cols(); ++step) {
        result.acceleration_sequence_rad_s2.push_back(solver->work->u(0, step));
    }
    result.input_constraints = capture_main_yaw_input_constraints(solver);
    if (!result.input_constraints.input_projection_residual_rad_s2.empty()) {
        result.max_abs_u_minus_znew = *std::max_element(
            result.input_constraints.input_projection_residual_rad_s2.begin(),
            result.input_constraints.input_projection_residual_rad_s2.end());
    }
    if (!result.acceleration_sequence_rad_s2.empty()) {
        result.first_acceleration_rad_s2 =
          result.acceleration_sequence_rad_s2.front();
    }
    result.predicted_yaw_sequence_rad.reserve(
        static_cast<std::size_t>(solver->work->x.cols()));
    result.predicted_velocity_sequence_rad_s.reserve(
        static_cast<std::size_t>(solver->work->x.cols()));
    for (int step = 0; step < solver->work->x.cols(); ++step) {
        result.predicted_yaw_sequence_rad.push_back(
          solver->work->x(0, step) + yaw0);
        result.predicted_velocity_sequence_rad_s.push_back(
          solver->work->x(1, step));
    }
    return result;
}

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

// 整段连续 MPC 采样：同板区间线性插值；跨板边界严禁把两块不同装甲板线性混合，
// 而是沿各自所在装甲板的真实角速度单侧外推，消除换板瞬间的虚假中点与突刺。
void preview_sample_no_cross_smear(
  const SwitchPreview & preview, double index,
  double & out_yaw_wrapped, double & out_vel, int & out_armor_id)
{
  const double last_index = static_cast<double>(HORIZON - 1);
  if (index <= 0.0) {
    out_armor_id = preview.armor_id[0];
    out_vel = preview.yaw_vel_rad_s[0];
    out_yaw_wrapped = tools::limit_rad(preview.yaw_rad[0] + index * DT * out_vel);
    return;
  }
  if (index >= last_index) {
    const std::size_t last = static_cast<std::size_t>(HORIZON - 1);
    out_armor_id = preview.armor_id[last];
    out_vel = preview.yaw_vel_rad_s[last];
    out_yaw_wrapped = tools::limit_rad(
      preview.yaw_rad[last] + (index - last_index) * DT * out_vel);
    return;
  }
  const int whole = static_cast<int>(std::floor(index));
  const double fraction = index - whole;
  const std::size_t lo = static_cast<std::size_t>(whole);
  const std::size_t hi = static_cast<std::size_t>(whole + 1);
  if (preview.armor_id[lo] == preview.armor_id[hi]) {
    out_armor_id = preview.armor_id[lo];
    out_yaw_wrapped = tools::limit_rad(
      preview.yaw_rad[lo] +
      fraction * tools::limit_rad(preview.yaw_rad[hi] - preview.yaw_rad[lo]));
    out_vel = preview.yaw_vel_rad_s[lo] +
      fraction * (preview.yaw_vel_rad_s[hi] - preview.yaw_vel_rad_s[lo]);
  } else if (fraction < 0.5) {
    out_armor_id = preview.armor_id[lo];
    out_vel = preview.yaw_vel_rad_s[lo];
    out_yaw_wrapped = tools::limit_rad(
      preview.yaw_rad[lo] + fraction * DT * out_vel);
  } else {
    out_armor_id = preview.armor_id[hi];
    out_vel = preview.yaw_vel_rad_s[hi];
    out_yaw_wrapped = tools::limit_rad(
      preview.yaw_rad[hi] + (fraction - 1.0) * DT * out_vel);
  }
}
}  // namespace

Planner::Planner(
  const std::string & config_path, TxReplayOptions replay_options,
  PlannerMode mode)
: planner_mode_(mode)
{
  if (planner_mode_ != PlannerMode::three_solver &&
      planner_mode_ != PlannerMode::tx_pitch_only) {
    throw std::invalid_argument("unknown Planner mode");
  }
  auto yaml = tools::load(config_path);
  if (replay_options.preview_window_steps == 0) {
    replay_options.preview_window_steps =
      yaml["planner_switch_preview_window_steps"].IsDefined()
        ? yaml["planner_switch_preview_window_steps"].as<int>() : 10;
  }
  if (replay_options.preview_window_steps < 1 ||
      replay_options.preview_window_steps >= HORIZON ||
      !std::isfinite(replay_options.blend_duration_ms) ||
      replay_options.blend_duration_ms < 0.0 ||
      replay_options.blend_duration_ms > 200.0 ||
      (replay_options.yaw_velocity_weight != -1.0 &&
       (!std::isfinite(replay_options.yaw_velocity_weight) ||
        replay_options.yaw_velocity_weight < 0.0 ||
        replay_options.yaw_velocity_weight > 1e7)) ||
      !std::isfinite(
          replay_options.ballistic_settling_velocity_threshold_rad_s_for_replay) ||
      replay_options.ballistic_settling_velocity_threshold_rad_s_for_replay < 0.0 ||
      (!replay_options.ballistic_settling_exit_for_replay &&
       replay_options.ballistic_settling_velocity_threshold_rad_s_for_replay > 0.0)) {
    throw std::invalid_argument("invalid TX replay options");
  }
  tx_replay_options_ = replay_options;
  yaw_offset_ = tools::read<double>(yaml, "yaw_offset") / 57.3;
  pitch_offset_ = tools::read<double>(yaml, "pitch_offset") / 57.3;
  barrel_z_offset_m_ = yaml["barrel_z_offset_m"].IsDefined()
                         ? yaml["barrel_z_offset_m"].as<double>()
                         : 0.0;
  if (!std::isfinite(barrel_z_offset_m_) || std::abs(barrel_z_offset_m_) > 0.5) {
    throw std::invalid_argument("barrel_z_offset_m must be within [-0.5, 0.5] m");
  }
  fire_thresh_ = tools::read<double>(yaml, "fire_thresh");
  fire_feedback_alignment_enabled_ =
    yaml["planner_fire_feedback_alignment_enabled"].IsDefined()
      ? yaml["planner_fire_feedback_alignment_enabled"].as<bool>() : true;
  auto read_optional_tolerance_rad = [&](const char * key) {
    const double deg = yaml[key].IsDefined() ? yaml[key].as<double>() : 0.0;
    if (!std::isfinite(deg) || deg < 0.0 || deg > 10.0) {
      throw std::invalid_argument(std::string(key) + " must be in [0, 10]");
    }
    return deg * 3.14159265358979323846 / 180.0;
  };
  fire_feedback_yaw_tolerance_rad_ =
    read_optional_tolerance_rad("planner_fire_feedback_yaw_tolerance_deg");
  fire_feedback_pitch_tolerance_rad_ =
    read_optional_tolerance_rad("planner_fire_feedback_pitch_tolerance_deg");
  fire_feedback_armor_width_ratio_ =
    yaml["planner_fire_feedback_armor_width_ratio"].IsDefined()
      ? yaml["planner_fire_feedback_armor_width_ratio"].as<double>() : 0.0;
  if (!std::isfinite(fire_feedback_armor_width_ratio_) ||
      fire_feedback_armor_width_ratio_ < 0.0 ||
      fire_feedback_armor_width_ratio_ > 1.5) {
    throw std::invalid_argument(
      "planner_fire_feedback_armor_width_ratio must be in [0, 1.5]");
  }
  fire_feedback_lead_ms_ =
    yaml["planner_fire_feedback_lead_ms"].IsDefined()
      ? yaml["planner_fire_feedback_lead_ms"].as<double>() : 0.0;
  if (!std::isfinite(fire_feedback_lead_ms_) ||
      fire_feedback_lead_ms_ < 0.0 ||
      fire_feedback_lead_ms_ > 80.0) {
    throw std::invalid_argument(
      "planner_fire_feedback_lead_ms must be finite and in [0, 80]");
  }
  fire_stop_lead_ms_ = yaml["planner_fire_stop_lead_ms"].IsDefined()
    ? yaml["planner_fire_stop_lead_ms"].as<double>() : 0.0;
  if (!std::isfinite(fire_stop_lead_ms_) ||
      fire_stop_lead_ms_ < 0.0 || fire_stop_lead_ms_ > 500.0) {
    throw std::invalid_argument("planner_fire_stop_lead_ms must be in [0, 500]");
  }
  fire_allow_preview_switch_ = yaml["planner_fire_allow_preview_switch"].IsDefined()
    ? yaml["planner_fire_allow_preview_switch"].as<bool>() : false;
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
  const double tx_follow_rate_deg_s =
    yaml["planner_tx_follow_rate_deg_s"].IsDefined()
      ? yaml["planner_tx_follow_rate_deg_s"].as<double>() : 0.0;
  if (!std::isfinite(fire_thresh_) || fire_thresh_ <= 0.0 || fire_thresh_ > 0.01 ||
      !std::isfinite(tx_follow_rate_deg_s) || tx_follow_rate_deg_s < 0.0 ||
      tx_follow_rate_deg_s > 100.0) {
    throw std::invalid_argument("invalid Planner fire/TX limits");
  }
  tx_follow_rate_rad_s_ = tx_follow_rate_deg_s * 3.14159265358979323846 / 180.0;
  switch_preview_tx_enabled_ = yaml["planner_switch_preview_tx_enabled"].IsDefined()
    ? yaml["planner_switch_preview_tx_enabled"].as<bool>() : false;
  tx_continuous_mpc_enabled_ = yaml["planner_tx_continuous_mpc"].IsDefined()
    ? yaml["planner_tx_continuous_mpc"].as<bool>() : false;
  if (tx_continuous_mpc_enabled_ && !switch_preview_tx_enabled_) {
    throw std::invalid_argument(
      "planner_tx_continuous_mpc requires planner_switch_preview_tx_enabled: true");
  }
  tx_pitch_switch_preview_ms_ = yaml["planner_tx_pitch_switch_preview_ms"].IsDefined()
    ? yaml["planner_tx_pitch_switch_preview_ms"].as<double>() : 0.0;
  if (!std::isfinite(tx_pitch_switch_preview_ms_) ||
      tx_pitch_switch_preview_ms_ < 0.0 ||
      tx_pitch_switch_preview_ms_ > 200.0) {
    throw std::invalid_argument(
      "planner_tx_pitch_switch_preview_ms must be finite and in [0, 200]");
  }
  tx_yaw_to_pitch_ff_gain_ = yaml["planner_tx_yaw_to_pitch_ff_gain"].IsDefined()
    ? yaml["planner_tx_yaw_to_pitch_ff_gain"].as<double>() : 0.0;
  tx_yaw_to_pitch_ff_delay_ms_ = yaml["planner_tx_yaw_to_pitch_ff_delay_ms"].IsDefined()
    ? yaml["planner_tx_yaw_to_pitch_ff_delay_ms"].as<double>() : 15.0;
  const double tx_yaw_to_pitch_ff_max_deg =
    yaml["planner_tx_yaw_to_pitch_ff_max_deg"].IsDefined()
      ? yaml["planner_tx_yaw_to_pitch_ff_max_deg"].as<double>() : 0.6;
  if (!std::isfinite(tx_yaw_to_pitch_ff_gain_) ||
      std::abs(tx_yaw_to_pitch_ff_gain_) > 0.5 ||
      !std::isfinite(tx_yaw_to_pitch_ff_delay_ms_) ||
      tx_yaw_to_pitch_ff_delay_ms_ < 0.0 ||
      tx_yaw_to_pitch_ff_delay_ms_ > 100.0 ||
      !std::isfinite(tx_yaw_to_pitch_ff_max_deg) ||
      tx_yaw_to_pitch_ff_max_deg < 0.0 ||
      tx_yaw_to_pitch_ff_max_deg > 3.0) {
    throw std::invalid_argument("invalid planner_tx_yaw_to_pitch_ff configuration");
  }
  tx_yaw_to_pitch_ff_max_rad_ =
    tx_yaw_to_pitch_ff_max_deg * 3.14159265358979323846 / 180.0;
  if (tx_continuous_mpc_enabled_) {
    // 整段连续 MPC 启用精确二阶 B 矩阵、首步真实 dt 与跨板 u_ref 归零，消除换板突刺。
    tx_replay_options_.corrected_tx_position_model = true;
    tx_replay_options_.actual_dt_first_step_model = true;
    tx_replay_options_.suppress_cross_id_u_ref = true;
  }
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

  if (planner_mode_ == PlannerMode::tx_pitch_only && !switch_preview_tx_enabled_) {
    throw std::invalid_argument(
      "tx_pitch_only requires planner_switch_preview_tx_enabled: true");
  }
  if (planner_mode_ == PlannerMode::three_solver) setup_yaw_solver(config_path);
  setup_pitch_solver(config_path);
  if (switch_preview_tx_enabled_) setup_tx_yaw_solver(config_path);
  if (planner_mode_ == PlannerMode::tx_pitch_only && tx_yaw_solver_ == nullptr) {
    throw std::logic_error("tx_pitch_only requires an allocated TX Yaw solver");
  }
}

void Planner::set_gimbal_response_delay_ms(double delay_ms)
{
  if (!std::isfinite(delay_ms) || delay_ms < 0.0 || delay_ms > 100.0) {
    throw std::invalid_argument(
      "planner_gimbal_response_delay_ms must be finite and in [0, 100]");
  }
  gimbal_response_delay_ms_ = delay_ms;
}

void Planner::set_main_mpc_iteration_trace_enabled(bool enabled)
{
  if (enabled && yaw_solver_ == nullptr) {
    throw std::logic_error("main MPC trace is unavailable without the main Yaw solver");
  }
  main_mpc_iteration_trace_enabled_ = enabled;
}

void Planner::set_main_yaw_constraint_trace_enabled(bool enabled)
{
  if (enabled && yaw_solver_ == nullptr) {
    throw std::logic_error("main Yaw constraint trace requires the main Yaw solver");
  }
  main_yaw_constraint_trace_enabled_ = enabled;
}

void Planner::set_main_yaw_max_iterations_for_replay(int max_iterations)
{
    if (max_iterations < 1 || max_iterations > 1000) {
        throw std::invalid_argument(
          "main Yaw replay iteration limit must be in [1, 1000]");
    }
    if (yaw_solver_ == nullptr) {
        throw std::logic_error("main Yaw iteration override requires the main Yaw solver");
    }
    yaw_solver_->settings->max_iter = max_iterations;
}

void Planner::set_main_yaw_solver_skipped_for_replay(bool enabled)
{
    if (enabled && yaw_solver_ == nullptr) {
        throw std::logic_error("replay skip flag requires an allocated main Yaw solver");
    }
    main_yaw_solver_skipped_for_replay_ = enabled;
}

void Planner::set_main_yaw_iteration_comparison_limit(int max_iterations)
{
    if (max_iterations < 0 || max_iterations > 1000) {
        throw std::invalid_argument(
          "main Yaw comparison iteration limit must be in [0, 1000]");
    }
    if (max_iterations > 0 && yaw_solver_ == nullptr) {
        throw std::logic_error("main Yaw comparison requires the main Yaw solver");
    }
    main_yaw_iteration_comparison_limit_ = max_iterations;
}

void Planner::set_main_yaw_bound_comparison_for_replay(
    double alternate_limit_rad_s2)
{
    if (!std::isfinite(alternate_limit_rad_s2) ||
        alternate_limit_rad_s2 < 0.0 || alternate_limit_rad_s2 > 1000.0) {
        throw std::invalid_argument(
          "main Yaw alternate acceleration limit must be in [0, 1000] rad/s^2");
    }
    if (alternate_limit_rad_s2 > 0.0 && yaw_solver_ == nullptr) {
        throw std::logic_error("main Yaw bound comparison requires the main Yaw solver");
    }
    main_yaw_bound_comparison_limit_rad_s2_ = alternate_limit_rad_s2;
}

void Planner::set_main_yaw_rho_sweep_for_replay(
    std::vector<double> rho_candidates, double stateful_rho)
{
    if (yaw_solver_ == nullptr) {
        throw std::logic_error("main Yaw rho sweep requires the main Yaw solver");
    }
    constexpr double kMinimumRho = 0.01;
    constexpr double kMaximumRho = 100.0;
    if (!std::isfinite(stateful_rho) ||
        stateful_rho < kMinimumRho || stateful_rho > kMaximumRho) {
        throw std::invalid_argument(
          "stateful main Yaw rho must be finite and in [0.01, 100]");
    }
    if (rho_candidates.empty() || rho_candidates.size() > 16) {
        throw std::invalid_argument(
          "main Yaw rho sweep requires between 1 and 16 candidates");
    }

    bool includes_baseline = false;
    bool includes_stateful = false;
    for (std::size_t index = 0; index < rho_candidates.size(); ++index) {
        const double rho = rho_candidates[index];
        if (!std::isfinite(rho) || rho < kMinimumRho || rho > kMaximumRho) {
            throw std::invalid_argument(
              "main Yaw rho candidates must be finite and in [0.01, 100]");
        }
        includes_baseline = includes_baseline || std::abs(rho - 1.0) < 1e-12;
        includes_stateful =
          includes_stateful || std::abs(rho - stateful_rho) < 1e-12;
        for (std::size_t previous = 0; previous < index; ++previous) {
            if (std::abs(rho - rho_candidates[previous]) < 1e-12) {
                throw std::invalid_argument("main Yaw rho candidates must be unique");
            }
        }
    }
    if (!includes_baseline) {
        throw std::invalid_argument("main Yaw rho sweep must include rho=1 baseline");
    }
    if (!includes_stateful) {
        throw std::invalid_argument(
          "main Yaw rho candidates must include the stateful rho");
    }
    if (main_yaw_iteration_comparison_limit_ > 0 ||
        main_yaw_bound_comparison_limit_rad_s2_ > 0.0) {
        throw std::invalid_argument(
          "main Yaw rho sweep cannot be combined with another solver comparison");
    }
    main_yaw_rho_stateful_for_replay_ = stateful_rho;
    main_yaw_rho_stateful_initialized_ = false;
    main_yaw_rho_sweep_for_replay_ = std::move(rho_candidates);
}

void Planner::reset_tx_yaw()
{
    tx_yaw_line_ = {};
    tx_yaw_to_pitch_ff_history_.clear();
    tx_yaw_to_pitch_ff_generation_ = 0;
}

void Planner::prepare_tx_yaw(
    Plan & plan, std::uint64_t target_generation, int armor_id,
    std::chrono::steady_clock::time_point now,
    const SwitchPreview * switch_preview,
    std::chrono::steady_clock::time_point preview_origin,
    const PlannerState * initial_state, bool use_target_reference,
    const TxSettlingReference * settling_reference)
{
    plan.tx_execution_path = TxExecutionPath::invalid;
    plan.tx_mpc_requested_acceleration_rad_s2 = 0.0;
    plan.tx_mpc_acceleration_limited = false;
    plan.tx_settling_after_switch = false;
    plan.tx_settling_exited = false;
    plan.tx_settling_ballistic_reference_valid = false;
    plan.tx_settling_ballistic_reference_used = false;
    plan.tx_settling_relative_velocity_valid = false;
    plan.tx_settling_relative_velocity_rad_s = 0.0;
    plan.tx_settling_velocity_gate_active = false;
    plan.tx_settling_velocity_gate_pass = false;
    plan.tx_tracking_anomaly_gate_triggered = false;
    plan.tx_tracking_reference_residual_rad = 0.0;
    plan.tx_mpc_diagnostic_valid = false;
    plan.tx_mpc_acceleration_sequence_rad_s2.clear();
    plan.tx_mpc_predicted_yaw_sequence_rad.clear();
    plan.tx_mpc_predicted_velocity_sequence_rad_s.clear();
    plan.tx_mpc_reference_time_offset_s.clear();
    plan.tx_mpc_reference_yaw_sequence_rad.clear();
    plan.tx_mpc_reference_velocity_sequence_rad_s.clear();
    plan.tx_mpc_reference_armor_id_from.clear();
    plan.tx_mpc_reference_armor_id_to.clear();
    plan.tx_mpc_position_velocity_raw_rad_s.clear();
    plan.tx_mpc_u_ref_unmasked_rad_s2.clear();
    plan.tx_mpc_u_ref_applied_rad_s2.clear();
    plan.tx_mpc_u_ref_cross_id_mask.clear();
    plan.tx_replay_common_x0_applied = false;

    constexpr double kRadPerDegree = 3.14159265358979323846 / 180.0;
    constexpr double kSpikeGate = 0.5 * kRadPerDegree;
    constexpr double kRecoveryStep = 0.15 * kRadPerDegree;
    // 超过 50 ms 断流不再把大 dt 代入单步 TX MPC（避免 0.5*a*dt^2 甩飞），改按当前反馈重建线。
    constexpr double kMaxGapSeconds = 0.05;
    constexpr double kPositionGain = 0.25;
    constexpr double kVelocityGain = 0.10;
    // 预览窗口由 YAML 设置；缺省 10 步，即 100 ms。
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
        plan.tx_execution_path = preserve_previous_tx
            ? TxExecutionPath::initialized_from_previous_tx
            : (start_from_feedback
                ? TxExecutionPath::initialized_from_feedback
                : TxExecutionPath::initialized_from_target);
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
            line.settling_from_armor_switch = false;
            line.settling_raw_valid = true;
            line.settling_raw_yaw = raw_yaw;
            line.settling_raw_velocity = std::isfinite(plan.command_target_yaw_vel)
                ? plan.command_target_yaw_vel : 0.0;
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
        bool continuous_future_switch_confirmed = false;
        bool continuous_has_future_switch = false;
        if (tx_continuous_mpc_enabled_) {
            if (armor_switched) {
                plan.tx_armor_switch = true;
                line.armor_id = armor_id;
                line.preview_candidate_id = -1;
                line.preview_candidate_count = 0;
                line.confirmed_switch_id = -1;
                line.confirmed_switch_time_valid = false;
                line.blend_valid = false;
                line.settling_from_armor_switch = true;
            }
            const bool has_valid_preview = switch_preview && switch_preview->valid;
            continuous_has_future_switch = has_valid_preview &&
                switch_preview->switch_id >= 0 &&
                switch_preview->switch_id != armor_id &&
                switch_preview->switch_step >= 1 &&
                switch_preview->switch_step < HORIZON &&
                switch_preview->armor_id[
                    static_cast<std::size_t>(switch_preview->switch_step)] ==
                    switch_preview->switch_id;
            if (continuous_has_future_switch) {
                if (switch_preview->switch_id == line.confirmed_switch_id) {
                    continuous_future_switch_confirmed = true;
                    line.preview_candidate_id = switch_preview->switch_id;
                    line.preview_candidate_count = 2;
                } else if (line.preview_candidate_id == switch_preview->switch_id) {
                    ++line.preview_candidate_count;
                    if (line.preview_candidate_count >= 2) {
                        line.confirmed_switch_id = switch_preview->switch_id;
                        continuous_future_switch_confirmed = true;
                    }
                } else {
                    line.preview_candidate_id = switch_preview->switch_id;
                    line.preview_candidate_count = 1;
                }
                if (continuous_future_switch_confirmed) {
                    const auto raw_sw_time = preview_origin +
                        std::chrono::duration_cast<Clock::duration>(
                            std::chrono::duration<double>(switch_preview->switch_step * DT));
                    if (!line.confirmed_switch_time_valid) {
                        line.confirmed_switch_time = raw_sw_time;
                        line.confirmed_switch_time_valid = true;
                    } else {
                        // 平滑跟踪未来换板绝对时刻；临近换板（<= 60 ms）时禁止向后回跳，
                        // 消除 10 ms 离散步长在丢帧时造成的 +acc -> -acc -> +acc 反向突刺。
                        const double remaining_s = std::chrono::duration<double>(
                            line.confirmed_switch_time - now).count();
                        const double delta_s = std::chrono::duration<double>(
                            raw_sw_time - line.confirmed_switch_time).count();
                        constexpr double kSwitchTimeAlpha = 0.35;
                        double step_s = kSwitchTimeAlpha * delta_s;
                        if (remaining_s <= 0.060 && step_s > 0.0) {
                            step_s = 0.0;
                        }
                        line.confirmed_switch_time +=
                            std::chrono::duration_cast<Clock::duration>(
                                std::chrono::duration<double>(step_s));
                    }
                }
            } else {
                line.preview_candidate_id = -1;
                line.preview_candidate_count = 0;
                if (!has_valid_preview ||
                    (switch_preview->switch_id >= 0 &&
                     switch_preview->switch_id != line.confirmed_switch_id)) {
                    line.confirmed_switch_id = -1;
                    line.confirmed_switch_time_valid = false;
                }
            }
            // 整段连续 MPC 每一帧都运行同一套 TX MPC，不再回落 direct_tracking 分段状态机。
            line.phase = (continuous_future_switch_confirmed &&
                          continuous_has_future_switch &&
                          switch_preview->switch_step <= tx_replay_options_.preview_window_steps)
                ? TxYawLine::Phase::switching
                : TxYawLine::Phase::settling;
            line.trajectory_target_id =
                (line.phase == TxYawLine::Phase::switching)
                    ? switch_preview->switch_id : armor_id;
        } else if (armor_switched) {
            plan.tx_armor_switch = true;
            line.armor_id = armor_id;
            line.preview_candidate_id = -1;
            line.preview_candidate_count = 0;
            line.blend_valid = false;
            // 真实切板后改为 MPC 跟随当前板参考；不把旧板的预测曲线继续外推。
            line.phase = TxYawLine::Phase::settling;
            line.trajectory_target_id = armor_id;
            line.settling_from_armor_switch = true;
            line.settling_raw_valid = false;
            line.settling_raw_yaw = 0.0;
            line.settling_raw_velocity = 0.0;
        }

        const bool preview_candidate =
            !tx_continuous_mpc_enabled_ &&
            !armor_switched && line.phase == TxYawLine::Phase::tracking &&
            switch_preview && switch_preview->valid &&
            switch_preview->switch_id >= 0 &&
            switch_preview->switch_id != armor_id &&
            switch_preview->switch_step >= 1 &&
            switch_preview->switch_step <= tx_replay_options_.preview_window_steps &&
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
                if (plan.tx_replay_common_x0_requested &&
                    std::isfinite(plan.tx_replay_common_x0_yaw_rad) &&
                    std::isfinite(plan.tx_replay_common_x0_velocity_rad_s)) {
                    // 回放中用相同 Phase 1 初态隔离 B 矩阵对首轮控制量的影响。
                    line.yaw = plan.tx_replay_common_x0_yaw_rad;
                    line.velocity = plan.tx_replay_common_x0_velocity_rad_s;
                    line.output_velocity = plan.tx_replay_common_x0_velocity_rad_s;
                    plan.tx_replay_common_x0_applied = true;
                }
                line.preview_candidate_id = -1;
                line.preview_candidate_count = 0;
                if (tx_replay_options_.blend_duration_ms > 0.0) {
                    // 锚点采用确认时已发送的角与速度；窗口不够时缩短实际过渡。
                    const auto reference_origin = line.time + lookahead;
                    const auto switch_time = preview_origin +
                        std::chrono::duration_cast<Clock::duration>(
                            std::chrono::duration<double>(switch_preview->switch_step * DT));
                    const auto requested_start = switch_time -
                        std::chrono::duration_cast<Clock::duration>(
                            std::chrono::duration<double, std::milli>(
                                tx_replay_options_.blend_duration_ms));
                    const auto start_time = std::max(reference_origin, requested_start);
                    const double end_velocity = preview_yaw_velocity(
                        *switch_preview, switch_preview->switch_step);
                    if (switch_time > start_time && std::isfinite(end_velocity)) {
                        line.blend_start_time = start_time;
                        line.blend_end_time = switch_time;
                        line.blend_start_velocity = line.output_velocity;
                        line.blend_start_yaw = line.yaw + line.output_velocity *
                            std::chrono::duration<double>(start_time - reference_origin).count();
                        const double end_wrapped = tools::limit_rad(
                            preview_yaw_unwrapped(*switch_preview,
                                switch_preview->switch_step));
                        line.blend_end_yaw = line.blend_start_yaw +
                            tools::limit_rad(end_wrapped -
                                tools::limit_rad(line.blend_start_yaw));
                        line.blend_end_velocity = end_velocity;
                        line.blend_valid = std::isfinite(line.blend_end_yaw);
                    }
                }
            }
        } else if (line.phase == TxYawLine::Phase::tracking) {
            line.preview_candidate_id = -1;
            line.preview_candidate_count = 0;
        }

        if (tx_continuous_mpc_enabled_ || line.phase != TxYawLine::Phase::tracking) {
        // 按固定 10 ms 动力学离散化做有限时域跟踪，控制量是角加速度。
        Eigen::Matrix<double, 2, TX_MPC_HORIZON> x_ref;
        Eigen::Matrix<double, 1, TX_MPC_HORIZON - 1> u_ref;
        const auto previous_send_time = line.time + lookahead;
        const double previous_send_index =
            std::chrono::duration<double>(previous_send_time - preview_origin).count() / DT;
        // 首步模型从上一发送状态推进实际 dt；其余预测步仍按固定 10 ms。
        const auto reference_offset_seconds = [&](int step) {
            if (!tx_replay_options_.actual_dt_first_step_model) {
                return step * DT;
            }
            return step == 0 ? 0.0 : dt + (step - 1) * DT;
        };
        std::array<int, TX_MPC_HORIZON> reference_armor_id_from;
        std::array<int, TX_MPC_HORIZON> reference_armor_id_to;
        reference_armor_id_from.fill(-1);
        reference_armor_id_to.fill(-1);
        const bool has_preview_reference =
            (tx_continuous_mpc_enabled_ || line.phase == TxYawLine::Phase::switching) &&
            switch_preview && switch_preview->valid;
        const bool has_blend_reference =
            !tx_continuous_mpc_enabled_ &&
            line.phase == TxYawLine::Phase::switching && line.blend_valid;
        const auto blend_reference = [&](Clock::time_point sample_time) {
            const double duration = std::chrono::duration<double>(
                line.blend_end_time - line.blend_start_time).count();
            const double elapsed = std::chrono::duration<double>(
                sample_time - line.blend_start_time).count();
            if (elapsed <= 0.0) {
                return std::pair<double, double>{
                    line.blend_start_yaw + line.blend_start_velocity * elapsed,
                    line.blend_start_velocity};
            }
            if (elapsed >= duration) {
                return std::pair<double, double>{
                    line.blend_end_yaw + line.blend_end_velocity * (elapsed - duration),
                    line.blend_end_velocity};
            }
            // 五次 Hermite 匹配两端角度、角速度及零角加速度。
            const double u = elapsed / duration;
            const double u2 = u * u;
            const double u3 = u2 * u;
            const double u4 = u3 * u;
            const double u5 = u4 * u;
            const double distance = line.blend_end_yaw - line.blend_start_yaw -
                line.blend_start_velocity * duration;
            const double velocity_change =
                (line.blend_end_velocity - line.blend_start_velocity) * duration;
            const double c3 = 10.0 * distance - 4.0 * velocity_change;
            const double c4 = -15.0 * distance + 7.0 * velocity_change;
            const double c5 = 6.0 * distance - 3.0 * velocity_change;
            return std::pair<double, double>{
                line.blend_start_yaw + line.blend_start_velocity * elapsed +
                    c3 * u3 + c4 * u4 + c5 * u5,
                line.blend_start_velocity +
                    (3.0 * c3 * u2 + 4.0 * c4 * u3 + 5.0 * c5 * u4) / duration};
        };
        const double model_target_velocity = std::isfinite(plan.command_target_yaw_vel)
            ? plan.command_target_yaw_vel : 0.0;
        double settling_reference_velocity = model_target_velocity;
        if (line.phase == TxYawLine::Phase::settling) {
            if (!line.settling_raw_valid) {
                line.settling_raw_valid = true;
                line.settling_raw_yaw = raw_yaw;
                line.settling_raw_velocity = model_target_velocity;
            } else {
                // 在折返等高加速度工况下，常速展开的 command_target_yaw_vel 会滞后于
                // 实际 raw_yaw 变化率；用限幅 EMA 融合同板实测速率，消除 settling 稳态滞后。
                constexpr double kSettlingVelocityTauSeconds = 0.025;
                constexpr double kMaxObservedOffsetRadS = 1.5;
                const double observed_velocity =
                    tools::limit_rad(raw_yaw - line.settling_raw_yaw) / dt;
                const double clamped_observed = std::clamp(
                    observed_velocity,
                    model_target_velocity - kMaxObservedOffsetRadS,
                    model_target_velocity + kMaxObservedOffsetRadS);
                const double alpha =
                    1.0 - std::exp(-dt / kSettlingVelocityTauSeconds);
                line.settling_raw_velocity =
                    (1.0 - alpha) * line.settling_raw_velocity +
                    alpha * clamped_observed;
                line.settling_raw_yaw = raw_yaw;
            }
            if (!tx_replay_options_.ballistic_settling_exit_for_replay) {
                settling_reference_velocity = line.settling_raw_velocity;
            }
        }
        double previous_wrapped_yaw = 0.0;
        double previous_reference_yaw = line.yaw;
        for (int step = 0; step < TX_MPC_HORIZON; ++step) {
            if (tx_continuous_mpc_enabled_ && has_preview_reference) {
                const double offset_s = reference_offset_seconds(step);
                const double index = previous_send_index + offset_s / DT;
                double wrapped_yaw = 0.0;
                double sample_vel = 0.0;
                int sample_armor_id = armor_id;
                if (continuous_has_future_switch && !continuous_future_switch_confirmed &&
                    index >= static_cast<double>(switch_preview->switch_step) - 0.5) {
                    // 未满两帧确认的新换板（静止/低速防单帧误判）：暂按当前板连续外推。
                    const double horizon_from_current = offset_s - dt;
                    wrapped_yaw = tools::limit_rad(
                        raw_yaw + model_target_velocity * horizon_from_current);
                    sample_vel = model_target_velocity;
                    sample_armor_id = armor_id;
                } else {
                    preview_sample_no_cross_smear(
                        *switch_preview, index, wrapped_yaw, sample_vel, sample_armor_id);
                    // 单调换板时刻守卫：若离散 10 ms 预览在丢帧瞬间把已确认的换板步往后推，
                    // 对已越过 confirmed_switch_time 的采样步直接沿新板速度外推，消除反向突刺。
                    const auto sample_time = previous_send_time +
                        std::chrono::duration_cast<Clock::duration>(
                            std::chrono::duration<double>(offset_s));
                    if (continuous_future_switch_confirmed &&
                        continuous_has_future_switch &&
                        line.confirmed_switch_time_valid &&
                        sample_armor_id == armor_id &&
                        sample_time >= line.confirmed_switch_time) {
                        const std::size_t sw_idx =
                            static_cast<std::size_t>(switch_preview->switch_step);
                        const double dt_from_sw =
                            (index - static_cast<double>(switch_preview->switch_step)) * DT;
                        sample_armor_id = switch_preview->switch_id;
                        sample_vel = switch_preview->yaw_vel_rad_s[sw_idx];
                        wrapped_yaw = tools::limit_rad(
                            switch_preview->yaw_rad[sw_idx] + dt_from_sw * sample_vel);
                    }
                }
                if (step == 0) {
                    previous_reference_yaw = line.yaw +
                        tools::limit_rad(wrapped_yaw - tools::limit_rad(line.yaw));
                } else {
                    previous_reference_yaw +=
                        tools::limit_rad(wrapped_yaw - previous_wrapped_yaw);
                }
                previous_wrapped_yaw = wrapped_yaw;
                x_ref(0, step) = previous_reference_yaw;
                x_ref(1, step) = sample_vel;
                reference_armor_id_from[step] = sample_armor_id;
                reference_armor_id_to[step] = sample_armor_id;
            } else if (has_blend_reference) {
                const auto sample_time = previous_send_time +
                    std::chrono::duration_cast<Clock::duration>(
                        std::chrono::duration<double>(
                            reference_offset_seconds(step)));
                const auto reference = blend_reference(sample_time);
                x_ref(0, step) = reference.first;
                x_ref(1, step) = reference.second;
                reference_armor_id_from[step] = line.armor_id;
                reference_armor_id_to[step] = line.trajectory_target_id;
            } else if (has_preview_reference) {
                const double index = previous_send_index +
                    reference_offset_seconds(step) / DT;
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
                const double bounded_index = std::clamp(
                    index, 0.0, static_cast<double>(HORIZON - 1));
                const int lower_index = static_cast<int>(std::floor(bounded_index));
                const int upper_index = std::min(lower_index + 1, HORIZON - 1);
                reference_armor_id_from[step] =
                    switch_preview->armor_id[static_cast<std::size_t>(lower_index)];
                reference_armor_id_to[step] =
                    switch_preview->armor_id[static_cast<std::size_t>(upper_index)];
            } else if (line.phase == TxYawLine::Phase::switching) {
                // 预览暂缺时先保持已发送角，禁火等待下一帧有效参考，避免追向旧板。
                x_ref(0, step) = line.yaw;
                x_ref(1, step) = 0.0;
            } else {
                // 切板已发生后使用当前板实时参考及其斜率，不再追踪下一次预览切板。
                const double target_velocity = settling_reference_velocity;
                const double horizon_from_current =
                    reference_offset_seconds(step) - dt;
                x_ref(0, step) = line.yaw + tools::limit_rad(
                    raw_yaw + target_velocity * horizon_from_current -
                    tools::limit_rad(line.yaw));
                x_ref(1, step) = target_velocity;
                reference_armor_id_from[step] = armor_id;
                reference_armor_id_to[step] = armor_id;
            }
        }
        plan.tx_reference_valid = true;
        plan.tx_reference_yaw_rad = tools::limit_rad(x_ref(0, 0));
        plan.tx_reference_yaw_unwrapped_rad = x_ref(0, 0);
        plan.tx_reference_yaw_vel_rad_s = x_ref(1, 0);
        plan.tx_reference_steady_ns = std::chrono::duration_cast<
            std::chrono::nanoseconds>(previous_send_time.time_since_epoch()).count();
        plan.tx_blend_active = has_blend_reference;
        if (has_blend_reference) {
            plan.tx_blend_duration_ms = std::chrono::duration<double, std::milli>(
                line.blend_end_time - line.blend_start_time).count();
        }
        for (int step = 0; step < TX_MPC_HORIZON - 1; ++step) {
            const double reference_dt =
                tx_replay_options_.actual_dt_first_step_model && step == 0
                    ? dt : DT;
            const double unmasked_u_ref = std::clamp(
                (x_ref(1, step + 1) - x_ref(1, step)) / reference_dt,
                -switch_max_yaw_acc_, switch_max_yaw_acc_);
            const bool ids_valid =
                reference_armor_id_from[step] >= 0 &&
                reference_armor_id_to[step] >= 0 &&
                reference_armor_id_from[step + 1] >= 0 &&
                reference_armor_id_to[step + 1] >= 0;
            // 跨板边界可能落在采样点之间，也可能落在某列的插值区间内。
            const bool crosses_id = ids_valid &&
                (reference_armor_id_from[step] != reference_armor_id_to[step] ||
                 reference_armor_id_to[step] !=
                    reference_armor_id_from[step + 1] ||
                 reference_armor_id_from[step + 1] !=
                    reference_armor_id_to[step + 1]);
            const double applied_u_ref =
                tx_replay_options_.suppress_cross_id_u_ref && crosses_id
                    ? 0.0 : unmasked_u_ref;
            u_ref(0, step) = applied_u_ref;
            if (tx_replay_options_.collect_tx_mpc_trajectory) {
                // 跨板位置差分只留作诊断，避免将跳变速度直接交给优化器。
                plan.tx_mpc_position_velocity_raw_rad_s.push_back(
                    (x_ref(0, step + 1) - x_ref(0, step)) / reference_dt);
                plan.tx_mpc_u_ref_unmasked_rad_s2.push_back(unmasked_u_ref);
                plan.tx_mpc_u_ref_applied_rad_s2.push_back(applied_u_ref);
                plan.tx_mpc_u_ref_cross_id_mask.push_back(crosses_id ? 1 : 0);
            }
        }
        if (tx_replay_options_.collect_tx_mpc_trajectory) {
            for (int step = 0; step < TX_MPC_HORIZON; ++step) {
                plan.tx_mpc_reference_time_offset_s.push_back(
                    reference_offset_seconds(step));
                plan.tx_mpc_reference_yaw_sequence_rad.push_back(x_ref(0, step));
                plan.tx_mpc_reference_velocity_sequence_rad_s.push_back(x_ref(1, step));
                plan.tx_mpc_reference_armor_id_from.push_back(
                    reference_armor_id_from[step]);
                plan.tx_mpc_reference_armor_id_to.push_back(
                    reference_armor_id_to[step]);
            }
        }

        // 从上一帧实际发送角的差分速度起步，确保 MPC 加速度约束连续作用于 TX 输出。
        Eigen::Vector2d x0(line.yaw, line.output_velocity);
        plan.tx_mpc_actual_dt_s = dt;
        plan.tx_mpc_x0_yaw_rad = x0(0);
        plan.tx_mpc_x0_velocity_rad_s = x0(1);
        int solver_status = 0;
        if (tx_replay_options_.actual_dt_first_step_model) {
            Eigen::Matrix2d first_A;
            first_A << 1.0, dt, 0.0, 1.0;
            Eigen::Vector2d first_B;
            first_B << 0.5 * dt * dt, dt;
            solver_status = tiny_set_first_step_model(
                tx_yaw_solver_, first_A, first_B);
        }
        if (solver_status == 0) {
            solver_status = tiny_set_x0(tx_yaw_solver_, x0);
        }
        if (solver_status == 0) {
            solver_status = tiny_set_x_ref(tx_yaw_solver_, x_ref);
        }
        if (solver_status == 0) {
            solver_status = tiny_set_u_ref(tx_yaw_solver_, u_ref);
        }
        if (solver_status == 0 && plan.tx_cache_ab_requested) {
            auto *solver = tx_yaw_solver_;
            // 两个分支都从设置好 x0/Xref/Uref 后的同一完整工作区开始；探针结束后恢复修复版快照。
            const TinyWorkspace initial_work = *solver->work;
            const TinySolution initial_solution = *solver->solution;
            const TinyCache fixed_cache = *solver->cache;
            const TinySettings initial_settings = *solver->settings;
            TxCacheAbRecord record;
            record.frame = plan.tx_cache_ab_frame;
            record.tx_phase = line.phase == TxYawLine::Phase::switching ? 1 : 2;
            record.target_armor_id = plan.tx_cache_ab_target_armor_id;
            record.aimer_armor_id = plan.tx_cache_ab_aimer_armor_id;
            record.actual_dt_s = dt;
            record.x0 = {x0(0), x0(1)};
            record.x_ref_row_major = matrix_row_major(initial_work.Xref);
            record.u_ref_row_major = matrix_row_major(initial_work.Uref);
            record.first_A_row_major = matrix_row_major(
                initial_work.first_step_model_enabled
                    ? initial_work.first_step_Adyn : initial_work.Adyn);
            record.first_B_row_major = matrix_row_major(
                initial_work.first_step_model_enabled
                    ? initial_work.first_step_Bdyn : initial_work.Bdyn);
            record.future_A_row_major = matrix_row_major(initial_work.Adyn);
            record.future_B_row_major = matrix_row_major(initial_work.Bdyn);
            record.fdyn = vector_values(initial_work.fdyn);
            record.first_step_Adyn_row_major = matrix_row_major(initial_work.first_step_Adyn);
            record.first_step_Bdyn_row_major = matrix_row_major(initial_work.first_step_Bdyn);
            record.initial_first_step_Kinf_row_major =
                matrix_row_major(initial_work.first_step_Kinf);
            record.initial_first_step_Quu_inv_row_major =
                matrix_row_major(initial_work.first_step_Quu_inv);
            record.initial_first_step_AmBKt_row_major =
                matrix_row_major(initial_work.first_step_AmBKt);
            record.initial_first_step_APf = vector_values(initial_work.first_step_APf);
            record.initial_first_step_BPf = vector_values(initial_work.first_step_BPf);
            record.rho = fixed_cache.rho;
            record.workspace_Q_diagonal.assign(
                initial_work.Q.data(), initial_work.Q.data() + initial_work.Q.size());
            record.workspace_R_diagonal.assign(
                initial_work.R.data(), initial_work.R.data() + initial_work.R.size());
            record.raw_Q_diagonal = record.workspace_Q_diagonal;
            record.raw_R_diagonal = record.workspace_R_diagonal;
            for (double &value : record.raw_Q_diagonal) value -= record.rho;
            for (double &value : record.raw_R_diagonal) value -= record.rho;
            record.x_min_row_major = matrix_row_major(initial_work.x_min);
            record.x_max_row_major = matrix_row_major(initial_work.x_max);
            record.u_min_row_major = matrix_row_major(initial_work.u_min);
            record.u_max_row_major = matrix_row_major(initial_work.u_max);
            record.state_cone_coefficients = vector_values(initial_work.cx);
            record.input_cone_coefficients = vector_values(initial_work.cu);
            record.linear_state_A_row_major = matrix_row_major(initial_work.Alin_x);
            record.linear_state_b = vector_values(initial_work.blin_x);
            record.linear_input_A_row_major = matrix_row_major(initial_work.Alin_u);
            record.linear_input_b = vector_values(initial_work.blin_u);
            for (Eigen::Index index = 0; index < initial_work.Acx.size(); ++index) {
                record.state_cone_offsets.push_back(initial_work.Acx(index));
            }
            for (Eigen::Index index = 0; index < initial_work.Acu.size(); ++index) {
                record.input_cone_offsets.push_back(initial_work.Acu(index));
            }
            for (Eigen::Index index = 0; index < initial_work.qcx.size(); ++index) {
                record.state_cone_dimensions.push_back(initial_work.qcx(index));
            }
            for (Eigen::Index index = 0; index < initial_work.qcu.size(); ++index) {
                record.input_cone_dimensions.push_back(initial_work.qcu(index));
            }
            record.abs_pri_tol = initial_settings.abs_pri_tol;
            record.abs_dua_tol = initial_settings.abs_dua_tol;
            record.max_iter = initial_settings.max_iter;
            record.check_termination = initial_settings.check_termination;
            record.work_iter = initial_work.iter;
            record.work_status = initial_work.status;
            record.nx = initial_work.nx;
            record.nu = initial_work.nu;
            record.horizon_points = initial_work.N;
            record.num_state_cones = initial_work.numStateCones;
            record.num_input_cones = initial_work.numInputCones;
            record.num_state_linear = initial_work.numStateLinear;
            record.num_input_linear = initial_work.numInputLinear;
            record.first_step_model_enabled = initial_work.first_step_model_enabled;
            record.initial_primal_residual_state = initial_work.primal_residual_state;
            record.initial_primal_residual_input = initial_work.primal_residual_input;
            record.initial_dual_residual_state = initial_work.dual_residual_state;
            record.initial_dual_residual_input = initial_work.dual_residual_input;
            record.solution_iter = initial_solution.iter;
            record.solution_solved = initial_solution.solved;
            record.adaptive_rho = initial_settings.adaptive_rho;
            record.adaptive_rho_min = initial_settings.adaptive_rho_min;
            record.adaptive_rho_max = initial_settings.adaptive_rho_max;
            record.adaptive_rho_enable_clipping =
                initial_settings.adaptive_rho_enable_clipping;
            record.en_state_bound = initial_settings.en_state_bound;
            record.en_input_bound = initial_settings.en_input_bound;
            record.en_state_soc = initial_settings.en_state_soc;
            record.en_input_soc = initial_settings.en_input_soc;
            record.en_state_linear = initial_settings.en_state_linear;
            record.en_input_linear = initial_settings.en_input_linear;
            capture_tx_admm_warm_state(initial_work, initial_solution, record);

            // 历史路径把已含一次 rho 的 Workspace Q/R 再送入缓存，复现 Q/R + 2rho。
            TinyCache legacy_cache = fixed_cache;
            const int legacy_cache_status = tiny_precompute_and_set_cache(
                &legacy_cache, initial_work.Adyn, initial_work.Bdyn, initial_work.fdyn,
                initial_work.Q.asDiagonal(), initial_work.R.asDiagonal(),
                initial_work.nx, initial_work.nu, record.rho, 0);
            record.legacy_cache_rebuild_status = legacy_cache_status;
            if (legacy_cache_status == 0) {
                record.legacy_cache = run_tx_cache_ab_branch(
                    solver, initial_work, initial_solution, initial_settings, legacy_cache,
                    switch_max_yaw_acc_);
            }
            record.fixed_cache = run_tx_cache_ab_branch(
                solver, initial_work, initial_solution, initial_settings, fixed_cache,
                switch_max_yaw_acc_);

            // 探针不得污染连续回放的状态；正式两轮求解仍从修复版原快照继续。
            *solver->work = initial_work;
            *solver->solution = initial_solution;
            *solver->cache = fixed_cache;
            *solver->settings = initial_settings;
            plan.tx_cache_ab = std::move(record);
        }
        if (solver_status == 0 && plan.tx_admm_four_way_requested) {
            auto *solver = tx_yaw_solver_;
            const TinyWorkspace hot_work = *solver->work;
            const TinySolution hot_solution = *solver->solution;
            const TinyCache hot_cache = *solver->cache;
            TxAdmmFourWayRecord record;
            record.actual_dt_s = dt;
            record.x0 = {x0(0), x0(1)};
            record.reference_time_offset_s = plan.tx_mpc_reference_time_offset_s;
            for (int step = 0; step < x_ref.cols(); ++step) {
                record.x_ref_yaw_rad.push_back(x_ref(0, step));
                record.x_ref_velocity_rad_s.push_back(x_ref(1, step));
            }
            Eigen::Matrix<double, 1, TX_MPC_HORIZON - 1> masked_u_ref = u_ref;
            for (int step = 0; step < masked_u_ref.cols(); ++step) {
                record.u_ref_original_rad_s2.push_back(u_ref(0, step));
                if (plan.tx_mpc_u_ref_cross_id_mask[static_cast<std::size_t>(step)]) {
                    masked_u_ref(0, step) = 0.0;
                }
                record.u_ref_masked_rad_s2.push_back(masked_u_ref(0, step));
            }
            const auto &work = *solver->work;
            const auto &settings = *solver->settings;
            record.first_A_row_major = matrix_row_major(work.first_step_model_enabled
                ? work.first_step_Adyn : work.Adyn);
            record.first_B_row_major = matrix_row_major(work.first_step_model_enabled
                ? work.first_step_Bdyn : work.Bdyn);
            record.future_A_row_major = matrix_row_major(work.Adyn);
            record.future_B_row_major = matrix_row_major(work.Bdyn);
            record.internal_Q_diagonal.assign(work.Q.data(), work.Q.data() + work.Q.size());
            record.internal_R_diagonal.assign(work.R.data(), work.R.data() + work.R.size());
            record.objective_Q_diagonal = record.internal_Q_diagonal;
            record.objective_R_diagonal = record.internal_R_diagonal;
            record.rho = solver->cache->rho;
            for (double &value : record.objective_Q_diagonal) value -= record.rho;
            for (double &value : record.objective_R_diagonal) value -= record.rho;
            record.x_min_row_major = matrix_row_major(work.x_min);
            record.x_max_row_major = matrix_row_major(work.x_max);
            record.u_min_row_major = matrix_row_major(work.u_min);
            record.u_max_row_major = matrix_row_major(work.u_max);
            record.abs_pri_tol = settings.abs_pri_tol;
            record.abs_dua_tol = settings.abs_dua_tol;
            record.max_iter = settings.max_iter;
            record.check_termination = settings.check_termination;
            record.en_state_bound = settings.en_state_bound;
            record.en_input_bound = settings.en_input_bound;
            record.en_state_soc = settings.en_state_soc;
            record.en_input_soc = settings.en_input_soc;
            record.en_state_linear = settings.en_state_linear;
            record.en_input_linear = settings.en_input_linear;

            for (int group = 0; group < 4; ++group) {
                *solver->work = hot_work;
                *solver->solution = hot_solution;
                *solver->cache = hot_cache;
                const bool hot_start = group >= 2;
                const bool masked_reference = group == 1 || group == 3;
                if (!hot_start) clear_admm_warm_state(*solver->work, *solver->solution);
                int status = tiny_set_x0(solver, x0);
                if (status == 0) status = tiny_set_x_ref(solver, x_ref);
                if (status == 0) {
                    status = tiny_set_u_ref(solver, masked_reference ? masked_u_ref : u_ref);
                }
                TxAdmmTraceContext trace{
                    &record.groups[static_cast<std::size_t>(group)], 1};
                tiny_set_iteration_callback(solver, collect_tx_admm_iteration, &trace);
                if (status == 0) {
                    status = tiny_solve(solver);
                    ++trace.trial->solve_calls;
                    if (status == 0) {
                        trace.solve_call = 2;
                        status = tiny_solve(solver);
                        ++trace.trial->solve_calls;
                    }
                }
                tiny_set_iteration_callback(solver, nullptr, nullptr);
                auto &trial = record.groups[static_cast<std::size_t>(group)];
                trial.solver_status = status;
                trial.final_call_iterations = solver->solution->iter;
                if (solver->work->u.allFinite()) {
                    for (int step = 0; step < solver->work->u.cols(); ++step) {
                        trial.acceleration_sequence_rad_s2.push_back(
                            solver->work->u(0, step));
                    }
                    if (!trial.acceleration_sequence_rad_s2.empty()) {
                        trial.first_acceleration_rad_s2 =
                            trial.acceleration_sequence_rad_s2.front();
                    }
                }
            }
            *solver->work = hot_work;
            *solver->solution = hot_solution;
            *solver->cache = hot_cache;
            plan.tx_admm_four_way = std::move(record);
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
        plan.tx_mpc_solver_converged = solver_status == 0;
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
        plan.tx_execution_path = solved
            ? TxExecutionPath::mpc_converged
            : (action_finite
                ? TxExecutionPath::mpc_unconverged_finite
                : TxExecutionPath::mpc_nonfinite_fallback);
        plan.tx_mpc_action_finite = action_finite;
        plan.tx_mpc_valid = solved;
        if (action_finite) {
            plan.tx_mpc_acceleration_sequence_rad_s2.reserve(TX_MPC_HORIZON - 1);
            for (int step = 0; step < TX_MPC_HORIZON - 1; ++step) {
                plan.tx_mpc_acceleration_sequence_rad_s2.push_back(
                    tx_yaw_solver_->work->u(0, step));
            }
            if (tx_replay_options_.collect_tx_mpc_trajectory) {
                plan.tx_mpc_predicted_yaw_sequence_rad.reserve(TX_MPC_HORIZON);
                plan.tx_mpc_predicted_velocity_sequence_rad_s.reserve(TX_MPC_HORIZON);
                for (int step = 0; step < TX_MPC_HORIZON; ++step) {
                    plan.tx_mpc_predicted_yaw_sequence_rad.push_back(
                        tx_yaw_solver_->work->x(0, step));
                    plan.tx_mpc_predicted_velocity_sequence_rad_s.push_back(
                        tx_yaw_solver_->work->x(1, step));
                }
            }
        }
        const double old_velocity = line.output_velocity;
        // 即使迭代未收敛，只要控制量有限也可在硬限幅内继续过渡；非有限时受限减速，
        // 不能沿用旧速度自由漂移。切板阶段始终禁火，收敛状态也会写入诊断。
        const double requested_acceleration = action_finite
            ? tx_yaw_solver_->work->u(0, 0) : -old_velocity / dt;
        const double acceleration = std::clamp(
            requested_acceleration, -switch_max_yaw_acc_, switch_max_yaw_acc_);
        plan.tx_mpc_requested_acceleration_rad_s2 = requested_acceleration;
        plan.tx_mpc_acceleration_limited =
            std::abs(acceleration - requested_acceleration) > 1e-9;
        double output_velocity = old_velocity + acceleration * dt;
        double output = line.yaw + old_velocity * dt + 0.5 * acceleration * dt * dt;
        plan.tx_mpc_x1_yaw_rad = output;
        plan.tx_mpc_x1_velocity_rad_s = output_velocity;
        plan.tx_mpc_diagnostic_valid = true;
        line.yaw = output;
        line.velocity = output_velocity;
        line.output_velocity = output_velocity;
        line.preview_advance = 0.0;
        line.time = now;
        line.rejected_count = 0;

        plan.tx_yaw = static_cast<float>(tools::limit_rad(output));
        plan.tx_yaw_valid = true;
        plan.tx_cross_board_follow = true;
        plan.tx_step_yaw_rad = std::abs(tools::limit_rad(output - previous_tx));
        plan.tx_to_raw_error_rad = std::abs(tools::limit_rad(output - raw_yaw));
        if (tx_continuous_mpc_enabled_) {
            const bool in_preview_window =
                continuous_future_switch_confirmed &&
                continuous_has_future_switch &&
                switch_preview->switch_step <= tx_replay_options_.preview_window_steps;
            plan.tx_switch_preview_active = in_preview_window;
            if (in_preview_window) {
                plan.tx_timeline_phase = 1;
                line.phase = TxYawLine::Phase::switching;
            } else if (plan.tx_to_raw_error_rad >= fire_thresh_) {
                plan.tx_timeline_phase = 2;
                line.phase = TxYawLine::Phase::settling;
            } else {
                plan.tx_timeline_phase = 0;
                line.phase = TxYawLine::Phase::tracking;
                line.settling_from_armor_switch = false;
            }
        } else {
            plan.tx_switch_preview_active = line.phase == TxYawLine::Phase::switching;
            plan.tx_timeline_phase =
                line.phase == TxYawLine::Phase::switching ? 1 : 2;
        }
        plan.tx_mpc_acceleration_rad_s2 = (output_velocity - old_velocity) / dt;
        plan.tx_yaw_vel_rad_s = static_cast<float>(output_velocity);
        plan.tx_yaw_acc_rad_s2 = static_cast<float>(plan.tx_mpc_acceleration_rad_s2);
        plan.tx_settling_after_switch =
            line.phase == TxYawLine::Phase::settling &&
            line.settling_from_armor_switch;
        const bool use_ballistic_exit =
            tx_replay_options_.ballistic_settling_exit_for_replay &&
            line.settling_from_armor_switch;
        const auto sample_steady_ns = std::chrono::duration_cast<
            std::chrono::nanoseconds>(send_time.time_since_epoch()).count();
        const bool ballistic_reference_valid =
            settling_reference &&
            settling_reference->armor_id == armor_id &&
            settling_reference->sample_steady_ns == sample_steady_ns &&
            std::isfinite(settling_reference->yaw_rad);
        plan.tx_settling_ballistic_reference_valid =
            line.phase == TxYawLine::Phase::settling &&
            ballistic_reference_valid;
        plan.tx_settling_ballistic_reference_used =
            line.phase == TxYawLine::Phase::settling &&
            use_ballistic_exit && ballistic_reference_valid;
        const bool velocity_reference_valid =
            ballistic_reference_valid &&
            settling_reference->yaw_velocity_valid &&
            std::isfinite(settling_reference->yaw_velocity_rad_s);
        plan.tx_settling_relative_velocity_valid =
            line.phase == TxYawLine::Phase::settling &&
            line.settling_from_armor_switch && velocity_reference_valid;
        if (plan.tx_settling_relative_velocity_valid) {
            plan.tx_settling_relative_velocity_rad_s =
                output_velocity - settling_reference->yaw_velocity_rad_s;
        }
        plan.tx_settling_velocity_gate_active =
            line.phase == TxYawLine::Phase::settling &&
            use_ballistic_exit &&
            tx_replay_options_
                .ballistic_settling_velocity_threshold_rad_s_for_replay > 0.0;
        plan.tx_settling_velocity_gate_pass =
            plan.tx_settling_velocity_gate_active &&
            plan.tx_settling_relative_velocity_valid &&
            std::abs(plan.tx_settling_relative_velocity_rad_s) <
                tx_replay_options_
                    .ballistic_settling_velocity_threshold_rad_s_for_replay;
        // B 组缺少同板、同时刻的有效参考时继续 settling；开火门仍使用原判据。
        const bool exit_error_below_threshold = use_ballistic_exit
            ? ballistic_reference_valid &&
                std::abs(tools::limit_rad(
                    output - settling_reference->yaw_rad)) < fire_thresh_
            : plan.tx_to_raw_error_rad < fire_thresh_;
        // 生产路径退出 settling 时同时要求速度基本对齐，避免过冲穿越 fire_thresh_ 时
        // 带着反向/高速残余速度切入直跟，导致首帧触发异常门甚至飞车。
        constexpr double kSettlingExitVelocityToleranceRadS = 0.35;
        const double settling_target_velocity = settling_reference_velocity;
        const bool non_replay_velocity_matched =
            use_ballistic_exit ||
            std::abs(output_velocity - settling_target_velocity) <=
                kSettlingExitVelocityToleranceRadS;
        // 开火始终按当前物理板的原始目标角校验；settling 速度未对齐时同样禁止提前开火。
        if (!action_finite || plan.tx_to_raw_error_rad >= fire_thresh_ ||
            (line.phase == TxYawLine::Phase::settling && !non_replay_velocity_matched)) {
            plan.fire = false;
        }
        // C 组同时要求位置和相对速度匹配；A/B 离线对照保留其原门控。
        if (!tx_continuous_mpc_enabled_ &&
            line.phase == TxYawLine::Phase::settling && action_finite &&
            exit_error_below_threshold && non_replay_velocity_matched &&
            (!plan.tx_settling_velocity_gate_active ||
             plan.tx_settling_velocity_gate_pass)) {
            line.phase = TxYawLine::Phase::tracking;
            line.settling_from_armor_switch = false;
            line.settling_raw_valid = false;
            line.settling_raw_yaw = 0.0;
            line.settling_raw_velocity = 0.0;
            plan.tx_settling_exited = true;
        }
        return;
        }
    }

    const double candidate =
        line.yaw + tools::limit_rad(raw_yaw - tools::limit_rad(line.yaw));
    const double expected = line.yaw + line.velocity * dt;
    const double residual = candidate - expected;
    plan.tx_tracking_reference_residual_rad = residual;
    plan.tx_tracking_anomaly_gate_triggered =
        std::abs(residual) > kSpikeGate;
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
        // 连续性判断同时接受沿目标当前斜率的平滑步进，避免 line.velocity 与目标反向或失配时
        // rejected_count 永远卡在 1，导致 output 沿陈旧斜率持续外推飞车。
        const double reference_velocity =
            std::isfinite(plan.command_target_yaw_vel)
                ? plan.command_target_yaw_vel : 0.0;
        const double candidate_step = candidate - line.last_rejected_yaw;
        const bool matches_line_slope =
            std::abs(candidate_step - line.velocity * dt) < kSpikeGate;
        const bool matches_target_slope =
            std::abs(candidate_step - reference_velocity * dt) < kSpikeGate;
        const bool consistent =
            line.rejected_count > 0 &&
            (tx_follow_rate_rad_s_ == 0.0 ||
             residual * line.last_rejected_residual > 0.0) &&
            (matches_line_slope || matches_target_slope);
        const double previous_rejected_yaw = line.last_rejected_yaw;
        line.rejected_count = consistent ? line.rejected_count + 1 : 1;
        line.last_rejected_yaw = candidate;
        line.last_rejected_residual = residual;
        stable_preview =
            preview_candidate &&
            line.preview_switch_id == plan.preview_switch_id &&
            line.rejected_count >= 2;
        if (tx_follow_rate_rad_s_ > 0.0 && line.rejected_count >= 2) {
            // 首帧异常仍拒绝；持续同向变化按真实帧间隔限速跟随。
            // 当目标本身高速同向运动时保留目标基线速度，并同步更新直线斜率以防追上后回弹。
            const double error_to_candidate = candidate - line.yaw;
            const bool moving_with_target =
                error_to_candidate * reference_velocity > 0.0;
            const double effective_rate = tx_follow_rate_rad_s_ +
                (moving_with_target ? std::abs(reference_velocity) : 0.0);
            const double max_step = effective_rate * dt;
            output = line.yaw + std::clamp(
                error_to_candidate, -max_step, max_step);
            if (plan.command_target_yaw_reference_valid &&
                std::isfinite(plan.command_target_yaw_vel)) {
                line.velocity = plan.command_target_yaw_vel;
            } else {
                const double observed_velocity =
                    (candidate - previous_rejected_yaw) / dt;
                if (std::isfinite(observed_velocity)) {
                    line.velocity = std::clamp(
                        observed_velocity, -effective_rate, effective_rate);
                }
            }
        } else if (tx_follow_rate_rad_s_ == 0.0 && line.rejected_count >= 3) {
            output += std::clamp(residual, -kRecoveryStep, kRecoveryStep);
        }
        plan.tx_yaw_spike_suppressed =
            tx_follow_rate_rad_s_ == 0.0 || line.rejected_count < 2;
    } else {
        line.rejected_count = 0;
        if (plan.command_target_yaw_reference_valid &&
            std::isfinite(plan.command_target_yaw_vel)) {
            // 有解析目标角速度参考时按真实帧间隔融合位置与速度前馈，
            // 消除 60 Hz 或高速小陀螺下的二阶曲率滞后，避免直跟段长期卡在 fire_thresh_ 之外。
            constexpr double kPositionTauSeconds = 0.010;
            constexpr double kVelocityTauSeconds = 0.015;
            const double pos_gain = std::max(
                kPositionGain, -std::expm1(-dt / kPositionTauSeconds));
            const double vel_blend = -std::expm1(-dt / kVelocityTauSeconds);
            output += pos_gain * residual;
            line.velocity +=
                vel_blend * (plan.command_target_yaw_vel - line.velocity) +
                kVelocityGain * residual / dt;
        } else {
            // 小偏差缓慢修正位置和斜率，使斜边接近直线而仍能跟随速度变化。
            output += kPositionGain * residual;
            line.velocity += kVelocityGain * residual / dt;
        }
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
    plan.tx_execution_path = TxExecutionPath::direct_tracking;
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
    std::chrono::steady_clock::time_point preview_origin,
    const TxSettlingReference * settling_reference)
{
    prepare_tx_yaw(
        plan, target_generation, armor_id, now, switch_preview,
        preview_origin, &feedback, true, settling_reference);
    plan.control = plan.control && plan.tx_yaw_valid;
    if (!plan.control) {
        plan.fire = false;
        return;
    }
    // 主 MPC 的参考残差只是诊断；控制和开火必须以最终 TX 角为准。
    plan.fire_reference_error_rad = std::hypot(
        tools::limit_rad(plan.command_target_yaw - plan.tx_yaw),
        plan.command_target_pitch - plan.pitch);
    plan.fire_pitch_output_valid = plan.pitch_solver_status == 0 &&
        std::isfinite(plan.pitch) && std::isfinite(plan.pitch_vel) &&
        std::isfinite(plan.pitch_acc);

    // direct_tracking 每帧沿用有效 TX 轨迹，不调用 TX MPC；MPC 路径则要求本帧成功收敛。
    switch (plan.tx_execution_path) {
      case TxExecutionPath::direct_tracking:
        plan.fire_tx_execution_valid = plan.tx_yaw_valid;
        break;
      case TxExecutionPath::mpc_converged:
        plan.fire_tx_execution_valid = plan.tx_yaw_valid &&
            plan.tx_mpc_valid && plan.tx_mpc_action_finite &&
            plan.tx_mpc_solver_converged && plan.tx_mpc_solver_status == 0;
        break;
      default:
        // 初始化、未收敛控制及非有限回退均不作为开火所依据的 TX 轨迹。
        plan.fire_tx_execution_valid = false;
        break;
    }

    const bool target_reference_valid =
        plan.command_target_yaw_reference_valid &&
        std::isfinite(plan.command_target_yaw) &&
        std::isfinite(plan.command_target_yaw_vel) &&
        std::isfinite(plan.command_target_pitch) &&
        std::isfinite(plan.command_target_pitch_vel) &&
        std::isfinite(plan.command_target_pitch_acc);
    const bool tx_output_finite = plan.tx_yaw_valid &&
        std::isfinite(plan.tx_yaw) &&
        std::isfinite(plan.tx_yaw_vel_rad_s) &&
        std::isfinite(plan.tx_yaw_acc_rad_s2);
    plan.fire_tx_reference_clear =
        !plan.tx_yaw_spike_suppressed &&
        std::isfinite(plan.tx_preview_advance_yaw) &&
        std::abs(plan.tx_preview_advance_yaw) <= 1e-6 &&
        std::isfinite(plan.tx_to_raw_error_rad) &&
        plan.tx_to_raw_error_rad < fire_thresh_;

    constexpr double kDegToRad = 3.14159265358979323846 / 180.0;
    constexpr double kAdaptiveMinRad = 0.25 * kDegToRad;
    constexpr double kAdaptiveMaxRad = 2.5 * kDegToRad;
    auto resolve_feedback_tol = [&](double fixed_rad, double armor_half_rad) {
        double tol = fixed_rad;
        if (fire_feedback_armor_width_ratio_ > 0.0 &&
            std::isfinite(armor_half_rad) && armor_half_rad > 0.0) {
            const double adaptive = std::clamp(
                fire_feedback_armor_width_ratio_ * armor_half_rad,
                kAdaptiveMinRad, kAdaptiveMaxRad);
            tol = tol > 0.0 ? std::min(tol, adaptive) : adaptive;
        }
        return tol;
    };
    const double eff_yaw_tol_rad = resolve_feedback_tol(
        fire_feedback_yaw_tolerance_rad_, plan.fire_feedback_armor_half_width_rad);
    const double eff_pitch_tol_rad = resolve_feedback_tol(
        fire_feedback_pitch_tolerance_rad_, plan.fire_feedback_armor_half_height_rad);
    plan.fire_feedback_yaw_tolerance_rad = eff_yaw_tol_rad;
    plan.fire_feedback_pitch_tolerance_rad = eff_pitch_tol_rad;

    bool feedback_aligned = true;
    if (fire_feedback_alignment_enabled_) {
        if (eff_yaw_tol_rad > 0.0) {
            feedback_aligned = feedback_aligned &&
                plan.feedback_alignment_valid &&
                std::isfinite(plan.feedback_yaw_error_rad) &&
                std::abs(plan.feedback_yaw_error_rad) <= eff_yaw_tol_rad;
            if (feedback_aligned && fire_feedback_lead_ms_ > 0.0 &&
                std::isfinite(plan.command_target_yaw_vel) &&
                std::isfinite(feedback.yaw_vel)) {
                // 前推校验出膛时刻反馈误差：拦住换板超调高速掠过中心（|rxVy - tgtVy| 很大）时的第 1 发飞弹，
                // 同向稳态跟板（含 12 rad/s 高速陀螺）因速度差小不受影响。
                const double projected_yaw_err =
                    plan.feedback_yaw_error_rad +
                    (static_cast<double>(plan.command_target_yaw_vel) - feedback.yaw_vel) *
                        (fire_feedback_lead_ms_ * 1e-3);
                feedback_aligned =
                    std::isfinite(projected_yaw_err) &&
                    std::abs(projected_yaw_err) <= eff_yaw_tol_rad;
            }
        }
        if (eff_pitch_tol_rad > 0.0) {
            feedback_aligned = feedback_aligned &&
                plan.feedback_alignment_valid &&
                std::isfinite(plan.feedback_pitch_error_rad) &&
                std::abs(plan.feedback_pitch_error_rad) <= eff_pitch_tol_rad;
        }
    }
    plan.fire_feedback_aligned = feedback_aligned;

    constexpr double kPlannerTargetStepMs = 2.0 * DT * 1000.0;
    const double base_stop_window_ms = fire_allow_preview_switch_
        ? kPlannerTargetStepMs
        : (switch_preview_tx_enabled_
               ? static_cast<double>(tx_replay_options_.preview_window_steps) * DT * 1000.0
               : 0.0);
    const double pre_switch_stop_ms = base_stop_window_ms + fire_stop_lead_ms_;
    plan.fire_pre_switch_clear =
        !(fire_stop_lead_ms_ > 0.0 &&
          plan.preview_switch_step >= 1 &&
          static_cast<double>(plan.preview_switch_step) * DT * 1000.0 <=
              pre_switch_stop_ms + 1e-6);

    const bool tx_phase_ready =
        plan.tx_timeline_phase == 0 || plan.tx_settling_exited;
    // 允许预览换板前半段续射：因云台存在响应延迟，tx_phase==1 前半段真实枪管仍稳稳指向旧板；
    // 必须同时满足目标板未切换、真实反馈在装甲板门限内、TX MPC 有限以及 Pitch 锁稳。
    const bool feedback_gate_ready_for_mpc_fire =
        !fire_feedback_alignment_enabled_ ||
        (eff_yaw_tol_rad > 0.0 && plan.feedback_alignment_valid);
    const bool preview_switch_fire_allowed =
        fire_allow_preview_switch_ &&
        plan.tx_timeline_phase == 1 &&
        !plan.tx_yaw_spike_suppressed &&
        feedback_gate_ready_for_mpc_fire &&
        (plan.tx_execution_path == TxExecutionPath::mpc_converged ||
         plan.tx_execution_path == TxExecutionPath::mpc_unconverged_finite) &&
        plan.tx_mpc_action_finite &&
        std::isfinite(plan.command_target_pitch - plan.pitch) &&
        std::abs(plan.command_target_pitch - plan.pitch) < fire_thresh_;
    const bool continuous_mpc_fire_allowed =
        tx_continuous_mpc_enabled_ &&
        !plan.tx_yaw_spike_suppressed &&
        feedback_gate_ready_for_mpc_fire &&
        (plan.tx_execution_path == TxExecutionPath::mpc_converged ||
         plan.tx_execution_path == TxExecutionPath::mpc_unconverged_finite) &&
        plan.tx_mpc_action_finite &&
        std::isfinite(plan.command_target_pitch - plan.pitch) &&
        std::abs(plan.command_target_pitch - plan.pitch) < fire_thresh_ &&
        (plan.tx_timeline_phase == 0 ||
         (plan.tx_timeline_phase == 1 && fire_allow_preview_switch_) ||
         (plan.tx_timeline_phase == 2 &&
          std::isfinite(plan.tx_to_raw_error_rad) &&
          plan.tx_to_raw_error_rad <= std::max(fire_thresh_, eff_yaw_tol_rad)));
    const bool normal_tracking_fire_ready =
        tx_phase_ready &&
        plan.fire_tx_execution_valid && plan.fire_tx_reference_clear &&
        std::isfinite(plan.fire_reference_error_rad) &&
        plan.fire_reference_error_rad < fire_thresh_;

    // 开火资格绑定实际 TX Yaw 执行路径、Pitch 求解结果、当帧目标-反馈对准以及换板前提前停火门控。
    plan.fire = plan.control && plan.fire_pitch_output_valid &&
        target_reference_valid && tx_output_finite &&
        plan.fire_feedback_aligned && plan.fire_pre_switch_clear &&
        plan.planner_target_armor_id == armor_id &&
        (normal_tracking_fire_ready || preview_switch_fire_allowed ||
         continuous_mpc_fire_allowed);

    // 换板 Pitch 提前起跑（放在 plan.fire 判定之后）：
    // 1. 仅在已经停火 (!plan.fire) 且确实处于“离开当前板”阶段时生效：
    //    - plan.tx_timeline_phase == 1（Yaw 已进入换板预览过渡），或
    //    - plan.tx_timeline_phase == 0 && !plan.fire_pre_switch_clear（板尾提前停火门控已触发）；
    //    绝不在刚落地新板的 ph==2 落稳期或板中未对准时抢跳下下块板（避免 12 rad/s 每板 130 ms 时
    //    刚切上新板就在 psw=8~9 处把 txP 反向甩回下下块板形成尖刺）；
    // 2. 满足上述条件且距换板 <= tx_pitch_switch_preview_ms_（或 ph==1）时，
    //    直接将下发 plan.pitch 提前切向新板在换板时刻的目标高度，为较慢的 Pitch 环抢出响应时间；
    // 3. 不修改 plan.feedback_pitch_error_rad，保持反馈误差与开火门控口径纯净。
    plan.tx_pitch_preview_active = false;
    const bool leaving_current_plate_for_pitch =
        plan.tx_timeline_phase == 1 ||
        (plan.tx_timeline_phase == 0 && !plan.fire_pre_switch_clear);
    if (tx_pitch_switch_preview_ms_ > 0.0 && !plan.fire &&
        leaving_current_plate_for_pitch &&
        switch_preview != nullptr && switch_preview->valid &&
        switch_preview->switch_step >= 1 && switch_preview->switch_step < HORIZON) {
        const double elapsed_ms =
            (preview_origin != std::chrono::steady_clock::time_point{})
              ? std::max(
                  0.0,
                  std::chrono::duration<double>(now - preview_origin).count() * 1000.0)
              : 0.0;
        const double remaining_to_switch_ms =
            static_cast<double>(switch_preview->switch_step) * DT * 1000.0 - elapsed_ms;
        if (plan.tx_timeline_phase == 1 ||
            (remaining_to_switch_ms >= 0.0 &&
             remaining_to_switch_ms <= tx_pitch_switch_preview_ms_ + 1e-6)) {
            const auto target_step = static_cast<std::size_t>(switch_preview->switch_step);
            const double preview_pitch = switch_preview->pitch_rad[target_step];
            const double preview_pitch_vel = switch_preview->pitch_vel_rad_s[target_step];
            if (std::isfinite(preview_pitch)) {
                plan.pitch = static_cast<float>(preview_pitch);
                if (std::isfinite(preview_pitch_vel)) {
                    plan.pitch_vel = static_cast<float>(preview_pitch_vel);
                }
                plan.pitch_acc = 0.0F;
                plan.tx_pitch_preview_active = true;
            }
        }
    }

    // 开环 Yaw->Pitch 抗耦合前馈放在开火门控之后叠加：
    // 1. 不污染 plan.feedback_pitch_error_rad 与 command_target_pitch - pitch 门控；
    // 2. 纯开环吃 Yaw 追踪差 (tx_yaw - feedback.yaw)，不会引入 Pitch 闭环自激；
    // 3. 右手系 pitch 向下为正：正增益下 tx_yaw > feedback.yaw 时增大 plan.pitch（压低枪口）抵消上甩。
    plan.tx_yaw_to_pitch_ff_rad = 0.0F;
    if (!plan.control || !plan.tx_yaw_valid ||
        !std::isfinite(plan.tx_yaw) || !std::isfinite(feedback.yaw) ||
        !std::isfinite(plan.pitch)) {
        tx_yaw_to_pitch_ff_history_.clear();
        tx_yaw_to_pitch_ff_generation_ = 0;
        return;
    }
    if (tx_yaw_to_pitch_ff_gain_ == 0.0 || tx_yaw_to_pitch_ff_max_rad_ <= 0.0) {
        return;
    }
    if (target_generation != tx_yaw_to_pitch_ff_generation_ ||
        (!tx_yaw_to_pitch_ff_history_.empty() &&
         now < tx_yaw_to_pitch_ff_history_.back().time)) {
        tx_yaw_to_pitch_ff_history_.clear();
        tx_yaw_to_pitch_ff_generation_ = target_generation;
    }
    const double yaw_err_rad =
        tools::limit_rad(static_cast<double>(plan.tx_yaw) - feedback.yaw);
    if (!tx_yaw_to_pitch_ff_history_.empty() &&
        now == tx_yaw_to_pitch_ff_history_.back().time) {
        tx_yaw_to_pitch_ff_history_.back().yaw_err_rad = yaw_err_rad;
    } else {
        tx_yaw_to_pitch_ff_history_.push_back(YawToPitchFfSample{now, yaw_err_rad});
    }
    const auto delay_us = std::chrono::microseconds(
        static_cast<std::int64_t>(std::llround(tx_yaw_to_pitch_ff_delay_ms_ * 1000.0)));
    const auto keep_after = now - std::chrono::milliseconds(200);
    while (tx_yaw_to_pitch_ff_history_.size() > 2 &&
           tx_yaw_to_pitch_ff_history_[1].time < keep_after) {
        tx_yaw_to_pitch_ff_history_.pop_front();
    }

    double delayed_yaw_err_rad = 0.0;
    if (delay_us.count() <= 0) {
        delayed_yaw_err_rad = yaw_err_rad;
    } else {
        const auto query_time = now - delay_us;
        if (tx_yaw_to_pitch_ff_history_.front().time <= query_time) {
            for (std::size_t i = 1; i < tx_yaw_to_pitch_ff_history_.size(); ++i) {
                const auto & prev = tx_yaw_to_pitch_ff_history_[i - 1];
                const auto & curr = tx_yaw_to_pitch_ff_history_[i];
                if (curr.time >= query_time) {
                    const double span_s =
                        std::chrono::duration<double>(curr.time - prev.time).count();
                    if (span_s > 1e-9) {
                        const double alpha = std::clamp(
                            std::chrono::duration<double>(query_time - prev.time).count() / span_s,
                            0.0, 1.0);
                        delayed_yaw_err_rad =
                            prev.yaw_err_rad + alpha * (curr.yaw_err_rad - prev.yaw_err_rad);
                    } else {
                        delayed_yaw_err_rad = curr.yaw_err_rad;
                    }
                    break;
                }
            }
        }
    }

    const double ff_rad = std::clamp(
        tx_yaw_to_pitch_ff_gain_ * delayed_yaw_err_rad,
        -tx_yaw_to_pitch_ff_max_rad_,
        tx_yaw_to_pitch_ff_max_rad_);
    plan.tx_yaw_to_pitch_ff_rad = static_cast<float>(ff_rad);
    plan.pitch += plan.tx_yaw_to_pitch_ff_rad;
}

Plan Planner::plan(Target target, double bullet_speed)
{
  if (yaw_solver_ == nullptr) {
    throw std::logic_error(
      "legacy Planner::plan requires the main Yaw solver; use the reference-path overload");
  }
  constexpr int kPlannerSwitchSettledFrames = 2;
  std::array<int, HORIZON> selected_armor_ids;
  selected_armor_ids.fill(-1);

  // 0. Check bullet speed
  if (bullet_speed < 10 || bullet_speed > 25) {
    bullet_speed = 22;
  }

    // 先把目标外推到云台响应时刻，再叠加弹丸飞行时间；原版运行入口此前未使用该配置。
    const double response_lead_s = gimbal_response_delay_ms_ / 1000.0;
    target.predict_state_only(response_lead_s);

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
    bullet_speed, min_dist, xyz.z() - barrel_z_offset_m_, ballistic_resistance_, ballistic_gravity_);
  target.predict_state_only(bullet_traj.fly_time);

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
  std::vector<MainMpcAdmmIterationRecord> yaw_iteration_trace;
  MainMpcAdmmTraceContext yaw_trace_context{yaw_solver_, &yaw_iteration_trace};
  if (main_mpc_iteration_trace_enabled_) {
    tiny_set_iteration_callback(
      yaw_solver_, collect_main_mpc_admm_iteration, &yaw_trace_context);
  }
  const int yaw_status = tiny_solve(yaw_solver_);
  if (main_mpc_iteration_trace_enabled_) {
    tiny_set_iteration_callback(yaw_solver_, nullptr, nullptr);
  }

  // 4. Solve pitch
  x0 << traj(2, 0), traj(3, 0);
  tiny_set_x0(pitch_solver_, x0);

  pitch_solver_->work->Xref = traj.block(2, 0, 2, HORIZON);
  std::vector<MainMpcAdmmIterationRecord> pitch_iteration_trace;
  MainMpcAdmmTraceContext pitch_trace_context{pitch_solver_, &pitch_iteration_trace};
  if (main_mpc_iteration_trace_enabled_) {
    tiny_set_iteration_callback(
      pitch_solver_, collect_main_mpc_admm_iteration, &pitch_trace_context);
  }
  const int pitch_status = tiny_solve(pitch_solver_);
  if (main_mpc_iteration_trace_enabled_) {
    tiny_set_iteration_callback(pitch_solver_, nullptr, nullptr);
  }

  Plan plan{};
  plan.yaw_admm_iteration_trace = std::move(yaw_iteration_trace);
  plan.pitch_admm_iteration_trace = std::move(pitch_iteration_trace);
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
  plan.main_yaw_solver_present = true;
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
  if (yaw_solver_ == nullptr) return {false};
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
      bullet_speed, distance, xyz.z() - barrel_z_offset_m_, ballistic_resistance_, ballistic_gravity_);
    if (flight.unsolvable || !std::isfinite(flight.fly_time)) return {false};
    target.predict_state_only(flight.fly_time);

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
    result.main_yaw_solver_present = true;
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
    cursor.predict_state_only(-DT * (HALF_HORIZON + 1));
    bool valid = true;
    for (int i = 0; i < HORIZON + 2; ++i) {
      const auto choice = preview_aimer.preview_aim_point(cursor, preview_lock_id);
      if (!choice.valid || choice.armor_id < 0 ||
          choice.armor_id >= armor_count) {
        valid = false;
        break;
      }
      candidate_ids[i] = choice.armor_id;
      cursor.predict_state_only(DT);
    }
    if (!valid || candidate_ids[HALF_HORIZON + 1] != armor_id) continue;
    if (selected_ids && *selected_ids != candidate_ids) return std::nullopt;
    selected_ids = candidate_ids;
  }
  if (!selected_ids) return std::nullopt;

  std::array<Eigen::Vector2d, HORIZON + 2> angles;
  Target cursor = target;
  cursor.predict_state_only(-DT * (HALF_HORIZON + 1));
  for (int i = 0; i < HORIZON + 2; ++i) {
    angles[i] = aim(cursor, bullet_speed, (*selected_ids)[i]);
    cursor.predict_state_only(DT);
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
  if (planner_mode_ == PlannerMode::tx_pitch_only) {
    const auto armors = target.armor_xyza_list();
    if (!armor_id || *armor_id < 0 || preview_aimer == nullptr ||
        static_cast<std::size_t>(*armor_id) >= armors.size()) {
      return {false};
    }
  }
  if (switch_preview) *switch_preview = {};
  // 单次离线设置在本次 plan() 消耗，避免异常输入将对照误带到后续帧。
  const double alternate_bound = std::exchange(
    main_yaw_bound_comparison_limit_rad_s2_, 0.0);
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
  target.predict_state_only(extra_lead_ms / 1000.0);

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
    bullet_speed, min_dist, nearest_xyz.z() - barrel_z_offset_m_, ballistic_resistance_, ballistic_gravity_);
  if (flight.unsolvable || !std::isfinite(flight.fly_time)) return {false};
  target.predict_state_only(flight.fly_time);
  fire_target.predict_state_only(flight.fly_time);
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
        switch_preview->pitch_rad[step] = traj(2, step);
        switch_preview->pitch_vel_rad_s[step] = traj(3, step);
      }
    }
    Eigen::Vector2d yaw_x0(tools::limit_rad(state.yaw - yaw0), state.yaw_vel);
    Eigen::Vector2d pitch_x0(traj(2, 0), traj(3, 0));
    // yaw 保留反馈初态以诊断云台跟踪；pitch 从目标轨迹起算，避免短前视输出被反馈角锁住。
    // 反馈 pitch 仍单独用于开火对准门，不参与 pitch MPC 的轨迹初态。
    const bool skip_main_yaw =
      planner_mode_ == PlannerMode::tx_pitch_only ||
      main_yaw_solver_skipped_for_replay_;
    const double not_available = std::numeric_limits<double>::quiet_NaN();
    int yaw_status = skip_main_yaw ? kMainYawSkippedStatus : -1;
    if (!skip_main_yaw) {
      if (tiny_set_x0(yaw_solver_, yaw_x0) != 0) return {false};
      yaw_solver_->work->Xref = traj.block(0, 0, 2, HORIZON);
    }
    std::vector<MainMpcAdmmIterationRecord> yaw_iteration_trace;
    double yaw_solver_elapsed_us = 0.0;
    std::optional<MainYawMpcIterationComparison> yaw_iteration_comparison;
    std::optional<MainYawMpcBoundComparison> yaw_bound_comparison;
    std::optional<MainYawMpcRhoSweepRecord> yaw_rho_sweep;
    if (skip_main_yaw) {
      // B 组保持 -2 状态，不触碰主 Yaw 求解器的热启动工作区。
    } else if (!main_yaw_rho_sweep_for_replay_.empty()) {
      constexpr int kRhoSweepMaxIterations = 120;
      const auto initial_snapshot = snapshot_main_yaw_solver(yaw_solver_);
      const double baseline_rho = initial_snapshot.cache.rho;
      const double expected_rho = main_yaw_rho_stateful_initialized_
        ? main_yaw_rho_stateful_for_replay_ : 1.0;
      if (alternate_bound > 0.0 || main_yaw_iteration_comparison_limit_ > 0 ||
          initial_snapshot.settings.adaptive_rho != 0 ||
          initial_snapshot.work.first_step_model_enabled != 0 ||
          !std::isfinite(baseline_rho) || baseline_rho <= 0.0 ||
          std::abs(baseline_rho - expected_rho) > 1e-12) {
        throw std::runtime_error(
          "main Yaw rho sweep requires the expected fixed rho, standard model, "
          "and no other solver comparison");
      }

      // tiny_setup() stores Q/R with one rho already added. Recover the raw cost,
      // then rebuild the cache from raw Q/R so Riccati receives exactly one rho.
      const tinyVector raw_Q =
        (initial_snapshot.work.Q.array() - baseline_rho).matrix();
      const tinyVector raw_R =
        (initial_snapshot.work.R.array() - baseline_rho).matrix();
      if (!raw_Q.allFinite() || !raw_R.allFinite() ||
          rebuild_main_yaw_cache_for_rho(
            yaw_solver_, raw_Q, raw_R, baseline_rho) != 0) {
        throw std::runtime_error("failed to rebuild corrected rho=1 Riccati cache");
      }

      const auto common_snapshot = snapshot_main_yaw_solver(yaw_solver_);
      MainYawMpcRhoSweepRecord sweep;
      sweep.shared_problem = main_yaw_problem_snapshot(
        yaw_solver_, kRhoSweepMaxIterations);
      sweep.baseline_rho = baseline_rho;
      sweep.stateful_rho = main_yaw_rho_stateful_for_replay_;
      sweep.max_iterations = kRhoSweepMaxIterations;
      sweep.raw_Q_diagonal = vector_values(raw_Q);
      sweep.raw_R_diagonal = vector_values(raw_R);
      sweep.candidates.reserve(main_yaw_rho_sweep_for_replay_.size());

      std::optional<MainYawTinySnapshot> stateful_result_snapshot;
      int stateful_status = -1;
      double stateful_elapsed_us = 0.0;
      std::vector<MainMpcAdmmIterationRecord> stateful_iteration_trace;
      for (const double rho : main_yaw_rho_sweep_for_replay_) {
        restore_main_yaw_solver(yaw_solver_, common_snapshot);

        MainYawMpcRhoCandidateRecord candidate;
        candidate.rho = rho;
        candidate.dual_warm_start_scale = baseline_rho / rho;
        scale_main_yaw_dual_variables(
          *yaw_solver_->work, candidate.dual_warm_start_scale);
        if (rebuild_main_yaw_cache_for_rho(
              yaw_solver_, raw_Q, raw_R, rho) != 0) {
          throw std::runtime_error("failed to rebuild candidate Riccati cache");
        }
        if (!std::isfinite(yaw_solver_->cache->rho) ||
            std::abs(yaw_solver_->cache->rho - rho) > 1e-12) {
          throw std::runtime_error("candidate Riccati cache rho mismatch");
        }
        // Re-form the linear terms using this candidate's rho-scaled duals and cache.
        update_linear_cost(yaw_solver_);

        candidate.workspace_Q_diagonal = vector_values(yaw_solver_->work->Q);
        candidate.workspace_R_diagonal = vector_values(yaw_solver_->work->R);
        candidate.riccati_Q_diagonal.reserve(
          static_cast<std::size_t>(raw_Q.size()));
        candidate.riccati_R_diagonal.reserve(
          static_cast<std::size_t>(raw_R.size()));
        for (Eigen::Index index = 0; index < raw_Q.size(); ++index) {
          candidate.riccati_Q_diagonal.push_back(raw_Q(index) + rho);
        }
        for (Eigen::Index index = 0; index < raw_R.size(); ++index) {
          candidate.riccati_R_diagonal.push_back(raw_R(index) + rho);
        }
        candidate.trial = run_main_yaw_trial(
          yaw_solver_, kRhoSweepMaxIterations, yaw0,
          common_snapshot.iteration_callback,
          common_snapshot.iteration_context);

        if (std::abs(rho - main_yaw_rho_stateful_for_replay_) < 1e-12) {
          stateful_status = candidate.trial.solver_status;
          stateful_elapsed_us = candidate.trial.elapsed_us;
          stateful_iteration_trace = candidate.trial.iteration_trace;
          // 下一帧沿用所选 rho 的完整 ADMM 状态，避免回退到 rho=1 分支。
          stateful_result_snapshot = snapshot_main_yaw_solver(yaw_solver_);
        }
        sweep.candidates.push_back(std::move(candidate));
      }
      if (!stateful_result_snapshot) {
        throw std::runtime_error("rho sweep did not produce its stateful candidate");
      }
      restore_main_yaw_solver(yaw_solver_, *stateful_result_snapshot);
      if (!std::isfinite(yaw_solver_->cache->rho) ||
          std::abs(yaw_solver_->cache->rho -
              main_yaw_rho_stateful_for_replay_) > 1e-12) {
        throw std::runtime_error("restored stateful Riccati cache rho mismatch");
      }
      main_yaw_rho_stateful_initialized_ = true;
      yaw_status = stateful_status;
      yaw_solver_elapsed_us = stateful_elapsed_us;
      yaw_iteration_trace = std::move(stateful_iteration_trace);
      yaw_rho_sweep = std::move(sweep);
    } else if (alternate_bound > 0.0) {
      // 输入边界只存于 Workspace；模型、Q/R 与 rho 不变，因此沿用同一 Riccati Cache。
      const auto initial_snapshot = snapshot_main_yaw_solver(yaw_solver_);
      const double baseline_lower = initial_snapshot.work.u_min.minCoeff();
      const double baseline_upper = initial_snapshot.work.u_max.maxCoeff();
      if (!std::isfinite(baseline_lower) || !std::isfinite(baseline_upper) ||
          baseline_lower >= 0.0 || baseline_upper <= 0.0 ||
          std::abs(baseline_lower + baseline_upper) > 1e-9 ||
          (initial_snapshot.work.u_min.array() - baseline_lower).abs().maxCoeff() > 1e-9 ||
          (initial_snapshot.work.u_max.array() - baseline_upper).abs().maxCoeff() > 1e-9) {
        throw std::runtime_error(
          "main Yaw bound comparison requires uniform symmetric finite input bounds");
      }
      MainYawMpcBoundComparison comparison;
      comparison.shared_problem = main_yaw_problem_snapshot(
        yaw_solver_, initial_snapshot.settings.max_iter);
      comparison.baseline_acceleration_bound_rad_s2 = baseline_upper;
      comparison.alternate_acceleration_bound_rad_s2 = alternate_bound;
      comparison.baseline = run_main_yaw_trial(
        yaw_solver_, initial_snapshot.settings.max_iter, yaw0,
        initial_snapshot.iteration_callback, initial_snapshot.iteration_context);
      const auto baseline_snapshot = snapshot_main_yaw_solver(yaw_solver_);

      restore_main_yaw_solver(yaw_solver_, initial_snapshot);
      auto alternate_u_min = initial_snapshot.work.u_min;
      auto alternate_u_max = initial_snapshot.work.u_max;
      alternate_u_min.setConstant(-alternate_bound);
      alternate_u_max.setConstant(alternate_bound);
      if (tiny_set_bound_constraints(
            yaw_solver_, initial_snapshot.work.x_min, initial_snapshot.work.x_max,
            alternate_u_min, alternate_u_max) != 0) {
        throw std::runtime_error("failed to install alternate main Yaw bounds");
      }
      comparison.alternate = run_main_yaw_trial(
        yaw_solver_, initial_snapshot.settings.max_iter, yaw0,
        initial_snapshot.iteration_callback, initial_snapshot.iteration_context);
      restore_main_yaw_solver(yaw_solver_, baseline_snapshot);

      yaw_status = comparison.baseline.solver_status;
      yaw_solver_elapsed_us = comparison.baseline.elapsed_us;
      yaw_iteration_trace = comparison.baseline.iteration_trace;
      yaw_bound_comparison = std::move(comparison);
      main_yaw_iteration_comparison_limit_ = 0;
    } else if (main_yaw_iteration_comparison_limit_ > 0) {
      // 两次求解从完整相同快照起步，只改变 max_iter；随后恢复 60 次分支状态。
      const auto initial_snapshot = snapshot_main_yaw_solver(yaw_solver_);
      MainYawMpcIterationComparison comparison;
      comparison.shared_problem = main_yaw_problem_snapshot(
        yaw_solver_, initial_snapshot.settings.max_iter);
      comparison.baseline = run_main_yaw_trial(
        yaw_solver_, initial_snapshot.settings.max_iter, yaw0,
        initial_snapshot.iteration_callback, initial_snapshot.iteration_context);
      const auto baseline_snapshot = snapshot_main_yaw_solver(yaw_solver_);

      restore_main_yaw_solver(yaw_solver_, initial_snapshot);
      comparison.extended = run_main_yaw_trial(
        yaw_solver_, main_yaw_iteration_comparison_limit_, yaw0,
        initial_snapshot.iteration_callback, initial_snapshot.iteration_context);
      restore_main_yaw_solver(yaw_solver_, baseline_snapshot);

      yaw_status = comparison.baseline.solver_status;
      yaw_solver_elapsed_us = comparison.baseline.elapsed_us;
      yaw_iteration_trace = comparison.baseline.iteration_trace;
      yaw_iteration_comparison = std::move(comparison);
      main_yaw_iteration_comparison_limit_ = 0;
    } else {
      MainMpcAdmmTraceContext yaw_trace_context{
        yaw_solver_, &yaw_iteration_trace, false};
      if (main_mpc_iteration_trace_enabled_) {
        tiny_set_iteration_callback(
          yaw_solver_, collect_main_mpc_admm_iteration, &yaw_trace_context);
      }
      const auto yaw_solve_start = std::chrono::steady_clock::now();
      yaw_status = tiny_solve(yaw_solver_);
      yaw_solver_elapsed_us = std::chrono::duration<double, std::micro>(
        std::chrono::steady_clock::now() - yaw_solve_start).count();
      if (main_mpc_iteration_trace_enabled_) {
        tiny_set_iteration_callback(yaw_solver_, nullptr, nullptr);
      }
    }
    if (tiny_set_x0(pitch_solver_, pitch_x0) != 0) return {false};
    pitch_solver_->work->Xref = traj.block(2, 0, 2, HORIZON);
    std::vector<MainMpcAdmmIterationRecord> pitch_iteration_trace;
    MainMpcAdmmTraceContext pitch_trace_context{pitch_solver_, &pitch_iteration_trace};
    if (main_mpc_iteration_trace_enabled_) {
      tiny_set_iteration_callback(
        pitch_solver_, collect_main_mpc_admm_iteration, &pitch_trace_context);
    }
    const int pitch_status = tiny_solve(pitch_solver_);
    if (main_mpc_iteration_trace_enabled_) {
      tiny_set_iteration_callback(pitch_solver_, nullptr, nullptr);
    }

    // 第 2 步对应规划后 20 ms；A 的位置更新不含同一步加速度，取第 1 步无法响应新目标。
    constexpr int next_step = 2;
    constexpr int diagnostic_step = 10;
    Plan plan{};
    plan.yaw_admm_iteration_trace = std::move(yaw_iteration_trace);
    plan.yaw_solver_elapsed_us = yaw_solver_elapsed_us;
    plan.main_yaw_iteration_comparison = std::move(yaw_iteration_comparison);
    plan.main_yaw_bound_comparison = std::move(yaw_bound_comparison);
    plan.main_yaw_rho_sweep = std::move(yaw_rho_sweep);
    if (!skip_main_yaw && main_yaw_constraint_trace_enabled_) {
      plan.main_yaw_input_constraint_trace =
        capture_main_yaw_input_constraints(yaw_solver_);
    }
    plan.pitch_admm_iteration_trace = std::move(pitch_iteration_trace);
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
    if (std::isfinite(min_dist) && min_dist > 0.1) {
      const double armor_half_width_m =
        target.armor_type == ArmorType::big ? 0.115 : 0.0675;
      constexpr double kArmorHalfHeightM = 0.0625;
      plan.fire_feedback_armor_half_width_rad =
        std::atan2(armor_half_width_m, min_dist);
      plan.fire_feedback_armor_half_height_rad =
        std::atan2(kArmorHalfHeightM, min_dist);
    }
    plan.preview_switch_step = preview_switch_step;
    plan.preview_switch_id = preview_switch_id;
    plan.yaw_solver_status = yaw_status;
    plan.pitch_solver_status = pitch_status;
    plan.main_yaw_solver_present = yaw_solver_ != nullptr;
    plan.main_yaw_solver_skipped = skip_main_yaw;
    plan.main_yaw_solver_skipped_for_replay =
      main_yaw_solver_skipped_for_replay_;
    plan.yaw_solver_iterations = skip_main_yaw ? 0 : yaw_solver_->solution->iter;
    plan.pitch_solver_iterations = pitch_solver_->solution->iter;
    // TinyMPC 的状态/输入残差分别计算，记录较大者，便于定位未收敛的轴。
    plan.yaw_primal_residual_max = skip_main_yaw ? not_available : std::max(
      yaw_solver_->work->primal_residual_state,
      yaw_solver_->work->primal_residual_input);
    plan.yaw_dual_residual_max = skip_main_yaw ? not_available : std::max(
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
    plan.command_target_yaw_reference_valid =
      std::isfinite(plan.command_target_yaw) &&
      std::isfinite(plan.command_target_yaw_vel);
    plan.target_yaw_100ms = tools::limit_rad(traj(0, diagnostic_step) + yaw0);
    plan.target_pitch_100ms = traj(2, diagnostic_step);
    plan.yaw = skip_main_yaw ? not_available
      : tools::limit_rad(yaw_solver_->work->x(0, next_step) + yaw0);
    plan.yaw_100ms = skip_main_yaw ? not_available
      : tools::limit_rad(yaw_solver_->work->x(0, diagnostic_step) + yaw0);
    plan.yaw_vel = skip_main_yaw ? not_available
      : yaw_solver_->work->x(1, next_step);
    plan.yaw_acc = skip_main_yaw ? not_available
      : yaw_solver_->work->u(0, next_step);
    plan.pitch = pitch_solver_->work->x(0, next_step);
    plan.pitch_100ms = pitch_solver_->work->x(0, diagnostic_step);
    plan.pitch_vel = pitch_solver_->work->x(1, next_step);
    plan.pitch_acc = pitch_solver_->work->u(0, next_step);
    plan.fire = false;
    plan.diagnostic_valid = std::isfinite(plan.target_yaw) &&
      std::isfinite(plan.target_pitch) && std::isfinite(plan.pitch) &&
      std::isfinite(plan.pitch_vel) && std::isfinite(plan.pitch_acc) &&
      (skip_main_yaw || (std::isfinite(plan.yaw) &&
        std::isfinite(plan.yaw_vel) && std::isfinite(plan.yaw_acc)));
    plan.solver_converged = !skip_main_yaw && yaw_status == 0 && pitch_status == 0;
    // 与原版运行入口一致：有限的未收敛解仍可控云台，开火必须收敛。
    plan.control = plan.diagnostic_valid;
    // 此兼容入口只用规划参考误差作为角度开火门；反馈对准误差继续记录用于诊断。
    constexpr int fire_check_offset = 2;
    constexpr int fire_check_step = next_step + fire_check_offset;
    plan.fire_reference_error_rad = skip_main_yaw ? not_available : std::hypot(
      tools::limit_rad(traj(0, fire_check_step) -
                       yaw_solver_->work->x(0, fire_check_step)),
      traj(2, fire_check_step) - pitch_solver_->work->x(0, fire_check_step));
    plan.fire_alignment_error_rad = std::hypot(
      plan.feedback_yaw_error_rad, plan.feedback_pitch_error_rad);
    plan.fire = plan.control && plan.solver_converged &&
                std::isfinite(plan.fire_reference_error_rad) &&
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
  Eigen::MatrixXd B{{
    tx_replay_options_.corrected_tx_position_model ? 0.5 * DT * DT : 0.0},
    {DT}};
  Eigen::VectorXd f{{0.0, 0.0}};
  Eigen::Matrix<double, 2, 1> Q(q_yaw.data());
  if (tx_replay_options_.yaw_velocity_weight >= 0.0) {
    Q(1) = tx_replay_options_.yaw_velocity_weight;
  }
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
  double yaw = 0.0;
  auto min_dist = 1e10;
  bool selected = false;
  int picked_armor_id = -1;

  if (armor_id) {
    if (*armor_id < 0 || *armor_id >= target.armor_num()) {
      throw std::out_of_range("Planner armor ID not present");
    }
    const auto xyza = target.armor_xyza(*armor_id);
    min_dist = xyza.head<2>().norm();
    xyz = xyza.head<3>();
    yaw = xyza[3];
    selected = true;
    picked_armor_id = *armor_id;
  } else {
    const auto armors = target.armor_xyza_list();
    for (std::size_t id = 0; id < armors.size(); ++id) {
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
  }
  if (!selected) throw std::out_of_range("Planner armor ID not present");
  if (selected_armor_id) *selected_armor_id = picked_armor_id;
  debug_xyza = Eigen::Vector4d(xyz.x(), xyz.y(), xyz.z(), yaw);

  auto azim = std::atan2(xyz.y(), xyz.x());
  auto bullet_traj = tools::Trajectory(
    bullet_speed, min_dist, xyz.z() - barrel_z_offset_m_, ballistic_resistance_, ballistic_gravity_);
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

  // 轨迹生成只读状态均值：维护单份滞后一拍的 last_target 同步步进，
  // 消除每步 2 次完整 EKF 协方差预测与 100 次含 map 的 Target 拷贝。
  target.predict_state_only(-DT * (start_at_now ? 1 : HALF_HORIZON + 1));
  Target last_target = target;
  // 旧入口第 50 列对应当前时刻；实测初态入口第 0 列对应当前时刻。
  target.predict_state_only(DT);
  int yaw_pitch_armor_id = -1;
  auto yaw_pitch = aim(target, bullet_speed, selected_id, &yaw_pitch_armor_id);
  Eigen::Matrix<double, 2, 1> prev_yaw_pitch = Eigen::Matrix<double, 2, 1>::Zero();
  int prev_yaw_pitch_armor_id = -1;
  double previous_yaw_reference = 0.0;
  bool have_previous_yaw_reference = false;

  for (int i = 0; i < HORIZON; i++) {
    target.predict_state_only(DT);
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
    Eigen::Matrix<double, 2, 1> yaw_pitch_next;
    Eigen::Matrix<double, 2, 1> yaw_pitch_last_same;
    Eigen::Matrix<double, 2, 1> yaw_pitch_next_same;
    try {
      yaw_pitch_next = aim(target, bullet_speed, next_id, &next_armor_id);
      // 当前列的速度属于当前物理板；跨板角度阶跃只能作为选板事件，不能当成目标角速度。
      yaw_pitch_last_same = (prev_yaw_pitch_armor_id == yaw_pitch_armor_id)
        ? prev_yaw_pitch
        : aim(last_target, bullet_speed, yaw_pitch_armor_id);
      yaw_pitch_next_same = (next_armor_id == yaw_pitch_armor_id)
        ? yaw_pitch_next
        : aim(target, bullet_speed, yaw_pitch_armor_id);
    } catch (const std::exception &) {
      // 仅对 start_at_now 远期外推步（> 20 ms，超出当前控制步 next_step=2）做末端保持，
      // 防止快速逼近目标在 0.5~1.0 s 匀速外推穿身时把当前合法控制帧整帧炸成 ctrl=0。
      if (!start_at_now || i <= 2) throw;
      for (int tail = i; tail < HORIZON; ++tail) {
        const double held_yaw = have_previous_yaw_reference
          ? previous_yaw_reference : tools::limit_rad(yaw_pitch(0) - yaw0);
        traj.col(tail) << held_yaw, 0.0, yaw_pitch(1), 0.0;
        if (preview_armor_ids) (*preview_armor_ids)[tail] = yaw_pitch_armor_id;
      }
      break;
    }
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

    last_target.predict_state_only(DT);
    prev_yaw_pitch = yaw_pitch;
    prev_yaw_pitch_armor_id = yaw_pitch_armor_id;
    yaw_pitch = yaw_pitch_next;
    yaw_pitch_armor_id = next_armor_id;
    selected_id = next_id;
  }

  return traj;
}

}  // namespace auto_aim
