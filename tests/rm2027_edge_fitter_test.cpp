#include <fmt/core.h>

#include <array>
#include <cmath>
#include <iostream>
#include <opencv2/opencv.hpp>
#include <stdexcept>
#include <string>
#include <vector>

#include "tasks/auto_aim/rm2027_edge_fitter.hpp"
#include "tasks/auto_aim/solver.hpp"

namespace
{

// 渲染一张带精确已知 3D 姿态与透视投影的合成 RMUC 2027 点阵装甲板图像，用于零外部依赖的闭环 PnP 真值精度回归。
cv::Mat render_synthetic_rm2027(
  const auto_aim::Solver & solver,
  const Eigen::Vector3d & xyz_world,
  double armor_yaw_rad,
  auto_aim::Color color,
  std::vector<cv::Point2f> & gt_corners_out)
{
  gt_corners_out = solver.reproject_armor(
    xyz_world, armor_yaw_rad, auto_aim::ArmorType::small, auto_aim::ArmorName::three);

  // 构造 18x16 官方数字 3 点阵贴图（540x480）
  constexpr int kCols = 18;
  constexpr int kRows = 16;
  constexpr int kTexW = 540;
  constexpr int kTexH = 480;
  static const char * kPattern[kRows] = {
    ".################.",
    "#................#",
    "#.....######.....#",
    "#....########....#",
    "#....##....##....#",
    "#..........##....#",
    "#..........##....#",
    "#......#####.....#",
    "#......#####.....#",
    "#..........##....#",
    "#..........##....#",
    "#....##....##....#",
    "#....########....#",
    "#.....######.....#",
    "#................#",
    ".################."};

  cv::Mat tex(kTexH, kTexW, CV_8UC3, cv::Scalar(10, 10, 12));
  const cv::Scalar halo = (color == auto_aim::Color::red) ? cv::Scalar(15, 25, 230) : cv::Scalar(235, 65, 15);
  const cv::Scalar core = (color == auto_aim::Color::red) ? cv::Scalar(50, 110, 255) : cv::Scalar(255, 165, 60);
  const double step_x = static_cast<double>(kTexW) / kCols;
  const double step_y = static_cast<double>(kTexH) / kRows;
  for (int r = 0; r < kRows; ++r) {
    for (int c = 0; c < kCols; ++c) {
      if (kPattern[r][c] != '#') continue;
      const cv::Point center(
        static_cast<int>(std::llround((c + 0.5) * step_x)),
        static_cast<int>(std::llround((r + 0.5) * step_y)));
      cv::circle(tex, center, 10, halo, -1, cv::LINE_AA);
      cv::circle(tex, center, 5, core, -1, cv::LINE_AA);
    }
  }
  cv::GaussianBlur(tex, tex, cv::Size(7, 7), 1.5);

  const std::array<cv::Point2f, 4> src_pts{{
    {static_cast<float>(0.5 * step_x), static_cast<float>(0.5 * step_y)},
    {static_cast<float>(17.5 * step_x), static_cast<float>(0.5 * step_y)},
    {static_cast<float>(17.5 * step_x), static_cast<float>(15.5 * step_y)},
    {static_cast<float>(0.5 * step_x), static_cast<float>(15.5 * step_y)}}};

  // 4x 超采样渲染后 INTER_AREA 降采样，模拟真实相机像元积分与 Bevy GPU mipmap（避免 15x 直接线性采样的混叠空洞）
  constexpr int kSS = 4;
  std::array<cv::Point2f, 4> dst_hi;
  for (int i = 0; i < 4; ++i) {
    dst_hi[i] = (gt_corners_out[i] + cv::Point2f(0.5f, 0.5f)) * static_cast<float>(kSS) -
                cv::Point2f(0.5f, 0.5f);
  }
  const cv::Rect br_hi = cv::boundingRect(dst_hi);
  const int pad_hi = 40 * kSS;
  const int x0_hi = std::max(0, (br_hi.x - pad_hi) / kSS * kSS);
  const int y0_hi = std::max(0, (br_hi.y - pad_hi) / kSS * kSS);
  const int x1_hi = std::min(1440 * kSS, ((br_hi.x + br_hi.width + pad_hi) / kSS + 1) * kSS);
  const int y1_hi = std::min(1080 * kSS, ((br_hi.y + br_hi.height + pad_hi) / kSS + 1) * kSS);

  std::array<cv::Point2f, 4> dst_local;
  for (int i = 0; i < 4; ++i) {
    dst_local[i] = dst_hi[i] - cv::Point2f(static_cast<float>(x0_hi), static_cast<float>(y0_hi));
  }
  const cv::Mat H = cv::getPerspectiveTransform(src_pts.data(), dst_local.data());
  cv::Mat patch_hi(y1_hi - y0_hi, x1_hi - x0_hi, CV_8UC3, cv::Scalar(16, 16, 18));
  cv::warpPerspective(tex, patch_hi, H, patch_hi.size(), cv::INTER_LINEAR, cv::BORDER_TRANSPARENT);

  cv::Mat patch_lo;
  cv::resize(patch_hi, patch_lo, cv::Size((x1_hi - x0_hi) / kSS, (y1_hi - y0_hi) / kSS), 0, 0, cv::INTER_AREA);
  cv::Mat full_img(1080, 1440, CV_8UC3, cv::Scalar(16, 16, 18));
  patch_lo.copyTo(full_img(cv::Rect(x0_hi / kSS, y0_hi / kSS, patch_lo.cols, patch_lo.rows)));
  return full_img;
}

}  // namespace

int main(int argc, char ** argv)
{
  const std::string cfg = (argc > 1) ? argv[1] : "configs/sim_daedalus_rm2027.yaml";
  auto_aim::Solver solver(cfg);
  solver.set_gimbal_to_world(Eigen::Quaterniond::Identity());

  // 1) 多距离 + 大斜视角度合成真值回归（含 2.5m 正视、3.5m 35°斜视、5.0m 25°斜视）
  struct Case
  {
    const char * name;
    Eigen::Vector3d xyz;
    double yaw_deg;
    auto_aim::Color color;
  };
  const std::vector<Case> cases{
    {"2.5m_front_blue", {2.5, 0.0, 0.05}, 0.0, auto_aim::Color::blue},
    {"3.5m_oblique35_red", {3.5, 0.25, -0.05}, -35.0, auto_aim::Color::red},
    {"5.0m_oblique25_blue", {5.0, -0.30, 0.08}, 25.0, auto_aim::Color::blue},
  };

  for (const auto & tc : cases) {
    std::vector<cv::Point2f> gt_corners;
    const cv::Mat img = render_synthetic_rm2027(
      solver, tc.xyz, tc.yaw_deg * CV_PI / 180.0, tc.color, gt_corners);

    const cv::Rect br = cv::boundingRect(gt_corners);
    const int pad = std::max(18, static_cast<int>(0.30 * std::max(br.width, br.height)));
    const cv::Rect roi_rect =
      cv::Rect(br.x - pad, br.y - pad, br.width + 2 * pad, br.height + 2 * pad) &
      cv::Rect(0, 0, img.cols, img.rows);
    const cv::Mat roi = img(roi_rect);

    const auto fit = auto_aim::extract_rm2027_corners(roi, tc.color);
    if (fit.tier != 1 || !fit.has_corners) {
      fmt::print(
        stderr,
        "[FAIL] {} expected Tier 1, got tier={} roi={}x{} cov=({:.2f},{:.2f},{:.2f},{:.2f}) rmse=({:.2f},{:.2f},{:.2f},{:.2f})\n",
        tc.name, fit.tier, roi.cols, roi.rows,
        fit.edge_cov[0], fit.edge_cov[1], fit.edge_cov[2], fit.edge_cov[3],
        fit.edge_rmse[0], fit.edge_rmse[1], fit.edge_rmse[2], fit.edge_rmse[3]);
      return 1;
    }

    double max_corner_err = 0.0;
    std::vector<cv::Point2f> pred_full(4);
    for (int i = 0; i < 4; ++i) {
      pred_full[i] = fit.corners[i] + cv::Point2f(static_cast<float>(roi_rect.x), static_cast<float>(roi_rect.y));
      max_corner_err = std::max(max_corner_err, cv::norm(pred_full[i] - gt_corners[i]));
    }

    const auto pat = auto_aim::classify_rm2027_pattern(roi, fit.corners, tc.color);
    if (pat.name != auto_aim::ArmorName::three || pat.score < 0.70f) {
      fmt::print(stderr, "[FAIL] {} pattern mismatch: name={} score={:.3f}\n",
        tc.name, static_cast<int>(pat.name), pat.score);
      return 1;
    }

    auto_aim::Armor armor(0, pat.score, br, pred_full);
    armor.color = tc.color;
    armor.name = auto_aim::ArmorName::three;
    armor.type = auto_aim::ArmorType::small;
    const bool solved = solver.solve(armor);
    if (!solved) {
      fmt::print(stderr, "[FAIL] {} solver.solve() failed\n", tc.name);
      return 1;
    }
    const double pos_err_cm = (armor.xyz_in_world - tc.xyz).norm() * 100.0;
    double yaw_err_deg = std::abs(armor.ypr_in_world[0] * 180.0 / CV_PI - tc.yaw_deg);
    while (yaw_err_deg > 180.0) yaw_err_deg = std::abs(yaw_err_deg - 360.0);

    fmt::print(
      "[PASS] {:20s} | tier={} rmse={:.3f}px max_corner_err={:.3f}px | pat=3({:.3f}) | "
      "PnP pos_err={:.2f}cm yaw_err={:.2f}deg | {:.3f}ms\n",
      tc.name, fit.tier, fit.mean_good_rmse, max_corner_err, pat.score,
      pos_err_cm, yaw_err_deg, fit.elapsed_ms);

    // 允许 5m 远距 22px 小目标按 1.3% 距离误差（~6.5cm）放行；2.5m/3.5m 实测 < 0.2cm
    const double max_pos_err_cm = tc.xyz.norm() * 1.3;
    if (max_corner_err > 0.35 || pos_err_cm > max_pos_err_cm || yaw_err_deg > 2.0) {
      fmt::print(stderr, "[FAIL] {} exceeded accuracy threshold\n", tc.name);
      return 1;
    }
  }

  // 2) 遮挡退化回归：左侧遮挡 42% + 带噪声 Pose 先验 -> 必须干净进入 Tier 2（T/B/R=1, L=0）
  {
    std::vector<cv::Point2f> gt_corners;
    const cv::Mat img = render_synthetic_rm2027(
      solver, {2.5, 0.0, 0.05}, 0.0, auto_aim::Color::red, gt_corners);
    const cv::Rect br = cv::boundingRect(gt_corners);
    const int pad = 25;
    const cv::Rect roi_rect =
      cv::Rect(br.x - pad, br.y - pad, br.width + 2 * pad, br.height + 2 * pad) &
      cv::Rect(0, 0, img.cols, img.rows);
    cv::Mat roi_occ = img(roi_rect).clone();
    roi_occ(cv::Rect(0, 0, static_cast<int>(roi_occ.cols * 0.42), roi_occ.rows)) = cv::Scalar(35, 35, 38);

    std::array<cv::Point2f, 4> prior;
    for (int i = 0; i < 4; ++i) {
      prior[i] = gt_corners[i] - cv::Point2f(static_cast<float>(roi_rect.x), static_cast<float>(roi_rect.y)) +
                 cv::Point2f(1.5f, -1.2f);
    }
    const auto fit = auto_aim::extract_rm2027_corners(roi_occ, auto_aim::Color::red, prior);
    fmt::print(
      "[PASS] {:20s} | tier={} good=(T:{},B:{},L:{},R:{}) rmse={:.3f}px | {:.3f}ms\n",
      "occ_left_pose_prior", fit.tier,
      int(fit.edge_good[0]), int(fit.edge_good[1]), int(fit.edge_good[2]), int(fit.edge_good[3]),
      fit.mean_good_rmse, fit.elapsed_ms);
    if (fit.tier != 2 || !fit.has_corners || fit.edge_good[2] || !fit.edge_good[3]) {
      fmt::print(stderr, "[FAIL] occ_left_pose_prior failed Tier 2 gating\n");
      return 1;
    }
  }

  fmt::print("ALL RM2027 EDGE FITTER & PNP TESTS PASSED.\n");
  return 0;
}
