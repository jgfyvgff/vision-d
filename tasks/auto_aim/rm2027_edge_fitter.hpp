#ifndef AUTO_AIM__RM2027_EDGE_FITTER_HPP
#define AUTO_AIM__RM2027_EDGE_FITTER_HPP

#include <array>
#include <opencv2/core.hpp>
#include <optional>
#include <vector>

#include "tasks/auto_aim/armor.hpp"

namespace auto_aim
{

// 对应 RMUC 2027 新装甲板外框四条直边的顺序：top, bottom, left, right。
enum Rm2027EdgeIndex : int
{
  RM2027_EDGE_TOP = 0,
  RM2027_EDGE_BOTTOM = 1,
  RM2027_EDGE_LEFT = 2,
  RM2027_EDGE_RIGHT = 3
};

struct Rm2027FitResult
{
  // Tier 1: 四条外框直边均通过覆盖率与亚像素残差门控，输出精确交点（TL, TR, BR, BL）
  // Tier 2: 部分遮挡（>=2 有效边且含左或右竖边）；若提供 pose_prior 则融合可见精修边与先验边
  // Tier 3: 信号过弱或无法可靠提取，调用方回退到纯 Pose 先验或丢弃
  int tier = 3;
  bool has_corners = false;
  std::array<cv::Point2f, 4> corners{};  // ROI 局部坐标系: TL, TR, BR, BL
  std::array<bool, 4> edge_good{false, false, false, false};
  std::array<double, 4> edge_cov{0.0, 0.0, 0.0, 0.0};
  std::array<double, 4> edge_rmse{99.0, 99.0, 99.0, 99.0};
  double mean_good_rmse = 99.0;
  double elapsed_ms = 0.0;
};

struct Rm2027PatternMatch
{
  ArmorName name = ArmorName::not_armor;
  float score = -1.0f;       // 最佳模板零均值归一化相关系数 (NCC)
  float second_score = -1.0f;
};

// 从单个候选装甲板 ROI 提取 RMUC 2027 外圈 LED 灯环四边交点（虚拟直角角点：TL, TR, BR, BL）。
// 若提供 pose_prior（例如来自 YOLOv8n-pose 粗预测角点），则围绕先验做窄窗精修并在遮挡时优雅降级到 Tier 2。
Rm2027FitResult extract_rm2027_corners(
  const cv::Mat & roi_bgr,
  Color color,
  const std::optional<std::array<cv::Point2f, 4>> & pose_prior = std::nullopt);

// 利用提取出的 4 个亚像素外环角点做单应性校正，将内部 14x12 LED 点阵与官方附录 3 模板做 NCC 匹配。
Rm2027PatternMatch classify_rm2027_pattern(
  const cv::Mat & roi_bgr,
  const std::array<cv::Point2f, 4> & corners,
  Color color);

}  // namespace auto_aim

#endif  // AUTO_AIM__RM2027_EDGE_FITTER_HPP
