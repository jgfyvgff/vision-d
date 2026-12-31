#ifndef AUTO_AIM__RM2027_DETECTOR_HPP
#define AUTO_AIM__RM2027_DETECTOR_HPP

#include <list>
#include <memory>
#include <opencv2/opencv.hpp>
#include <string>

#include "tasks/auto_aim/yolo.hpp"

namespace auto_aim
{

// RMUC 2027 新装甲板闭环验证检测器（实现 YOLOBase，可通过 yolo_name: rm2027 无缝切换）：
// 1. 半分辨率团队色连通域快速提取候选 ROI（~0.4ms @ 1440x1080）
// 2. 调用 rm2027_edge_fitter 提取外圈灯环四边亚像素虚拟角点（~0.2ms / ROI）
// 3. 单应性校正后与附录 3 18x16 点阵模板做 NCC 分类（1/2/3/4/5/7/Base/Outpost）
// 4. 后续训完 YOLOv8n-pose 后，可直接复用同一 rm2027_edge_fitter + pose_prior 做 Tier 1/2/3 融合。
class RM2027Detector : public YOLOBase
{
public:
  RM2027Detector(const std::string & config_path, bool debug = false);

  std::unique_ptr<YOLOBase> create_worker() const override;

  std::list<Armor> detect(const cv::Mat & img, int frame_count) override;

  std::list<Lightbar> detect_lightbars(const cv::Mat & img) override;

  std::list<Armor> postprocess(
    double scale, cv::Mat & output, const cv::Mat & bgr_img, int frame_count) override;

private:
  std::string config_path_;
  bool debug_ = false;
  Color enemy_color_ = Color::blue;
  int proposal_diff_thresh_ = 45;
  int proposal_bright_thresh_ = 110;
  double min_area_px_ = 180.0;
  double min_pattern_score_ = 0.35;
  bool use_roi_ = false;
  cv::Rect roi_;
  cv::Point2f offset_{0.0f, 0.0f};
};

}  // namespace auto_aim

#endif  // AUTO_AIM__RM2027_DETECTOR_HPP
