#ifndef AUTO_AIM__RM2027_POSE_HPP
#define AUTO_AIM__RM2027_POSE_HPP

#include <list>
#include <memory>
#include <opencv2/opencv.hpp>
#include <openvino/openvino.hpp>
#include <string>

#include "tasks/auto_aim/yolo.hpp"

namespace auto_aim
{

// RMUC 2027 完整两级混合检测器（yolo_name: rm2027_pose）：
// 1. OpenVINO 运行 12 类 YOLOv8n-pose（416x416），一次前向直接输出类别（队色+编号）、粗框与 4 个外环虚拟角点先验；
// 2. 对每个候选 ROI 调用 rm2027_edge_fitter（传入 Pose 4 角点先验）：
//    - Tier 1（无遮挡）：四条外环灯条亚像素交点精修（~0.10-0.20 px）
//    - Tier 2（部分遮挡）：可见边亚像素精修 + 遮挡边保留 YOLO-pose 先验
//    - Tier 3（重度遮挡/极远小目标）：平滑退回纯 YOLO-pose 预测角点保跟踪不丢锁。
class RM2027PoseDetector : public YOLOBase
{
public:
  RM2027PoseDetector(
    const std::string & config_path, bool debug = false,
    YoloPerformanceMode performance_mode = YoloPerformanceMode::Latency,
    std::shared_ptr<ov::CompiledModel> shared_model = nullptr);

  std::unique_ptr<YOLOBase> create_worker() const override;

  std::list<Armor> detect(const cv::Mat & img, int frame_count) override;

  std::list<Lightbar> detect_lightbars(const cv::Mat & img) override;

  std::list<Armor> postprocess(
    double scale, cv::Mat & output, const cv::Mat & bgr_img, int frame_count) override;

private:
  std::string config_path_;
  std::string model_path_;
  std::string device_ = "CPU";
  bool debug_ = false;
  bool use_roi_ = false;
  bool refine_edges_ = true;
  int input_size_ = 416;
  float score_threshold_ = 0.45f;
  float nms_threshold_ = 0.40f;
  YoloPerformanceMode performance_mode_ = YoloPerformanceMode::Latency;

  cv::Rect roi_;
  cv::Point2f offset_{0.0f, 0.0f};

  ov::Core core_;
  std::shared_ptr<ov::CompiledModel> compiled_model_;
  ov::InferRequest infer_request_;
  cv::Mat input_buffer_;
  cv::Size last_resized_size_{0, 0};

  std::list<Armor> parse(
    double scale, const cv::Mat & output, const cv::Mat & raw_img, int frame_count);
};

}  // namespace auto_aim

#endif  // AUTO_AIM__RM2027_POSE_HPP
