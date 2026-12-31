#ifndef AUTO_AIM__RM2027_POSE_HPP
#define AUTO_AIM__RM2027_POSE_HPP

#include <list>
#include <memory>
#include <opencv2/opencv.hpp>
#include <openvino/openvino.hpp>
#include <optional>
#include <string>

#include "tasks/auto_aim/yolo.hpp"

namespace auto_aim
{

// RMUC 2027 完整两级混合检测器（yolo_name: rm2027_pose）：
// 1. 支持“全图搜寻模型（可选 640）+ 跟踪态 1:1 局部 ROI 模型（416）”双引擎无缝切换：
//    - detect(): 全图搜索（若配置了 rm2027_pose_search_model_path 则使用大分辨率搜索模型）；
//    - detect_in_roi(): 跟踪态按预测 ROI 裁剪（<= input_size 时 1:1 零缩放直输），
//      输出框与 4 角点自动加回 ROI 偏移还原原图坐标；
// 2. 在原图全分辨率 ROI 上调用 rm2027_edge_fitter（Stage 1/2 + 误检/远距 NCC 门控）：
//    - Tier 1（无遮挡）：四条外环灯条亚像素交点精修（~0.08-0.20 px）
//    - Tier 2（部分遮挡）：可见边亚像素精修 + 遮挡边保留 YOLO-pose 先验
//    - Tier 3（重度遮挡 / 背景灯带门控）。
class RM2027PoseDetector : public YOLOBase
{
public:
  RM2027PoseDetector(
    const std::string & config_path, bool debug = false,
    YoloPerformanceMode performance_mode = YoloPerformanceMode::Latency,
    std::shared_ptr<ov::CompiledModel> shared_model = nullptr,
    std::shared_ptr<ov::CompiledModel> shared_search_model = nullptr);

  std::unique_ptr<YOLOBase> create_worker() const override;

  std::list<Armor> detect(const cv::Mat & img, int frame_count) override;

  std::list<Armor> detect_in_roi(
    const cv::Mat & img, const cv::Rect & roi, int frame_count) override;

  std::list<Lightbar> detect_lightbars(const cv::Mat & img) override;

  std::list<Armor> postprocess(
    double scale, cv::Mat & output, const cv::Mat & bgr_img, int frame_count) override;

private:
  struct InferenceEngine
  {
    std::string model_path;
    int input_size = 416;
    std::shared_ptr<ov::CompiledModel> compiled_model;
    ov::InferRequest infer_request;
    cv::Mat input_buffer;
    cv::Size last_resized_size{0, 0};
  };

  std::string config_path_;
  std::string device_ = "CPU";
  bool debug_ = false;
  bool use_roi_ = false;
  bool refine_edges_ = true;
  float score_threshold_ = 0.45f;
  float nms_threshold_ = 0.40f;
  YoloPerformanceMode performance_mode_ = YoloPerformanceMode::Latency;

  cv::Rect roi_;
  cv::Point2f offset_{0.0f, 0.0f};

  ov::Core core_;
  InferenceEngine track_engine_;
  std::optional<InferenceEngine> search_engine_;

  void init_engine(
    InferenceEngine & engine,
    std::shared_ptr<ov::CompiledModel> shared_model);

  std::list<Armor> run_engine(
    InferenceEngine & engine, const cv::Mat & raw_img,
    const cv::Rect & crop_rect, int frame_count);

  std::list<Armor> parse(
    double scale, const cv::Mat & output, const cv::Mat & raw_img,
    const cv::Point2f & active_offset, int frame_count);
};

}  // namespace auto_aim

#endif  // AUTO_AIM__RM2027_POSE_HPP
