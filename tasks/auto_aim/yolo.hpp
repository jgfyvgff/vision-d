#ifndef AUTO_AIM__YOLO_HPP
#define AUTO_AIM__YOLO_HPP

#include <list>
#include <memory>
#include <opencv2/opencv.hpp>
#include <string>

#include "armor.hpp"

namespace auto_aim
{
enum class YoloPerformanceMode
{
  Latency,
  Throughput
};

class YOLOBase
{
public:
  virtual ~YOLOBase() = default;

  virtual std::list<Armor> detect(const cv::Mat & img, int frame_count) = 0;
  // 在指定动态 ROI 窗口内运行检测并自动把输出框与角点变换回原图坐标系；默认回退全图检测。
  virtual std::list<Armor> detect_in_roi(
    const cv::Mat & img, const cv::Rect & roi, int frame_count)
  {
    (void)roi;
    return detect(img, frame_count);
  }
  virtual std::list<Lightbar> detect_lightbars(const cv::Mat & img) = 0;

  virtual std::list<Armor> postprocess(
    double scale, cv::Mat & output, const cv::Mat & bgr_img, int frame_count) = 0;

  // 每个推理通道必须拥有独立的可变后处理状态和推理请求。
  virtual std::unique_ptr<YOLOBase> create_worker() const { return nullptr; }
};

class YOLO
{
public:
  YOLO(
    const std::string & config_path, bool debug = true,
    YoloPerformanceMode performance_mode = YoloPerformanceMode::Latency);

  std::unique_ptr<YOLO> create_worker() const;

  std::list<Armor> detect(const cv::Mat & img, int frame_count = -1);

  std::list<Armor> detect_in_roi(
    const cv::Mat & img, const cv::Rect & roi, int frame_count = -1);

  std::list<Lightbar> detect_lightbars(const cv::Mat & img);

  std::list<Armor> postprocess(
    double scale, cv::Mat & output, const cv::Mat & bgr_img, int frame_count);

private:
  explicit YOLO(std::unique_ptr<YOLOBase> yolo);

  std::unique_ptr<YOLOBase> yolo_;
};

}  // namespace auto_aim

#endif  // AUTO_AIM__YOLO_HPP
