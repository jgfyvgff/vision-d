#include "yolo.hpp"

#include <stdexcept>
#include <utility>

#include <yaml-cpp/yaml.h>

#include "yolos/rm2027_detector.hpp"
#include "yolos/rm2027_pose.hpp"
#include "yolos/yolo11.hpp"
#include "yolos/yolov5.hpp"
#include "yolos/yolov8.hpp"

namespace auto_aim
{
YOLO::YOLO(
  const std::string & config_path, bool debug, YoloPerformanceMode performance_mode)
{
  auto yaml = YAML::LoadFile(config_path);
  auto yolo_name = yaml["yolo_name"].as<std::string>();

  if (yolo_name == "yolov8") {
    yolo_ = std::make_unique<YOLOV8>(config_path, debug, performance_mode);
  }

  else if (yolo_name == "yolo11") {
    yolo_ = std::make_unique<YOLO11>(config_path, debug);
  }

  else if (yolo_name == "yolov5") {
    yolo_ = std::make_unique<YOLOV5>(config_path, debug);
  }

  else if (yolo_name == "rm2027") {
    yolo_ = std::make_unique<RM2027Detector>(config_path, debug);
  }

  else if (yolo_name == "rm2027_pose") {
    yolo_ = std::make_unique<RM2027PoseDetector>(config_path, debug, performance_mode);
  }

  else {
    throw std::runtime_error("Unknown yolo name: " + yolo_name + "!");
  }
}

YOLO::YOLO(std::unique_ptr<YOLOBase> yolo) : yolo_(std::move(yolo)) {}

std::unique_ptr<YOLO> YOLO::create_worker() const
{
  auto worker = yolo_->create_worker();
  if (!worker) {
    throw std::runtime_error("This YOLO backend does not support independent inference workers");
  }
  return std::unique_ptr<YOLO>(new YOLO(std::move(worker)));
}

std::list<Armor> YOLO::detect(const cv::Mat & img, int frame_count)
{
  return yolo_->detect(img, frame_count);
}

std::list<Armor> YOLO::detect_in_roi(
  const cv::Mat & img, const cv::Rect & roi, int frame_count)
{
  return yolo_->detect_in_roi(img, roi, frame_count);
}

std::list<Lightbar> YOLO::detect_lightbars(const cv::Mat & img)
{
  return yolo_->detect_lightbars(img);
}

std::list<Armor> YOLO::postprocess(
  double scale, cv::Mat & output, const cv::Mat & bgr_img, int frame_count)
{
  return yolo_->postprocess(scale, output, bgr_img, frame_count);
}

}  // namespace auto_aim
