#include "tasks/auto_aim/yolos/rm2027_detector.hpp"

#include <yaml-cpp/yaml.h>

#include <algorithm>
#include <array>
#include <cmath>
#include <vector>

#include "tasks/auto_aim/rm2027_edge_fitter.hpp"

namespace auto_aim
{
namespace
{

int lookup_armor_class_id(Color color, ArmorName name, ArmorType type)
{
  for (std::size_t i = 0; i < armor_properties.size(); ++i) {
    const auto & [c, n, t] = armor_properties[i];
    if (c == color && n == name && t == type) {
      return static_cast<int>(i);
    }
  }
  return -1;
}

}  // namespace

RM2027Detector::RM2027Detector(const std::string & config_path, bool debug)
: config_path_(config_path), debug_(debug)
{
  auto yaml = YAML::LoadFile(config_path);
  if (yaml["enemy_color"].IsDefined()) {
    enemy_color_ = (yaml["enemy_color"].as<std::string>() == "red") ? Color::red : Color::blue;
  }
  if (yaml["rm2027_proposal_diff_thresh"].IsDefined()) {
    proposal_diff_thresh_ = yaml["rm2027_proposal_diff_thresh"].as<int>();
  }
  if (yaml["rm2027_proposal_bright_thresh"].IsDefined()) {
    proposal_bright_thresh_ = yaml["rm2027_proposal_bright_thresh"].as<int>();
  }
  if (yaml["rm2027_min_area_px"].IsDefined()) {
    min_area_px_ = yaml["rm2027_min_area_px"].as<double>();
  }
  if (yaml["rm2027_min_pattern_score"].IsDefined()) {
    min_pattern_score_ = yaml["rm2027_min_pattern_score"].as<double>();
  }
  if (yaml["use_roi"].IsDefined()) {
    use_roi_ = yaml["use_roi"].as<bool>();
  }
  if (use_roi_ && yaml["roi"].IsDefined()) {
    const int x = yaml["roi"]["x"].as<int>();
    const int y = yaml["roi"]["y"].as<int>();
    const int w = yaml["roi"]["width"].as<int>();
    const int h = yaml["roi"]["height"].as<int>();
    roi_ = cv::Rect(x, y, w, h);
    offset_ = cv::Point2f(static_cast<float>(x), static_cast<float>(y));
  }
}

std::unique_ptr<YOLOBase> RM2027Detector::create_worker() const
{
  return std::make_unique<RM2027Detector>(config_path_, debug_);
}

std::list<Armor> RM2027Detector::detect(const cv::Mat & raw_img, int /*frame_count*/)
{
  std::list<Armor> armors;
  if (raw_img.empty()) return armors;

  cv::Rect active_roi(0, 0, raw_img.cols, raw_img.rows);
  if (use_roi_) {
    cv::Rect r = roi_;
    if (r.width == -1) r.width = raw_img.cols - r.x;
    if (r.height == -1) r.height = raw_img.rows - r.y;
    active_roi = r & cv::Rect(0, 0, raw_img.cols, raw_img.rows);
    if (active_roi.empty()) return armors;
  }
  const cv::Mat view = raw_img(active_roi);

  // 2x 降采样快速提议候选连通域（1440x1080 -> 720x540，耗时 < 0.5 ms）
  const bool downsample = (view.cols >= 640 && view.rows >= 480);
  const int scale = downsample ? 2 : 1;
  cv::Mat small_img;
  if (downsample) {
    cv::resize(view, small_img, cv::Size(view.cols / 2, view.rows / 2), 0.0, 0.0, cv::INTER_AREA);
  } else {
    small_img = view;
  }

  cv::Mat mask(small_img.rows, small_img.cols, CV_8UC1, cv::Scalar(0));
  const bool is_red = (enemy_color_ == Color::red);
  for (int r = 0; r < small_img.rows; ++r) {
    const cv::Vec3b * src = small_img.ptr<cv::Vec3b>(r);
    uint8_t * mp = mask.ptr<uint8_t>(r);
    for (int c = 0; c < small_img.cols; ++c) {
      const int b = src[c][0];
      const int g = src[c][1];
      const int rv = src[c][2];
      const int diff = is_red
        ? std::min(rv - b, rv - g)
        : std::min(b - rv, b - static_cast<int>(std::lround(0.65 * g)));
      const int lum = is_red ? rv : b;
      if (diff >= proposal_diff_thresh_ && lum >= proposal_bright_thresh_) {
        mp[c] = 255;
      }
    }
  }

  // 仅做轻量 3x3 闭运算连接单块装甲板外圈点阵，不合并相邻两块装甲板
  static const cv::Mat kClose = cv::getStructuringElement(cv::MORPH_ELLIPSE, cv::Size(3, 3));
  cv::morphologyEx(mask, mask, cv::MORPH_CLOSE, kClose);

  std::vector<std::vector<cv::Point>> cnts;
  cv::findContours(mask, cnts, cv::RETR_EXTERNAL, cv::CHAIN_APPROX_SIMPLE);

  // 按面积降序处理前 12 个候选，避免极端背景噪点拖慢帧率
  std::vector<std::pair<double, std::size_t>> ranked;
  ranked.reserve(cnts.size());
  for (std::size_t i = 0; i < cnts.size(); ++i) {
    const double area_full = cv::contourArea(cnts[i]) * static_cast<double>(scale * scale);
    if (area_full >= min_area_px_) {
      ranked.emplace_back(area_full, i);
    }
  }
  std::sort(
    ranked.begin(), ranked.end(),
    [](const auto & a, const auto & b) { return a.first > b.first; });
  if (ranked.size() > 12) ranked.resize(12);

  for (const auto & [area_full, idx] : ranked) {
    (void)area_full;
    const cv::Rect br_s = cv::boundingRect(cnts[idx]);
    const int bx = br_s.x * scale;
    const int by = br_s.y * scale;
    const int bw = br_s.width * scale;
    const int bh = br_s.height * scale;
    if (bw < 14 || bh < 14) continue;
    const double box_ar = static_cast<double>(bw) / static_cast<double>(bh);
    if (box_ar < 0.20 || box_ar > 2.20) continue;

    const int pad = std::max(14, static_cast<int>(std::round(0.28 * std::max(bw, bh))));
    const int x1 = std::max(0, bx - pad);
    const int y1 = std::max(0, by - pad);
    const int x2 = std::min(view.cols, bx + bw + pad);
    const int y2 = std::min(view.rows, by + bh + pad);
    if (x2 - x1 < 16 || y2 - y1 < 16) continue;

    const cv::Mat roi_bgr = view(cv::Rect(x1, y1, x2 - x1, y2 - y1));
    const Rm2027FitResult fit = extract_rm2027_corners(roi_bgr, enemy_color_);
    if (fit.tier != 1 || !fit.has_corners) continue;

    const Rm2027PatternMatch pat = classify_rm2027_pattern(roi_bgr, fit.corners, enemy_color_);
    if (pat.name == ArmorName::not_armor || pat.score < static_cast<float>(min_pattern_score_)) {
      continue;
    }

    const cv::Point2f full_offset(
      static_cast<float>(active_roi.x + x1), static_cast<float>(active_roi.y + y1));
    std::vector<cv::Point2f> kps(4);
    float min_x = 1e9f, min_y = 1e9f, max_x = -1e9f, max_y = -1e9f;
    for (int k = 0; k < 4; ++k) {
      kps[k] = fit.corners[k] + full_offset;
      min_x = std::min(min_x, kps[k].x);
      min_y = std::min(min_y, kps[k].y);
      max_x = std::max(max_x, kps[k].x);
      max_y = std::max(max_y, kps[k].y);
    }

    const cv::Rect full_box(
      std::max(0, static_cast<int>(std::floor(min_x))),
      std::max(0, static_cast<int>(std::floor(min_y))),
      std::max(1, static_cast<int>(std::ceil(max_x - min_x))),
      std::max(1, static_cast<int>(std::ceil(max_y - min_y))));

    // RMUC 2027 统一全部装甲板物理尺寸为 106x91 mm，固定使用 ArmorType::small（避免触发平衡步兵双板分支）
    const int class_id = lookup_armor_class_id(enemy_color_, pat.name, ArmorType::small);
    const float conf = std::clamp(pat.score, 0.0f, 1.0f);
    Armor armor(class_id, conf, full_box, kps);
    armor.color = enemy_color_;
    armor.name = pat.name;
    armor.type = ArmorType::small;
    armor.duplicated = false;
    armor.center_norm = cv::Point2f(
      armor.center.x / static_cast<float>(raw_img.cols),
      armor.center.y / static_cast<float>(raw_img.rows));

    armors.emplace_back(std::move(armor));
  }

  return armors;
}

std::list<Lightbar> RM2027Detector::detect_lightbars(const cv::Mat & /*img*/)
{
  // RM2027 四边提取已直接在 detect() 中输出完整亚像素四角点（含左右竖边端点供 UVL 使用）；
  // 不再用旧版传统灯条二值化误把 2027 封闭灯环拆成杂散单灯条。
  return {};
}

std::list<Armor> RM2027Detector::postprocess(
  double /*scale*/, cv::Mat & /*output*/, const cv::Mat & bgr_img, int frame_count)
{
  return detect(bgr_img, frame_count);
}

}  // namespace auto_aim
