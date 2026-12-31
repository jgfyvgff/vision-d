#include "tasks/auto_aim/yolos/rm2027_pose.hpp"

#include <yaml-cpp/yaml.h>

#include <algorithm>
#include <array>
#include <cmath>
#include <stdexcept>
#include <utility>
#include <vector>

#include "tasks/auto_aim/rm2027_edge_fitter.hpp"
#include "tools/logger.hpp"

namespace auto_aim
{
namespace
{

constexpr int kNumRm2027Classes = 12;

// 严格对齐 rm2027_pose.yaml 类别顺序：
// 0..5: blue_{1,3,4,7,base,outpost}, 6..11: red_{1,3,4,7,base,outpost}
constexpr std::array<std::pair<Color, ArmorName>, kNumRm2027Classes> kRm2027ClassMap{{
  {Color::blue, ArmorName::one},
  {Color::blue, ArmorName::three},
  {Color::blue, ArmorName::four},
  {Color::blue, ArmorName::sentry},
  {Color::blue, ArmorName::base},
  {Color::blue, ArmorName::outpost},
  {Color::red, ArmorName::one},
  {Color::red, ArmorName::three},
  {Color::red, ArmorName::four},
  {Color::red, ArmorName::sentry},
  {Color::red, ArmorName::base},
  {Color::red, ArmorName::outpost},
}};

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

RM2027PoseDetector::RM2027PoseDetector(
  const std::string & config_path, bool debug, YoloPerformanceMode performance_mode,
  std::shared_ptr<ov::CompiledModel> shared_model,
  std::shared_ptr<ov::CompiledModel> shared_search_model)
: config_path_(config_path), debug_(debug), performance_mode_(performance_mode)
{
  auto yaml = YAML::LoadFile(config_path);
  track_engine_.model_path = yaml["rm2027_pose_model_path"].IsDefined()
                               ? yaml["rm2027_pose_model_path"].as<std::string>()
                               : "assets/rm2027_yolov8n_pose.xml";
  if (yaml["device"].IsDefined()) device_ = yaml["device"].as<std::string>();
  if (yaml["rm2027_pose_input_size"].IsDefined()) {
    track_engine_.input_size = yaml["rm2027_pose_input_size"].as<int>();
  }
  if (yaml["rm2027_pose_score_threshold"].IsDefined()) {
    score_threshold_ = yaml["rm2027_pose_score_threshold"].as<float>();
  } else if (yaml["min_confidence"].IsDefined()) {
    score_threshold_ = yaml["min_confidence"].as<float>();
  }
  if (yaml["rm2027_pose_nms_threshold"].IsDefined()) {
    nms_threshold_ = yaml["rm2027_pose_nms_threshold"].as<float>();
  }
  if (yaml["rm2027_pose_refine_edges"].IsDefined()) {
    refine_edges_ = yaml["rm2027_pose_refine_edges"].as<bool>();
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

  init_engine(track_engine_, std::move(shared_model));

  // 可选全图搜索模型（例如 640x640）：lost 态全图搜敌用高分辨率，tracking 态局部 ROI 用 416 1:1 零损失高速推理
  if (yaml["rm2027_pose_search_model_path"].IsDefined()) {
    const auto search_path = yaml["rm2027_pose_search_model_path"].as<std::string>();
    if (!search_path.empty()) {
      InferenceEngine search;
      search.model_path = search_path;
      search.input_size = yaml["rm2027_pose_search_input_size"].IsDefined()
                            ? yaml["rm2027_pose_search_input_size"].as<int>()
                            : 640;
      init_engine(search, std::move(shared_search_model));
      search_engine_ = std::move(search);
    }
  }
}

void RM2027PoseDetector::init_engine(
  InferenceEngine & engine, std::shared_ptr<ov::CompiledModel> shared_model)
{
  if (shared_model) {
    engine.compiled_model = std::move(shared_model);
  } else {
    auto model = core_.read_model(engine.model_path);
    ov::preprocess::PrePostProcessor ppp(model);
    auto & input = ppp.input();
    input.tensor()
      .set_element_type(ov::element::u8)
      .set_shape({1, engine.input_size, engine.input_size, 3})
      .set_layout("NHWC")
      .set_color_format(ov::preprocess::ColorFormat::BGR);
    input.model().set_layout("NCHW");
    input.preprocess()
      .convert_element_type(ov::element::f32)
      .convert_color(ov::preprocess::ColorFormat::RGB)
      .scale(255.0);
    model = ppp.build();

    const auto hint = performance_mode_ == YoloPerformanceMode::Throughput
                        ? ov::hint::PerformanceMode::THROUGHPUT
                        : ov::hint::PerformanceMode::LATENCY;
    ov::AnyMap props{ov::hint::performance_mode(hint)};
    if (device_.rfind("GPU", 0) == 0) {
      props.emplace(ov::hint::inference_precision(ov::element::f16));
    }
    engine.compiled_model = std::make_shared<ov::CompiledModel>(
      core_.compile_model(model, device_, props));
  }

  engine.infer_request = engine.compiled_model->create_infer_request();
  engine.input_buffer = cv::Mat(
    engine.input_size, engine.input_size, CV_8UC3, cv::Scalar(114, 114, 114));
  engine.last_resized_size = cv::Size(0, 0);
}

std::unique_ptr<YOLOBase> RM2027PoseDetector::create_worker() const
{
  return std::make_unique<RM2027PoseDetector>(
    config_path_, debug_, performance_mode_, track_engine_.compiled_model,
    search_engine_ ? search_engine_->compiled_model : nullptr);
}

std::list<Lightbar> RM2027PoseDetector::detect_lightbars(const cv::Mat & /*img*/)
{
  return {};
}

std::list<Armor> RM2027PoseDetector::run_engine(
  InferenceEngine & engine, const cv::Mat & raw_img,
  const cv::Rect & crop_rect, int frame_count)
{
  const cv::Mat bgr_img = raw_img(crop_rect);
  const int sz = engine.input_size;
  double scale = 1.0;
  int resized_w = bgr_img.cols;
  int resized_h = bgr_img.rows;

  // 若局部 ROI 尺寸 <= 模型输入尺寸，直接 1:1 零插值拷贝（消除双线性下采样损失）；否则等比缩放
  if (bgr_img.cols <= sz && bgr_img.rows <= sz) {
    scale = 1.0;
    resized_w = bgr_img.cols;
    resized_h = bgr_img.rows;
  } else {
    scale = std::min(
      static_cast<double>(sz) / static_cast<double>(bgr_img.rows),
      static_cast<double>(sz) / static_cast<double>(bgr_img.cols));
    resized_w = std::max(1, static_cast<int>(std::lround(bgr_img.cols * scale)));
    resized_h = std::max(1, static_cast<int>(std::lround(bgr_img.rows * scale)));
  }

  const cv::Size target_size(resized_w, resized_h);
  if (target_size != engine.last_resized_size) {
    engine.input_buffer.setTo(cv::Scalar(114, 114, 114));
    engine.last_resized_size = target_size;
  }

  cv::Mat dst_roi = engine.input_buffer(cv::Rect(0, 0, resized_w, resized_h));
  if (scale == 1.0) {
    bgr_img.copyTo(dst_roi);
  } else {
    cv::resize(bgr_img, dst_roi, target_size);
  }

  ov::Tensor input_tensor(
    ov::element::u8,
    {1, static_cast<std::size_t>(sz), static_cast<std::size_t>(sz), 3},
    engine.input_buffer.data);

  engine.infer_request.set_input_tensor(input_tensor);
  engine.infer_request.infer();

  auto output_tensor = engine.infer_request.get_output_tensor(0);
  const auto output_shape = output_tensor.get_shape();
  if (output_shape.size() != 3) return {};
  const cv::Mat output(
    static_cast<int>(output_shape[1]), static_cast<int>(output_shape[2]),
    CV_32F, output_tensor.data());

  return parse(
    scale, output, raw_img,
    cv::Point2f(static_cast<float>(crop_rect.x), static_cast<float>(crop_rect.y)),
    frame_count);
}

std::list<Armor> RM2027PoseDetector::detect(const cv::Mat & raw_img, int frame_count)
{
  if (raw_img.empty()) {
    tools::logger()->warn("[RM2027Pose] Empty img!");
    return {};
  }

  cv::Rect crop_rect(0, 0, raw_img.cols, raw_img.rows);
  if (use_roi_) {
    cv::Rect r = roi_;
    if (r.width == -1) r.width = raw_img.cols - r.x;
    if (r.height == -1) r.height = raw_img.rows - r.y;
    r &= crop_rect;
    if (r.empty()) return {};
    crop_rect = r;
  }

  InferenceEngine & engine = search_engine_ ? *search_engine_ : track_engine_;
  return run_engine(engine, raw_img, crop_rect, frame_count);
}

std::list<Armor> RM2027PoseDetector::detect_in_roi(
  const cv::Mat & raw_img, const cv::Rect & roi, int frame_count)
{
  if (raw_img.empty()) {
    tools::logger()->warn("[RM2027Pose] Empty img!");
    return {};
  }
  const cv::Rect clamped = roi & cv::Rect(0, 0, raw_img.cols, raw_img.rows);
  if (clamped.width < 32 || clamped.height < 32) {
    return detect(raw_img, frame_count);
  }
  return run_engine(track_engine_, raw_img, clamped, frame_count);
}

std::list<Armor> RM2027PoseDetector::postprocess(
  double scale, cv::Mat & output, const cv::Mat & bgr_img, int frame_count)
{
  return parse(
    scale, output, bgr_img,
    use_roi_ ? offset_ : cv::Point2f(0.0f, 0.0f), frame_count);
}

std::list<Armor> RM2027PoseDetector::parse(
  double scale, const cv::Mat & output, const cv::Mat & raw_img,
  const cv::Point2f & active_offset, int /*frame_count*/)
{
  // 输出布局: [4 + 12 + 8, num_anchors] = [24, 3549]
  if (output.rows < 4 + kNumRm2027Classes + 8 || output.cols <= 0 || output.type() != CV_32F) {
    return {};
  }

  const int num_anchors = output.cols;
  const float inv_scale = static_cast<float>(1.0 / scale);
  const float * row_x = output.ptr<float>(0);
  const float * row_y = output.ptr<float>(1);
  const float * row_w = output.ptr<float>(2);
  const float * row_h = output.ptr<float>(3);

  std::array<const float *, kNumRm2027Classes> cls_rows{};
  for (int k = 0; k < kNumRm2027Classes; ++k) {
    cls_rows[k] = output.ptr<float>(4 + k);
  }
  std::array<const float *, 8> kp_rows{};
  for (int k = 0; k < 8; ++k) {
    kp_rows[k] = output.ptr<float>(4 + kNumRm2027Classes + k);
  }

  std::vector<int> ids;
  std::vector<float> confidences;
  std::vector<cv::Rect> boxes;
  std::vector<std::array<cv::Point2f, 4>> kpts_list;
  ids.reserve(16);
  confidences.reserve(16);
  boxes.reserve(16);
  kpts_list.reserve(16);

  for (int c = 0; c < num_anchors; ++c) {
    float best_score = cls_rows[0][c];
    int best_id = 0;
    for (int k = 1; k < kNumRm2027Classes; ++k) {
      const float s = cls_rows[k][c];
      if (s > best_score) {
        best_score = s;
        best_id = k;
      }
    }
    if (best_score < score_threshold_) continue;

    const float x = row_x[c];
    const float y = row_y[c];
    const float w = row_w[c];
    const float h = row_h[c];
    const int left = static_cast<int>(std::floor((x - 0.5f * w) * inv_scale));
    const int top = static_cast<int>(std::floor((y - 0.5f * h) * inv_scale));
    const int bw = std::max(1, static_cast<int>(std::ceil(w * inv_scale)));
    const int bh = std::max(1, static_cast<int>(std::ceil(h * inv_scale)));

    std::array<cv::Point2f, 4> kps{};
    for (int i = 0; i < 4; ++i) {
      kps[i] = {
        kp_rows[i * 2][c] * inv_scale + active_offset.x,
        kp_rows[i * 2 + 1][c] * inv_scale + active_offset.y};
    }

    ids.push_back(best_id);
    confidences.push_back(best_score);
    boxes.emplace_back(
      left + static_cast<int>(std::lround(active_offset.x)),
      top + static_cast<int>(std::lround(active_offset.y)), bw, bh);
    kpts_list.push_back(kps);
  }

  std::vector<int> indices;
  cv::dnn::NMSBoxes(boxes, confidences, score_threshold_, nms_threshold_, indices);

  std::list<Armor> armors;
  for (int idx : indices) {
    const int raw_cls = ids[idx];
    auto [color, name] = kRm2027ClassMap[static_cast<std::size_t>(raw_cls)];
    const float conf = confidences[idx];
    std::array<cv::Point2f, 4> final_pts = kpts_list[idx];
    bool drop_false_positive = false;

    // Online Tier 1/2/3 OpenCV 4-edge refinement guided by YOLO-pose 4-corner prior
    if (refine_edges_) {
      float min_x = 1e9f, min_y = 1e9f, max_x = -1e9f, max_y = -1e9f;
      for (const auto & p : final_pts) {
        min_x = std::min(min_x, p.x);
        min_y = std::min(min_y, p.y);
        max_x = std::max(max_x, p.x);
        max_y = std::max(max_y, p.y);
      }
      const float span = std::max(max_x - min_x, max_y - min_y);
      if (span >= 14.0f) {
        const int pad = std::max(14, static_cast<int>(std::round(0.30f * span)));
        const int x1 = std::max(0, static_cast<int>(std::floor(min_x)) - pad);
        const int y1 = std::max(0, static_cast<int>(std::floor(min_y)) - pad);
        const int x2 = std::min(raw_img.cols, static_cast<int>(std::ceil(max_x)) + pad);
        const int y2 = std::min(raw_img.rows, static_cast<int>(std::ceil(max_y)) + pad);
        if (x2 - x1 >= 16 && y2 - y1 >= 16) {
          const cv::Mat roi_bgr = raw_img(cv::Rect(x1, y1, x2 - x1, y2 - y1));
          const cv::Point2f roi_off(static_cast<float>(x1), static_cast<float>(y1));
          std::array<cv::Point2f, 4> prior_local{};
          for (int k = 0; k < 4; ++k) prior_local[k] = final_pts[k] - roi_off;

          // Stage 1: 先跑无先验自由精提取（自带真红血条过滤 + 2遍脊线迭代 + 上下横边外溢保护），
          // 即使 416x416 YOLO 先验在 1440x1080 大图上偏移 8~12px，无遮挡板仍可稳稳锁在 0.08~0.20px！
          // 仅当自由提取未达 Tier 1（存在外部遮挡或大斜视凹槽自遮挡）或中心/宽度偏离先验过大时，
          // 才切入 Stage 2（以 YOLO-pose 先验引导的 Tier 2/3 遮挡融合）。
          const Rm2027FitResult fit_free = extract_rm2027_corners(roi_bgr, color, std::nullopt);
          bool accept_free = false;
          if (fit_free.tier == 1 && fit_free.has_corners) {
            const cv::Point2f free_c =
              0.25f * (fit_free.corners[0] + fit_free.corners[1] + fit_free.corners[2] + fit_free.corners[3]);
            const cv::Point2f prior_c =
              0.25f * (prior_local[0] + prior_local[1] + prior_local[2] + prior_local[3]);
            const float free_w = 0.5f * (
              static_cast<float>(cv::norm(fit_free.corners[1] - fit_free.corners[0])) +
              static_cast<float>(cv::norm(fit_free.corners[2] - fit_free.corners[3])));
            const float prior_w = 0.5f * (
              static_cast<float>(cv::norm(prior_local[1] - prior_local[0])) +
              static_cast<float>(cv::norm(prior_local[2] - prior_local[3])));
            const float free_h = 0.5f * (
              static_cast<float>(cv::norm(fit_free.corners[3] - fit_free.corners[0])) +
              static_cast<float>(cv::norm(fit_free.corners[2] - fit_free.corners[1])));
            const float prior_h = 0.5f * (
              static_cast<float>(cv::norm(prior_local[3] - prior_local[0])) +
              static_cast<float>(cv::norm(prior_local[2] - prior_local[1])));
            // 校验自由提取结果与当前 YOLO 框中心/各边对称对齐，防止：
            // (1) ROI 内误锁相邻同色装甲板；
            // (2) 不透明柱体/单侧遮挡导致单边内缩到内部数字笔画（此时宽高比 rw/rh 失衡且单边偏移 |dL-dR| 巨大）。
            // 而在暗背景 Bevy 等场景下，416x416 YOLO 先验若整体同比例偏大（例如 rw≈rh≈0.71 且四边对称内缩），
            // 只要自由提取给出极高质量完整四边环（min_cov>=0.82, rmse<=0.45），仍直接接受 0.10px 亚像素锁定！
            cv::Point2f u_dir = (prior_local[1] - prior_local[0]) + (prior_local[2] - prior_local[3]);
            const float u_len = static_cast<float>(cv::norm(u_dir));
            cv::Point2f v_dir = (prior_local[3] - prior_local[0]) + (prior_local[2] - prior_local[1]);
            const float v_len = static_cast<float>(cv::norm(v_dir));
            const cv::Point2f u_hat = (u_len > 1e-4f) ? (u_dir * (1.0f / u_len)) : cv::Point2f(1.0f, 0.0f);
            const cv::Point2f v_hat = (v_len > 1e-4f) ? (v_dir * (1.0f / v_len)) : cv::Point2f(0.0f, 1.0f);
            auto proj_diff = [](const cv::Point2f & a, const cv::Point2f & b, const cv::Point2f & axis) {
              const cv::Point2f d = a - b;
              return d.x * axis.x + d.y * axis.y;
            };
            // 各边相对先验的内缩量（正值 = 向板中心内缩）
            const float dL = proj_diff(
              0.5f * (fit_free.corners[0] + fit_free.corners[3]),
              0.5f * (prior_local[0] + prior_local[3]), u_hat);
            const float dR = -proj_diff(
              0.5f * (fit_free.corners[1] + fit_free.corners[2]),
              0.5f * (prior_local[1] + prior_local[2]), u_hat);
            const float dT = proj_diff(
              0.5f * (fit_free.corners[0] + fit_free.corners[1]),
              0.5f * (prior_local[0] + prior_local[1]), v_hat);
            const float dB = -proj_diff(
              0.5f * (fit_free.corners[3] + fit_free.corners[2]),
              0.5f * (prior_local[3] + prior_local[2]), v_hat);

            const float rw = free_w / std::max(1.0f, prior_w);
            const float rh = free_h / std::max(1.0f, prior_h);
            const float ar_consist = std::min(rw, rh) / std::max(1e-4f, std::max(rw, rh));
            const double min_cov = *std::min_element(
              fit_free.edge_cov.begin(), fit_free.edge_cov.end());
            const bool center_ok = cv::norm(free_c - prior_c) <= std::max(8.0f, 0.25f * span);
            const bool sym_ok =
              (ar_consist >= 0.84f) &&
              (std::abs(dL - dR) <= std::max(4.0f, 0.16f * prior_w)) &&
              (std::abs(dT - dB) <= std::max(4.0f, 0.16f * prior_h));
            const bool size_ok = (rw >= 0.78f) && (rh >= 0.78f) && (rw <= 1.30f) && (rh <= 1.30f);
            const bool tight_ring_ok =
              (min_cov >= 0.82) && (fit_free.mean_good_rmse <= 0.45) &&
              (rw >= 0.58f) && (rh >= 0.58f) && (rw <= 1.35f) && (rh <= 1.35f);
            accept_free = center_ok && sym_ok && (size_ok || tight_ring_ok);
            // 极端边界兜底（如暗背景 Bevy 中 416x416 YOLO 先验非对称偏大，但物理板完全无遮挡）：
            // 当自由提取给出了极高质量四边环（T1, min_cov>=0.85, rmse<=0.35）但因先验偏大未过 sym_ok 时，
            // 用官方 18x16 附录3点阵模板做一次单应性 NCC 验证（~0.04ms）：
            // 若内部点阵与 YOLO 预测编号完全一致且 NCC >= 0.72，说明四边必然严丝合缝且绝未裁切遮挡！
            if (!accept_free && center_ok && tight_ring_ok &&
                min_cov >= 0.85 && fit_free.mean_good_rmse <= 0.35) {
              const Rm2027PatternMatch pat = classify_rm2027_pattern(roi_bgr, fit_free.corners, color);
              if (pat.name == name && pat.score >= 0.72f) {
                accept_free = true;
              }
            }
          }

          int final_tier = 3;
          std::array<cv::Point2f, 4> final_local = prior_local;
          if (accept_free) {
            final_tier = 1;
            final_local = fit_free.corners;
            for (int k = 0; k < 4; ++k) {
              final_pts[k] = fit_free.corners[k] + roi_off;
            }
          } else {
            const Rm2027FitResult fit_prior = extract_rm2027_corners(roi_bgr, color, prior_local);
            final_tier = fit_prior.tier;
            if ((fit_prior.tier == 1 || fit_prior.tier == 2) && fit_prior.has_corners) {
              final_local = fit_prior.corners;
              for (int k = 0; k < 4; ++k) {
                final_pts[k] = fit_prior.corners[k] + roi_off;
              }
            } else {
              // 场地装饰灯条/背景误检门控：
              // 真实 RMUC 2027 装甲板即使大斜视或部分遮挡，在先验窄窗下也至少能扫到 >=1 条有效外环边；
              // 仅当先验精修一条外环边都找不到（prior_good_cnt == 0）或仅 1 条边且明显为细长竖条（w/h < 0.45，
              // 如场地立柱装饰蓝灯带）且置信度未达极高（< 0.85）时，判定为非装甲板误检并剔除。
              int prior_good_cnt = 0;
              for (bool g : fit_prior.edge_good) {
                if (g) ++prior_good_cnt;
              }
              const float prior_w = 0.5f * (
                static_cast<float>(cv::norm(prior_local[1] - prior_local[0])) +
                static_cast<float>(cv::norm(prior_local[2] - prior_local[3])));
              const float prior_h = 0.5f * (
                static_cast<float>(cv::norm(prior_local[3] - prior_local[0])) +
                static_cast<float>(cv::norm(prior_local[2] - prior_local[1])));
              const float prior_ar = prior_w / std::max(1.0f, prior_h);
              if (conf < 0.85f &&
                  (prior_good_cnt == 0 || (prior_good_cnt <= 1 && prior_ar < 0.45f))) {
                drop_false_positive = true;
              }
            }
          }

          // 远距小目标全分辨率附录3模板纠偏（~0.04ms）：
          // 416x416 下采样后 4~5m 远距前哨站仅 ~6x8 px，YOLO 易在 outpost <-> base/sentry 间摇摆；
          // 当四边环完整锁死（Tier 1）且 YOLO 置信度不高（<0.78）或目标偏小（span<55px）时，
          // 在原图全分辨率 ROI 上用官方 18x16 附录3点阵做 NCC 校核，高置信优势时直接纠正类别。
          if (!drop_false_positive && final_tier == 1 && conf < 0.78f && span < 55.0f) {
            const Rm2027PatternMatch pat = classify_rm2027_pattern(roi_bgr, final_local, color);
            if (pat.name != ArmorName::not_armor &&
                pat.score >= 0.62f && (pat.score - pat.second_score) >= 0.12f) {
              name = pat.name;
            }
          }
        }
      }
    }
    if (drop_false_positive) continue;

    std::vector<cv::Point2f> pts_vec(final_pts.begin(), final_pts.end());
    const cv::Rect clamped_box = boxes[idx] & cv::Rect(0, 0, raw_img.cols, raw_img.rows);
    const int legacy_cid = lookup_armor_class_id(color, name, ArmorType::small);
    Armor armor(legacy_cid, confidences[idx], clamped_box, pts_vec);
    armor.color = color;
    armor.name = name;
    armor.type = ArmorType::small;
    armor.duplicated = false;
    armor.center_norm = cv::Point2f(
      armor.center.x / static_cast<float>(raw_img.cols),
      armor.center.y / static_cast<float>(raw_img.rows));

    armors.emplace_back(std::move(armor));
  }

  return armors;
}

}  // namespace auto_aim
