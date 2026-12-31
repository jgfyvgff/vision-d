#include "tasks/auto_aim/rm2027_edge_fitter.hpp"

#include <algorithm>
#include <array>
#include <chrono>
#include <cmath>
#include <numeric>
#include <opencv2/imgproc.hpp>
#include <vector>

namespace auto_aim
{
namespace
{

struct Line2d
{
  double vx = 0.0;
  double vy = 0.0;
  double x0 = 0.0;
  double y0 = 0.0;
  bool valid = false;
};

std::optional<cv::Point2d> intersect_lines(const Line2d & a, const Line2d & b)
{
  if (!a.valid || !b.valid) return std::nullopt;
  const double det = a.vx * (-b.vy) - a.vy * (-b.vx);
  if (std::abs(det) < 1e-6) return std::nullopt;
  const double dx = b.x0 - a.x0;
  const double dy = b.y0 - a.y0;
  const double t = (dx * (-b.vy) - dy * (-b.vx)) / det;
  return cv::Point2d(a.x0 + t * a.vx, a.y0 + t * a.vy);
}

inline double bilinear_sample_f32(const cv::Mat & img, double x, double y) noexcept
{
  const int x0 = static_cast<int>(x);
  const int y0 = static_cast<int>(y);
  const double fx = x - x0;
  const double fy = y - y0;
  const float * r0 = img.ptr<float>(y0);
  const float * r1 = img.ptr<float>(y0 + 1);
  return static_cast<double>(r0[x0]) * (1.0 - fx) * (1.0 - fy) +
         static_cast<double>(r0[x0 + 1]) * fx * (1.0 - fy) +
         static_cast<double>(r1[x0]) * (1.0 - fx) * fy +
         static_cast<double>(r1[x0 + 1]) * fx * fy;
}

double percentile_vec(std::vector<double> vals, double q_0_to_100)
{
  if (vals.empty()) return 0.0;
  if (vals.size() == 1) return vals[0];
  std::sort(vals.begin(), vals.end());
  const double pos = std::clamp(q_0_to_100, 0.0, 100.0) * 0.01 * static_cast<double>(vals.size() - 1);
  const std::size_t lo = static_cast<std::size_t>(std::floor(pos));
  const std::size_t hi = std::min(vals.size() - 1, lo + 1);
  const double frac = pos - static_cast<double>(lo);
  return vals[lo] * (1.0 - frac) + vals[hi] * frac;
}

double percentile_mat_f32(const cv::Mat & img, double q_0_to_100)
{
  std::vector<float> vals;
  vals.reserve(static_cast<std::size_t>(img.rows) * static_cast<std::size_t>(img.cols));
  for (int r = 0; r < img.rows; ++r) {
    const float * ptr = img.ptr<float>(r);
    vals.insert(vals.end(), ptr, ptr + img.cols);
  }
  if (vals.empty()) return 0.0;
  const double pos = std::clamp(q_0_to_100, 0.0, 100.0) * 0.01 * static_cast<double>(vals.size() - 1);
  const std::size_t idx = static_cast<std::size_t>(std::floor(pos));
  std::nth_element(vals.begin(), vals.begin() + static_cast<std::ptrdiff_t>(idx), vals.end());
  const double lo_v = static_cast<double>(vals[idx]);
  if (idx + 1 >= vals.size()) return lo_v;
  const double hi_v = static_cast<double>(*std::min_element(vals.begin() + static_cast<std::ptrdiff_t>(idx + 1), vals.end()));
  const double frac = pos - static_cast<double>(idx);
  return lo_v * (1.0 - frac) + hi_v * frac;
}

cv::Mat build_team_signal(const cv::Mat & roi_bgr, Color color)
{
  const int h = roi_bgr.rows;
  const int w = roi_bgr.cols;
  cv::Mat diff(h, w, CV_8UC1);
  cv::Mat lum(h, w, CV_8UC1);
  cv::Mat other_ch(h, w, CV_32FC1);
  cv::Mat sig_raw(h, w, CV_32FC1);
  cv::Mat strong_color_mask(h, w, CV_8UC1);

  const bool is_red = (color == Color::red);
  for (int r = 0; r < h; ++r) {
    const cv::Vec3b * src = roi_bgr.ptr<cv::Vec3b>(r);
    uint8_t * d_ptr = diff.ptr<uint8_t>(r);
    uint8_t * l_ptr = lum.ptr<uint8_t>(r);
    float * o_ptr = other_ch.ptr<float>(r);
    float * s_ptr = sig_raw.ptr<float>(r);
    uint8_t * m_ptr = strong_color_mask.ptr<uint8_t>(r);
    for (int c = 0; c < w; ++c) {
      const int b = src[c][0];
      const int g = src[c][1];
      const int rv = src[c][2];
      const int dv = std::max(0, is_red ? (rv - b) : (b - rv));
      const int lv = is_red ? rv : b;
      const float ov = 0.5f * static_cast<float>(g + (is_red ? b : rv));
      d_ptr[c] = static_cast<uint8_t>(dv);
      l_ptr[c] = static_cast<uint8_t>(lv);
      o_ptr[c] = ov;
      const float base = 0.65f * static_cast<float>(dv) + (dv > 25 ? 0.35f * static_cast<float>(lv) : 0.0f);
      s_ptr[c] = std::min(255.0f, base);
      // 过曝白芯邻域门控同时校验色相：红方要求 R-G>42（彻底过滤黄色裁判血条 R≈G>>B），蓝方要求 B-0.7*G>30。
      const bool true_hue = is_red
        ? ((rv - b) > 45 && (rv - g) > 42)
        : ((b - rv) > 45 && (static_cast<float>(b) - 0.70f * static_cast<float>(g)) > 30.0f);
      m_ptr[c] = true_hue ? 1 : 0;
    }
  }

  // 5m 过曝白/粉/青灯芯平滑补全：消除 R-B 在过曝白芯正中的 M 型凹陷，同时避免点亮灰/银外壳与黄色血条。
  static const cv::Mat kHaloKernel = cv::getStructuringElement(cv::MORPH_ELLIPSE, cv::Size(7, 7));
  cv::Mat near_strong;
  cv::dilate(strong_color_mask, near_strong, kHaloKernel);

  for (int r = 0; r < h; ++r) {
    const uint8_t * l_ptr = lum.ptr<uint8_t>(r);
    const float * o_ptr = other_ch.ptr<float>(r);
    const uint8_t * n_ptr = near_strong.ptr<uint8_t>(r);
    float * s_ptr = sig_raw.ptr<float>(r);
    for (int c = 0; c < w; ++c) {
      if (n_ptr[c] == 0) continue;
      const float lv = static_cast<float>(l_ptr[c]);
      if (lv <= 210.0f) continue;
      const float wl = std::clamp((lv - 210.0f) / 35.0f, 0.0f, 1.0f);
      const float wo = std::clamp((o_ptr[c] - 90.0f) / 60.0f, 0.0f, 1.0f);
      const float fill = wl * wo * lv;
      if (fill > s_ptr[c]) s_ptr[c] = fill;
    }
  }

  // 红方专用 5x5 真红邻域门控：彻底抹除机器人上方黄色/暖白血条（max R-G <= 23），
  // 同时完整保留 2m 橙红灯珠中心与 5m 过曝白芯。
  if (is_red) {
    cv::Mat red_core(h, w, CV_8UC1, cv::Scalar(0));
    for (int r = 0; r < h; ++r) {
      const cv::Vec3b * src = roi_bgr.ptr<cv::Vec3b>(r);
      uint8_t * rp = red_core.ptr<uint8_t>(r);
      for (int c = 0; c < w; ++c) {
        const int b = src[c][0], g = src[c][1], rv = src[c][2];
        if ((rv - g) > 55 && (rv - b) > 45) rp[c] = 1;
      }
    }
    static const cv::Mat kRedBand = cv::getStructuringElement(cv::MORPH_ELLIPSE, cv::Size(5, 5));
    cv::Mat near_red;
    cv::dilate(red_core, near_red, kRedBand);
    for (int r = 0; r < h; ++r) {
      const uint8_t * nr = near_red.ptr<uint8_t>(r);
      float * s_ptr = sig_raw.ptr<float>(r);
      for (int c = 0; c < w; ++c) {
        if (nr[c] == 0) s_ptr[c] = 0.0f;
      }
    }
  }

  return sig_raw;
}

struct InitQuad
{
  std::array<cv::Point2d, 4> corners{};  // TL, TR, BR, BL
  cv::Point2d center{0.0, 0.0};
  double span = 0.0;
};

InitQuad init_corners_from_outer_contour(const std::vector<cv::Point> & cnt)
{
  const cv::RotatedRect rect = cv::minAreaRect(cnt);
  cv::Point2f box_f[4];
  rect.points(box_f);
  std::array<cv::Point2d, 4> box;
  for (int i = 0; i < 4; ++i) box[i] = cv::Point2d(box_f[i].x, box_f[i].y);

  std::sort(box.begin(), box.end(), [](const cv::Point2d & a, const cv::Point2d & b) {
    return a.y < b.y;
  });
  cv::Point2d r_tl = box[0].x <= box[1].x ? box[0] : box[1];
  cv::Point2d r_tr = box[0].x <= box[1].x ? box[1] : box[0];
  cv::Point2d r_bl = box[2].x <= box[3].x ? box[2] : box[3];
  cv::Point2d r_br = box[2].x <= box[3].x ? box[3] : box[2];

  cv::Point2d u_dir = (r_tr - r_tl) + (r_br - r_bl);
  const double unorm = std::hypot(u_dir.x, u_dir.y) + 1e-9;
  u_dir *= (1.0 / unorm);
  cv::Point2d v_dir = (r_bl - r_tl) + (r_br - r_tr);
  const double vnorm = std::hypot(v_dir.x, v_dir.y) + 1e-9;
  v_dir *= (1.0 / vnorm);
  const cv::Point2d rcenter(rect.center.x, rect.center.y);

  const std::size_t n = cnt.size();
  std::vector<double> u_p(n), v_p(n);
  for (std::size_t i = 0; i < n; ++i) {
    const double dx = static_cast<double>(cnt[i].x) - rcenter.x;
    const double dy = static_cast<double>(cnt[i].y) - rcenter.y;
    u_p[i] = dx * u_dir.x + dy * u_dir.y;
    v_p[i] = dx * v_dir.x + dy * v_dir.y;
  }

  const double u_lo = percentile_vec(u_p, 1.0);
  const double u_hi = percentile_vec(u_p, 99.0);
  const double v_lo = percentile_vec(v_p, 1.0);
  const double v_hi = percentile_vec(v_p, 99.0);
  const double u_mid = 0.5 * (u_lo + u_hi);
  const double v_mid = 0.5 * (v_lo + v_hi);
  const double u_half = std::max(4.0, 0.5 * (u_hi - u_lo));
  const double v_half = std::max(4.0, 0.5 * (v_hi - v_lo));

  std::vector<double> un(n), vn(n);
  for (std::size_t i = 0; i < n; ++i) {
    un[i] = (u_p[i] - u_mid) / u_half;
    vn[i] = (v_p[i] - v_mid) / v_half;
  }

  auto fit_side_binned = [&](const std::vector<double> & along,
                             const std::vector<double> & across,
                             bool take_min) -> Line2d {
    constexpr int kBins = 12;
    constexpr double kRange = 0.62;
    std::array<int, kBins> best_idx;
    best_idx.fill(-1);
    std::array<double, kBins> best_val;
    best_val.fill(take_min ? 1e18 : -1e18);

    for (std::size_t i = 0; i < n; ++i) {
      const double al = along[i];
      if (std::abs(al) >= kRange) continue;
      int bin = static_cast<int>(((al + kRange) / (2.0 * kRange)) * kBins);
      if (bin < 0) bin = 0;
      if (bin >= kBins) bin = kBins - 1;
      const double ac = across[i];
      if ((take_min && ac < best_val[bin]) || (!take_min && ac > best_val[bin])) {
        best_val[bin] = ac;
        best_idx[bin] = static_cast<int>(i);
      }
    }

    std::vector<cv::Point2f> picked;
    picked.reserve(kBins);
    for (int b = 0; b < kBins; ++b) {
      if (best_idx[b] >= 0) {
        const auto & p = cnt[static_cast<std::size_t>(best_idx[b])];
        picked.emplace_back(static_cast<float>(p.x), static_cast<float>(p.y));
      }
    }
    if (picked.size() < 4) return {};
    cv::Vec4f fl;
    cv::fitLine(picked, fl, cv::DIST_HUBER, 0.0, 0.01, 0.01);
    return {fl[0], fl[1], fl[2], fl[3], true};
  };

  const Line2d l_top = fit_side_binned(un, vn, true);
  const Line2d l_bot = fit_side_binned(un, vn, false);
  const Line2d l_lef = fit_side_binned(vn, un, true);
  const Line2d l_rig = fit_side_binned(vn, un, false);

  const double span = std::min(u_half, v_half) * 2.0;
  auto tl = intersect_lines(l_top, l_lef);
  auto tr = intersect_lines(l_top, l_rig);
  auto br = intersect_lines(l_bot, l_rig);
  auto bl = intersect_lines(l_bot, l_lef);
  if (tl && tr && br && bl) {
    return {{*tl, *tr, *br, *bl}, 0.25 * (*tl + *tr + *br + *bl), span};
  }
  return {{r_tl, r_tr, r_br, r_bl}, rcenter, span};
}

struct RidgeMeasurement
{
  double s_left = 0.0;
  std::optional<double> s_right;
  double peak_val = 0.0;
};

std::optional<RidgeMeasurement> measure_outermost_ridge(
  const std::vector<double> & ss_v,
  const std::vector<double> & vals,
  double thr_pk)
{
  const int n = static_cast<int>(vals.size());
  if (n < 5) return std::nullopt;

  int a = -1;
  for (int i = 0; i < n; ++i) {
    if (vals[i] >= thr_pk) {
      a = i;
      break;
    }
  }
  if (a < 0 || a >= n - 1) return std::nullopt;

  int peak_idx = a;
  double peak_val = vals[a];
  double min_after_peak = peak_val;
  for (int k = a; k + 1 < n; ++k) {
    const double v_next = vals[k + 1];
    if (v_next > peak_val) {
      peak_val = v_next;
      peak_idx = k + 1;
      min_after_peak = peak_val;
    } else {
      if (v_next < min_after_peak) min_after_peak = v_next;
      if (v_next < 0.55 * peak_val) break;
      if (min_after_peak < 0.96 * peak_val && v_next > min_after_peak + 2.0) break;
    }
  }

  if (peak_idx == n - 1 && vals[n - 1] >= vals[n - 2]) return std::nullopt;

  // FW65M: 65% 峰值线性插值跨点，落在物理灯条陡坡上，高于 45~55% 的亚克力反光与内侧数字谷底。
  const double cut_val = 0.65 * peak_val;

  double s_left = 0.0;
  bool found_left = false;
  double min_out = peak_val;
  for (int l_i = peak_idx; l_i > 0; --l_i) {
    const double v_cur = vals[l_i];
    const double v_prv = vals[l_i - 1];
    if (v_cur < min_out) min_out = v_cur;
    if (v_prv < cut_val) {
      const double denom = v_cur - v_prv;
      const double frac = denom > 1e-6 ? (v_cur - cut_val) / denom : 0.5;
      s_left = ss_v[l_i] - frac * (ss_v[l_i] - ss_v[l_i - 1]);
      found_left = true;
      break;
    }
    if (min_out < 0.76 * peak_val && v_prv > min_out + 3.0) break;
  }
  if (!found_left) return std::nullopt;

  std::optional<double> s_right;
  double min_in = peak_val;
  for (int r_i = peak_idx; r_i < n - 1; ++r_i) {
    const double v_cur = vals[r_i];
    const double v_nxt = vals[r_i + 1];
    if (v_cur < min_in) min_in = v_cur;
    if (v_nxt < cut_val) {
      const double denom = v_cur - v_nxt;
      const double frac = denom > 1e-6 ? (v_cur - cut_val) / denom : 0.5;
      s_right = ss_v[r_i] + frac * (ss_v[r_i + 1] - ss_v[r_i]);
      break;
    }
    if (min_in < 0.76 * peak_val && v_nxt > min_in + 3.0) break;
  }

  return RidgeMeasurement{s_left, s_right, peak_val};
}

struct ScanPassResult
{
  std::array<Line2d, 4> lines{};
  std::array<double, 4> cov{0.0, 0.0, 0.0, 0.0};
  std::array<double, 4> rmse{99.0, 99.0, 99.0, 99.0};
  double ring_thick = 3.0;
};

ScanPassResult scan_four_edges(
  const cv::Mat & sig_raw,
  double p98,
  const std::array<cv::Point2d, 4> & corners_init,
  const cv::Point2d & center,
  double span,
  std::optional<double> strict_prior_tol)
{
  ScanPassResult out;
  const int h = sig_raw.rows;
  const int w = sig_raw.cols;
  out.ring_thick = std::clamp(0.075 * span, 2.0, 13.0);

  constexpr int kSamples = 26;
  constexpr std::array<double, 5> kTanFracs{-0.50, -0.25, 0.0, 0.25, 0.50};
  constexpr std::array<double, 5> kTanWts{0.15, 0.22, 0.26, 0.22, 0.15};
  const double global_floor = std::max(30.0, 0.17 * p98);

  const std::array<std::pair<cv::Point2d, cv::Point2d>, 4> chords{{
    {corners_init[0], corners_init[1]},  // top
    {corners_init[3], corners_init[2]},  // bottom
    {corners_init[0], corners_init[3]},  // left
    {corners_init[1], corners_init[2]}   // right
  }};

  struct Profile1D
  {
    cv::Point2d base;
    std::vector<double> ss_v;
    std::vector<double> vals_s;
  };

  const double top_len = std::hypot(corners_init[1].x - corners_init[0].x, corners_init[1].y - corners_init[0].y);
  const double bot_len = std::hypot(corners_init[2].x - corners_init[3].x, corners_init[2].y - corners_init[3].y);
  const double lef_len = std::hypot(corners_init[3].x - corners_init[0].x, corners_init[3].y - corners_init[0].y);
  const double rig_len = std::hypot(corners_init[2].x - corners_init[1].x, corners_init[2].y - corners_init[1].y);
  const double width_est = 0.5 * (top_len + bot_len);
  const double height_est = 0.5 * (lef_len + rig_len);

  for (int e = 0; e < 4; ++e) {
    const cv::Point2d & p0 = chords[e].first;
    const cv::Point2d & p1 = chords[e].second;
    const cv::Point2d d = p1 - p0;
    const double L = std::hypot(d.x, d.y);
    if (L < 8.0) continue;

    const cv::Point2d t_hat(d.x / L, d.y / L);
    cv::Point2d n_hat(-t_hat.y, t_hat.x);
    const cv::Point2d mid = 0.5 * (p0 + p1);
    if (n_hat.x * (center.x - mid.x) + n_hat.y * (center.y - mid.y) < 0.0) {
      n_hat = -n_hat;
    }

    const bool is_horiz = (e == RM2027_EDGE_TOP || e == RM2027_EDGE_BOTTOM);
    const double n_leds = is_horiz ? 18.0 : 16.0;
    const double led_pitch = L / n_leds;
    // 法向跨度（上下边对应板高 height，左右边对应板宽 width）：
    // 18x16 点阵内侧数字距外框 2 格（宽的 11.8%、高的 13.3%），有先验时法向容差不得跨过 1 格暗缝！
    const double perp_span = is_horiz ? height_est : width_est;
    std::optional<double> edge_prior_tol = strict_prior_tol;
    if (edge_prior_tol.has_value()) {
      const double geom_cap = std::clamp((is_horiz ? 0.105 : 0.092) * perp_span, 2.2, 11.0);
      edge_prior_tol = std::min(*edge_prior_tol, geom_cap);
    }

    double s_min = 0.0, s_max = 0.0;
    if (edge_prior_tol.has_value()) {
      s_min = -(*edge_prior_tol + 1.5);
      s_max = *edge_prior_tol + 1.5;
    } else {
      s_min = -std::max(5.5, 1.35 * out.ring_thick);
      s_max = std::max(13.5, 2.35 * out.ring_thick);
    }
    const int s_steps = static_cast<int>(std::llround((s_max - s_min) * 2.0)) + 1;
    std::vector<double> ss(static_cast<std::size_t>(s_steps));
    for (int i = 0; i < s_steps; ++i) {
      ss[i] = s_min + (s_max - s_min) * static_cast<double>(i) / static_cast<double>(std::max(1, s_steps - 1));
    }

    std::vector<Profile1D> profiles;
    profiles.reserve(kSamples);
    std::vector<double> peak_vals_edge;
    peak_vals_edge.reserve(kSamples);

    for (int si = 0; si < kSamples; ++si) {
      const double t = 0.20 + 0.60 * static_cast<double>(si) / static_cast<double>(kSamples - 1);
      const cv::Point2d base = p0 + t * d;

      std::vector<double> ss_v;
      std::vector<double> vals;
      ss_v.reserve(ss.size());
      vals.reserve(ss.size());

      for (double s : ss) {
        double acc = 0.0;
        bool ok = true;
        for (int ti = 0; ti < 5; ++ti) {
          const double dt_off = kTanFracs[ti] * led_pitch;
          const double bx = base.x + dt_off * t_hat.x + s * n_hat.x;
          const double by = base.y + dt_off * t_hat.y + s * n_hat.y;
          if (bx < 0.0 || bx >= static_cast<double>(w - 1) ||
              by < 0.0 || by >= static_cast<double>(h - 1)) {
            ok = false;
            break;
          }
          acc += kTanWts[ti] * bilinear_sample_f32(sig_raw, bx, by);
        }
        if (ok) {
          ss_v.push_back(s);
          vals.push_back(acc);
        }
      }

      if (vals.size() < 7) continue;
      std::vector<double> vals_s = vals;
      for (std::size_t k = 1; k + 1 < vals.size(); ++k) {
        vals_s[k] = 0.25 * vals[k - 1] + 0.50 * vals[k] + 0.25 * vals[k + 1];
      }

      if (auto probe = measure_outermost_ridge(ss_v, vals_s, global_floor); probe.has_value()) {
        peak_vals_edge.push_back(probe->peak_val);
      }
      profiles.push_back({base, std::move(ss_v), std::move(vals_s)});
    }

    if (profiles.empty() || peak_vals_edge.empty()) continue;

    const double edge_p80 = percentile_vec(peak_vals_edge, 80.0);
    const double thr_pk = std::max(global_floor, 0.68 * edge_p80);

    struct RawMeas
    {
      cv::Point2d base;
      double s_left;
      std::optional<double> s_right;
    };
    std::vector<RawMeas> raw_meas;
    raw_meas.reserve(profiles.size());
    std::vector<double> clean_hws;
    clean_hws.reserve(profiles.size());

    for (const auto & prof : profiles) {
      auto mres = measure_outermost_ridge(prof.ss_v, prof.vals_s, thr_pk);
      if (!mres.has_value()) continue;
      raw_meas.push_back({prof.base, mres->s_left, mres->s_right});
      if (mres->s_right.has_value() && *mres->s_right > mres->s_left) {
        const double hw = 0.5 * (*mres->s_right - mres->s_left);
        if (hw <= 1.25 * out.ring_thick) {
          clean_hws.push_back(hw);
        }
      }
    }

    const double med_hw =
      clean_hws.size() >= 4 ? percentile_vec(clean_hws, 50.0) : 0.45 * out.ring_thick;

    std::vector<cv::Point2d> pts;
    pts.reserve(raw_meas.size());
    for (const auto & rm : raw_meas) {
      double s_cen = 0.0;
      if (rm.s_right.has_value() && *rm.s_right > rm.s_left) {
        const double hw = 0.5 * (*rm.s_right - rm.s_left);
        s_cen = (hw <= 1.25 * med_hw) ? 0.5 * (rm.s_left + *rm.s_right) : (rm.s_left + med_hw);
      } else {
        s_cen = rm.s_left + med_hw;
      }
      if (edge_prior_tol.has_value() && std::abs(s_cen) > *edge_prior_tol) continue;
      pts.emplace_back(rm.base.x + s_cen * n_hat.x, rm.base.y + s_cen * n_hat.y);
    }

    out.cov[e] = static_cast<double>(pts.size()) / static_cast<double>(kSamples);
    if (pts.size() >= 8) {
      std::vector<cv::Point2f> pts_f;
      pts_f.reserve(pts.size());
      for (const auto & p : pts) {
        pts_f.emplace_back(static_cast<float>(p.x), static_cast<float>(p.y));
      }
      cv::Vec4f fl;
      cv::fitLine(pts_f, fl, cv::DIST_HUBER, 0.0, 0.01, 0.01);
      double vx = fl[0], vy = fl[1], x0 = fl[2], y0 = fl[3];
      const double inlier_thr = std::max(1.1, 0.18 * out.ring_thick);

      std::vector<cv::Point2f> pts_in;
      pts_in.reserve(pts.size());
      for (const auto & p : pts) {
        const double perp = std::abs((p.x - x0) * (-vy) + (p.y - y0) * vx);
        if (perp < inlier_thr) {
          pts_in.emplace_back(static_cast<float>(p.x), static_cast<float>(p.y));
        }
      }
      const auto & final_pts = (pts_in.size() >= 8) ? pts_in : pts_f;
      if (pts_in.size() >= 8) {
        cv::fitLine(pts_in, fl, cv::DIST_L2, 0.0, 0.01, 0.01);
        vx = fl[0];
        vy = fl[1];
        x0 = fl[2];
        y0 = fl[3];
        out.cov[e] = static_cast<double>(pts_in.size()) / static_cast<double>(kSamples);
      }

      double sq_sum = 0.0;
      for (const auto & p : final_pts) {
        const double perp = (static_cast<double>(p.x) - x0) * (-vy) + (static_cast<double>(p.y) - y0) * vx;
        sq_sum += perp * perp;
      }
      out.lines[e] = {vx, vy, x0, y0, true};
      out.rmse[e] = std::sqrt(sq_sum / static_cast<double>(final_pts.size()));
    }
  }

  return out;
}

// 官方 RMUC 2027 附录 3（第 94–99 页）精确 18x16 点阵原图（与 Bevy rm2027.rs 逐字一致），
// 匹配时仅取内部 r=2..13, c=2..15（12x14 区域），排除外圈 60 颗共享灯环与 1 格暗缝。
struct PatternTemplate
{
  ArmorName name;
  std::array<const char *, 16> rows;
};

const std::array<PatternTemplate, 6> & rm2027_templates()
{
  // RMUC 2027 仅存在 6 种合法图案（1/3/4/7哨兵/基地/前哨站，不含 2 与 5），
  // 剔除不存在的 2/5 模板可消除远距斜视时 3<->5 抖动误分类。
  static const std::array<PatternTemplate, 6> kTemplates{{
    {ArmorName::one, {{
      ".################.",
      "#................#",
      "#.......###......#",
      "#......####......#",
      "#.....#####......#",
      "#....######......#",
      "#....##.###......#",
      "#.......###......#",
      "#.......###......#",
      "#.......###......#",
      "#.......###......#",
      "#.......###......#",
      "#.......###......#",
      "#.......###......#",
      "#................#",
      ".################."
    }}},
    {ArmorName::three, {{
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
      ".################."
    }}},
    {ArmorName::four, {{
      ".################.",
      "#................#",
      "#.........##.....#",
      "#........###.....#",
      "#.......####.....#",
      "#......#####.....#",
      "#.....##.###.....#",
      "#....##..###.....#",
      "#...##...###.....#",
      "#..##....###.....#",
      "#..##########....#",
      "#..##########....#",
      "#........###.....#",
      "#........###.....#",
      "#................#",
      ".################."
    }}},
    // RMUC 2027 哨兵为 7 号图案
    {ArmorName::sentry, {{
      ".################.",
      "#................#",
      "#....########....#",
      "#....########....#",
      "#....########....#",
      "#.........###....#",
      "#.........###....#",
      "#.........###....#",
      "#.........###....#",
      "#.........###....#",
      "#.........###....#",
      "#.........###....#",
      "#.........###....#",
      "#.........###....#",
      "#................#",
      ".################."
    }}},
    {ArmorName::base, {{
      ".################.",
      "#................#",
      "#.....######.....#",
      "#....#.#..#.#....#",
      "#...#..#..#..#...#",
      "#...#..#..#..#...#",
      "#...#..#..#..#...#",
      "#...#.##..##.#...#",
      "#..############..#",
      "#..#...#..#...#..#",
      "#..#...#..#...#..#",
      "#..#...#..#...#..#",
      "#..#..##..##..#..#",
      "#..############..#",
      "#................#",
      ".################."
    }}},
    {ArmorName::outpost, {{
      ".################.",
      "#................#",
      "#.....######.....#",
      "#.....#....#.....#",
      "#.....#.##.#.....#",
      "#.....#....#.....#",
      "#.....######.....#",
      "#.....#.##.#.....#",
      "#.....#.##.#.....#",
      "#.....#.##.#.....#",
      "#....#.####.#....#",
      "#...#..#..#..#...#",
      "#..#..#....#..#..#",
      "#..############..#",
      "#................#",
      ".################."
    }}}
  }};
  return kTemplates;
}

}  // namespace

Rm2027FitResult extract_rm2027_corners(
  const cv::Mat & roi_bgr,
  Color color,
  const std::optional<std::array<cv::Point2f, 4>> & pose_prior)
{
  const auto t0 = std::chrono::steady_clock::now();
  Rm2027FitResult result;
  if (roi_bgr.empty() || roi_bgr.rows < 12 || roi_bgr.cols < 12) {
    return result;
  }

  const cv::Mat sig_raw = build_team_signal(roi_bgr, color);
  const double p98 = percentile_mat_f32(sig_raw, 98.5);
  if (p98 < 35.0) {
    result.elapsed_ms = std::chrono::duration<double, std::milli>(
      std::chrono::steady_clock::now() - t0).count();
    return result;
  }

  InitQuad init;
  std::optional<double> prior_tol;
  if (pose_prior.has_value()) {
    for (int i = 0; i < 4; ++i) {
      init.corners[i] = cv::Point2d((*pose_prior)[i].x, (*pose_prior)[i].y);
    }
    init.center = 0.25 * (init.corners[0] + init.corners[1] + init.corners[2] + init.corners[3]);
    const double top_len = std::hypot(init.corners[1].x - init.corners[0].x, init.corners[1].y - init.corners[0].y);
    const double left_len = std::hypot(init.corners[3].x - init.corners[0].x, init.corners[3].y - init.corners[0].y);
    init.span = 0.5 * (top_len + left_len);
    prior_tol = std::clamp(0.11 * init.span, 2.5, 11.0);
  } else {
    cv::Mat sig_mask;
    cv::GaussianBlur(sig_raw, sig_mask, cv::Size(3, 3), 0.0);
    const double thr = std::max(28.0, 0.17 * p98);
    cv::Mat mask(sig_raw.rows, sig_raw.cols, CV_8UC1);
    for (int r = 0; r < sig_raw.rows; ++r) {
      const float * sp = sig_mask.ptr<float>(r);
      uint8_t * mp = mask.ptr<uint8_t>(r);
      for (int c = 0; c < sig_raw.cols; ++c) {
        mp[c] = (sp[c] >= thr) ? 255 : 0;
      }
    }
    const int k = std::max(roi_bgr.rows, roi_bgr.cols) < 120 ? 3 : 5;
    cv::Mat mask_closed;
    cv::morphologyEx(
      mask, mask_closed, cv::MORPH_CLOSE,
      cv::getStructuringElement(cv::MORPH_ELLIPSE, cv::Size(k, k)));
    std::vector<std::vector<cv::Point>> cnts;
    cv::findContours(mask_closed, cnts, cv::RETR_EXTERNAL, cv::CHAIN_APPROX_NONE);
    if (cnts.empty()) {
      result.elapsed_ms = std::chrono::duration<double, std::milli>(
        std::chrono::steady_clock::now() - t0).count();
      return result;
    }
    auto best_it = std::max_element(
      cnts.begin(), cnts.end(),
      [](const auto & a, const auto & b) { return cv::contourArea(a) < cv::contourArea(b); });
    if (cv::contourArea(*best_it) < 100.0) {
      result.elapsed_ms = std::chrono::duration<double, std::milli>(
        std::chrono::steady_clock::now() - t0).count();
      return result;
    }
    init = init_corners_from_outer_contour(*best_it);
  }

  ScanPassResult pass = scan_four_edges(sig_raw, p98, init.corners, init.center, init.span, prior_tol);

  // 无外部先验时执行第二遍窄窗精修：用第一遍交点重置切向/法向，消除大透视斜视余差。
  if (!pose_prior.has_value() &&
      pass.lines[0].valid && pass.lines[1].valid &&
      pass.lines[2].valid && pass.lines[3].valid) {
    auto tl = intersect_lines(pass.lines[RM2027_EDGE_TOP], pass.lines[RM2027_EDGE_LEFT]);
    auto tr = intersect_lines(pass.lines[RM2027_EDGE_TOP], pass.lines[RM2027_EDGE_RIGHT]);
    auto br = intersect_lines(pass.lines[RM2027_EDGE_BOTTOM], pass.lines[RM2027_EDGE_RIGHT]);
    auto bl = intersect_lines(pass.lines[RM2027_EDGE_BOTTOM], pass.lines[RM2027_EDGE_LEFT]);
    if (tl && tr && br && bl) {
      const std::array<cv::Point2d, 4> refined_init{*tl, *tr, *br, *bl};
      const cv::Point2d refined_center = 0.25 * (*tl + *tr + *br + *bl);
      pass = scan_four_edges(
        sig_raw, p98, refined_init, refined_center, init.span,
        std::max(4.0, 0.85 * pass.ring_thick));
    }
  }

  const double max_rmse = std::max(0.95, 0.14 * pass.ring_thick);
  for (int e = 0; e < 4; ++e) {
    result.edge_cov[e] = pass.cov[e];
    result.edge_rmse[e] = pass.rmse[e];
    result.edge_good[e] =
      pass.lines[e].valid && pass.cov[e] >= 0.65 && pass.rmse[e] <= max_rmse;
  }

  // 上下横边外溢保护（防大斜视凹槽自遮挡时左/右竖边误锁内部数字笔画）：
  // 真实外环上下横灯条止于虚拟角点内侧 1 格（t ∈ [0.06, 0.94]）；若拟合出的左/右边外侧
  // （t ∈ [-0.22, -0.06] 或 [1.06, 1.22]）沿顶/底线仍有连续高亮点亮，则该竖边必然偏内，强制降级为 Tier 2！
  if (result.edge_good[RM2027_EDGE_TOP] && result.edge_good[RM2027_EDGE_BOTTOM]) {
    const double overshoot_thr = std::max(55.0, 0.42 * p98);
    auto check_side_overshoot = [&](int side_edge, double t_start, double t_end) -> bool {
      if (!result.edge_good[side_edge]) return false;
      auto tl = intersect_lines(pass.lines[RM2027_EDGE_TOP], pass.lines[RM2027_EDGE_LEFT]);
      auto tr = intersect_lines(pass.lines[RM2027_EDGE_TOP], pass.lines[RM2027_EDGE_RIGHT]);
      auto br = intersect_lines(pass.lines[RM2027_EDGE_BOTTOM], pass.lines[RM2027_EDGE_RIGHT]);
      auto bl = intersect_lines(pass.lines[RM2027_EDGE_BOTTOM], pass.lines[RM2027_EDGE_LEFT]);
      if (!tl || !tr || !br || !bl) return false;
      int bright_hits = 0;
      for (int hb = 0; hb < 2; ++hb) {
        const cv::Point2d a = (hb == 0) ? *tl : *bl;
        const cv::Point2d b = (hb == 0) ? *tr : *br;
        for (int k = 0; k < 5; ++k) {
          const double t = t_start + (t_end - t_start) * static_cast<double>(k) / 4.0;
          const double px = a.x + t * (b.x - a.x);
          const double py = a.y + t * (b.y - a.y);
          if (px >= 1.0 && px < sig_raw.cols - 2 && py >= 1.0 && py < sig_raw.rows - 2) {
            if (bilinear_sample_f32(sig_raw, px, py) >= overshoot_thr) ++bright_hits;
          }
        }
      }
      return bright_hits >= 4;
    };
    if (check_side_overshoot(RM2027_EDGE_LEFT, -0.22, -0.06)) {
      result.edge_good[RM2027_EDGE_LEFT] = false;
    }
    if (check_side_overshoot(RM2027_EDGE_RIGHT, 1.06, 1.22)) {
      result.edge_good[RM2027_EDGE_RIGHT] = false;
    }
  }

  int good_cnt = 0;
  double good_rmse_sum = 0.0;
  for (int e = 0; e < 4; ++e) {
    if (result.edge_good[e]) {
      ++good_cnt;
      good_rmse_sum += pass.rmse[e];
    }
  }
  if (good_cnt > 0) {
    result.mean_good_rmse = good_rmse_sum / static_cast<double>(good_cnt);
  }

  if (good_cnt == 4) {
    auto tl = intersect_lines(pass.lines[RM2027_EDGE_TOP], pass.lines[RM2027_EDGE_LEFT]);
    auto tr = intersect_lines(pass.lines[RM2027_EDGE_TOP], pass.lines[RM2027_EDGE_RIGHT]);
    auto br = intersect_lines(pass.lines[RM2027_EDGE_BOTTOM], pass.lines[RM2027_EDGE_RIGHT]);
    auto bl = intersect_lines(pass.lines[RM2027_EDGE_BOTTOM], pass.lines[RM2027_EDGE_LEFT]);
    if (tl && tr && br && bl) {
      const double len_t = std::hypot(tr->x - tl->x, tr->y - tl->y);
      const double len_b = std::hypot(br->x - bl->x, br->y - bl->y);
      const double len_l = std::hypot(bl->x - tl->x, bl->y - tl->y);
      const double len_r = std::hypot(br->x - tr->x, br->y - tr->y);
      const double rat_tb = std::min(len_t, len_b) / (std::max(len_t, len_b) + 1e-6);
      const double rat_lr = std::min(len_l, len_r) / (std::max(len_l, len_r) + 1e-6);
      const double ar = (0.5 * (len_t + len_b)) / (0.5 * (len_l + len_r) + 1e-6);
      if (rat_tb > 0.70 && rat_lr > 0.70 && ar >= 0.30 && ar <= 1.65) {
        result.corners = {
          cv::Point2f(static_cast<float>(tl->x), static_cast<float>(tl->y)),
          cv::Point2f(static_cast<float>(tr->x), static_cast<float>(tr->y)),
          cv::Point2f(static_cast<float>(br->x), static_cast<float>(br->y)),
          cv::Point2f(static_cast<float>(bl->x), static_cast<float>(bl->y))};
        result.has_corners = true;
        result.tier = 1;
      } else {
        result.tier = 2;
      }
    }
  }

  if (result.tier != 1 &&
      (result.edge_good[RM2027_EDGE_LEFT] || result.edge_good[RM2027_EDGE_RIGHT]) &&
      good_cnt >= 2) {
    result.tier = 2;
    if (pose_prior.has_value()) {
      const std::array<std::pair<cv::Point2d, cv::Point2d>, 4> chords{{
        {init.corners[0], init.corners[1]},
        {init.corners[3], init.corners[2]},
        {init.corners[0], init.corners[3]},
        {init.corners[1], init.corners[2]}
      }};
      std::array<Line2d, 4> fused;
      for (int e = 0; e < 4; ++e) {
        if (result.edge_good[e]) {
          fused[e] = pass.lines[e];
        } else {
          const cv::Point2d d = chords[e].second - chords[e].first;
          const double L = std::hypot(d.x, d.y) + 1e-9;
          fused[e] = {d.x / L, d.y / L, chords[e].first.x, chords[e].first.y, true};
        }
      }
      auto tl = intersect_lines(fused[RM2027_EDGE_TOP], fused[RM2027_EDGE_LEFT]);
      auto tr = intersect_lines(fused[RM2027_EDGE_TOP], fused[RM2027_EDGE_RIGHT]);
      auto br = intersect_lines(fused[RM2027_EDGE_BOTTOM], fused[RM2027_EDGE_RIGHT]);
      auto bl = intersect_lines(fused[RM2027_EDGE_BOTTOM], fused[RM2027_EDGE_LEFT]);
      if (tl && tr && br && bl) {
        result.corners = {
          cv::Point2f(static_cast<float>(tl->x), static_cast<float>(tl->y)),
          cv::Point2f(static_cast<float>(tr->x), static_cast<float>(tr->y)),
          cv::Point2f(static_cast<float>(br->x), static_cast<float>(br->y)),
          cv::Point2f(static_cast<float>(bl->x), static_cast<float>(bl->y))};
        result.has_corners = true;
      }
    }
  }

  result.elapsed_ms = std::chrono::duration<double, std::milli>(
    std::chrono::steady_clock::now() - t0).count();
  return result;
}

Rm2027PatternMatch classify_rm2027_pattern(
  const cv::Mat & roi_bgr,
  const std::array<cv::Point2f, 4> & corners,
  Color color)
{
  Rm2027PatternMatch match;
  if (roi_bgr.empty()) return match;

  // 外环灯条中心分别对应 18x16 点阵的 c=0, c=17 和 r=0, r=15。
  // 映射到 54x48（每格 3x3 像素），OpenCV 像素中心整数坐标使每格中心精确落在 (3*c+1, 3*r+1)。
  constexpr int kScale = 3;
  constexpr int kW = 18 * kScale;
  constexpr int kH = 16 * kScale;
  const std::array<cv::Point2f, 4> src_pts = corners;
  const std::array<cv::Point2f, 4> dst_pts{{
    {1.0f, 1.0f},
    {static_cast<float>(17 * kScale + 1), 1.0f},
    {static_cast<float>(17 * kScale + 1), static_cast<float>(15 * kScale + 1)},
    {1.0f, static_cast<float>(15 * kScale + 1)}
  }};

  const cv::Mat H = cv::getPerspectiveTransform(src_pts.data(), dst_pts.data());
  if (H.empty()) return match;

  cv::Mat warped_bgr;
  cv::warpPerspective(roi_bgr, warped_bgr, H, cv::Size(kW, kH), cv::INTER_LINEAR, cv::BORDER_CONSTANT);
  const cv::Mat warped_sig = build_team_signal(warped_bgr, color);

  // 采样内部 12x14 格（r=2..13, c=2..15），每格取中心 3x3 加权均值
  constexpr int kRows = 12;
  constexpr int kCols = 14;
  constexpr int kCells = kRows * kCols;
  std::array<float, kCells> obs{};
  double obs_mean = 0.0;
  for (int r = 0; r < kRows; ++r) {
    const int yr = (r + 2) * kScale;
    for (int c = 0; c < kCols; ++c) {
      const int xc = (c + 2) * kScale;
      const float v =
        0.50f * warped_sig.at<float>(yr + 1, xc + 1) +
        0.125f * (warped_sig.at<float>(yr, xc + 1) + warped_sig.at<float>(yr + 2, xc + 1) +
                  warped_sig.at<float>(yr + 1, xc) + warped_sig.at<float>(yr + 1, xc + 2));
      obs[static_cast<std::size_t>(r * kCols + c)] = v;
      obs_mean += static_cast<double>(v);
    }
  }
  obs_mean /= static_cast<double>(kCells);
  double obs_var = 0.0;
  for (float v : obs) {
    const double d = static_cast<double>(v) - obs_mean;
    obs_var += d * d;
  }
  const double obs_std = std::sqrt(obs_var);
  if (obs_std < 1e-3) return match;

  for (const auto & tmpl : rm2027_templates()) {
    double tmpl_mean = 0.0;
    std::array<double, kCells> tv{};
    for (int r = 0; r < kRows; ++r) {
      for (int c = 0; c < kCols; ++c) {
        const double val = (tmpl.rows[r + 2][c + 2] == '#') ? 1.0 : 0.0;
        tv[static_cast<std::size_t>(r * kCols + c)] = val;
        tmpl_mean += val;
      }
    }
    tmpl_mean /= static_cast<double>(kCells);
    double num = 0.0;
    double tmpl_var = 0.0;
    for (int i = 0; i < kCells; ++i) {
      const double dt = tv[static_cast<std::size_t>(i)] - tmpl_mean;
      const double dob = static_cast<double>(obs[static_cast<std::size_t>(i)]) - obs_mean;
      num += dt * dob;
      tmpl_var += dt * dt;
    }
    const float ncc = static_cast<float>(num / (obs_std * std::sqrt(tmpl_var) + 1e-9));
    if (ncc > match.score) {
      match.second_score = match.score;
      match.score = ncc;
      match.name = tmpl.name;
    } else if (ncc > match.second_score) {
      match.second_score = ncc;
    }
  }

  return match;
}

}  // namespace auto_aim
