#include <fmt/core.h>

#include <algorithm>
#include <chrono>
#include <filesystem>
#include <fstream>
#include <map>
#include <numeric>
#include <opencv2/opencv.hpp>
#include <sstream>
#include <string>
#include <vector>

#include "tasks/auto_aim/rm2027_edge_fitter.hpp"
#include "tasks/auto_aim/yolo.hpp"

namespace
{
std::pair<float, float> quad_wh(const std::vector<cv::Point2f> & pts)
{
  if (pts.size() < 4) return {0.0f, 0.0f};
  const float w = 0.5f * (
    static_cast<float>(cv::norm(pts[1] - pts[0])) +
    static_cast<float>(cv::norm(pts[2] - pts[3])));
  const float h = 0.5f * (
    static_cast<float>(cv::norm(pts[3] - pts[0])) +
    static_cast<float>(cv::norm(pts[2] - pts[1])));
  return {w, h};
}
}  // namespace

int main(int argc, char ** argv)
{
  const std::string cfg = (argc > 1) ? argv[1] : "configs/sim_daedalus_rm2027_pose.yaml";
  const std::string out_img =
    (argc > 2) ? argv[2]
               : "/home/ljq/.gemini/antigravity/brain/858583eb-c873-448c-a570-6d4a35ccbaa3/scratch/rm2027_pose_e2e_verify.png";

  auto_aim::YOLO yolo(cfg, false, auto_aim::YoloPerformanceMode::Latency);

  // Test across 6 diverse unseen images: Bevy full scene + real val (2m, 2m occ, 5m blue7, 5m red3, synth base/outpost)
  const std::string val_dir = "/home/ljq/Desktop/ljq_zq/rm2027_yolo/dataset/images/val";
  auto find_first = [&](const std::string & prefix, const std::string & must_contain = "") -> std::string {
    std::vector<std::string> hits;
    for (const auto & e : std::filesystem::directory_iterator(val_dir)) {
      const auto fn = e.path().filename().string();
      if (fn.rfind(prefix, 0) == 0 && (must_contain.empty() || fn.find(must_contain) != std::string::npos)) {
        hits.push_back(e.path().string());
      }
    }
    std::sort(hits.begin(), hits.end());
    return hits.empty() ? "" : hits[hits.size() / 2];
  };

  std::vector<std::pair<std::string, std::string>> samples = {
    {"Bevy RM2027 Scene (unseen!)", "/home/ljq/.gemini/antigravity/brain/858583eb-c873-448c-a570-6d4a35ccbaa3/scratch/new_armor_preview/bevy_rm2027_final.png"},
    {"Val Real 2m Red3", find_first("real_2m_red_3_")},
    {"Val Real 2m Occluded", find_first("real_2m_", "_occ")},
    {"Val Real 5m Blue7", find_first("real_5m_blue_7a_")},
    {"Val Real 5m Red3", find_first("real_5m_red_3_")},
    {"Val Synth Outpost/Base", find_first("synth_red_outpost_")},
  };

  // Warmup OpenVINO CPU
  cv::Mat warm = cv::imread(samples[0].second);
  for (int i = 0; i < 5; ++i) (void)yolo.detect(warm, i);

  std::vector<cv::Mat> tiles;
  std::vector<cv::Mat> zoom_crops;
  double total_ms = 0.0;
  int total_det = 0;

  for (const auto & [tag, path] : samples) {
    if (path.empty()) continue;
    cv::Mat img = cv::imread(path);
    if (img.empty()) continue;

    const auto t0 = std::chrono::steady_clock::now();
    auto armors = yolo.detect(img, 0);
    const double ms = std::chrono::duration<double, std::milli>(
      std::chrono::steady_clock::now() - t0).count();
    total_ms += ms;
    total_det += static_cast<int>(armors.size());

    cv::Mat vis = img.clone();
    std::string summary;
    for (const auto & a : armors) {
      const auto [fw, fh] = quad_wh(a.points);
      // Diagnostic probe: re-run fit_free and fit_prior on the final ROI to see tier/cov/rmse
      float min_x = 1e9f, min_y = 1e9f, max_x = -1e9f, max_y = -1e9f;
      for (const auto & p : a.points) {
        min_x = std::min(min_x, p.x);
        min_y = std::min(min_y, p.y);
        max_x = std::max(max_x, p.x);
        max_y = std::max(max_y, p.y);
      }
      const float span = std::max(max_x - min_x, max_y - min_y);
      const int pad = std::max(14, static_cast<int>(std::round(0.30f * span)));
      const int x1 = std::max(0, static_cast<int>(std::floor(min_x)) - pad);
      const int y1 = std::max(0, static_cast<int>(std::floor(min_y)) - pad);
      const int x2 = std::min(img.cols, static_cast<int>(std::ceil(max_x)) + pad);
      const int y2 = std::min(img.rows, static_cast<int>(std::ceil(max_y)) + pad);
      auto_aim::Rm2027FitResult diag_free, diag_prior;
      if (x2 - x1 >= 16 && y2 - y1 >= 16) {
        const cv::Mat roi = img(cv::Rect(x1, y1, x2 - x1, y2 - y1));
        std::array<cv::Point2f, 4> loc{};
        for (int k = 0; k < 4; ++k) loc[k] = a.points[k] - cv::Point2f(static_cast<float>(x1), static_cast<float>(y1));
        diag_free = auto_aim::extract_rm2027_corners(roi, a.color, std::nullopt);
        diag_prior = auto_aim::extract_rm2027_corners(roi, a.color, loc);
      }
      fmt::print(
        "    det {:12s} conf={:.2f} final_wh=({:.1f},{:.1f}) | free:T{} g={}{}{}{} rmse={:.2f} cov=({:.2f},{:.2f},{:.2f},{:.2f}) | prior:T{} g={}{}{}{} rmse={:.2f}\n",
        fmt::format("{}_{}", auto_aim::COLORS[a.color], auto_aim::ARMOR_NAMES[a.name]),
        a.confidence, fw, fh,
        diag_free.tier,
        int(diag_free.edge_good[0]), int(diag_free.edge_good[1]),
        int(diag_free.edge_good[2]), int(diag_free.edge_good[3]),
        diag_free.mean_good_rmse,
        diag_free.edge_cov[0], diag_free.edge_cov[1], diag_free.edge_cov[2], diag_free.edge_cov[3],
        diag_prior.tier,
        int(diag_prior.edge_good[0]), int(diag_prior.edge_good[1]),
        int(diag_prior.edge_good[2]), int(diag_prior.edge_good[3]),
        diag_prior.mean_good_rmse);

      const cv::Scalar col = (a.color == auto_aim::Color::red) ? cv::Scalar(40, 80, 255) : cv::Scalar(255, 190, 40);
      cv::rectangle(vis, a.box, col, 1);
      std::vector<cv::Point> poly;
      for (const auto & p : a.points) {
        poly.emplace_back(static_cast<int>(std::lround(p.x)), static_cast<int>(std::lround(p.y)));
      }
      cv::polylines(vis, poly, true, cv::Scalar(0, 255, 0), 2, cv::LINE_AA);
      for (const auto & p : poly) cv::circle(vis, p, 3, cv::Scalar(0, 255, 255), -1);
      const std::string lbl = fmt::format(
        "{}_{} {:.2f}", auto_aim::COLORS[a.color], auto_aim::ARMOR_NAMES[a.name], a.confidence);
      cv::putText(vis, lbl, {a.box.x, std::max(18, a.box.y - 5)},
        cv::FONT_HERSHEY_SIMPLEX, 0.55, cv::Scalar(0, 255, 255), 2, cv::LINE_AA);
      summary += lbl + " ";

      // Save high-resolution zoomed crop around this detection for sub-pixel visual inspection
      const int zpad = std::max(24, static_cast<int>(std::round(0.45f * span)));
      const int zx1 = std::max(0, static_cast<int>(std::floor(min_x)) - zpad);
      const int zy1 = std::max(0, static_cast<int>(std::floor(min_y)) - zpad);
      const int zx2 = std::min(img.cols, static_cast<int>(std::ceil(max_x)) + zpad);
      const int zy2 = std::min(img.rows, static_cast<int>(std::ceil(max_y)) + zpad);
      if (zx2 - zx1 >= 16 && zy2 - zy1 >= 16) {
        cv::Mat raw_crop = img(cv::Rect(zx1, zy1, zx2 - zx1, zy2 - zy1));
        const int cw = 280, ch = 280;
        const double zs = std::min(
          static_cast<double>(cw) / static_cast<double>(raw_crop.cols),
          static_cast<double>(ch - 26) / static_cast<double>(raw_crop.rows));
        const int rw = std::max(1, static_cast<int>(std::lround(raw_crop.cols * zs)));
        const int rh = std::max(1, static_cast<int>(std::lround(raw_crop.rows * zs)));
        const int ox = (cw - rw) / 2;
        const int oy = 26 + ((ch - 26) - rh) / 2;
        cv::Mat ztile(ch, cw, CV_8UC3, cv::Scalar(24, 24, 24));
        cv::resize(raw_crop, ztile(cv::Rect(ox, oy, rw, rh)), cv::Size(rw, rh), 0, 0, cv::INTER_NEAREST);
        std::vector<cv::Point> zpoly;
        for (const auto & p : a.points) {
          zpoly.emplace_back(
            ox + static_cast<int>(std::lround((p.x - static_cast<float>(zx1)) * zs)),
            oy + static_cast<int>(std::lround((p.y - static_cast<float>(zy1)) * zs)));
        }
        cv::polylines(ztile, zpoly, true, cv::Scalar(0, 255, 0), 2, cv::LINE_AA);
        for (const auto & p : zpoly) cv::circle(ztile, p, 3, cv::Scalar(0, 255, 255), -1);
        const std::string zhdr = fmt::format(
          "{} | {} T{}/{:.2f}", tag.substr(0, 14), lbl, diag_prior.tier, diag_prior.mean_good_rmse);
        cv::putText(ztile, zhdr, {6, 18}, cv::FONT_HERSHEY_SIMPLEX, 0.44, cv::Scalar(80, 255, 140), 1, cv::LINE_AA);
        zoom_crops.push_back(ztile);
      }
    }
    fmt::print("[E2E] {:26s} | {:5.2f} ms | det={} | {}\n", tag, ms, armors.size(), summary);

    cv::Mat tile;
    cv::resize(vis, tile, cv::Size(480, 360), 0, 0, cv::INTER_AREA);
    const std::string hdr = fmt::format("{} ({:.1f}ms, det={})", tag, ms, armors.size());
    cv::putText(tile, hdr, {8, 24}, cv::FONT_HERSHEY_SIMPLEX, 0.58, cv::Scalar(0, 0, 0), 3, cv::LINE_AA);
    cv::putText(tile, hdr, {8, 24}, cv::FONT_HERSHEY_SIMPLEX, 0.58, cv::Scalar(60, 255, 100), 1, cv::LINE_AA);
    tiles.push_back(tile);
  }

  while (tiles.size() < 6) tiles.push_back(cv::Mat::zeros(360, 480, CV_8UC3));
  cv::Mat row1, row2, grid;
  cv::hconcat(std::vector<cv::Mat>{tiles[0], tiles[1], tiles[2]}, row1);
  cv::hconcat(std::vector<cv::Mat>{tiles[3], tiles[4], tiles[5]}, row2);
  cv::vconcat(row1, row2, grid);
  cv::imwrite(out_img, grid);
  if (!zoom_crops.empty()) {
    const int cols = 3;
    const int rows = static_cast<int>((zoom_crops.size() + cols - 1) / cols);
    while (static_cast<int>(zoom_crops.size()) < rows * cols) {
      zoom_crops.push_back(cv::Mat::zeros(280, 280, CV_8UC3));
    }
    std::vector<cv::Mat> zrows;
    for (int r = 0; r < rows; ++r) {
      cv::Mat row_img;
      cv::hconcat(
        std::vector<cv::Mat>(zoom_crops.begin() + r * cols, zoom_crops.begin() + (r + 1) * cols),
        row_img);
      zrows.push_back(row_img);
    }
    cv::Mat zgrid;
    cv::vconcat(zrows, zgrid);
    const std::string crops_path = out_img.substr(0, out_img.find_last_of('.')) + "_crops.png";
    cv::imwrite(crops_path, zgrid);
    fmt::print("Saved zoomed crops ({}): {}\n", zoom_crops.size(), crops_path);
  }
  fmt::print("Mean C++ OpenVINO + 4-edge refine latency: {:.2f} ms | total_det={} | saved: {}\n",
    total_ms / static_cast<double>(samples.size()), total_det, out_img);

  if (argc > 3 && std::string(argv[3]) == "--fps-bench") {
    cv::Mat bench_img = cv::imread(
      "/home/ljq/.gemini/antigravity/brain/858583eb-c873-448c-a570-6d4a35ccbaa3/scratch/fp_raw_20.png");
    if (bench_img.empty()) bench_img = warm;
    const cv::Rect roi_track(
      std::max(0, std::min(bench_img.cols - 512, 958 - 256)),
      std::max(0, std::min(bench_img.rows - 512, 338 - 256)),
      std::min(512, bench_img.cols), std::min(512, bench_img.rows));

    // Warmup both paths
    for (int i = 0; i < 15; ++i) {
      (void)yolo.detect_in_roi(bench_img, roi_track, i);
      (void)yolo.detect(bench_img, i);
    }

    auto bench_fn = [](auto fn, int iters) {
      std::vector<double> ts;
      ts.reserve(iters);
      int det_sum = 0;
      for (int i = 0; i < iters; ++i) {
        const auto t0 = std::chrono::steady_clock::now();
        auto res = fn(i);
        ts.push_back(std::chrono::duration<double, std::milli>(
          std::chrono::steady_clock::now() - t0).count());
        det_sum += static_cast<int>(res.size());
      }
      std::sort(ts.begin(), ts.end());
      const double mean = std::accumulate(ts.begin(), ts.end(), 0.0) / static_cast<double>(ts.size());
      const double p50 = ts[ts.size() / 2];
      const double p95 = ts[static_cast<std::size_t>(0.95 * (ts.size() - 1))];
      return std::tuple<double, double, double, int>{mean, p50, p95, det_sum};
    };

    const auto [r_mean, r_p50, r_p95, r_det] = bench_fn(
      [&](int i) { return yolo.detect_in_roi(bench_img, roi_track, i); }, 200);
    const auto [f_mean, f_p50, f_p95, f_det] = bench_fn(
      [&](int i) { return yolo.detect(bench_img, i); }, 100);
    fmt::print("\n=== C++ END-TO-END 150 FPS BUDGET BENCHMARK (1-worker LATENCY, incl. 4-edge refine) ===\n");
    fmt::print(
      "  Tracking 1:1 ROI : mean={:.2f}ms  p50={:.2f}ms  p95={:.2f}ms  ({:.0f} FPS)  det/fr={:.2f}\n",
      r_mean, r_p50, r_p95, 1000.0 / r_mean, r_det / 200.0);
    fmt::print(
      "  Lost Full-Frame  : mean={:.2f}ms  p50={:.2f}ms  p95={:.2f}ms  ({:.0f} FPS)  det/fr={:.2f}\n",
      f_mean, f_p50, f_p95, 1000.0 / f_mean, f_det / 100.0);
    fmt::print(
      "  150 FPS frame budget = 6.67 ms | Tracking headroom = +{:.2f} ms | Lost-search headroom = {:+.2f} ms\n",
      6.667 - r_mean, 6.667 - f_mean);

    fmt::print("\n=== C++ FULL-PIPELINE (incl. full-res NCC + 4-edge) 5.4m OUTPOST CHECK ===\n");
    const std::array<std::pair<std::string, cv::Point>, 5> outpost_frames{{
      {"fp_raw_10.png", {865, 410}},
      {"fp_raw_15.png", {849, 378}},
      {"fp_raw_20.png", {958, 338}},
      {"fp_raw_25.png", {947, 342}},
      {"fp_raw_30.png", {941, 358}},
    }};
    for (const auto & [fn, ctr] : outpost_frames) {
      cv::Mat im = cv::imread(
        "/home/ljq/.gemini/antigravity/brain/858583eb-c873-448c-a570-6d4a35ccbaa3/scratch/" + fn);
      if (im.empty()) continue;
      auto ff = yolo.detect(im, 0);
      const cv::Rect r(
        std::max(0, std::min(im.cols - 512, ctr.x - 256)),
        std::max(0, std::min(im.rows - 512, ctr.y - 256)),
        std::min(512, im.cols), std::min(512, im.rows));
      auto rr = yolo.detect_in_roi(im, r, 0);
      auto fmt_list = [](const std::list<auto_aim::Armor> & ls) {
        if (ls.empty()) return std::string("MISS");
        std::string s;
        for (const auto & a : ls) {
          s += fmt::format("{}_{}:{:.2f} ", auto_aim::COLORS[a.color], auto_aim::ARMOR_NAMES[a.name], a.confidence);
        }
        return s;
      };
      fmt::print("  {:13s} | FULL: {:34s} | ROI: {}\n", fn, fmt_list(ff), fmt_list(rr));
    }
  }

  if (argc > 3 && std::string(argv[3]) == "--val-bench") {
    const std::string lbl_dir = "/home/ljq/Desktop/ljq_zq/rm2027_yolo/dataset/labels/val";
    std::map<std::string, std::vector<double>> errs;
    std::map<std::string, int> gt_cnt, matched_cnt, cls_ok_cnt;
    std::vector<std::tuple<double, std::string, std::string>> worst;
    std::vector<std::string> val_imgs;
    for (const auto & e : std::filesystem::directory_iterator(val_dir)) {
      if (e.path().extension() == ".jpg") val_imgs.push_back(e.path().string());
    }
    std::sort(val_imgs.begin(), val_imgs.end());
    for (const auto & img_path : val_imgs) {
      const std::string stem = std::filesystem::path(img_path).stem().string();
      const std::string lbl_path = lbl_dir + "/" + stem + ".txt";
      std::ifstream fin(lbl_path);
      if (!fin.is_open()) continue;
      cv::Mat img = cv::imread(img_path);
      if (img.empty()) continue;
      const std::string bucket =
        (stem.find("bezel") != std::string::npos) ? "bezel" :
        (stem.find("_occ") != std::string::npos) ? "occ" :
        (stem.rfind("real_2m", 0) == 0) ? "real_2m" :
        (stem.rfind("real_5m", 0) == 0) ? "real_5m" : "synth";
      auto armors = yolo.detect(img, 0);
      std::string line;
      while (std::getline(fin, line)) {
        std::istringstream iss(line);
        int gcls = -1;
        double bx, by, bw, bh;
        if (!(iss >> gcls >> bx >> by >> bw >> bh)) continue;
        std::array<cv::Point2f, 4> gkps{};
        bool ok = true;
        for (int k = 0; k < 4; ++k) {
          double kx, ky;
          if (!(iss >> kx >> ky)) { ok = false; break; }
          gkps[k] = {static_cast<float>(kx * img.cols), static_cast<float>(ky * img.rows)};
        }
        if (!ok) continue;
        ++gt_cnt[bucket];
        const cv::Point2f gc = 0.25f * (gkps[0] + gkps[1] + gkps[2] + gkps[3]);
        const auto_aim::Armor * best_a = nullptr;
        double best_d = 1e9;
        for (const auto & a : armors) {
          if (a.points.size() < 4) continue;
          const cv::Point2f pc = 0.25f * (a.points[0] + a.points[1] + a.points[2] + a.points[3]);
          const double d = cv::norm(pc - gc);
          if (d < best_d) { best_d = d; best_a = &a; }
        }
        if (best_a && best_d < 35.0) {
          ++matched_cnt[bucket];
          double cerr = 0.0;
          for (int k = 0; k < 4; ++k) cerr += cv::norm(best_a->points[k] - gkps[k]);
          cerr *= 0.25;
          errs[bucket].push_back(cerr);
          if (cerr > 4.0) worst.emplace_back(cerr, bucket, stem);
        }
      }
    }
    fmt::print("\n=== FULL C++ E2E VAL BENCHMARK ({} images) ===\n", val_imgs.size());
    for (const auto & b : {"real_2m", "real_5m", "occ", "bezel", "synth"}) {
      auto & v = errs[b];
      if (v.empty()) continue;
      std::sort(v.begin(), v.end());
      const double mean = std::accumulate(v.begin(), v.end(), 0.0) / static_cast<double>(v.size());
      const double p50 = v[v.size() / 2];
      const double p90 = v[static_cast<std::size_t>(0.90 * (v.size() - 1))];
      const double p95 = v[static_cast<std::size_t>(0.95 * (v.size() - 1))];
      const double mx = v.back();
      fmt::print(
        "  {:8s} | det={:3d}/{:3d} ({:5.1f}%) | mean={:5.2f}px p50={:4.2f}px p90={:4.2f}px p95={:4.2f}px max={:5.2f}px\n",
        b, matched_cnt[b], gt_cnt[b], 100.0 * matched_cnt[b] / std::max(1, gt_cnt[b]),
        mean, p50, p90, p95, mx);
    }
    std::sort(worst.begin(), worst.end(), std::greater<>());
    fmt::print("  Top outliers (>4px, count={}):\n", worst.size());
    for (std::size_t i = 0; i < std::min<std::size_t>(10, worst.size()); ++i) {
      fmt::print("    {:5.2f}px  [{:7s}]  {}\n",
        std::get<0>(worst[i]), std::get<1>(worst[i]), std::get<2>(worst[i]));
    }
  }
  return total_det >= 6 ? 0 : 1;
}
