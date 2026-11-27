#include <algorithm>
#include <chrono>
#include <cmath>
#include <condition_variable>
#include <cstdint>
#include <deque>
#include <exception>
#include <fstream>
#include <iostream>
#include <map>
#include <mutex>
#include <numeric>
#include <optional>
#include <stdexcept>
#include <string>
#include <thread>
#include <utility>
#include <vector>

#include <nlohmann/json.hpp>
#include <opencv2/opencv.hpp>
#include <yaml-cpp/yaml.h>

#include "tasks/auto_aim/yolo.hpp"

namespace
{
using Clock = std::chrono::steady_clock;
using Json = nlohmann::json;

const std::string keys =
  "{help h usage ? | | 输出命令行参数说明}"
  "{video          | | 输入 AVI 路径}"
  "{source-jsonl   | | 与视频对应的原始 JSONL}"
  "{output-jsonl   | | 离线检测结果 JSONL}"
  "{config         | configs/sentry_srm.yaml | YOLO 配置路径}"
  "{infer-workers  | 1 | 独立推理通道数，范围 1 到 3}"
  "{infer-mode     | latency | OpenVINO 提示：latency 或 throughput}";

struct Baseline
{
  std::map<int, int> armor_counts;
};

struct Job
{
  int frame_index = 0;
  cv::Mat image;
};

struct Result
{
  int frame_index = 0;
  int armor_count = 0;
  Clock::time_point inference_started_at;
  Clock::time_point inference_finished_at;
  double inference_ms = 0.0;
};

// 采集线程只解码并向有界队列投递帧；每个推理线程独占一个 YOLO/InferRequest。
// 队列满时生产者等待而不丢帧，保证 AVI 下标能和原 JSONL 逐帧对齐。
struct SharedState
{
  explicit SharedState(std::size_t queue_capacity) : capacity(queue_capacity) {}

  std::mutex mutex;
  std::condition_variable jobs_ready;
  std::condition_variable jobs_space;
  std::condition_variable results_ready;
  std::condition_variable results_space;
  std::deque<Job> jobs;
  std::deque<Result> results;
  const std::size_t capacity;
  bool producer_done = false;
  bool stopping = false;
  std::size_t workers_done = 0;
  std::size_t produced_frames = 0;
  std::exception_ptr failure;
};

void notify_all(SharedState & state)
{
  state.jobs_ready.notify_all();
  state.jobs_space.notify_all();
  state.results_ready.notify_all();
  state.results_space.notify_all();
}

void set_failure(SharedState & state, std::exception_ptr failure)
{
  {
    std::lock_guard<std::mutex> lock(state.mutex);
    if (!state.failure) state.failure = failure;
    state.stopping = true;
    state.producer_done = true;
    state.jobs.clear();
  }
  notify_all(state);
}

Baseline load_baseline(const std::string & path)
{
  std::ifstream input(path);
  if (!input) throw std::runtime_error("Cannot open source JSONL: " + path);

  Baseline baseline;
  std::string line;
  std::size_t line_number = 0;
  while (std::getline(input, line)) {
    ++line_number;
    const auto row = Json::parse(line);
    if (row.value("event", std::string{}) != "frame") continue;
    const auto index = row.find("video_frame_index");
    if (index == row.end() || !index->is_number_integer()) continue;
    const auto count = row.find("detected_armor_count");
    if (count == row.end() || !count->is_number_integer()) continue;
    const int frame_index = index->get<int>();
    if (!baseline.armor_counts.emplace(frame_index, count->get<int>()).second) {
      throw std::runtime_error(
        "Duplicate video_frame_index in source JSONL at line " +
        std::to_string(line_number));
    }
  }
  if (baseline.armor_counts.empty()) {
    throw std::runtime_error("Source JSONL has no indexed frame detections");
  }
  return baseline;
}

double duration_ms(Clock::duration duration)
{
  return std::chrono::duration<double, std::milli>(duration).count();
}

double percentile(std::vector<double> values, double fraction)
{
  if (values.empty()) return 0.0;
  std::sort(values.begin(), values.end());
  const auto index = static_cast<std::size_t>(
    std::ceil(fraction * static_cast<double>(values.size())) - 1.0);
  return values[std::min(index, values.size() - 1)];
}

void write_row(std::ofstream & output, const Json & row)
{
  output << row.dump() << '\n';
  if (!output) throw std::runtime_error("Failed writing benchmark JSONL");
}

int run(int argc, char * argv[])
{
  cv::CommandLineParser cli(argc, argv, keys);
  if (cli.has("help")) {
    cli.printMessage();
    return 0;
  }
  if (!cli.check()) {
    cli.printErrors();
    return 2;
  }

  const auto video_path = cli.get<std::string>("video");
  const auto source_jsonl_path = cli.get<std::string>("source-jsonl");
  const auto output_jsonl_path = cli.get<std::string>("output-jsonl");
  const auto config_path = cli.get<std::string>("config");
  const int worker_count = cli.get<int>("infer-workers");
  const auto infer_mode_name = cli.get<std::string>("infer-mode");
  if (video_path.empty() || source_jsonl_path.empty() || output_jsonl_path.empty()) {
    throw std::invalid_argument(
      "--video, --source-jsonl, and --output-jsonl are required");
  }
  if (worker_count < 1 || worker_count > 3) {
    throw std::invalid_argument("--infer-workers must be in [1, 3]");
  }

  auto_aim::YoloPerformanceMode infer_mode;
  if (infer_mode_name == "latency") {
    infer_mode = auto_aim::YoloPerformanceMode::Latency;
  } else if (infer_mode_name == "throughput") {
    infer_mode = auto_aim::YoloPerformanceMode::Throughput;
  } else {
    throw std::invalid_argument("--infer-mode must be latency or throughput");
  }
  const auto config = YAML::LoadFile(config_path);
  const auto backend = config["yolo_name"].as<std::string>();
  if ((worker_count > 1 || infer_mode == auto_aim::YoloPerformanceMode::Throughput) &&
      backend != "yolov8") {
    throw std::invalid_argument(
      "Multiple workers and throughput mode currently require yolo_name: yolov8");
  }

  const auto baseline = load_baseline(source_jsonl_path);
  cv::VideoCapture video(video_path);
  if (!video.isOpened()) throw std::runtime_error("Cannot open video: " + video_path);
  const auto expected_video_frames = static_cast<std::int64_t>(
    std::llround(video.get(cv::CAP_PROP_FRAME_COUNT)));

  std::ofstream output(output_jsonl_path);
  if (!output) throw std::runtime_error("Cannot open output JSONL: " + output_jsonl_path);
  write_row(output, {
    {"event", "run_config"}, {"program", "yolo_video_benchmark"},
    {"video_path", video_path}, {"source_jsonl_path", source_jsonl_path},
    {"config_path", config_path}, {"yolo_backend", backend},
    {"infer_mode", infer_mode_name}, {"infer_workers", worker_count},
    {"queue_capacity_per_stage", std::max(2, 2 * worker_count)},
    {"expected_video_frames", expected_video_frames},
    {"source_jsonl_index_rows", baseline.armor_counts.size()},
    {"wall_clock_fps_basis", "offline_processing_wall_time_not_video_playback_fps"}});

  std::vector<std::unique_ptr<auto_aim::YOLO>> yolos;
  yolos.reserve(static_cast<std::size_t>(worker_count));
  yolos.push_back(std::make_unique<auto_aim::YOLO>(config_path, false, infer_mode));
  for (int index = 1; index < worker_count; ++index) {
    yolos.push_back(yolos.front()->create_worker());
  }

  const auto queue_capacity = static_cast<std::size_t>(std::max(2, 2 * worker_count));
  SharedState state(queue_capacity);
  const auto pipeline_started_at = Clock::now();
  std::vector<std::thread> worker_threads;
  worker_threads.reserve(static_cast<std::size_t>(worker_count));
  std::thread producer_thread;

  try {
    for (int worker_index = 0; worker_index < worker_count; ++worker_index) {
      auto yolo = std::move(yolos[static_cast<std::size_t>(worker_index)]);
      worker_threads.emplace_back(
        [&, worker_index, yolo = std::move(yolo)]() mutable {
          try {
            while (true) {
              Job job;
              {
                std::unique_lock<std::mutex> lock(state.mutex);
                state.jobs_ready.wait(lock, [&] {
                  return state.stopping || state.producer_done || !state.jobs.empty();
                });
                if (state.stopping || (state.jobs.empty() && state.producer_done)) break;
                job = std::move(state.jobs.front());
                state.jobs.pop_front();
              }
              state.jobs_space.notify_one();

              Result result;
              result.frame_index = job.frame_index;
              result.inference_started_at = Clock::now();
              const auto armors = yolo->detect(job.image, job.frame_index);
              result.inference_finished_at = Clock::now();
              result.inference_ms = duration_ms(
                result.inference_finished_at - result.inference_started_at);
              result.armor_count = static_cast<int>(armors.size());

              {
                std::unique_lock<std::mutex> lock(state.mutex);
                state.results_space.wait(lock, [&] {
                  return state.stopping || state.results.size() < state.capacity;
                });
                if (state.stopping) break;
                state.results.push_back(std::move(result));
              }
              state.results_ready.notify_one();
            }
          } catch (...) {
            set_failure(state, std::current_exception());
          }
          {
            std::lock_guard<std::mutex> lock(state.mutex);
            ++state.workers_done;
          }
          state.results_ready.notify_all();
        });
    }

    producer_thread = std::thread([&] {
      try {
        cv::Mat frame;
        int frame_index = 0;
        while (video.read(frame)) {
          Job job;
          job.frame_index = frame_index;
          job.image = frame.clone();
          {
            std::unique_lock<std::mutex> lock(state.mutex);
            state.jobs_space.wait(lock, [&] {
              return state.stopping || state.jobs.size() < state.capacity;
            });
            if (state.stopping) break;
            state.jobs.push_back(std::move(job));
            ++state.produced_frames;
          }
          ++frame_index;
          state.jobs_ready.notify_one();
        }
        {
          std::lock_guard<std::mutex> lock(state.mutex);
          state.producer_done = true;
        }
        state.jobs_ready.notify_all();
      } catch (...) {
        set_failure(state, std::current_exception());
      }
    });

    std::map<int, Result> pending;
    std::vector<double> inference_samples_ms;
    std::size_t output_frames = 0;
    std::size_t positive_frames = 0;
    std::size_t aligned_frames = 0;
    std::size_t matching_detection_counts = 0;
    std::int64_t total_detected_armors = 0;
    std::optional<Clock::time_point> first_inference_started_at;
    std::optional<Clock::time_point> last_inference_finished_at;
    int next_frame_index = 0;

    while (true) {
      Result result;
      bool has_result = false;
      {
        std::unique_lock<std::mutex> lock(state.mutex);
        state.results_ready.wait(lock, [&] {
          return state.stopping || !state.results.empty() ||
            state.workers_done == static_cast<std::size_t>(worker_count);
        });
        if (state.stopping) {
          if (state.failure) std::rethrow_exception(state.failure);
          break;
        }
        if (!state.results.empty()) {
          result = std::move(state.results.front());
          state.results.pop_front();
          has_result = true;
        } else if (state.workers_done == static_cast<std::size_t>(worker_count)) {
          break;
        }
      }
      state.results_space.notify_one();
      if (!has_result) continue;
      pending.emplace(result.frame_index, std::move(result));

      while (true) {
        auto current = pending.find(next_frame_index);
        if (current == pending.end()) break;
        const auto & ordered = current->second;
        const auto original = baseline.armor_counts.find(ordered.frame_index);
        const bool has_original = original != baseline.armor_counts.end();
        const bool count_matches =
          has_original && original->second == ordered.armor_count;
        ++output_frames;
        if (ordered.armor_count > 0) ++positive_frames;
        total_detected_armors += ordered.armor_count;
        if (has_original) ++aligned_frames;
        if (count_matches) ++matching_detection_counts;
        inference_samples_ms.push_back(ordered.inference_ms);
        if (!first_inference_started_at ||
            ordered.inference_started_at < *first_inference_started_at) {
          first_inference_started_at = ordered.inference_started_at;
        }
        if (!last_inference_finished_at ||
            ordered.inference_finished_at > *last_inference_finished_at) {
          last_inference_finished_at = ordered.inference_finished_at;
        }
        write_row(output, {
          {"event", "frame"}, {"video_frame_index", ordered.frame_index},
          {"original_detected_armor_count", has_original
            ? Json(original->second) : Json(nullptr)},
          {"benchmark_detected_armor_count", ordered.armor_count},
          {"detection_count_matches_original", has_original
            ? Json(count_matches) : Json(nullptr)},
          {"yolo_detect_ms", ordered.inference_ms},
          {"detected", ordered.armor_count > 0}});
        pending.erase(current);
        ++next_frame_index;
      }
    }

    producer_thread.join();
    for (auto & thread : worker_threads) thread.join();
    {
      std::lock_guard<std::mutex> lock(state.mutex);
      if (state.failure) std::rethrow_exception(state.failure);
    }
    if (!pending.empty()) throw std::runtime_error("Missing ordered video frame result");

    const auto pipeline_finished_at = Clock::now();
    const double wall_seconds = std::chrono::duration<double>(
      pipeline_finished_at - pipeline_started_at).count();
    const double inference_window_seconds = first_inference_started_at &&
      last_inference_finished_at
      ? std::chrono::duration<double>(
          *last_inference_finished_at - *first_inference_started_at).count()
      : 0.0;
    const auto p50_ms = percentile(inference_samples_ms, 0.50);
    const auto p95_ms = percentile(inference_samples_ms, 0.95);
    const auto optional_rate = [](double count, double seconds) -> Json {
      return seconds > 0.0 ? Json(count / seconds) : Json(nullptr);
    };
    const Json summary{
      {"event", "run_summary"}, {"video_frames_expected", expected_video_frames},
      {"video_frames_decoded", state.produced_frames},
      {"video_frames_output", output_frames},
      {"source_jsonl_index_rows", baseline.armor_counts.size()},
      {"source_jsonl_aligned_frames", aligned_frames},
      {"source_jsonl_unmatched_rows", baseline.armor_counts.size() - aligned_frames},
      {"detection_count_match_frames", matching_detection_counts},
      {"detection_count_match_ratio", aligned_frames > 0
        ? Json(static_cast<double>(matching_detection_counts) / aligned_frames)
        : Json(nullptr)},
      {"armor_positive_frames", positive_frames},
      {"detected_armors_total", total_detected_armors},
      {"wall_elapsed_s", wall_seconds},
      {"yolo_detect_fps", optional_rate(output_frames, inference_window_seconds)},
      {"ordered_output_fps", optional_rate(output_frames, wall_seconds)},
      {"positive_detection_fps", optional_rate(positive_frames, wall_seconds)},
      {"yolo_detect_ms_mean", inference_samples_ms.empty()
        ? Json(nullptr)
        : Json(std::accumulate(
            inference_samples_ms.begin(), inference_samples_ms.end(), 0.0) /
          inference_samples_ms.size())},
      {"yolo_detect_ms_p50", inference_samples_ms.empty() ? Json(nullptr) : Json(p50_ms)},
      {"yolo_detect_ms_p95", inference_samples_ms.empty() ? Json(nullptr) : Json(p95_ms)}};
    write_row(output, summary);
    output.flush();
    std::cout << summary.dump(2) << '\n';
    return 0;
  } catch (...) {
    set_failure(state, std::current_exception());
    if (producer_thread.joinable()) producer_thread.join();
    for (auto & thread : worker_threads) {
      if (thread.joinable()) thread.join();
    }
    throw;
  }
}
}  // namespace

int main(int argc, char * argv[])
{
  try {
    return run(argc, argv);
  } catch (const std::exception & error) {
    std::cerr << "[yolo_video_benchmark] " << error.what() << '\n';
    return 1;
  }
}
