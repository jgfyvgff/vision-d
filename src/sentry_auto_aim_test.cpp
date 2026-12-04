#include <fmt/core.h>

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cmath>
#include <condition_variable>
#include <cstdint>
#include <cstdlib>
#include <deque>
#include <exception>
#include <filesystem>
#include <iostream>
#include <list>
#include <map>
#include <memory>
#include <mutex>
#include <optional>
#include <nlohmann/json.hpp>
#include <opencv2/opencv.hpp>
#include <stdexcept>
#include <string>
#include <thread>
#include <utility>
#include <vector>

#include "io/camera.hpp"
#include "io/camera_config.hpp"
#include "io/gimbal/gimbal.hpp"
#include "io/gimbal/feedback_time.hpp"
#include "tasks/auto_aim/aim_lateral_velocity_filter.hpp"
#include "tasks/auto_aim/aimer.hpp"
#include "tasks/auto_aim/planner/planner.hpp"
#include "tasks/auto_aim/shooter.hpp"
#include "tasks/auto_aim/solver.hpp"
#include "tasks/auto_aim/tracker.hpp"
#include "tasks/auto_aim/yolo.hpp"
#include "tools/exiter.hpp"
#include "tools/frame_sequence_gap.hpp"
#include "tools/img_tools.hpp"
#include "tools/jsonl_recorder.hpp"
#include "tools/logger.hpp"
#include "tools/math_tools.hpp"
#include "tools/plotter.hpp"
#include "tools/yaml.hpp"

using namespace std::chrono_literals;

namespace
{
constexpr double RAD_TO_DEG = 180.0 / CV_PI;
constexpr auto CAMERA_READ_TIMEOUT = 100ms;
constexpr auto CAMERA_STALL_TIMEOUT = 1500ms;
constexpr auto MAX_FRAME_AGE = 200ms;  // 过期图像不得继续生成有效控制或开火命令。

// 按串口整包写入成功的主机时刻统计最近 1 秒；保位包与有效自瞄控制分开计数。
class TxCommandRateWindow
{
public:
  using Clock = std::chrono::steady_clock;
  struct Rates
  {
    double command_hz = 0.0;
    double control_hz = 0.0;
  };

  Rates observe(Clock::time_point now, bool sent, bool control)
  {
    if (sent) {
      command_times_.push_back(now);
      if (control) control_times_.push_back(now);
    }
    const auto cutoff = now - std::chrono::seconds(1);
    while (!command_times_.empty() && command_times_.front() <= cutoff)
      command_times_.pop_front();
    while (!control_times_.empty() && control_times_.front() <= cutoff)
      control_times_.pop_front();
    return {static_cast<double>(command_times_.size()),
            static_cast<double>(control_times_.size())};
  }

private:
  std::deque<Clock::time_point> command_times_;
  std::deque<Clock::time_point> control_times_;
};

// 将 steady_clock 的时长统一换算为毫秒写入诊断日志。
double duration_ms(std::chrono::steady_clock::duration duration)
{
  return std::chrono::duration<double, std::milli>(duration).count();
}

std::optional<double> percentile_ms(const std::vector<double> & samples, double percentile)
{
  if (samples.empty()) return std::nullopt;
  auto sorted = samples;
  std::sort(sorted.begin(), sorted.end());
  const auto index = static_cast<std::size_t>(
    std::ceil(percentile * static_cast<double>(sorted.size())) - 1.0);
  return sorted[std::min(index, sorted.size() - 1)];
}

constexpr double kGimbalSweepYawStepDeg = 5.0;
constexpr double kGimbalSweepYawStepHoldS = 2.0;

const std::string keys =
  "{help h usage ? |           | 输出命令行参数说明}"
  "{show           | false     | 显示检测框和预测装甲板}"
  "{enable-tx      | false     | 启用云台指令发送，默认关闭}"
  "{enable-fire    | false     | 启用火控请求，必须同时启用 --enable-tx}"
  "{gimbal-sweep   | false     | 禁火执行正弦扫动和 5 度 yaw 阶跃}"
  "{gimbal-sweep-yaw-amplitude-deg | 2.0 | 扫动 yaw 振幅，最大 3 度}"
  "{gimbal-sweep-pitch-amplitude-deg | 1.0 | 扫动 pitch 振幅，最大 2 度}"
  "{gimbal-sweep-period-s | 8.0 | 扫动周期，范围 4 到 12 秒}"
  "{gimbal-sweep-duration-s | 32.0 | 扫动时长，至少两个周期且不超过 120 秒}"
  "{debug-udp      | false     | 向 PlotJuggler UDP 端口发送自瞄曲线}"
  "{debug-jsonl    |           | 逐帧 JSONL 路径，首行保存本次配置}"
  "{record-video   |           | 原始图像 AVI 路径；必须同时指定 --debug-jsonl}"
  "{infer-workers  | 0         | 独立推理通道数，0 表示读取 YAML，范围 1 到 3}"
  "{infer-mode     | config    | config 表示读取 YAML，也可指定 latency 或 throughput}"
  "{@config-path   | configs/sentry.yaml | 哨兵 YAML 配置路径}";

struct CapturedFrame
{
  cv::Mat image;
  std::chrono::steady_clock::time_point timestamp;
  std::uint64_t sequence = 0;
  std::list<auto_aim::Armor> armors;
  std::list<auto_aim::Lightbar> lightbars;
  std::chrono::steady_clock::duration armor_detection_duration{};
  std::chrono::steady_clock::duration lightbar_detection_duration{};
  std::chrono::steady_clock::time_point queued_at{};
  std::chrono::steady_clock::time_point inference_started_at{};
  std::chrono::steady_clock::time_point inference_completed_at{};
  std::chrono::steady_clock::duration inference_queue_wait{};
  std::chrono::steady_clock::duration result_queue_wait{};
};

// 相机采集与推理解耦，单槽输入队列保留最新帧；完成结果有界乱序等待后交给主线程。
// Tracker/Aimer/Planner 仍由主线程串行执行，避免推理完成顺序改变状态估计时间顺序。
class FrameCaptureWorker
{
public:
  struct Stats
  {
    std::uint64_t captured_frames = 0;
    std::uint64_t capture_queue_drops = 0;
    std::uint64_t result_queue_drops = 0;
    std::uint64_t known_drop_skips = 0;
    std::uint64_t reorder_skips = 0;
    std::uint64_t late_result_drops = 0;
    std::uint64_t timestamp_order_drops = 0;
  };

  FrameCaptureWorker(
    const std::string & config_path, std::size_t worker_count,
    auto_aim::YoloPerformanceMode performance_mode,
    std::chrono::milliseconds reorder_wait)
  : camera_(config_path), reorder_wait_(reorder_wait)
  {
    if (worker_count == 0 || worker_count > MAX_INFERENCE_WORKERS) {
      throw std::invalid_argument("Inference worker count must be in [1, 3]");
    }
    inference_yolos_.push_back(std::make_unique<auto_aim::YOLO>(
      config_path, false, performance_mode));
    for (std::size_t index = 1; index < worker_count; ++index) {
      inference_yolos_.push_back(inference_yolos_.front()->create_worker());
    }
  }

  ~FrameCaptureWorker()
  {
    request_stop();
    join();
  }

  FrameCaptureWorker(const FrameCaptureWorker &) = delete;
  FrameCaptureWorker & operator=(const FrameCaptureWorker &) = delete;

  void start()
  {
    if (started_) throw std::logic_error("Capture worker already started");
    started_ = true;
    try {
      for (std::size_t index = 0; index < inference_yolos_.size(); ++index) {
        inference_threads_.emplace_back(
          &FrameCaptureWorker::inference_loop, this, index);
      }
      capture_thread_ = std::thread(&FrameCaptureWorker::capture_loop, this);
    } catch (...) {
      request_stop();
      join();
      throw;
    }
  }

  void request_stop() noexcept
  {
    stop_requested_.store(true);
    input_ready_.notify_all();
    result_ready_.notify_all();
  }

  void join() noexcept
  {
    if (capture_thread_.joinable()) capture_thread_.join();
    for (auto & worker : inference_threads_) {
      if (worker.joinable()) worker.join();
    }
  }

  bool wait_for_next(CapturedFrame & frame, std::chrono::milliseconds timeout)
  {
    std::unique_lock<std::mutex> lock(mutex_);
    const auto caller_deadline = std::chrono::steady_clock::now() + timeout;
    while (true) {
      while (!completed_frames_.empty() &&
             completed_frames_.begin()->first < next_expected_sequence_) {
        completed_frames_.erase(completed_frames_.begin());
        ++stats_.late_result_drops;
      }

      auto expected = completed_frames_.find(next_expected_sequence_);
      if (expected != completed_frames_.end()) {
        frame = std::move(expected->second);
        completed_frames_.erase(expected);
        ++next_expected_sequence_;
        gap_wait_started_at_.reset();
        frame.result_queue_wait =
          std::chrono::steady_clock::now() - frame.inference_completed_at;
        if (last_delivered_timestamp_ && frame.timestamp <= *last_delivered_timestamp_) {
          ++stats_.timestamp_order_drops;
          continue;
        }
        last_delivered_timestamp_ = frame.timestamp;
        return true;
      }

      const auto pending_sequence = input_frames_.empty()
        ? std::optional<std::uint64_t>{}
        : std::optional<std::uint64_t>{input_frames_.front().sequence};
      const auto in_flight = in_flight_frames_.lower_bound(next_expected_sequence_);
      const auto in_flight_sequence = in_flight == in_flight_frames_.end()
        ? std::optional<std::uint64_t>{}
        : std::optional<std::uint64_t>{in_flight->first};
      const auto next_completed = completed_frames_.lower_bound(next_expected_sequence_);
      const auto completed_sequence = next_completed == completed_frames_.end()
        ? std::optional<std::uint64_t>{}
        : std::optional<std::uint64_t>{next_completed->first};
      const auto known_drops = tools::known_dropped_prefix(
        next_expected_sequence_, latest_captured_sequence_, pending_sequence,
        in_flight_sequence, completed_sequence);
      if (known_drops > 0) {
        // 队列已淘汰的帧没有等待价值；只对仍在推理中的缺口执行有界重排等待。
        stats_.known_drop_skips += known_drops;
        next_expected_sequence_ += known_drops;
        gap_wait_started_at_.reset();
        continue;
      }

      if (!completed_frames_.empty()) {
        const auto earliest = completed_frames_.begin();
        if (!gap_wait_started_at_) gap_wait_started_at_ = std::chrono::steady_clock::now();
        const auto gap_deadline = *gap_wait_started_at_ + reorder_wait_;
        const bool workers_done = finished_workers_ == inference_threads_.size();
        if (workers_done || std::chrono::steady_clock::now() >= gap_deadline) {
          // 等待超时后，仍在推理的帧记为重排超时；已淘汰的帧归入已知丢弃。
          const auto gap_size = earliest->first - next_expected_sequence_;
          std::uint64_t active_count = pending_sequence &&
            *pending_sequence >= next_expected_sequence_ &&
            *pending_sequence < earliest->first ? 1 : 0;
          for (auto it = in_flight_frames_.lower_bound(next_expected_sequence_);
               it != in_flight_frames_.end() && it->first < earliest->first; ++it) {
            ++active_count;
          }
          stats_.reorder_skips += active_count;
          stats_.known_drop_skips += gap_size - active_count;
          if (pending_sequence && *pending_sequence < earliest->first) {
            input_frames_.pop_front();
          }
          next_expected_sequence_ = earliest->first;
          gap_wait_started_at_.reset();
          continue;
        }
        if (std::chrono::steady_clock::now() >= caller_deadline) return false;
        result_ready_.wait_until(lock, std::min(caller_deadline, gap_deadline));
        continue;
      }

      const auto expected_in_flight = in_flight_frames_.find(next_expected_sequence_);
      const auto active_timestamp = expected_in_flight != in_flight_frames_.end()
        ? std::optional<std::chrono::steady_clock::time_point>{expected_in_flight->second}
        : pending_sequence && *pending_sequence == next_expected_sequence_
          ? std::optional<std::chrono::steady_clock::time_point>{input_frames_.front().timestamp}
          : std::optional<std::chrono::steady_clock::time_point>{};
      if (active_timestamp &&
          std::chrono::steady_clock::now() - *active_timestamp > MAX_FRAME_AGE) {
        // 没有后续结果时也要给卡住的推理设终点，迟到结果随后按旧序号丢弃。
        if (pending_sequence && *pending_sequence == next_expected_sequence_) {
          input_frames_.pop_front();
        }
        ++stats_.reorder_skips;
        ++next_expected_sequence_;
        gap_wait_started_at_.reset();
        continue;
      }

      const bool all_done = capture_finished_ &&
        finished_workers_ == inference_threads_.size() && input_frames_.empty();
      if (all_done || failure_) return false;
      if (std::chrono::steady_clock::now() >= caller_deadline) return false;
      const auto active_deadline = active_timestamp
        ? *active_timestamp + MAX_FRAME_AGE : caller_deadline;
      result_ready_.wait_until(lock, std::min(caller_deadline, active_deadline));
    }
  }

  bool finished() const
  {
    std::lock_guard<std::mutex> lock(mutex_);
    return capture_finished_ && finished_workers_ == inference_threads_.size() &&
           input_frames_.empty() && completed_frames_.empty();
  }

  Stats stats() const
  {
    std::lock_guard<std::mutex> lock(mutex_);
    return stats_;
  }

  void rethrow_if_failed() const
  {
    std::exception_ptr failure;
    {
      std::lock_guard<std::mutex> lock(mutex_);
      failure = failure_;
    }
    if (failure) std::rethrow_exception(failure);
  }

private:
  static constexpr std::size_t INPUT_QUEUE_CAPACITY = 1;
  static constexpr std::size_t MAX_COMPLETED_FRAMES = 3;
  static constexpr std::size_t MAX_INFERENCE_WORKERS = 3;

  void record_failure(std::exception_ptr failure) noexcept
  {
    {
      std::lock_guard<std::mutex> lock(mutex_);
      if (!failure_) failure_ = std::move(failure);
    }
    stop_requested_.store(true);
    input_ready_.notify_all();
    result_ready_.notify_all();
  }

  void capture_loop() noexcept
  {
    try {
      auto last_frame_at = std::chrono::steady_clock::now();
      std::uint64_t sequence = 0;

      while (!stop_requested_.load()) {
        CapturedFrame frame;
        if (!camera_.read_for(frame.image, frame.timestamp, CAMERA_READ_TIMEOUT)) {
          if (std::chrono::steady_clock::now() - last_frame_at > CAMERA_STALL_TIMEOUT) {
            throw std::runtime_error("Front camera stalled; stopping the auto-aim test");
          }
          continue;
        }
        if (frame.image.empty()) throw std::runtime_error("Front camera returned an empty frame");

        last_frame_at = std::chrono::steady_clock::now();
        frame.sequence = ++sequence;
        frame.queued_at = std::chrono::steady_clock::now();
        {
          std::lock_guard<std::mutex> lock(mutex_);
          if (stop_requested_.load()) break;
          ++stats_.captured_frames;
          latest_captured_sequence_ = frame.sequence;
          if (input_frames_.size() >= INPUT_QUEUE_CAPACITY) {
            input_frames_.pop_front();
            ++stats_.capture_queue_drops;
          }
          input_frames_.push_back(std::move(frame));
        }
        input_ready_.notify_one();
        result_ready_.notify_all();
      }
    } catch (...) {
      record_failure(std::current_exception());
    }

    {
      std::lock_guard<std::mutex> lock(mutex_);
      capture_finished_ = true;
    }
    input_ready_.notify_all();
    result_ready_.notify_all();
  }

  void inference_loop(std::size_t worker_index) noexcept
  {
    try {
      while (true) {
        CapturedFrame frame;
        {
          std::unique_lock<std::mutex> lock(mutex_);
          input_ready_.wait(lock, [this] {
            return stop_requested_.load() || !input_frames_.empty() || capture_finished_;
          });
          if (input_frames_.empty() && (stop_requested_.load() || capture_finished_)) break;
          frame = std::move(input_frames_.front());
          input_frames_.pop_front();
          in_flight_frames_.emplace(frame.sequence, frame.timestamp);
          frame.inference_started_at = std::chrono::steady_clock::now();
          frame.inference_queue_wait = frame.inference_started_at - frame.queued_at;
        }

        const auto armor_started_at = std::chrono::steady_clock::now();
        frame.armors = inference_yolos_[worker_index]->detect(frame.image);
        frame.armor_detection_duration = std::chrono::steady_clock::now() - armor_started_at;
        const auto lightbar_started_at = std::chrono::steady_clock::now();
        frame.lightbars = inference_yolos_[worker_index]->detect_lightbars(frame.image);
        frame.lightbar_detection_duration =
          std::chrono::steady_clock::now() - lightbar_started_at;
        frame.inference_completed_at = std::chrono::steady_clock::now();

        {
          std::lock_guard<std::mutex> lock(mutex_);
          in_flight_frames_.erase(frame.sequence);
          if (frame.sequence < next_expected_sequence_) {
            ++stats_.late_result_drops;
          } else {
            completed_frames_.emplace(frame.sequence, std::move(frame));
            while (completed_frames_.size() > MAX_COMPLETED_FRAMES) {
              completed_frames_.erase(completed_frames_.begin());
              ++stats_.result_queue_drops;
            }
          }
        }
        result_ready_.notify_all();
      }
    } catch (...) {
      record_failure(std::current_exception());
    }

    {
      std::lock_guard<std::mutex> lock(mutex_);
      ++finished_workers_;
    }
    result_ready_.notify_all();
  }

  io::Camera camera_;
  std::vector<std::unique_ptr<auto_aim::YOLO>> inference_yolos_;
  const std::chrono::milliseconds reorder_wait_;
  mutable std::mutex mutex_;
  std::condition_variable input_ready_;
  std::condition_variable result_ready_;
  std::deque<CapturedFrame> input_frames_;
  // 运行中的序号至多等于 Worker 数；与输入和完成队列一起判定缺口是否已被淘汰。
  std::map<std::uint64_t, std::chrono::steady_clock::time_point> in_flight_frames_;
  std::map<std::uint64_t, CapturedFrame> completed_frames_;
  std::uint64_t latest_captured_sequence_ = 0;
  std::optional<std::chrono::steady_clock::time_point> gap_wait_started_at_;
  std::optional<std::chrono::steady_clock::time_point> last_delivered_timestamp_;
  std::atomic<bool> stop_requested_{false};
  bool started_ = false;
  bool capture_finished_ = false;
  std::size_t finished_workers_ = 0;
  std::uint64_t next_expected_sequence_ = 1;
  Stats stats_;
  std::exception_ptr failure_;
  std::thread capture_thread_;
  std::vector<std::thread> inference_threads_;
};

// 退出或异常展开时撤销控制位，避免测试进程退出后留下有效控制命令。
class GimbalCommandGuard
{
public:
  GimbalCommandGuard(io::Gimbal & gimbal, bool enabled) : gimbal_(gimbal), enabled_(enabled) {}

  ~GimbalCommandGuard() { stop(); }

  bool stop() noexcept
  {
    if (!enabled_) return false;
    try {
      const auto state = gimbal_.state();
      const bool sent = gimbal_.send(
        false, false, state.yaw, 0.0F, 0.0F, state.pitch, 0.0F, 0.0F);
      enabled_ = !sent;
      return sent;
    } catch (...) {
      // 析构路径只能尽力撤销开火，不能把异常传播到栈展开过程。
      return false;
    }
  }

private:
  io::Gimbal & gimbal_;
  bool enabled_;
};

std::int64_t steady_ns(std::chrono::steady_clock::time_point time)
{
  return std::chrono::duration_cast<std::chrono::nanoseconds>(time.time_since_epoch()).count();
}

nlohmann::json wire_event_json(const io::GimbalWireEvent & event)
{
  nlohmann::json data{
    {"kind", event.kind == io::GimbalWireEvent::Kind::TX_TARGET ? "tx_target" : "rx_feedback"},
    {"steady_ns", steady_ns(event.time)},
    {"yaw_deg", event.yaw_deg},
    {"pitch_deg", event.pitch_deg}};
  if (event.kind == io::GimbalWireEvent::Kind::TX_TARGET) {
    data["fire_flag"] = event.fire_flag;
    data["yaw_vel_deg_s"] = event.yaw_vel_deg_s;
    data["pitch_vel_deg_s"] = event.pitch_vel_deg_s;
    data["yaw_acc_deg_s2"] = event.yaw_acc_deg_s2;
    data["pitch_acc_deg_s2"] = event.pitch_acc_deg_s2;
  } else {
    data["roll_deg"] = event.roll_deg;
    data["bullet_speed_mps"] = event.bullet_speed_mps;
    data["mode"] = event.mode;
    data["robot_id"] = event.robot_id;
    data["color"] = event.color;
    data["read_started_steady_ns"] = steady_ns(event.read_started_at);
    data["read_completed_steady_ns"] = steady_ns(event.time);
    data["batch_index"] = event.batch_index;
    data["batch_frames"] = event.batch_frames;
  }
  return data;
}

struct VideoRecordSubmission
{
    std::optional<std::uint64_t> frame_index;
    std::string status = "disabled";
};

struct VideoRecordStats
{
    std::uint64_t queued_frames = 0;
    std::uint64_t written_frames = 0;
    std::uint64_t queue_drops = 0;
    std::string error;
};

// 异步保存原始帧，避免 AVI 编码和磁盘写入占住 Tracker/Aimer 主循环。
// 队列满时只丢录像副本，并在 JSONL 标记该帧没有对应视频图像，不阻塞实时控制。
class AsyncVideoRecorder
{
public:
    AsyncVideoRecorder(const std::string & path, cv::Size frame_size)
    {
        if (path.empty()) throw std::invalid_argument("AVI output path must not be empty");
        const auto parent = std::filesystem::path(path).parent_path();
        if (!parent.empty()) std::filesystem::create_directories(parent);
        constexpr double VIDEO_FPS = 30.0;  // 播放帧率仅供普通播放器使用，回放时以 JSONL 时间戳为准。
        if (!writer_.open(
                    path, cv::VideoWriter::fourcc('M', 'J', 'P', 'G'), VIDEO_FPS, frame_size, true)) {
            throw std::runtime_error("Failed to open AVI recorder: " + path);
        }
        worker_ = std::thread(&AsyncVideoRecorder::write_loop, this);
    }

    ~AsyncVideoRecorder() { finish(); }

    AsyncVideoRecorder(const AsyncVideoRecorder &) = delete;
    AsyncVideoRecorder & operator=(const AsyncVideoRecorder &) = delete;

    VideoRecordSubmission submit(const cv::Mat & image)
    {
        std::lock_guard<std::mutex> lock(mutex_);
        if (!failure_.empty()) return {{}, "writer_failed"};
        if (stopping_) return {{}, "recorder_stopped"};
        if (queue_.size() >= MAX_QUEUE_SIZE) {
            ++queue_drops_;
            return {{}, "queue_full"};
        }

        const auto frame_index = queued_frames_++;
        // Mat 的引用计数保证缓冲区在线程消费前仍存活；调用方不得原地修改该帧。
        queue_.push_back({image, frame_index});
        ready_.notify_one();
        return {frame_index, "queued"};
    }

    void finish() noexcept
    {
        {
            std::lock_guard<std::mutex> lock(mutex_);
            stopping_ = true;
        }
        ready_.notify_all();
        if (worker_.joinable()) worker_.join();
        writer_.release();
    }

    VideoRecordStats stats() const
    {
        std::lock_guard<std::mutex> lock(mutex_);
        return {queued_frames_, written_frames_, queue_drops_, failure_};
    }

private:
    struct QueuedFrame
    {
        cv::Mat image;
        std::uint64_t frame_index;
    };

    static constexpr std::size_t MAX_QUEUE_SIZE = 8;

    void write_loop() noexcept
    {
        try {
            while (true) {
                QueuedFrame frame;
                {
                    std::unique_lock<std::mutex> lock(mutex_);
                    ready_.wait(lock, [this] { return stopping_ || !queue_.empty(); });
                    if (queue_.empty() && stopping_) break;
                    frame = std::move(queue_.front());
                    queue_.pop_front();
                }

                writer_.write(frame.image);
                {
                    std::lock_guard<std::mutex> lock(mutex_);
                    ++written_frames_;
                }
            }
        } catch (const std::exception & error) {
            std::lock_guard<std::mutex> lock(mutex_);
            failure_ = error.what();
            queue_.clear();
        } catch (...) {
            std::lock_guard<std::mutex> lock(mutex_);
            failure_ = "unknown AVI writer error";
            queue_.clear();
        }
    }

    mutable std::mutex mutex_;
    std::condition_variable ready_;
    std::deque<QueuedFrame> queue_;
    cv::VideoWriter writer_;
    std::thread worker_;
    bool stopping_ = false;
    std::uint64_t queued_frames_ = 0;
    std::uint64_t written_frames_ = 0;
    std::uint64_t queue_drops_ = 0;
    std::string failure_;
};

void add_video_record_fields(
    nlohmann::json & data, bool enabled, const VideoRecordSubmission & submission)
{
    data["video_recording_enabled"] = enabled;
    data["video_frame_index"] = submission.frame_index
        ? nlohmann::json(*submission.frame_index) : nlohmann::json(nullptr);
    data["video_record_status"] = submission.status;
}

int run(int argc, char * argv[])
{
  tools::Exiter exiter;
  cv::CommandLineParser cli(argc, argv, keys);
  if (cli.has("help")) {
    cli.printMessage();
    return 0;
  }
  if (!cli.check()) {
    cli.printErrors();
    return 2;
  }
  // OpenCV 参数解析器会忽略未知选项，必须显式拒绝旧模式参数以免误判求解器布局。
  for (int index = 1; index < argc; ++index) {
    if (std::string(argv[index]).rfind("--planner-mode", 0) == 0) {
      throw std::invalid_argument(
        "--planner-mode is removed; sentry_auto_aim_test uses tx_pitch_only");
    }
  }

  const auto config_path = cli.get<std::string>(0);
  const auto yaml = tools::load(config_path);
  // 前馈缩放只作用于最终 TX 发送量；缺省为原行为 1.0，配置范围为 [0, 1]。
  const auto read_tx_ff_scale = [&yaml](const char * key) {
    const auto node = yaml[key];
    const double value = node && !node.IsNull() ? node.as<double>() : 1.0;
    if (!std::isfinite(value) || value < 0.0 || value > 1.0) {
      throw std::invalid_argument(
        std::string(key) + " must be finite and in [0, 1]");
    }
    return value;
  };
  const double tx_yaw_velocity_ff_scale =
    read_tx_ff_scale("planner_tx_yaw_velocity_ff_scale");
  const double tx_pitch_velocity_ff_scale =
    read_tx_ff_scale("planner_tx_pitch_velocity_ff_scale");
  const double tx_yaw_acceleration_ff_scale =
    read_tx_ff_scale("planner_tx_yaw_acceleration_ff_scale");
  const double tx_pitch_acceleration_ff_scale =
    read_tx_ff_scale("planner_tx_pitch_acceleration_ff_scale");
  const auto show_requested = cli.get<bool>("show");
  const auto debug_udp = cli.get<bool>("debug-udp");
  const auto debug_jsonl_path = cli.get<std::string>("debug-jsonl");
  const auto record_video_path = cli.get<std::string>("record-video");
  const auto worker_arg = cli.get<int>("infer-workers");
  const auto infer_worker_count = worker_arg == 0
    ? (yaml["infer_workers"] ? yaml["infer_workers"].as<int>() : 1)
    : worker_arg;
  const auto mode_arg = cli.get<std::string>("infer-mode");
  const auto infer_mode_name = mode_arg == "config"
    ? (yaml["infer_mode"] ? yaml["infer_mode"].as<std::string>() : "latency")
    : mode_arg;
  if (infer_worker_count < 1 || infer_worker_count > 3) {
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
  if (!record_video_path.empty() && debug_jsonl_path.empty()) {
    throw std::invalid_argument("--record-video requires --debug-jsonl for frame alignment");
  }
  const auto enable_tx = cli.get<bool>("enable-tx");
  const auto enable_fire = cli.get<bool>("enable-fire");
  // 真机测试入口固定使用两求解器；其他 Planner 入口仍保留三求解器兼容布局。
  constexpr auto planner_mode = auto_aim::PlannerMode::tx_pitch_only;
  constexpr const char * planner_mode_name =
    planner_mode == auto_aim::PlannerMode::tx_pitch_only
      ? "tx_pitch_only" : "three_solver";
  const bool planner_tx_yaw_solver_enabled =
    yaml["planner_switch_preview_tx_enabled"].IsDefined() &&
    yaml["planner_switch_preview_tx_enabled"].as<bool>();
  const auto gimbal_sweep = cli.get<bool>("gimbal-sweep");
  const auto sweep_yaw_amplitude_deg =
    cli.get<double>("gimbal-sweep-yaw-amplitude-deg");
  const auto sweep_pitch_amplitude_deg =
    cli.get<double>("gimbal-sweep-pitch-amplitude-deg");
  const auto sweep_period_s = cli.get<double>("gimbal-sweep-period-s");
  const auto sweep_duration_s = cli.get<double>("gimbal-sweep-duration-s");
  const auto sweep_total_duration_s =
    sweep_duration_s + kGimbalSweepYawStepHoldS;
  // 火控位依赖控制 TX，禁止只启用开火而不发送云台指令。
  if (enable_fire && !enable_tx) {
    throw std::invalid_argument("--enable-fire requires --enable-tx");
  }
  // 两求解器真机入口允许按实际 TX/Pitch 状态开火，并保留逐帧运行日志。
  if (planner_mode == auto_aim::PlannerMode::tx_pitch_only) {
    if (!enable_tx) {
      throw std::invalid_argument("tx_pitch_only requires --enable-tx=1");
    }
    if (debug_jsonl_path.empty()) {
      throw std::invalid_argument("tx_pitch_only requires --debug-jsonl");
    }
  }
  if (gimbal_sweep) {
    if (!enable_tx) {
      throw std::invalid_argument("--gimbal-sweep requires --enable-tx=1");
    }
    if (enable_fire) {
      throw std::invalid_argument("--gimbal-sweep requires --enable-fire=0");
    }
    if (debug_jsonl_path.empty() || record_video_path.empty()) {
      throw std::invalid_argument(
        "--gimbal-sweep requires both --debug-jsonl and --record-video");
    }
    if (!std::isfinite(sweep_yaw_amplitude_deg) ||
        sweep_yaw_amplitude_deg < 0.0 || sweep_yaw_amplitude_deg > 3.0 ||
        !std::isfinite(sweep_pitch_amplitude_deg) ||
        sweep_pitch_amplitude_deg < 0.0 || sweep_pitch_amplitude_deg > 2.0) {
      throw std::invalid_argument(
        "gimbal sweep amplitudes must be finite, yaw <= 3 deg, pitch <= 2 deg");
    }
    if (!std::isfinite(sweep_period_s) || sweep_period_s < 4.0 ||
        sweep_period_s > 12.0 || !std::isfinite(sweep_duration_s) ||
        sweep_duration_s < 2.0 * sweep_period_s || sweep_duration_s > 120.0) {
      throw std::invalid_argument(
        "gimbal sweep period must be 4-12 s and duration 2 periods to 120 s");
    }
  }
  const auto camera_configs = io::load_camera_configs(config_path);
  const auto yolo_backend = yaml["yolo_name"].as<std::string>();
  if ((infer_worker_count > 1 || infer_mode == auto_aim::YoloPerformanceMode::Throughput) &&
      yolo_backend != "yolov8") {
    throw std::invalid_argument(
      "Multiple inference workers and throughput mode currently require yolo_name: yolov8");
  }
  const double camera_frame_rate_fps = camera_configs.empty()
    ? (yaml["frame_rate_fps"]
        ? yaml["frame_rate_fps"].as<double>() : io::kDefaultHikRobotFrameRateFps)
    : io::camera_config_for_role(camera_configs, "front").frame_rate_fps;
  if (!std::isfinite(camera_frame_rate_fps) || camera_frame_rate_fps <= 0.0) {
    throw std::invalid_argument("Front camera frame rate must be positive and finite");
  }
  // 乱序等待最多给一帧的名义间隔，并设上限，避免慢推理把 Tracker 长时间卡住。
  const auto reorder_wait = std::clamp(
    std::chrono::milliseconds{static_cast<long long>(
      std::ceil(1000.0 / camera_frame_rate_fps))}, 1ms, 25ms);
  const double camera_exposure_ms = camera_configs.empty()
    ? yaml["exposure_ms"].as<double>()
    : io::camera_config_for_role(camera_configs, "front").exposure_ms;
  const auto serial_send_to_image_offset_us =
    yaml["serial_send_to_image_microseconds"]
      ? yaml["serial_send_to_image_microseconds"].as<long long>() : 0LL;
  const auto max_shoot_distance =
    yaml["max_shoot_distance"] ? yaml["max_shoot_distance"].as<double>() : 5.0;
  if (!std::isfinite(max_shoot_distance) || max_shoot_distance <= 0.0) {
    throw std::invalid_argument("max_shoot_distance must be positive and finite");
  }
  // 配置固定弹速时，瞄准和规划共用该值；串口反馈仍独立记录以诊断下位机。
  const bool use_configured_aim_speed = yaml["aim_bullet_speed_mps"].IsDefined();
  const double configured_aim_speed = use_configured_aim_speed
      ? yaml["aim_bullet_speed_mps"].as<double>() : 0.0;
  if (use_configured_aim_speed &&
      (!std::isfinite(configured_aim_speed) ||
       configured_aim_speed < 10.0 || configured_aim_speed > 25.0)) {
      throw std::invalid_argument("Invalid aim_bullet_speed_mps configuration");
  }
  const double aim_lateral_velocity_tau_ms = yaml["aim_lateral_velocity_tau_ms"]
      ? yaml["aim_lateral_velocity_tau_ms"].as<double>() : 0.0;

  std::unique_ptr<tools::JsonlRecorder> jsonl;
  if (!debug_jsonl_path.empty()) {
    jsonl = std::make_unique<tools::JsonlRecorder>(debug_jsonl_path);
    jsonl->write({
      {"event", "run_config"},
      {"program", "sentry_auto_aim_test"},
      {"config_path", config_path},
      {"config_yaml", YAML::Dump(yaml)},
      {"infer_mode", infer_mode_name},
      {"infer_workers", infer_worker_count},
      {"capture_queue_capacity", 1},
      {"completed_result_queue_capacity", 3},
      {"reorder_wait_ms", reorder_wait.count()},
      {"camera_requested_frame_rate_fps", camera_frame_rate_fps},
      {"image_timestamp_source", "host_steady_clock_in_camera_capture_adapter"},
      {"hardware_exposure_timestamp_available", false},
      {"image_timestamp_accuracy_status", "absolute_accuracy_unavailable_without_hardware_timestamp"},
      {"camera_exposure_ms", camera_exposure_ms},
      {"serial_send_to_image_microseconds", serial_send_to_image_offset_us},
      {"enable_tx", enable_tx},
      {"enable_fire", enable_fire},
      {"planner_mode", planner_mode_name},
      {"planner_main_yaw_solver_allocated",
        planner_mode == auto_aim::PlannerMode::three_solver},
      {"planner_tx_yaw_solver_allocated", planner_tx_yaw_solver_enabled},
      {"planner_pitch_solver_allocated", true},
      {"planner_tx_yaw_velocity_ff_scale", tx_yaw_velocity_ff_scale},
      {"planner_tx_pitch_velocity_ff_scale", tx_pitch_velocity_ff_scale},
      {"planner_tx_yaw_acceleration_ff_scale", tx_yaw_acceleration_ff_scale},
      {"planner_tx_pitch_acceleration_ff_scale", tx_pitch_acceleration_ff_scale},
      {"gimbal_sweep_enabled", gimbal_sweep},
      {"gimbal_sweep_yaw_amplitude_deg", sweep_yaw_amplitude_deg},
      {"gimbal_sweep_pitch_amplitude_deg", sweep_pitch_amplitude_deg},
      {"gimbal_sweep_period_s", sweep_period_s},
      {"gimbal_sweep_duration_s", sweep_duration_s},
      {"gimbal_sweep_yaw_step_deg", kGimbalSweepYawStepDeg},
      {"gimbal_sweep_yaw_step_hold_s", kGimbalSweepYawStepHoldS},
      {"gimbal_sweep_total_duration_s", gimbal_sweep
        ? nlohmann::json(sweep_total_duration_s) : nlohmann::json(nullptr)},
      {"tracker_no_independent_lightbar_counterfactual", gimbal_sweep},
      {"actual_shot_count_available", false},
      {"actual_shot_count_source", "unavailable_in_current_serial_protocol"},
      {"video_recording_enabled", !record_video_path.empty()},
      {"video_path", record_video_path.empty()
        ? nlohmann::json(nullptr) : nlohmann::json(record_video_path)},
      {"video_playback_fps", record_video_path.empty()
        ? nlohmann::json(nullptr) : nlohmann::json(30.0)},
      {"steady_ns", steady_ns(std::chrono::steady_clock::now())}});
  }

  const auto display_available =
    std::getenv("DISPLAY") != nullptr || std::getenv("WAYLAND_DISPLAY") != nullptr;
  const auto show = show_requested && display_available;
  if (show_requested && !display_available) {
    tools::logger()->warn("[Display] No display found; image window is disabled.");
  }
  if (!enable_tx) {
    tools::logger()->warn("[Gimbal] Command output disabled; pass --enable-tx=1 to enable.");
  }

  std::unique_ptr<tools::Plotter> plotter;
  if (debug_udp) plotter = std::make_unique<tools::Plotter>();

  io::Gimbal gimbal(config_path);
  GimbalCommandGuard command_guard(gimbal, enable_tx);
  io::GimbalState sweep_center = gimbal.state();
  std::optional<std::chrono::steady_clock::time_point> sweep_started_at;
  std::string sweep_stop_reason;
  if (gimbal_sweep) {
    if (gimbal.mode() != io::GimbalMode::AUTO_AIM) {
      throw std::runtime_error("gimbal sweep requires AUTO_AIM mode");
    }
    std::cout
      << "确认云台周围无人员和障碍、行程两侧留有余量，并将云台置于安全中心附近。"
      << std::endl
      << "本次扫动会保持禁火；输入 SWEEP 开始：";
    std::string confirmation;
    if (!std::getline(std::cin, confirmation) || confirmation != "SWEEP") {
      tools::logger()->info("[GimbalSweep] Cancelled; no sweep command was sent.");
      return 0;
    }
    // 用确认时的 RX 姿态作扫动中心；RX pitch 使用固件符号，命令使用视觉符号。
    sweep_center = gimbal.state();
    sweep_center.pitch = -sweep_center.pitch;
  }
  auto_aim::Solver solver(config_path);
  auto_aim::Tracker tracker(config_path, solver);
  tracker.set_uvl_jsonl_diagnostics_enabled(plotter || (jsonl && jsonl->enabled()));
  std::unique_ptr<auto_aim::Solver> no_independent_lightbar_solver;
  std::unique_ptr<auto_aim::Tracker> no_independent_lightbar_tracker;
  if (gimbal_sweep) {
    no_independent_lightbar_solver =
      std::make_unique<auto_aim::Solver>(config_path);
    no_independent_lightbar_tracker =
      std::make_unique<auto_aim::Tracker>(
        config_path, *no_independent_lightbar_solver);
  }
  auto_aim::Aimer aimer(config_path);
  auto_aim::AimLateralVelocityFilter aim_velocity_filter(aim_lateral_velocity_tau_ms);
  auto_aim::Planner planner(config_path, {}, planner_mode);
  if (planner.mode() != planner_mode ||
      planner.has_main_yaw_solver() !=
        (planner_mode == auto_aim::PlannerMode::three_solver) ||
      !planner.has_tx_yaw_solver() || !planner.has_pitch_solver()) {
    throw std::logic_error("Planner solver allocation does not match tx_pitch_only");
  }
  auto_aim::Shooter shooter(config_path, enable_fire);
  FrameCaptureWorker capture(
    config_path, static_cast<std::size_t>(infer_worker_count), infer_mode, reorder_wait);
  capture.start();
  const auto pipeline_run_started_at = std::chrono::steady_clock::now();
  if (gimbal_sweep) {
    // 把时长起点放在相机与检测线程启动后，避免初始化耗时挤占有效扫动窗口。
    sweep_started_at = std::chrono::steady_clock::now();
    if (jsonl && jsonl->enabled()) {
      jsonl->write({
        {"event", "gimbal_sweep_start"},
        {"steady_ns", steady_ns(*sweep_started_at)},
        {"center_yaw_deg", sweep_center.yaw * RAD_TO_DEG},
        {"center_pitch_deg", sweep_center.pitch * RAD_TO_DEG}});
    }
  }
  std::unique_ptr<AsyncVideoRecorder> video_recorder;
  TxCommandRateWindow tx_rate_window;

  auto last_status_log = std::chrono::steady_clock::now();
  std::optional<std::chrono::steady_clock::time_point> previous_process_started_at;
  std::vector<double> capture_to_command_ready_ms;
  std::vector<double> capture_to_tx_return_ms;
  std::vector<double> feedback_bracket_ms_samples;
  std::vector<double> telemetry_build_duration_ms;
  std::vector<double> plotter_call_duration_ms;
  std::vector<double> jsonl_enqueue_duration_ms;
  std::uint64_t tracker_update_count = 0;
  while (!exiter.exit()) {
    if (gimbal_sweep && sweep_started_at) {
      const auto now = std::chrono::steady_clock::now();
      if (now - *sweep_started_at >=
          std::chrono::duration<double>(sweep_total_duration_s)) {
        sweep_stop_reason = "duration_complete";
        command_guard.stop();
        break;
      }
      if (gimbal.mode() != io::GimbalMode::AUTO_AIM) {
        sweep_stop_reason = "gimbal_mode_changed";
        command_guard.stop();
        break;
      }
    }
    CapturedFrame frame;
    if (!capture.wait_for_next(frame, 50ms)) {
      capture.rethrow_if_failed();
      if (capture.finished()) break;
      continue;
    }

    if (!record_video_path.empty() && !video_recorder) {
      video_recorder = std::make_unique<AsyncVideoRecorder>(record_video_path, frame.image.size());
    }
    const auto video_submission = video_recorder
      ? video_recorder->submit(frame.image) : VideoRecordSubmission{};

    const auto process_started_at = std::chrono::steady_clock::now();
    std::optional<double> loop_start_interval_ms;
    if (previous_process_started_at) {
      loop_start_interval_ms =
        duration_ms(process_started_at - *previous_process_started_at);
    }
    previous_process_started_at = process_started_at;

    const auto feedback_wait_started_at = std::chrono::steady_clock::now();
    const auto age_at_process_start = process_started_at - frame.timestamp;
    const bool valid_age_at_start = age_at_process_start >= 0ms &&
      age_at_process_start <= MAX_FRAME_AGE;
    const auto gimbal_pose_query_at = io::gimbal_feedback_query_time(
      frame.timestamp, camera_exposure_ms,
      std::chrono::microseconds{serial_send_to_image_offset_us});
    const auto feedback = valid_age_at_start
      ? gimbal.sample_at(gimbal_pose_query_at)
      : std::optional<io::MatchedGimbalPose>{};
    const auto feedback_wait_duration =
      std::chrono::steady_clock::now() - feedback_wait_started_at;
    if (!feedback) {
      // 缺少图像时间两侧的有效姿态时不能让这帧进入 Tracker，也不能沿用上一帧火控。
      planner.reset_tx_yaw();
      const auto state = gimbal.state();
      const bool hold_sent = gimbal_sweep
        ? command_guard.stop()
        : enable_tx && gimbal.send(
            false, false, state.yaw, 0.0F, 0.0F, state.pitch, 0.0F, 0.0F);
      const auto tx_rates = tx_rate_window.observe(
        std::chrono::steady_clock::now(), hold_sent, false);
      const auto wire_events = gimbal.take_wire_events();
      const bool record_jsonl = jsonl && jsonl->enabled();
      if (plotter || record_jsonl) {
        const auto pipeline_stats = capture.stats();
        const auto telemetry_build_started_at = std::chrono::steady_clock::now();
        nlohmann::json data{
          {"event", "skip"},
          {"frame", frame.sequence},
          {"frame_skipped", 1},
          {"skip_reason_code", valid_age_at_start ? 1 : 2},
          {"capture_steady_ns", steady_ns(frame.timestamp)},
          {"gimbal_pose_query_steady_ns", steady_ns(gimbal_pose_query_at)},
          {"skip_reason", valid_age_at_start
            ? "no_fresh_feedback_bracket" : "stale_before_tracking"},
          {"detected_armor_count", frame.armors.size()},
          {"detected_lightbar_count", frame.lightbars.size()},
          {"pipeline_frame_status", frame.armors.empty() && frame.lightbars.empty()
            ? "no_detection" : "detected"},
          {"latency_armor_detection_ms", duration_ms(frame.armor_detection_duration)},
          {"latency_lightbar_detection_ms", duration_ms(frame.lightbar_detection_duration)},
          {"latency_pipeline_backpressure_ms", 0.0},
          {"pipeline_backpressure_events", 0},
          {"latency_inference_queue_wait_ms", duration_ms(frame.inference_queue_wait)},
          {"latency_inference_result_wait_ms", duration_ms(frame.result_queue_wait)},
          {"latency_pipeline_queue_wait_ms", duration_ms(frame.result_queue_wait)},
          {"pipeline_capture_queue_drops", pipeline_stats.capture_queue_drops},
          {"pipeline_result_queue_drops", pipeline_stats.result_queue_drops},
          {"pipeline_known_drop_skips", pipeline_stats.known_drop_skips},
          {"pipeline_reorder_skips", pipeline_stats.reorder_skips},
          {"latency_feedback_wait_ms", duration_ms(feedback_wait_duration)},
          {"tx_command_sent", hold_sent},
          {"tx_command_rate_hz", tx_rates.command_hz},
          {"tx_control_rate_hz", tx_rates.control_hz},
          {"tx_command_fire_flag", hold_sent ? nlohmann::json(0) : nlohmann::json(nullptr)},
          {"wire_events_dropped", gimbal.dropped_wire_events()}};
        add_video_record_fields(data, video_recorder != nullptr, video_submission);

        if (record_jsonl) {
          data["wire_trace_events"] = nlohmann::json::array();
          for (const auto & event : wire_events) {
            data["wire_trace_events"].push_back(wire_event_json(event));
          }
        }
        telemetry_build_duration_ms.push_back(duration_ms(
          std::chrono::steady_clock::now() - telemetry_build_started_at));
        if (plotter) {
          const auto plotter_started_at = std::chrono::steady_clock::now();
          nlohmann::json curves = nlohmann::json::object();
          for (auto it = data.cbegin(); it != data.cend(); ++it) {
            if (it.key().find("_steady_ns") != std::string::npos) continue;
            if (it.value().is_boolean()) {
              curves[it.key()] = it.value().get<bool>() ? 1 : 0;
            } else if (it.value().is_number()) {
              curves[it.key()] = it.value();
            }
          }
          plotter->plot(curves);
          plotter_call_duration_ms.push_back(duration_ms(
            std::chrono::steady_clock::now() - plotter_started_at));
        }
        if (record_jsonl) {
          const auto enqueue_started_at = std::chrono::steady_clock::now();
          jsonl->write(std::move(data));
          jsonl_enqueue_duration_ms.push_back(duration_ms(
            std::chrono::steady_clock::now() - enqueue_started_at));
        }
      }
      if (gimbal_sweep) {
        sweep_stop_reason = valid_age_at_start
          ? "no_fresh_feedback_bracket" : "stale_before_tracking";
        tools::logger()->warn("[GimbalSweep] Stopping: {}", sweep_stop_reason);
        break;
      }
      continue;
    }

    const auto pose_started_at = std::chrono::steady_clock::now();
    solver.set_R_gimbal2world(feedback->q);
    const auto gimbal_pos = tools::eulers(solver.R_gimbal2world(), 2, 1, 0);
    const auto pose_duration = std::chrono::steady_clock::now() - pose_started_at;

    auto armors = std::move(frame.armors);
    auto lightbars = std::move(frame.lightbars);
    std::list<auto_aim::Armor> no_independent_lightbar_armors;
    if (no_independent_lightbar_tracker) {
      // 保存 Tracker 修改前的整板观测，供同帧反事实 Tracker 使用。
      no_independent_lightbar_armors = armors;
    }
    const auto armor_detection_duration = frame.armor_detection_duration;
    const auto lightbar_detection_duration = frame.lightbar_detection_duration;
    const auto detected_armor_count = armors.size();
    const auto detected_lightbar_count = lightbars.size();

    // 在 Tracker 关联和筛选前留存原始像素观测，便于区分检测抖动与滤波更新抖动。
    nlohmann::json detected_armor_observations;
    nlohmann::json detected_lightbar_observations;
    nlohmann::json pnp_candidate_branches;
    if (jsonl && jsonl->enabled()) {
      detected_armor_observations = nlohmann::json::array();
      pnp_candidate_branches = nlohmann::json::array();
      std::size_t detection_index = 0;
      for (const auto & armor : armors) {
        nlohmann::json keypoints = nlohmann::json::array();
        for (const auto & point : armor.points) {
          keypoints.push_back({point.x, point.y});
        }
        detected_armor_observations.push_back({
          {"index", detection_index++},
          {"class_id", armor.class_id},
          {"confidence", armor.confidence},
          {"box_xywh_px", {
            armor.box.x, armor.box.y, armor.box.width, armor.box.height}},
          {"keypoints_px", std::move(keypoints)}});

        // 在 Tracker 修改装甲板状态前记录 IPPE 的全部分支，隔离 PnP 分支跳变与滤波后验。
        const auto candidates = solver.pnp_candidates(armor);
        for (const auto & candidate : candidates) {
          const Eigen::Vector3d xyz_in_gimbal =
            solver.R_gimbal2world().transpose() * candidate.xyz_in_world;
          const Eigen::Vector3d outward_normal_world =
            -candidate.R_armor2world.col(0);
          nlohmann::json rotation_world = nlohmann::json::array();
          for (int row = 0; row < 3; ++row) {
            rotation_world.push_back({
              candidate.R_armor2world(row, 0),
              candidate.R_armor2world(row, 1),
              candidate.R_armor2world(row, 2)});
          }
          pnp_candidate_branches.push_back({
            {"detection_index", detection_index - 1},
            {"class_id", armor.class_id},
            {"center_px", {armor.center.x, armor.center.y}},
            {"branch_index", candidate.branch_index},
            {"physically_valid", candidate.physically_valid},
            {"reprojection_gate_passed", candidate.reprojection_gate_passed},
            {"gravity_cost", candidate.gravity_cost},
            {"reprojection_error_px", candidate.reprojection_error},
            {"car_tilt_deg", candidate.car_tilt_rad * RAD_TO_DEG},
            {"yaw_in_world_deg", candidate.yaw_in_world * RAD_TO_DEG},
            {"xyz_in_camera_m", {
              candidate.xyz_in_camera.x(),
              candidate.xyz_in_camera.y(),
              candidate.xyz_in_camera.z()}},
            {"xyz_in_gimbal_m", {
              xyz_in_gimbal.x(), xyz_in_gimbal.y(), xyz_in_gimbal.z()}},
            {"xyz_in_world_m", {
              candidate.xyz_in_world.x(),
              candidate.xyz_in_world.y(),
              candidate.xyz_in_world.z()}},
            {"outward_normal_world", {
              outward_normal_world.x(),
              outward_normal_world.y(),
              outward_normal_world.z()}},
            {"R_armor2world", std::move(rotation_world)}});
        }
      }

      detected_lightbar_observations = nlohmann::json::array();
      for (const auto & lightbar : lightbars) {
        detected_lightbar_observations.push_back({
          {"id", lightbar.id},
          {"color_id", static_cast<int>(lightbar.color)},
          {"center_px", {lightbar.center.x, lightbar.center.y}},
          {"top_px", {lightbar.top.x, lightbar.top.y}},
          {"bottom_px", {lightbar.bottom.x, lightbar.bottom.y}},
          {"length_px", lightbar.length},
          {"angle_rad", lightbar.angle}});
      }
    }

    const auto tracker_started_at = std::chrono::steady_clock::now();
    auto targets = tracker.track(armors, lightbars, frame.timestamp);
    ++tracker_update_count;
    const auto tracker_duration = std::chrono::steady_clock::now() - tracker_started_at;
    const auto tracker_state = tracker.state();
    const auto gimbal_state = gimbal.state();

    // 图像坐标变换使用采集时刻的插值姿态；规划与开火使用最近完整 RX 反馈。
    io::Command command{false, false, gimbal_state.yaw, gimbal_state.pitch};
    io::Command aimer_command{false, false, 0.0, 0.0};
    std::optional<Eigen::Vector2d> aim_prediction_velocity;
    auto_aim::Plan plan{};
    auto_aim::SwitchPreview switch_preview{};
    std::int64_t planner_start_steady_ns = 0;
    std::int64_t planner_tx_prepare_steady_ns = 0;
    std::optional<int> selected_armor_id;
    bool aimer_called = false;
    bool planner_attempted = false;
    auto aimer_duration = std::chrono::steady_clock::duration::zero();
    auto planner_duration = std::chrono::steady_clock::duration::zero();
    std::string command_source = "feedback_hold";
    const bool rx_bullet_speed_valid =
      std::isfinite(gimbal_state.bullet_speed) &&
      gimbal_state.bullet_speed >= 10.0F && gimbal_state.bullet_speed <= 25.0F;
    const double aim_bullet_speed = use_configured_aim_speed
        ? configured_aim_speed : gimbal_state.bullet_speed;
    const bool valid_bullet_speed =
        std::isfinite(aim_bullet_speed) &&
        aim_bullet_speed >= 10.0 && aim_bullet_speed <= 25.0;
    const auto frame_age = std::chrono::steady_clock::now() - frame.timestamp;
    const bool frame_fresh = frame_age >= 0ms && frame_age <= MAX_FRAME_AGE;

    if (frame_fresh && valid_bullet_speed && !targets.empty() &&
        tracker_state != "lost" && tracker_state != "switching") {
      const auto aimer_started_at = std::chrono::steady_clock::now();
      // 两个预测器共用同一速度副本，Tracker 和 Shooter 继续读取原始后验。
      auto aim_targets = targets;
      aim_targets.front() = aim_velocity_filter.apply(
          targets.front(), frame.timestamp, tracker.target_generation());
      const auto aim_x = aim_targets.front().ekf_x();
      aim_prediction_velocity = Eigen::Vector2d(aim_x[1], aim_x[3]);
      aimer_command = aimer.aim_with_explicit_speed(
        aim_targets, frame.timestamp, aim_bullet_speed);
      aimer_duration = std::chrono::steady_clock::now() - aimer_started_at;
      aimer_called = true;
      if (aimer_command.control && aimer.debug_aim_point.valid &&
          aimer.debug_aim_point.armor_id >= 0) {
        selected_armor_id = aimer.debug_aim_point.armor_id;
        // 回放与实机共用 yaw 反馈初态及 Aimer 板号；pitch 从目标轨迹起算。
        auto target = aim_targets.front();
        const auto planner_start = std::chrono::steady_clock::now();
        planner_start_steady_ns = steady_ns(planner_start);
        target.predict(planner_start);
        // 串口回传 pitch 使用固件符号；Planner 的 pitch 位置和速度统一转换到轨迹符号。
        const auto planner_state = auto_aim::PlannerState{
          gimbal_state.yaw, gimbal_state.yaw_vel,
          -gimbal_state.pitch, -gimbal_state.pitch_vel};
        plan = planner.plan(
          target, aim_bullet_speed, planner_state,
          *selected_armor_id, &aimer, &switch_preview);
        // TX 回放使用同一个准备时刻，避免用整段 Planner 耗时近似求解起点。
        const auto tx_prepare_time = std::chrono::steady_clock::now();
        planner_tx_prepare_steady_ns = steady_ns(tx_prepare_time);
        // 诊断 MPC 与最终发送状态分开记录；开火门必须检查最后一条发送曲线。
        planner.prepare_control_yaw(
          plan, tracker.target_generation(), *selected_armor_id,
          planner_state,
          tx_prepare_time, &switch_preview, planner_start);
        planner_attempted = true;
        planner_duration = std::chrono::steady_clock::now() - planner_start;
        if (plan.diagnostic_valid && plan.control) {
          command.control = true;
          command.yaw = plan.tx_yaw;
          command.pitch = plan.pitch;
          command_source = "planner_tx_mpc";
        }
      }
    }
    double tx_yaw_vel = plan.tx_yaw_vel_rad_s;
    double tx_yaw_acc = plan.tx_yaw_acc_rad_s2;
    double tx_pitch_vel = plan.pitch_vel;
    double tx_pitch_acc = plan.pitch_acc;
    double sweep_elapsed_s = 0.0;
    std::string sweep_phase = "inactive";
    std::string sweep_frame_abort_reason;
    if (gimbal_sweep && sweep_started_at) {
      sweep_elapsed_s = std::chrono::duration<double>(
        std::chrono::steady_clock::now() - *sweep_started_at).count();
      if (gimbal.mode() != io::GimbalMode::AUTO_AIM) {
        sweep_frame_abort_reason = "gimbal_mode_changed";
      } else if (sweep_elapsed_s >= sweep_total_duration_s) {
        sweep_frame_abort_reason = "duration_complete";
      } else {
        // 阶跃从正弦轨迹终点增加 5 度；俯仰保持终点，避免混入俯仰阶跃。
        constexpr double TWO_PI = 2.0 * CV_PI;
        const double omega = TWO_PI / sweep_period_s;
        const double yaw_amplitude = sweep_yaw_amplitude_deg / RAD_TO_DEG;
        const double pitch_amplitude = sweep_pitch_amplitude_deg / RAD_TO_DEG;
        const double end_phase = omega * sweep_duration_s;
        const double yaw_step_origin =
          sweep_center.yaw + yaw_amplitude * std::sin(end_phase);
        const double pitch_step_hold =
          sweep_center.pitch + pitch_amplitude * std::sin(end_phase + CV_PI / 2.0);
        if (sweep_elapsed_s >= sweep_duration_s) {
          command = {
            true, false,
            yaw_step_origin + kGimbalSweepYawStepDeg / RAD_TO_DEG,
            pitch_step_hold};
          tx_yaw_vel = 0.0;
          tx_yaw_acc = 0.0;
          tx_pitch_vel = 0.0;
          tx_pitch_acc = 0.0;
          sweep_phase = "yaw_step_hold";
          command_source = "gimbal_sweep_yaw_step";
        } else {
          // 正弦段解析求导，使位置、速度和加速度共享同一相位。
          const double yaw_phase = omega * sweep_elapsed_s;
          const double pitch_phase = yaw_phase + CV_PI / 2.0;
          command = {
            true, false,
            sweep_center.yaw + yaw_amplitude * std::sin(yaw_phase),
            sweep_center.pitch + pitch_amplitude * std::sin(pitch_phase)};
          tx_yaw_vel = yaw_amplitude * omega * std::cos(yaw_phase);
          tx_yaw_acc = -yaw_amplitude * omega * omega * std::sin(yaw_phase);
          tx_pitch_vel = pitch_amplitude * omega * std::cos(pitch_phase);
          tx_pitch_acc = -pitch_amplitude * omega * omega * std::sin(pitch_phase);
          sweep_phase = "slow_sine";
          command_source = "gimbal_sweep";
        }
      }
    }

    // 同时保留缩放前后值，JSONL 的 cmd_* 字段始终表示真正交给协议层的前馈。
    const double tx_yaw_vel_unscaled = tx_yaw_vel;
    const double tx_yaw_acc_unscaled = tx_yaw_acc;
    const double tx_pitch_vel_unscaled = tx_pitch_vel;
    const double tx_pitch_acc_unscaled = tx_pitch_acc;
    tx_yaw_vel *= tx_yaw_velocity_ff_scale;
    tx_yaw_acc *= tx_yaw_acceleration_ff_scale;
    tx_pitch_vel *= tx_pitch_velocity_ff_scale;
    tx_pitch_acc *= tx_pitch_acceleration_ff_scale;
    if (!std::isfinite(tx_yaw_vel) || !std::isfinite(tx_yaw_acc) ||
        !std::isfinite(tx_pitch_vel) || !std::isfinite(tx_pitch_acc)) {
      command = {false, false, gimbal_state.yaw, gimbal_state.pitch};
      command_source = "invalid_scaled_feedforward";
    }

    const bool frame_fresh_at_tx =
      std::chrono::steady_clock::now() - frame.timestamp <= MAX_FRAME_AGE;
    if (!frame_fresh_at_tx) {
      // 推理/规划耗时也算在图像年龄内；过期时只下发最新反馈保持角。
      command = {false, false, gimbal_state.yaw, gimbal_state.pitch};
      command_source = "stale_hold";
      if (gimbal_sweep) sweep_frame_abort_reason = "stale_frame_before_tx";
    }

    double target_distance = -1.0;
    if (!targets.empty()) {
      const auto x = targets.front().ekf_x();
      target_distance = std::hypot(x[0], x[2]);
    }
    // Shooter 的跳变与反馈对准判据也要看当前实际 TX 角和最新 RX yaw。
    const Eigen::Vector3d shooter_feedback(gimbal_state.yaw, gimbal_state.pitch, 0.0);
    const auto shooter_started_at = std::chrono::steady_clock::now();
    const bool shooter_fire = shooter.shoot(command, aimer, targets, shooter_feedback);
    const auto shooter_duration = std::chrono::steady_clock::now() - shooter_started_at;
    const bool distance_ok = target_distance >= 0.0 && target_distance <= max_shoot_distance;
    command.shoot = !gimbal_sweep && enable_fire && selected_armor_id.has_value() &&
                    command.control && plan.control && plan.fire && shooter_fire &&
                    distance_ok && frame_fresh_at_tx;

    if (gimbal_sweep && !sweep_frame_abort_reason.empty()) {
      command = {false, false, gimbal_state.yaw, gimbal_state.pitch};
      command_source = "gimbal_sweep_stopped";
    }
    const auto command_ready_at = std::chrono::steady_clock::now();
    bool tx_sent = false;
    const auto tx_started_at = std::chrono::steady_clock::now();
    if (gimbal_sweep && !sweep_frame_abort_reason.empty()) {
      sweep_stop_reason = sweep_frame_abort_reason;
      tx_sent = command_guard.stop();
    } else if (enable_tx) {
      tx_sent = gimbal.send(
        command.control, command.shoot, command.yaw,
        tx_yaw_vel, tx_yaw_acc, command.pitch,
        tx_pitch_vel, tx_pitch_acc);
    }
    const auto tx_returned_at = std::chrono::steady_clock::now();
    capture_to_command_ready_ms.push_back(duration_ms(command_ready_at - frame.timestamp));
    if (enable_tx) {
      capture_to_tx_return_ms.push_back(duration_ms(tx_returned_at - frame.timestamp));
    }
    feedback_bracket_ms_samples.push_back(feedback->bracket_ms);
    const auto tx_rates = tx_rate_window.observe(
      tx_returned_at, tx_sent, command.control);
    const auto wire_events = gimbal.take_wire_events();
    std::list<auto_aim::Target> no_independent_lightbar_targets;
    double no_independent_lightbar_tracker_duration_ms = 0.0;
    if (no_independent_lightbar_tracker) {
      const auto counterfactual_started_at = std::chrono::steady_clock::now();
      no_independent_lightbar_solver->set_R_gimbal2world(feedback->q);
      const std::list<auto_aim::Lightbar> no_lightbars;
      no_independent_lightbar_targets =
        no_independent_lightbar_tracker->track(
          no_independent_lightbar_armors, no_lightbars, frame.timestamp);
      no_independent_lightbar_tracker_duration_ms =
        duration_ms(std::chrono::steady_clock::now() - counterfactual_started_at);
    }

    if (plotter || (jsonl && jsonl->enabled())) {
      const auto pipeline_stats = capture.stats();
      const auto telemetry_build_started_at = std::chrono::steady_clock::now();
      nlohmann::json data;
      data["frame"] = frame.sequence;
      add_video_record_fields(data, video_recorder != nullptr, video_submission);
      data["frame_skipped"] = 0;
      data["skip_reason_code"] = 0;
      data["pipeline_capture_queue_drops"] = pipeline_stats.capture_queue_drops;
      data["pipeline_result_queue_drops"] = pipeline_stats.result_queue_drops;
      data["pipeline_known_drop_skips"] = pipeline_stats.known_drop_skips;
      data["pipeline_reorder_skips"] = pipeline_stats.reorder_skips;
      data["pipeline_late_result_drops"] = pipeline_stats.late_result_drops;
      data["pipeline_timestamp_order_drops"] = pipeline_stats.timestamp_order_drops;
      data["pipeline_backpressure_events"] = 0;
      data["detection_count"] = armors.size();
      data["detected_armor_count"] = detected_armor_count;
      data["detected_lightbar_count"] = detected_lightbar_count;
      data["pipeline_frame_status"] = detected_armor_count == 0 &&
        detected_lightbar_count == 0 ? "no_detection" : "detected";
      data["target_count"] = targets.size();
      data["gimbal_command_enabled"] = enable_tx ? 1 : 0;
      data["enable_fire"] = enable_fire ? 1 : 0;
      data["cmd_control"] = command.control ? 1 : 0;
      data["cmd_fire"] = command.shoot ? 1 : 0;
      data["tx_fire"] = tx_sent && command.control && command.shoot ? 1 : 0;
      data["tx_command_rate_hz"] = tx_rates.command_hz;
      data["tx_control_rate_hz"] = tx_rates.control_hz;
      // 当前 RX 协议不含累计发弹计数；不得把 TX 开火请求冒充实际发弹。
      data["actual_shot_count"] = nullptr;
      data["gimbal_yaw_deg"] = gimbal_pos[0] * RAD_TO_DEG;
      data["gimbal_pitch_deg"] = -gimbal_pos[1] * RAD_TO_DEG;
      data["rx_feedback_yaw_deg"] = gimbal_state.yaw * RAD_TO_DEG;
      data["rx_feedback_pitch_deg"] = gimbal_state.pitch * RAD_TO_DEG;
      data["rx_feedback_yaw_vel_deg_s"] = gimbal_state.velocity_valid
        ? nlohmann::json(gimbal_state.yaw_vel * RAD_TO_DEG) : nlohmann::json(nullptr);
      data["rx_feedback_pitch_vel_deg_s"] = gimbal_state.velocity_valid
        ? nlohmann::json(gimbal_state.pitch_vel * RAD_TO_DEG) : nlohmann::json(nullptr);
      data["rx_feedback_velocity_valid"] = gimbal_state.velocity_valid ? 1 : 0;
      data["rx_feedback_age_ms"] = gimbal_state.received_at.time_since_epoch().count() > 0
        ? nlohmann::json(duration_ms(command_ready_at - gimbal_state.received_at))
        : nlohmann::json(nullptr);
      data["cmd_yaw_deg"] = command.yaw * RAD_TO_DEG;
      data["cmd_pitch_deg"] = command.pitch * RAD_TO_DEG;
      data["cmd_yaw_vel_unscaled_deg_s"] = command.control
        ? tx_yaw_vel_unscaled * RAD_TO_DEG : 0.0;
      data["cmd_yaw_acc_unscaled_deg_s2"] = command.control
        ? tx_yaw_acc_unscaled * RAD_TO_DEG : 0.0;
      data["cmd_pitch_vel_unscaled_deg_s"] = command.control
        ? tx_pitch_vel_unscaled * RAD_TO_DEG : 0.0;
      data["cmd_pitch_acc_unscaled_deg_s2"] = command.control
        ? tx_pitch_acc_unscaled * RAD_TO_DEG : 0.0;
      data["cmd_yaw_vel_deg_s"] = command.control
        ? tx_yaw_vel * RAD_TO_DEG : 0.0;
      data["cmd_yaw_acc_deg_s2"] = command.control
        ? tx_yaw_acc * RAD_TO_DEG : 0.0;
      data["cmd_pitch_vel_deg_s"] = command.control
        ? tx_pitch_vel * RAD_TO_DEG : 0.0;
      data["cmd_pitch_acc_deg_s2"] = command.control
        ? tx_pitch_acc * RAD_TO_DEG : 0.0;
      data["tx_yaw_velocity_ff_scale"] = tx_yaw_velocity_ff_scale;
      data["tx_yaw_acceleration_ff_scale"] = tx_yaw_acceleration_ff_scale;
      data["tx_pitch_velocity_ff_scale"] = tx_pitch_velocity_ff_scale;
      data["tx_pitch_acceleration_ff_scale"] = tx_pitch_acceleration_ff_scale;
      data["gimbal_sweep_active"] =
        gimbal_sweep && command.control ? 1 : 0;
      data["gimbal_sweep_elapsed_s"] = gimbal_sweep
        ? nlohmann::json(sweep_elapsed_s) : nlohmann::json(nullptr);
      data["gimbal_sweep_phase"] = sweep_phase;
      data["gimbal_sweep_yaw_step_deg"] = gimbal_sweep
        ? nlohmann::json(kGimbalSweepYawStepDeg) : nlohmann::json(nullptr);
      data["gimbal_sweep_center_yaw_deg"] = gimbal_sweep
        ? nlohmann::json(sweep_center.yaw * RAD_TO_DEG) : nlohmann::json(nullptr);
      data["gimbal_sweep_center_pitch_deg"] = gimbal_sweep
        ? nlohmann::json(sweep_center.pitch * RAD_TO_DEG) : nlohmann::json(nullptr);
      data["target_distance_m"] = target_distance;
      data["frame_age_ms"] =
        std::chrono::duration<double, std::milli>(frame_age).count();
      data["frame_fresh"] = frame_fresh_at_tx ? 1 : 0;
      data["bullet_speed_valid"] = rx_bullet_speed_valid ? 1 : 0;
      data["bullet_speed_mps"] = gimbal_state.bullet_speed;
      data["aim_bullet_speed_valid"] = valid_bullet_speed ? 1 : 0;
      data["aim_bullet_speed_mps"] = aim_bullet_speed;
      data["aim_bullet_speed_from_config"] = use_configured_aim_speed ? 1 : 0;
      data["aim_lateral_velocity_tau_ms"] = aim_lateral_velocity_tau_ms;
      if (aim_prediction_velocity) {
        data["aim_prediction_vx_mps"] = aim_prediction_velocity->x();
        data["aim_prediction_vy_mps"] = aim_prediction_velocity->y();
      }
      data["shooter_fire"] = shooter_fire ? 1 : 0;
      data["distance_ok"] = distance_ok ? 1 : 0;
      data["planner_control"] = plan.control ? 1 : 0;
      data["planner_fire"] = plan.fire ? 1 : 0;
      data["planner_fire_pitch_output_valid"] =
        plan.fire_pitch_output_valid ? 1 : 0;
      data["planner_fire_tx_execution_valid"] =
        plan.fire_tx_execution_valid ? 1 : 0;
      data["planner_fire_tx_reference_clear"] =
        plan.fire_tx_reference_clear ? 1 : 0;
      data["planner_solver_converged"] = plan.solver_converged ? 1 : 0;
      data["planner_mode"] = planner_mode_name;
      data["planner_main_yaw_solver_present"] = plan.main_yaw_solver_present;
      data["planner_main_yaw_solver_skipped"] = plan.main_yaw_solver_skipped;
      data["planner_yaw_solver_iterations"] = plan.yaw_solver_iterations;
      data["planner_pitch_solver_iterations"] = plan.pitch_solver_iterations;
      data["planner_preview_switch_step"] = plan.preview_switch_step;
      data["planner_feedback_alignment_valid"] =
        plan.feedback_alignment_valid ? 1 : 0;
      data["planner_feedback_yaw_error_deg"] = plan.feedback_alignment_valid
        ? nlohmann::json(plan.feedback_yaw_error_rad * RAD_TO_DEG)
        : nlohmann::json(nullptr);
      data["planner_feedback_pitch_error_deg"] = plan.feedback_alignment_valid
        ? nlohmann::json(plan.feedback_pitch_error_rad * RAD_TO_DEG)
        : nlohmann::json(nullptr);
      data["planner_fire_alignment_error_deg"] = plan.feedback_alignment_valid
        ? nlohmann::json(plan.fire_alignment_error_rad * RAD_TO_DEG)
        : nlohmann::json(nullptr);
      if (!targets.empty()) {
        const auto & target = targets.front();
        const auto x = target.ekf_x();
        const auto center_ypr = target.center_ypr();
        data["tracker_center_yaw_deg"] = center_ypr[0] * RAD_TO_DEG;
        data["tracker_center_pitch_deg"] = center_ypr[1] * RAD_TO_DEG;
        data["tracker_center_roll_deg"] = center_ypr[2] * RAD_TO_DEG;
        data["tracker_angular_velocity_rad_s"] = x[7];
      }
      const bool no_independent_lightbar_target_valid =
        !no_independent_lightbar_targets.empty();
      data["tracker_center_yaw_no_independent_lightbar_valid"] =
        no_independent_lightbar_target_valid ? 1 : 0;
      data["tracker_center_yaw_no_independent_lightbar_deg"] =
        no_independent_lightbar_target_valid
        ? nlohmann::json(
            no_independent_lightbar_targets.front().center_ypr()[0] * RAD_TO_DEG)
        : nlohmann::json(nullptr);
      data["tracker_no_independent_lightbar_duration_ms"] =
        no_independent_lightbar_tracker
        ? nlohmann::json(no_independent_lightbar_tracker_duration_ms)
        : nlohmann::json(nullptr);
      if (aimer_called && aimer.debug_aim_point.valid) {
        data["aim_armor_id"] = aimer.debug_aim_point.armor_id;
        data["aimer_yaw_deg"] = aimer_command.yaw * RAD_TO_DEG;
        data["aimer_pitch_deg"] = aimer_command.pitch * RAD_TO_DEG;
      }
      if (plan.diagnostic_valid) {
        data["planner_target_yaw_deg"] = plan.target_yaw * RAD_TO_DEG;
        data["planner_target_pitch_deg"] = plan.target_pitch * RAD_TO_DEG;
        data["planner_command_target_yaw_deg"] = plan.command_target_yaw * RAD_TO_DEG;
        data["planner_command_target_pitch_deg"] = plan.command_target_pitch * RAD_TO_DEG;
        data["planner_yaw_deg"] = plan.yaw * RAD_TO_DEG;
        data["planner_pitch_deg"] = plan.pitch * RAD_TO_DEG;
        data["planner_tx_raw_yaw_deg"] = plan.tx_yaw_valid
          ? nlohmann::json(plan.tx_raw_yaw * RAD_TO_DEG) : nlohmann::json(nullptr);
        if (plan.tx_yaw_valid) {
          data["planner_tx_yaw_deg"] = plan.tx_yaw * RAD_TO_DEG;
        } else {
          data["planner_tx_yaw_deg"] = nullptr;
        }
        data["planner_fire_reference_error_deg"] =
          plan.fire_reference_error_rad * RAD_TO_DEG;
      }
      const bool record_jsonl = jsonl && jsonl->enabled();
      if (plotter || record_jsonl) {
        if (record_jsonl) {
          data["event"] = "frame";
          data["pnp_selected_branches"] = nlohmann::json::array();
          for (const auto & armor : armors) {
            if (armor.pnp_branch_index < 0) continue;
            // 只记录实际进入 Tracker 的已选分支，便于与原始角点逐帧对照。
            const auto branches = solver.pnp_candidates(armor);
            const auto selected = std::find_if(
              branches.begin(), branches.end(),
              [&armor](const auto & candidate) {
                return candidate.branch_index == armor.pnp_branch_index;
              });
            nlohmann::json branch_log{
              {"class_id", armor.class_id},
              {"center_px", {armor.center.x, armor.center.y}},
              {"branch_index", armor.pnp_branch_index},
              {"car_tilt_deg", armor.pnp_car_tilt_deg},
              {"score_margin", armor.pnp_score_margin},
              {"raw_pnp_xyz_in_camera_m", nullptr},
              {"raw_pnp_xyz_in_gimbal_m", nullptr},
              {"raw_pnp_xyz_in_world_m", nullptr}};
            if (selected != branches.end()) {
              // 原始 PnP 坐标用于隔离坐标变换误差与 Tracker 后验变化。
              const auto xyz_in_gimbal =
                solver.R_gimbal2world().transpose() * selected->xyz_in_world;
              branch_log["raw_pnp_xyz_in_camera_m"] = nlohmann::json::array({
                selected->xyz_in_camera.x(),
                selected->xyz_in_camera.y(),
                selected->xyz_in_camera.z()});
              branch_log["raw_pnp_xyz_in_gimbal_m"] = nlohmann::json::array({
                xyz_in_gimbal.x(), xyz_in_gimbal.y(), xyz_in_gimbal.z()});
              branch_log["raw_pnp_xyz_in_world_m"] = nlohmann::json::array({
                selected->xyz_in_world.x(),
                selected->xyz_in_world.y(),
                selected->xyz_in_world.z()});
            }
            data["pnp_selected_branches"].push_back(std::move(branch_log));
          }
          data["detected_armor_observations"] =
            std::move(detected_armor_observations);
          data["pnp_candidate_branches"] = std::move(pnp_candidate_branches);
          data["detected_lightbar_observations"] =
            std::move(detected_lightbar_observations);
        }
        data["capture_steady_ns"] = steady_ns(frame.timestamp);
        data["gimbal_pose_query_steady_ns"] = steady_ns(gimbal_pose_query_at);
        data["log_steady_ns"] = steady_ns(std::chrono::steady_clock::now());
        // 计时从主机收到 SDK 图像的时间戳开始，不代表传感器曝光时刻。
        data["latency_loop_start_interval_ms"] = loop_start_interval_ms
          ? nlohmann::json(*loop_start_interval_ms) : nlohmann::json(nullptr);
        data["latency_capture_to_process_start_ms"] =
          duration_ms(process_started_at - frame.timestamp);
        data["latency_pipeline_backpressure_ms"] = 0.0;
        data["latency_inference_queue_wait_ms"] = duration_ms(frame.inference_queue_wait);
        data["latency_inference_result_wait_ms"] = duration_ms(frame.result_queue_wait);
        data["latency_pipeline_queue_wait_ms"] = duration_ms(frame.result_queue_wait);
        data["latency_feedback_wait_ms"] = duration_ms(feedback_wait_duration);
        data["feedback_bracket_ms"] = feedback->bracket_ms;
        data["feedback_interpolation_ratio"] = feedback->interpolation_ratio;
        if (record_jsonl) {
          const auto quaternion_json = [](const Eigen::Quaterniond & q) {
            return nlohmann::json::array({q.x(), q.y(), q.z(), q.w()});
          };
          data["feedback_q_xyzw"] = quaternion_json(feedback->q);
          data["feedback_q_before_xyzw"] = quaternion_json(feedback->q_before);
          data["feedback_q_after_xyzw"] = quaternion_json(feedback->q_after);
          data["feedback_before_steady_ns"] = steady_ns(feedback->before_at);
          data["feedback_after_steady_ns"] = steady_ns(feedback->after_at);
          const Eigen::Matrix3d R_gimbal2world = solver.R_gimbal2world();
          data["R_gimbal2world"] = nlohmann::json::array();
          for (int row = 0; row < 3; ++row) {
            data["R_gimbal2world"].push_back({
              R_gimbal2world(row, 0),
              R_gimbal2world(row, 1),
              R_gimbal2world(row, 2)});
          }
        }
        data["latency_pose_ms"] = duration_ms(pose_duration);
        data["latency_armor_detection_ms"] = duration_ms(armor_detection_duration);
        data["latency_lightbar_detection_ms"] = duration_ms(lightbar_detection_duration);
        data["latency_tracker_ms"] = duration_ms(tracker_duration);
        data["latency_aimer_ms"] = duration_ms(aimer_duration);
        data["latency_planner_ms"] = duration_ms(planner_duration);
        data["latency_shooter_ms"] = duration_ms(shooter_duration);
        data["latency_process_start_to_command_ready_ms"] =
          duration_ms(command_ready_at - process_started_at);
        data["latency_capture_to_command_ready_ms"] =
          duration_ms(command_ready_at - frame.timestamp);
        data["latency_tx_call_ms"] = enable_tx
          ? nlohmann::json(duration_ms(tx_returned_at - tx_started_at))
          : nlohmann::json(nullptr);
        data["latency_capture_to_tx_return_ms"] = enable_tx
          ? nlohmann::json(duration_ms(tx_returned_at - frame.timestamp))
          : nlohmann::json(nullptr);
        data["aimer_called"] = aimer_called;
        data["tracker_state"] = tracker_state;
        data["tracker_generation"] = tracker.target_generation();
        data["tracker_observation_accepted"] = tracker.observation_accepted();
        const auto & uvl_trace = tracker.uvl_frame_trace();
        data["uvl_trace_generation"] = uvl_trace.prediction_valid
          ? nlohmann::json(uvl_trace.target_generation) : nlohmann::json(nullptr);
        data["uvl_update_attempted"] = uvl_trace.update_attempted;
        data["uvl_update_accepted"] = uvl_trace.update_accepted;
        data["uvl_full_armor_factor_count"] = uvl_trace.full_armor_factor_count;
        data["uvl_eligible_lightbar_count"] = uvl_trace.eligible_lightbar_count;
        data["uvl_duplicate_lightbar_count"] = uvl_trace.duplicate_lightbar_count;
        data["uvl_independent_factor_count"] = uvl_trace.independent_factor_count;
        const auto & association = tracker.association_debug();
        data["association_assignment_mode"] = association.assignment_mode;
        if (record_jsonl) {
          data["association_model_candidates"] = nlohmann::json::array();
          for (int index = 0; index < association.model_candidate_count; ++index) {
            const auto & candidate =
              association.model_candidates[static_cast<std::size_t>(index)];
            data["association_model_candidates"].push_back({
              {"detection_index", candidate.detection_index},
              {"model_id", candidate.model_id},
              {"selected", candidate.selected},
              {"gate_passed", candidate.gate_passed},
              {"physical_feasible", candidate.physical_feasible},
              {"image_cost", candidate.image_ranking_cost},
              {"corner_rms_px", candidate.image_min_corner_rms_px},
              {"mahalanobis_distance", candidate.mahalanobis_distance}});
          }
          data["uvl_bar_observations"] = nlohmann::json::array();
          for (const auto & bar : uvl_trace.observed_bars) {
            data["uvl_bar_observations"].push_back({
              {"source", bar.independent ? "independent_lightbar" : "full_armor"},
              {"armor_id", bar.armor_id},
              {"side", bar.is_left ? "left" : "right"},
              {"top_px", nlohmann::json::array({bar.top.x, bar.top.y})},
              {"bottom_px", nlohmann::json::array({bar.bottom.x, bar.bottom.y})}});
          }
        }
        data["observation_type"] = uvl_trace.full_armor_factor_count > 0
          ? (uvl_trace.independent_factor_count > 0 ? "mixed" : "full_armor")
          : (uvl_trace.independent_factor_count > 0 ? "single_lightbar" : "none");
        data["update_reject_reason"] = uvl_trace.reject_reason.empty()
          ? nlohmann::json(nullptr) : nlohmann::json(uvl_trace.reject_reason);
        if (record_jsonl) {
          data["aimer_fly_time_converged"] = aimer_called
            ? nlohmann::json(aimer.debug_fly_time_converged) : nlohmann::json(nullptr);
          data["aimer_iteration_trace"] = nlohmann::json::array();
          if (aimer_called) {
            for (std::size_t i = 0; i < aimer.debug_iteration_trace_size; ++i) {
              const auto & trace = aimer.debug_iteration_trace[i];
              data["aimer_iteration_trace"].push_back({
                {"iteration", trace.iteration},
                {"armor_id", trace.armor_id},
                {"candidate_lock_id", trace.candidate_lock_id},
                {"prediction_dt_ms", trace.prediction_dt_ms},
                {"input_fly_time_ms", trace.input_fly_time_ms},
                {"output_fly_time_ms", trace.output_fly_time_ms},
                {"delta_fly_time_ms", trace.delta_fly_time_ms},
                {"selected_point_yaw_deg", trace.selected_point_yaw_rad * RAD_TO_DEG},
                {"selected_point_distance_m", trace.selected_point_distance_m},
                {"converged", trace.converged}});
            }
          }
          data["tracker_x_pred_before_update"] = uvl_trace.prediction_valid
            ? nlohmann::json(uvl_trace.state_before) : nlohmann::json(nullptr);
          data["tracker_x_after_update"] = uvl_trace.prediction_valid
            ? nlohmann::json(uvl_trace.state_after) : nlohmann::json(nullptr);
          data["tracker_P_pred_before_update"] =
            uvl_trace.prediction_valid && uvl_trace.update_attempted
            ? nlohmann::json(uvl_trace.covariance_before) : nlohmann::json(nullptr);
          data["uvl_factor_trace"] = nlohmann::json::array();
          for (const auto & factor : uvl_trace.factors) {
            // 每根灯条保留独立诊断，避免同帧整板和额外灯条混合时平均残差掩盖异常。
            data["uvl_factor_trace"].push_back({
              {"source", factor.independent ? "independent_lightbar" : "full_armor"},
              {"armor_id", factor.armor_id},
              {"side", factor.is_left ? "left" : "right"},
              {"residual_uvl", factor.valid
                ? nlohmann::json(factor.innovation) : nlohmann::json(nullptr)},
              {"nis_prior", factor.valid
                ? nlohmann::json(factor.nis) : nlohmann::json(nullptr)},
              {"rejected_by_nis_gate", factor.rejected_by_nis_gate},
              {"factor_reject_reason", factor.reject_reason.empty()
                ? nlohmann::json(nullptr) : nlohmann::json(factor.reject_reason)},
              {"contributed_to_accepted_update", factor.contributed_to_accepted_update}});
          }
        }
        data["aimer_control"] = aimer_command.control;
        if (aimer_called) {
          data["aimer_prediction_dt_ms"] = aimer.debug_prediction_dt * 1000.0;
          data["aimer_base_prediction_dt_ms"] = aimer.debug_base_prediction_dt * 1000.0;
          data["aimer_delay_ms"] = aimer.debug_delay_time * 1000.0;
          data["aimer_fly_time_ms"] = aimer.debug_fly_time * 1000.0;
          data["aimer_high_speed_mode"] = aimer.debug_high_speed_mode;
        }
        if (!targets.empty()) {
          const auto & target = targets.front();
          const auto x = target.ekf_x();
          data["tracker_x_m"] = x[0];
          data["tracker_vx_mps"] = x[1];
          data["tracker_y_m"] = x[2];
          data["tracker_vy_mps"] = x[3];
          data["tracker_z_m"] = x[4];
          data["tracker_vz_mps"] = x[5];
          const auto center_ypr = target.center_ypr();
          data["tracker_yaw_rad"] = center_ypr[0];
          data["tracker_pitch_rad"] = center_ypr[1];
          data["tracker_roll_rad"] = center_ypr[2];
          data["tracker_angular_velocity_rad_s"] = x[7];
          data["tracker_r1_m"] = x[8];
          data["tracker_r2_m"] = x[9];
          data["tracker_dz_m"] = x[10];
          data["tracker_rot_y_component_rad"] = x[11];
          data["tracker_rot_x_component_rad"] = x[12];
          data["tracker_last_armor_id"] = target.last_id;
          const auto & metrics = target.ekf().data;
          for (const char * key : {
                 "residual_yaw", "residual_pitch", "residual_distance", "residual_angle",
                 "residual_armor_roll", "residual_armor_pitch", "residual_armor_yaw",
                 "residual_uvl_angle", "residual_uvl_center_u", "residual_uvl_center_v",
                 "residual_uvl_length",
                 "nis", "nis_prior_joint", "nis_prior_joint_fail", "nees", "nis_fail",
                 "nees_fail", "recent_nis_failures"}) {
            const auto it = metrics.find(key);
            if (it != metrics.end()) data[key] = it->second;
          }
        }
        data["planner_attempted"] = planner_attempted;
        data["planner_diagnostic_valid"] = plan.diagnostic_valid;
        data["planner_status"] = !planner_attempted ? "not_run" :
          !plan.diagnostic_valid ? "invalid" :
          planner_mode == auto_aim::PlannerMode::tx_pitch_only
            ? "tx_pitch_only_main_yaw_skipped" :
          plan.solver_converged ? "ok" : "unconverged_reference";
        data["planner_yaw_solver_status"] = plan.yaw_solver_status;
        data["planner_pitch_solver_status"] = plan.pitch_solver_status;
        data["planner_yaw_primal_residual_max"] = plan.yaw_primal_residual_max;
        data["planner_yaw_dual_residual_max"] = plan.yaw_dual_residual_max;
        data["planner_pitch_primal_residual_max"] = plan.pitch_primal_residual_max;
        data["planner_pitch_dual_residual_max"] = plan.pitch_dual_residual_max;
        data["planner_preview_switch_id"] = plan.preview_switch_id;
        data["planner_target_armor_id"] = plan.diagnostic_valid
          ? nlohmann::json(plan.planner_target_armor_id) : nlohmann::json(nullptr);
        data["planner_switch_accel_limit_bypassed"] =
          plan.planner_switch_accel_limit_bypassed ? 1 : 0;
        data["planner_gimbal_response_delay_ms"] = plan.gimbal_response_delay_ms;
        data["planner_target_lead_compensation_ms"] = plan.target_lead_compensation_ms;
        data["planner_tx_phase"] = plan.tx_timeline_phase;
        data["planner_tx_armor_switch"] = plan.tx_armor_switch ? 1 : 0;
        data["planner_tx_preview_active"] = plan.tx_switch_preview_active ? 1 : 0;
        data["planner_tx_step_yaw_deg"] = plan.tx_step_yaw_rad * RAD_TO_DEG;
        data["planner_tx_to_raw_error_deg"] = plan.tx_to_raw_error_rad * RAD_TO_DEG;
        data["planner_tx_mpc_action_finite"] = plan.tx_mpc_action_finite ? 1 : 0;
        data["planner_tx_mpc_solver_status"] = plan.tx_mpc_solver_status;
        data["planner_tx_mpc_iterations"] = plan.tx_mpc_iterations;
        data["planner_tx_mpc_primal_residual_max"] = plan.tx_mpc_primal_residual_max;
        data["planner_tx_mpc_dual_residual_max"] = plan.tx_mpc_dual_residual_max;
        if (plan.diagnostic_valid) {
          data["planner_yaw_vel_rad_s"] = plan.yaw_vel;
          data["planner_pitch_vel_rad_s"] = plan.pitch_vel;
          data["planner_yaw_acc_rad_s2"] = plan.yaw_acc;
          data["planner_pitch_acc_rad_s2"] = plan.pitch_acc;
          data["planner_target_yaw_100ms_deg"] = plan.target_yaw_100ms * RAD_TO_DEG;
          data["planner_yaw_100ms_deg"] = plan.yaw_100ms * RAD_TO_DEG;
          data["planner_target_pitch_100ms_deg"] = plan.target_pitch_100ms * RAD_TO_DEG;
          data["planner_pitch_100ms_deg"] = plan.pitch_100ms * RAD_TO_DEG;
          data["planner_command_target_yaw_vel_rad_s"] =
            plan.command_target_yaw_vel;
        }
        data["tx_command_source"] = command_source;
        data["tx_command_sent"] = tx_sent;
        data["tx_command_fire_flag"] = tx_sent
          ? nlohmann::json(command.control && command.shoot ? 1 : 0)
          : nlohmann::json(nullptr);
        if (record_jsonl) {
          data["planner_start_steady_ns"] = planner_start_steady_ns > 0
            ? nlohmann::json(planner_start_steady_ns) : nlohmann::json(nullptr);
          data["planner_tx_prepare_steady_ns"] = planner_tx_prepare_steady_ns > 0
            ? nlohmann::json(planner_tx_prepare_steady_ns) : nlohmann::json(nullptr);
          data["planner_preview_valid"] = switch_preview.valid;
          data["planner_preview_step_dt_ms"] = auto_aim::DT * 1000.0;
          data["planner_preview_base_offset_ms"] = switch_preview.valid
            ? nlohmann::json(switch_preview.trajectory_base_offset_ms)
            : nlohmann::json(nullptr);
          data["planner_preview_yaw_sequence_deg"] = nlohmann::json::array();
          data["planner_preview_yaw_velocity_sequence_rad_s"] =
            nlohmann::json::array();
          data["planner_preview_armor_id_sequence"] = nlohmann::json::array();
          data["planner_target_armor_id_sequence"] = nlohmann::json::array();
          if (plan.diagnostic_valid) {
            for (const int id : plan.planner_target_armor_id_sequence) {
              data["planner_target_armor_id_sequence"].push_back(id);
            }
          }
          if (switch_preview.valid) {
            for (std::size_t step = 0; step < auto_aim::HORIZON; ++step) {
              data["planner_preview_yaw_sequence_deg"].push_back(
                switch_preview.yaw_rad[step] * RAD_TO_DEG);
              data["planner_preview_yaw_velocity_sequence_rad_s"].push_back(
                switch_preview.yaw_vel_rad_s[step]);
              data["planner_preview_armor_id_sequence"].push_back(
                switch_preview.armor_id[step]);
            }
          }
          const int switch_step = switch_preview.switch_step;
          const bool switch_sample_valid =
            switch_preview.valid && switch_preview.switch_id >= 0 &&
            switch_step >= 0 && switch_step < auto_aim::HORIZON &&
            switch_preview.armor_id[static_cast<std::size_t>(switch_step)] ==
              switch_preview.switch_id;
          if (switch_sample_valid) {
            const auto switch_index = static_cast<std::size_t>(switch_step);
            data["planner_preview_switch_yaw_deg"] =
              switch_preview.yaw_rad[switch_index] * RAD_TO_DEG;
            data["planner_preview_switch_yaw_vel_rad_s"] =
              switch_preview.yaw_vel_rad_s[switch_index];
            if (planner_start_steady_ns > 0) {
              const auto base_ns = planner_start_steady_ns +
                static_cast<std::int64_t>(
                  switch_preview.trajectory_base_offset_ms * 1e6);
              data["planner_preview_base_steady_ns"] = base_ns;
              data["planner_preview_switch_steady_ns"] = base_ns +
                static_cast<std::int64_t>(switch_step * auto_aim::DT * 1e9);
            } else {
              data["planner_preview_base_steady_ns"] = nullptr;
              data["planner_preview_switch_steady_ns"] = nullptr;
            }
          } else {
            data["planner_preview_switch_yaw_deg"] = nullptr;
            data["planner_preview_switch_yaw_vel_rad_s"] = nullptr;
            data["planner_preview_base_steady_ns"] = nullptr;
            data["planner_preview_switch_steady_ns"] = nullptr;
          }
          data["wire_trace_events"] = nlohmann::json::array();
          for (const auto & event : wire_events) {
            data["wire_trace_events"].push_back(wire_event_json(event));
          }
        }
        data["wire_events_dropped"] = gimbal.dropped_wire_events();
        telemetry_build_duration_ms.push_back(duration_ms(
          std::chrono::steady_clock::now() - telemetry_build_started_at));
        if (plotter) {
          const auto plotter_started_at = std::chrono::steady_clock::now();
          nlohmann::json curves = nlohmann::json::object();
          for (auto it = data.cbegin(); it != data.cend(); ++it) {
            // 纳秒绝对时间不适合作为曲线；字符串和结构化字段仍保留在 JSONL。
            if (it.key().find("_steady_ns") != std::string::npos) continue;
            if (it.value().is_boolean()) {
              curves[it.key()] = it.value().get<bool>() ? 1 : 0;
            } else if (it.value().is_number()) {
              curves[it.key()] = it.value();
            }
          }
          plotter->plot(curves);
          plotter_call_duration_ms.push_back(duration_ms(
            std::chrono::steady_clock::now() - plotter_started_at));
        }
        if (record_jsonl) {
          const auto enqueue_started_at = std::chrono::steady_clock::now();
          jsonl->write(std::move(data));
          jsonl_enqueue_duration_ms.push_back(duration_ms(
            std::chrono::steady_clock::now() - enqueue_started_at));
        }
      }
    }

    if (show) {
      auto debug_image = frame.image.clone();
      for (const auto & armor : armors) {
        tools::draw_points(debug_image, armor.points, {0, 255, 255});
      }
      for (const auto & target : targets) {
        const auto predicted_armors = target.armor_xyza_list();
        for (std::size_t id = 0; id < predicted_armors.size(); ++id) {
          // 预览与 UVL 关联使用同一完整姿态，避免绿色框误导几何诊断。
          const auto points = solver.reproject_armor_pose(
              predicted_armors[id].head(3),
              target.armor_rotation_matrix(static_cast<int>(id)),
              target.armor_type);
          tools::draw_points(debug_image, points, {0, 255, 0});
        }
      }
      if (aimer_called && aimer.debug_aim_point.valid && !targets.empty()) {
        const auto & target = targets.front();
        const auto & point = aimer.debug_aim_point.xyza;
        const auto points = solver.reproject_armor(
          point.head(3), point[3], target.armor_type, target.name);
        tools::draw_points(debug_image, points, {0, 0, 255});
      }
      tools::draw_text(
        debug_image,
        fmt::format(
          "Tracker: {}  frame: {}  control: {}  fire: {}",
          tracker_state, frame.sequence, command.control, command.shoot),
        {10, 30});
      cv::resize(debug_image, debug_image, {}, 0.5, 0.5);
      cv::imshow("sentry_auto_aim_test", debug_image);
      if (cv::waitKey(1) == 'q') break;
    }

    if (gimbal_sweep && !sweep_frame_abort_reason.empty()) {
      tools::logger()->warn("[GimbalSweep] Stopping: {}", sweep_stop_reason);
      break;
    }

    const auto now = std::chrono::steady_clock::now();
    if (now - last_status_log >= 1s) {
      tools::logger()->info(
        "[SentryAutoAim] state={} frame={} detections={} targets={} capture_drops={} "
        "control={} fire={} yaw={:.2f}deg pitch={:.2f}deg",
        tracker_state, frame.sequence, armors.size(), targets.size(),
        capture.stats().capture_queue_drops,
        command.control, command.shoot, command.yaw * RAD_TO_DEG, command.pitch * RAD_TO_DEG);
      last_status_log = now;
    }
  }

  if (gimbal_sweep) {
    if (sweep_stop_reason.empty()) {
      sweep_stop_reason = exiter.exit() ? "operator_exit" : "capture_stopped";
    }
    // 先撤销设备控制，再等待采集线程退出，避免清理耗时期间继续扫动。
    command_guard.stop();
  }
  capture.request_stop();
  capture.join();
  capture.rethrow_if_failed();
  const auto pipeline_run_finished_at = std::chrono::steady_clock::now();
  const auto pipeline_stats = capture.stats();
  // 只在采集和控制循环结束后等待日志排空，避免将磁盘 I/O 放回实时路径。
  if (jsonl && jsonl->enabled()) jsonl->drain();
  const auto jsonl_stats = jsonl ? jsonl->stats() : tools::JsonlRecorder::Stats{};
  command_guard.stop();
  VideoRecordStats video_stats;
  if (video_recorder) {
    video_recorder->finish();
    video_stats = video_recorder->stats();
    tools::logger()->info(
      "[VideoRecorder] queued={} written={} queue_drops={} error={}",
      video_stats.queued_frames, video_stats.written_frames,
      video_stats.queue_drops, video_stats.error.empty() ? "none" : video_stats.error);
  }
  {
    const auto optional_number = [](const std::optional<double> & value) {
      return value ? nlohmann::json(*value) : nlohmann::json(nullptr);
    };
    const double run_duration_s = std::chrono::duration<double>(
      pipeline_run_finished_at - pipeline_run_started_at).count();
    const std::optional<double> effective_tracker_fps =
      run_duration_s > 0.0
      ? std::optional<double>(static_cast<double>(tracker_update_count) / run_duration_s)
      : std::nullopt;
    const auto capture_to_command_p50 = percentile_ms(capture_to_command_ready_ms, 0.50);
    const auto capture_to_command_p95 = percentile_ms(capture_to_command_ready_ms, 0.95);
    const auto capture_to_tx_p50 = percentile_ms(capture_to_tx_return_ms, 0.50);
    const auto capture_to_tx_p95 = percentile_ms(capture_to_tx_return_ms, 0.95);
    const auto feedback_bracket_p50 = percentile_ms(feedback_bracket_ms_samples, 0.50);
    const auto feedback_bracket_p95 = percentile_ms(feedback_bracket_ms_samples, 0.95);
    const auto telemetry_build_p50 = percentile_ms(telemetry_build_duration_ms, 0.50);
    const auto telemetry_build_p95 = percentile_ms(telemetry_build_duration_ms, 0.95);
    const auto plotter_call_p50 = percentile_ms(plotter_call_duration_ms, 0.50);
    const auto plotter_call_p95 = percentile_ms(plotter_call_duration_ms, 0.95);
    const auto jsonl_enqueue_p50 = percentile_ms(jsonl_enqueue_duration_ms, 0.50);
    const auto jsonl_enqueue_p95 = percentile_ms(jsonl_enqueue_duration_ms, 0.95);
    const auto jsonl_dump_p50 = percentile_ms(jsonl_stats.dump_duration_ms, 0.50);
    const auto jsonl_dump_p95 = percentile_ms(jsonl_stats.dump_duration_ms, 0.95);
    const auto jsonl_stream_write_p50 = percentile_ms(
      jsonl_stats.stream_write_duration_ms, 0.50);
    const auto jsonl_stream_write_p95 = percentile_ms(
      jsonl_stats.stream_write_duration_ms, 0.95);
    const auto jsonl_flush_p50 = percentile_ms(jsonl_stats.flush_duration_ms, 0.50);
    const auto jsonl_flush_p95 = percentile_ms(jsonl_stats.flush_duration_ms, 0.95);
    nlohmann::json summary{
      {"event", "run_summary"},
      {"steady_ns", steady_ns(pipeline_run_finished_at)},
      {"infer_mode", infer_mode_name},
      {"infer_workers", infer_worker_count},
      {"capture_queue_capacity", 1},
      {"completed_result_queue_capacity", 3},
      {"reorder_wait_ms", reorder_wait.count()},
      {"image_timestamp_source", "host_steady_clock_in_camera_capture_adapter"},
      {"hardware_exposure_timestamp_available", false},
      {"image_timestamp_accuracy_status", "absolute_accuracy_unavailable_without_hardware_timestamp"},
      {"run_duration_s", run_duration_s},
      {"captured_frames_enqueued", pipeline_stats.captured_frames},
      {"tracker_update_count", tracker_update_count},
      {"effective_tracker_update_fps", optional_number(effective_tracker_fps)},
      {"capture_queue_drops", pipeline_stats.capture_queue_drops},
      {"result_queue_drops", pipeline_stats.result_queue_drops},
      {"known_drop_skips", pipeline_stats.known_drop_skips},
      {"reorder_skips", pipeline_stats.reorder_skips},
      {"late_result_drops", pipeline_stats.late_result_drops},
      {"timestamp_order_drops", pipeline_stats.timestamp_order_drops},
      {"capture_to_command_ready_p50_ms", optional_number(capture_to_command_p50)},
      {"capture_to_command_ready_p95_ms", optional_number(capture_to_command_p95)},
      {"capture_to_tx_return_p50_ms", optional_number(capture_to_tx_p50)},
      {"capture_to_tx_return_p95_ms", optional_number(capture_to_tx_p95)},
      {"feedback_bracket_p50_ms", optional_number(feedback_bracket_p50)},
      {"feedback_bracket_p95_ms", optional_number(feedback_bracket_p95)},
      {"latency_telemetry_build_p50_ms", optional_number(telemetry_build_p50)},
      {"latency_telemetry_build_p95_ms", optional_number(telemetry_build_p95)},
      {"latency_plotter_call_p50_ms", optional_number(plotter_call_p50)},
      {"latency_plotter_call_p95_ms", optional_number(plotter_call_p95)},
      {"latency_jsonl_enqueue_p50_ms", optional_number(jsonl_enqueue_p50)},
      {"latency_jsonl_enqueue_p95_ms", optional_number(jsonl_enqueue_p95)},
      {"latency_jsonl_dump_p50_ms", optional_number(jsonl_dump_p50)},
      {"latency_jsonl_dump_p95_ms", optional_number(jsonl_dump_p95)},
      {"latency_jsonl_stream_write_p50_ms", optional_number(jsonl_stream_write_p50)},
      {"latency_jsonl_stream_write_p95_ms", optional_number(jsonl_stream_write_p95)},
      {"latency_jsonl_flush_p50_ms", optional_number(jsonl_flush_p50)},
      {"latency_jsonl_flush_p95_ms", optional_number(jsonl_flush_p95)},
      {"jsonl_queue_capacity", 32},
      {"jsonl_accepted_samples_before_summary", jsonl_stats.accepted_samples},
      {"jsonl_written_samples_before_summary", jsonl_stats.written_samples},
      {"jsonl_dropped_samples_before_summary", jsonl_stats.dropped_samples},
      {"jsonl_queue_peak", jsonl_stats.queue_peak},
      {"jsonl_writer_error", jsonl_stats.error.empty()
        ? nlohmann::json(nullptr) : nlohmann::json(jsonl_stats.error)}};
    if (jsonl && jsonl->enabled()) jsonl->write(std::move(summary));
    const auto latency_p50_text = capture_to_command_p50
      ? fmt::format("{:.2f}", *capture_to_command_p50) : "n/a";
    const auto latency_p95_text = capture_to_command_p95
      ? fmt::format("{:.2f}", *capture_to_command_p95) : "n/a";
    tools::logger()->info(
      "[PipelineSummary] updates={} update_hz={} cmd_ready_p50/p95={}/{}ms "
      "capture_drops={} result_drops={} known_drop_skips={} reorder_skips={}",
      tracker_update_count,
      effective_tracker_fps ? fmt::format("{:.1f}", *effective_tracker_fps) : "n/a",
      latency_p50_text, latency_p95_text,
      pipeline_stats.capture_queue_drops, pipeline_stats.result_queue_drops,
      pipeline_stats.known_drop_skips, pipeline_stats.reorder_skips);
  }
  if (jsonl && jsonl->enabled()) {
    nlohmann::json shutdown{{"event", "shutdown"},
                            {"steady_ns", steady_ns(std::chrono::steady_clock::now())},
                            {"wire_trace_events", nlohmann::json::array()},
                            {"wire_events_dropped", gimbal.dropped_wire_events()},
                            {"gimbal_sweep_enabled", gimbal_sweep},
                            {"gimbal_sweep_stop_reason", gimbal_sweep
                              ? nlohmann::json(sweep_stop_reason) : nlohmann::json(nullptr)},
                            {"video_recording_enabled", video_recorder != nullptr},
                            {"video_frames_queued", video_stats.queued_frames},
                            {"video_frames_written", video_stats.written_frames},
                            {"video_record_queue_drops", video_stats.queue_drops},
                            {"video_record_error", video_stats.error.empty()
                                ? nlohmann::json(nullptr) : nlohmann::json(video_stats.error)}};
    for (const auto & event : gimbal.take_wire_events()) {
      shutdown["wire_trace_events"].push_back(wire_event_json(event));
    }
    jsonl->write(std::move(shutdown));
  }
  if (jsonl) {
    jsonl->stop();
    const auto final_jsonl_stats = jsonl->stats();
    tools::logger()->info(
      "[JSONL] accepted={} written={} dropped={} queue_peak={}",
      final_jsonl_stats.accepted_samples, final_jsonl_stats.written_samples,
      final_jsonl_stats.dropped_samples, final_jsonl_stats.queue_peak);
    if (!final_jsonl_stats.error.empty()) {
      tools::logger()->error("[JSONL] {}", final_jsonl_stats.error);
    }
  }
  if (show) cv::destroyWindow("sentry_auto_aim_test");
  return 0;
}
}  // namespace

int main(int argc, char * argv[])
{
  try {
    return run(argc, argv);
  } catch (const std::exception & error) {
    tools::logger()->error("[SentryAutoAim] {}", error.what());
    return 1;
  }
}
