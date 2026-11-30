#ifndef TOOLS__JSONL_RECORDER_HPP
#define TOOLS__JSONL_RECORDER_HPP

#include <atomic>
#include <condition_variable>
#include <cstdint>
#include <deque>
#include <fstream>
#include <mutex>
#include <nlohmann/json.hpp>
#include <string>
#include <thread>
#include <vector>

namespace tools
{
// 有界异步 JSONL 记录器：控制线程只入队，后台线程序列化和写盘。
class JsonlRecorder
{
public:
  struct Stats
  {
    std::uint64_t accepted_samples = 0;
    std::uint64_t written_samples = 0;
    std::uint64_t dropped_samples = 0;
    std::size_t queue_peak = 0;
    std::vector<double> dump_duration_ms;
    std::vector<double> stream_write_duration_ms;
    std::vector<double> flush_duration_ms;
    std::string error;
  };

  explicit JsonlRecorder(const std::string & path);
  ~JsonlRecorder();
  JsonlRecorder(const JsonlRecorder &) = delete;
  JsonlRecorder & operator=(const JsonlRecorder &) = delete;

  // 队列满时丢弃本条并立即返回，避免磁盘慢写阻塞控制线程。
  bool write(nlohmann::json sample);
  // 等待已入队样本写完；仅在停止处理帧后的汇总阶段调用。
  void drain();
  // 停止接收、排空队列、刷新文件并等待写线程退出；可重复调用。
  void stop() noexcept;
  bool enabled() const noexcept { return enabled_.load(); }
  Stats stats() const;

private:
  static constexpr std::size_t kQueueCapacity = 32;
  static constexpr std::size_t kBatchSize = 32;

  void writer_loop() noexcept;
  void mark_failed(const char * message) noexcept;

  mutable std::mutex mutex_;
  std::condition_variable ready_;
  std::condition_variable drained_;
  std::deque<nlohmann::json> pending_;
  std::ofstream output_;
  std::thread worker_;
  std::atomic<bool> enabled_{false};
  bool stopping_ = false;
  bool worker_busy_ = false;
  std::size_t active_batch_samples_ = 0;
  Stats stats_;
};
}  // namespace tools

#endif  // TOOLS__JSONL_RECORDER_HPP
