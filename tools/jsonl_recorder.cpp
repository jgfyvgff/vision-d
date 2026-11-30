#include "jsonl_recorder.hpp"

#include <chrono>
#include <filesystem>
#include <stdexcept>
#include <utility>

namespace tools
{
namespace
{
using Clock = std::chrono::steady_clock;
constexpr auto kFlushInterval = std::chrono::milliseconds(100);

double elapsed_ms(Clock::time_point start, Clock::time_point end)
{
  return std::chrono::duration<double, std::milli>(end - start).count();
}
}  // namespace

JsonlRecorder::JsonlRecorder(const std::string & path)
{
  if (path.empty()) throw std::invalid_argument("JSONL path must not be empty");
  const auto parent = std::filesystem::path(path).parent_path();
  if (!parent.empty()) std::filesystem::create_directories(parent);
  output_.open(path, std::ios::out | std::ios::trunc);
  if (!output_) throw std::runtime_error("Failed to open JSONL: " + path);
  enabled_.store(true);
  worker_ = std::thread(&JsonlRecorder::writer_loop, this);
}

JsonlRecorder::~JsonlRecorder()
{
  stop();
}

bool JsonlRecorder::write(nlohmann::json sample)
{
  if (!enabled_.load()) return false;
  {
    std::lock_guard<std::mutex> lock(mutex_);
    if (stopping_ || !enabled_.load()) return false;
    if (pending_.size() >= kQueueCapacity) {
      ++stats_.dropped_samples;
      return false;
    }
    pending_.push_back(std::move(sample));
    ++stats_.accepted_samples;
    if (pending_.size() > stats_.queue_peak) stats_.queue_peak = pending_.size();
  }
  ready_.notify_one();
  return true;
}

void JsonlRecorder::drain()
{
  std::unique_lock<std::mutex> lock(mutex_);
  drained_.wait(lock, [this] {
    return (pending_.empty() && !worker_busy_) || !enabled_.load();
  });
}

void JsonlRecorder::stop() noexcept
{
  {
    std::lock_guard<std::mutex> lock(mutex_);
    stopping_ = true;
  }
  ready_.notify_all();
  if (worker_.joinable()) worker_.join();
  enabled_.store(false);
}

JsonlRecorder::Stats JsonlRecorder::stats() const
{
  std::lock_guard<std::mutex> lock(mutex_);
  return stats_;
}

void JsonlRecorder::writer_loop() noexcept
{
  try {
    while (true) {
      std::vector<nlohmann::json> batch;
      batch.reserve(kBatchSize);
    bool timed_out = false;
    bool should_exit = false;
    {
      std::unique_lock<std::mutex> lock(mutex_);
      const bool awakened = ready_.wait_for(lock, kFlushInterval, [this] {
        return stopping_ || pending_.size() >= kBatchSize;
      });
      timed_out = !awakened;
      while (!pending_.empty() && batch.size() < kBatchSize) {
        batch.push_back(std::move(pending_.front()));
        pending_.pop_front();
      }
      worker_busy_ = !batch.empty();
      active_batch_samples_ = batch.size();
      should_exit = stopping_ && batch.empty();
      if (should_exit) {
        enabled_.store(false);
        drained_.notify_all();
      }
    }
    if (should_exit) return;
    if (batch.empty()) continue;

    std::vector<double> dump_times;
    std::vector<double> stream_write_times;
    std::vector<double> flush_times;
    dump_times.reserve(batch.size());
    stream_write_times.reserve(batch.size());
    std::uint64_t written = 0;
    std::string failure;

    for (const auto & sample : batch) {
      try {
        const auto dump_started_at = Clock::now();
        const auto line = sample.dump();
        dump_times.push_back(elapsed_ms(dump_started_at, Clock::now()));

        const auto write_started_at = Clock::now();
        output_ << line << '\n';
        stream_write_times.push_back(elapsed_ms(write_started_at, Clock::now()));
        if (!output_) {
          failure = "JSONL stream write failed";
          break;
        }
        ++written;
      } catch (const std::exception & error) {
        failure = std::string("JSONL writer failed: ") + error.what();
        break;
      } catch (...) {
        failure = "JSONL writer failed with an unknown exception";
        break;
      }
    }

    bool stopping = false;
    {
      std::lock_guard<std::mutex> lock(mutex_);
      stopping = stopping_;
    }
    const bool flush_due = timed_out || stopping || batch.size() >= kBatchSize;
    if (failure.empty() && flush_due) {
      const auto flush_started_at = Clock::now();
      output_.flush();
      flush_times.push_back(elapsed_ms(flush_started_at, Clock::now()));
      if (!output_) failure = "JSONL stream flush failed";
    }

    {
      std::lock_guard<std::mutex> lock(mutex_);
      stats_.dump_duration_ms.insert(
        stats_.dump_duration_ms.end(), dump_times.begin(), dump_times.end());
      stats_.stream_write_duration_ms.insert(
        stats_.stream_write_duration_ms.end(),
        stream_write_times.begin(), stream_write_times.end());
      stats_.flush_duration_ms.insert(
        stats_.flush_duration_ms.end(), flush_times.begin(), flush_times.end());
      stats_.written_samples += written;
      worker_busy_ = false;
      active_batch_samples_ = 0;
      if (!failure.empty()) {
        stats_.error = std::move(failure);
        enabled_.store(false);
        stopping_ = true;
        stats_.dropped_samples += batch.size() - written + pending_.size();
        pending_.clear();
      }
      if (pending_.empty()) drained_.notify_all();
    }
      if (!enabled_.load()) {
        ready_.notify_all();
        return;
      }
    }
  } catch (const std::exception & error) {
    mark_failed(error.what());
  } catch (...) {
    mark_failed("JSONL writer failed with an unknown exception");
  }
}

void JsonlRecorder::mark_failed(const char * message) noexcept
{
  try {
    std::lock_guard<std::mutex> lock(mutex_);
    stats_.error = message;
    stats_.dropped_samples += active_batch_samples_ + pending_.size();
    pending_.clear();
    active_batch_samples_ = 0;
    worker_busy_ = false;
    stopping_ = true;
  } catch (...) {
    // 即使错误信息分配失败，也必须让主线程的 drain() 和 stop() 退出。
  }
  enabled_.store(false);
  ready_.notify_all();
  drained_.notify_all();
}
}  // namespace tools
