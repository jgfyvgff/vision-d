#ifndef IO__GIMBAL_HPP
#define IO__GIMBAL_HPP

#include <Eigen/Geometry>
#include <atomic>
#include <chrono>
#include <condition_variable>
#include <cstdint>
#include <deque>
#include <mutex>
#include <optional>
#include <string>
#include <thread>
#include <tuple>
#include <vector>

#include "serial/serial.h"
#include "io/gimbal/feedback_buffer.hpp"
#include "io/gimbal/gimbal_types.hpp"
#include "io/gimbal/feedback_stream_parser.hpp"
#include "io/gimbal/gimbal_protocol.hpp"
#include "tools/thread_safe_queue.hpp"

namespace io
{
struct __attribute__((packed)) GimbalToVision
{
  float yaw;
  float pitch;
  float roll;
  std::int32_t mode;
  std::int32_t robot_id;
};

static_assert(sizeof(GimbalToVision) == 20);

struct __attribute__((packed)) ShootToVision
{
  float bullet_speed;
};

static_assert(sizeof(ShootToVision) == 4);

// TX 统计反映主机写入和视觉命令更新，不代表下位机已接收或执行。
struct GimbalTxStats
{
  double host_write_rate_hz = 0.0;
  double host_control_write_rate_hz = 0.0;
  double host_write_interval_ms = -1.0;
  double vision_command_update_rate_hz = 0.0;
  double command_age_ms = -1.0;
  double last_yaw_deg = 0.0;
  double last_pitch_deg = 0.0;
  int last_fire_flag = 0;
  std::uint64_t write_failures = 0;
  bool periodic_tx_enabled = false;
};

class Gimbal
{
public:
  Gimbal(const std::string & config_path);

  ~Gimbal();

  GimbalMode mode() const;
  GimbalState state() const;
  std::string str(GimbalMode mode) const;
  Eigen::Quaterniond q(std::chrono::steady_clock::time_point t);
  // 最多等待 30 ms 的后侧反馈；两侧样本间隔超过 100 ms 时返回空。
  std::optional<MatchedGimbalPose> sample_at(std::chrono::steady_clock::time_point image_time);

  // 返回完整串口包是否写入；false 时不得将本帧记作实际 TX。
  bool send(
    bool control, bool fire, float yaw, float yaw_vel, float yaw_acc, float pitch, float pitch_vel,
    float pitch_acc);

  bool send(io::VisionToGimbal VisionToGimbal);
  // 按固定周期重复发送最新视觉命令；生产者只覆盖邮箱，不积压过期命令。
  void start_periodic_tx();
  bool update_latest_command(const VisionToGimbal & command);
  GimbalTxStats tx_stats() const;
  std::vector<GimbalWireEvent> take_wire_events();
  std::uint64_t dropped_wire_events() const;

private:
  serial::Serial serial_;
  std::string configured_port_;
  std::vector<std::string> candidate_ports_;

  std::thread thread_;
  std::atomic<bool> quit_ = false;
  mutable std::mutex mutex_;
  std::condition_variable feedback_changed_;
  // 接收线程和主线程只在此锁内交换有界事件；串口 I/O 与 JSONL 写入都在锁外。
  mutable std::mutex wire_events_mutex_;
  std::deque<GimbalWireEvent> wire_events_;
  std::uint64_t dropped_wire_events_ = 0;

  // TX 线程只读取此单槽邮箱；串口写入在锁外执行，避免阻塞视觉线程更新命令。
  mutable std::mutex tx_mutex_;
  std::condition_variable tx_changed_;
  std::optional<VisionToGimbal> latest_command_;
  std::chrono::steady_clock::time_point latest_command_time_{};
  std::deque<std::chrono::steady_clock::time_point> vision_update_history_;
  struct TxHistorySample
  {
    std::chrono::steady_clock::time_point time;
    bool control;
  };
  std::deque<TxHistorySample> tx_write_history_;
  std::thread tx_thread_;
  std::atomic<bool> tx_quit_ = false;
  bool periodic_tx_running_ = false;
  bool periodic_tx_started_ = false;
  std::chrono::steady_clock::duration tx_period_{};
  std::chrono::milliseconds command_timeout_{50};
  bool pitch_positive_up_ = false;
  bool tx_include_feedforward_ = true;
  std::uint64_t tx_write_failures_ = 0;
  double last_tx_interval_ms_ = -1.0;
  double last_tx_yaw_deg_ = 0.0;
  double last_tx_pitch_deg_ = 0.0;
  int last_tx_fire_flag_ = 0;

  GimbalToVision rx_data_{};

  GimbalMode mode_ = GimbalMode::IDLE;
  GimbalState state_;
  // 与 mode_/state_ 共用 mutex_；接收线程只放入每次读取的最后一帧。
  FeedbackBuffer feedback_buffer_;
  tools::ThreadSafeQueue<std::tuple<Eigen::Quaterniond, std::chrono::steady_clock::time_point>>
    queue_{1000};
  FeedbackStreamParser feedback_parser_{
    static_cast<int16_t>(sizeof(GimbalToVision) + sizeof(ShootToVision) + 2 * sizeof(int16_t)),
    254};

  bool open_serial();
  std::vector<std::string> make_candidate_ports(const std::string & configured_port) const;
  void read_thread();
  void reconnect();
  bool send_impl(const VisionToGimbal & command, bool periodic);
  void periodic_tx_thread();
  void stop_periodic_tx();
  void push_wire_event(GimbalWireEvent event);
};

}  // namespace io

#endif  // IO__GIMBAL_HPP
