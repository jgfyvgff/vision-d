#include "gimbal.hpp"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <optional>
#include <stdexcept>
#include <vector>

#include "tools/logger.hpp"
#include "tools/math_tools.hpp"
#include "tools/yaml.hpp"

namespace io
{
namespace
{
constexpr double PI = 3.14159265358979323846;
constexpr double DEG_TO_RAD = PI / 180.0;
constexpr int16_t GIMBAL_RECV_ID = 1;
constexpr int16_t SHOOT_RECV_ID = 2;

struct DecodedFeedback
{
  GimbalToVision gimbal{};
  std::optional<ShootToVision> shoot;
};

template <typename T>
bool read_value(const std::vector<uint8_t> & buffer, size_t & pos, T & value)
{
  if (pos + sizeof(T) > buffer.size()) return false;
  std::memcpy(&value, buffer.data() + pos, sizeof(T));
  pos += sizeof(T);
  return true;
}

std::optional<DecodedFeedback> decode_feedback(const std::vector<uint8_t> & payload)
{
  DecodedFeedback decoded;
  size_t pos = 0;
  bool has_gimbal = false;
  while (pos < payload.size()) {
    int16_t id = 0;
    if (!read_value(payload, pos, id)) return std::nullopt;
    if (id == GIMBAL_RECV_ID) {
      if (has_gimbal || !read_value(payload, pos, decoded.gimbal)) return std::nullopt;
      has_gimbal = true;
    } else if (id == SHOOT_RECV_ID) {
      ShootToVision shoot{};
      if (decoded.shoot || !read_value(payload, pos, shoot)) return std::nullopt;
      decoded.shoot = shoot;
    } else {
      return std::nullopt;
    }
  }
  if (!has_gimbal || !std::isfinite(decoded.gimbal.yaw) ||
      !std::isfinite(decoded.gimbal.pitch) || !std::isfinite(decoded.gimbal.roll) ||
      (decoded.shoot &&
       (!std::isfinite(decoded.shoot->bullet_speed) || decoded.shoot->bullet_speed < 0.0F))) {
    return std::nullopt;
  }
  return decoded;
}

std::vector<std::string> glob_ports(const std::filesystem::path & dir, const std::string & prefix)
{
  std::vector<std::string> ports;
  std::error_code ec;
  if (!std::filesystem::exists(dir, ec)) return ports;

  for (const auto & entry : std::filesystem::directory_iterator(dir, ec)) {
    if (ec) break;
    auto path = entry.path().string();
    auto name = entry.path().filename().string();
    if (name.rfind(prefix, 0) == 0) ports.push_back(path);
  }

  std::sort(ports.begin(), ports.end());
  return ports;
}
}  // namespace

Gimbal::Gimbal(const std::string & config_path)
{
  auto yaml = tools::load(config_path);
  configured_port_ = tools::read<std::string>(yaml, "com_port");
  candidate_ports_ = make_candidate_ports(configured_port_);

  const auto baudrate = yaml["gimbal_baudrate"]
    ? yaml["gimbal_baudrate"].as<std::uint32_t>() : 115200U;
  const auto command_tx_hz = yaml["gimbal_command_tx_hz"]
    ? yaml["gimbal_command_tx_hz"].as<double>() : 1000.0;
  const auto command_timeout_ms = yaml["gimbal_command_timeout_ms"]
    ? yaml["gimbal_command_timeout_ms"].as<int>() : 50;
  pitch_positive_up_ = yaml["gimbal_pitch_positive_up"]
    ? yaml["gimbal_pitch_positive_up"].as<bool>() : false;
  tx_include_feedforward_ = yaml["gimbal_tx_include_feedforward"]
    ? yaml["gimbal_tx_include_feedforward"].as<bool>() : true;
  if (baudrate < 1200U || baudrate > 4000000U || !std::isfinite(command_tx_hz) ||
      command_tx_hz < 1.0 || command_tx_hz > 2000.0 || command_timeout_ms < 1 ||
      command_timeout_ms > 1000) {
    throw std::invalid_argument("Invalid gimbal TX configuration");
  }
  tx_period_ = std::chrono::duration_cast<std::chrono::steady_clock::duration>(
    std::chrono::duration<double>(1.0 / command_tx_hz));
  command_timeout_ = std::chrono::milliseconds(command_timeout_ms);
  serial_.setBaudrate(baudrate);
  // 有限字节间隔允许一次 read 返回部分数据，组包器负责跨读取拼接。
  serial_.setTimeout(2, 20, 0, 20, 0);

  if (!open_serial()) {
    tools::logger()->error("[Gimbal] Failed to open any serial port.");
    exit(1);
  }

  thread_ = std::thread(&Gimbal::read_thread, this);
  // 启动失败必须有界退出；否则构造函数会无限阻塞且无法正常销毁接收线程。
  std::unique_lock<std::mutex> lock(mutex_);
  const bool ready = feedback_changed_.wait_for(lock, std::chrono::seconds(3), [this] {
    return feedback_buffer_.has_sample();
  });
  if (!ready) {
    lock.unlock();
    quit_ = true;
    feedback_changed_.notify_all();
    if (thread_.joinable()) thread_.join();
    serial_.close();
    throw std::runtime_error("No valid gimbal feedback within 3 seconds");
  }
  lock.unlock();
  tools::logger()->info("[Gimbal] First q received.");
}

Gimbal::~Gimbal()
{
  stop_periodic_tx();
  quit_ = true;
  feedback_changed_.notify_all();
  if (thread_.joinable()) thread_.join();
  serial_.close();
}

GimbalMode Gimbal::mode() const
{
  std::lock_guard<std::mutex> lock(mutex_);
  return mode_;
}

GimbalState Gimbal::state() const
{
  std::lock_guard<std::mutex> lock(mutex_);
  return state_;
}

std::optional<MatchedGimbalPose> Gimbal::sample_at(
  std::chrono::steady_clock::time_point image_time)
{
  std::unique_lock<std::mutex> lock(mutex_);
  feedback_changed_.wait_for(lock, std::chrono::milliseconds(30), [this, image_time] {
    return quit_.load() || feedback_buffer_.reaches(image_time);
  });
  if (quit_) return std::nullopt;
  return feedback_buffer_.match(image_time, std::chrono::steady_clock::now());
}

std::string Gimbal::str(GimbalMode mode) const
{
  switch (mode) {
    case GimbalMode::IDLE:
      return "IDLE";
    case GimbalMode::AUTO_AIM:
      return "AUTO_AIM";
    case GimbalMode::SMALL_BUFF:
      return "SMALL_BUFF";
    case GimbalMode::BIG_BUFF:
      return "BIG_BUFF";
    default:
      return "INVALID";
  }
}

Eigen::Quaterniond Gimbal::q(std::chrono::steady_clock::time_point t)
{
  // 复用经过验证的 feedback_buffer_ 插值路径；旧 queue_ 实现中 delta_time(t_a, t_b)
  // 参数写反导致 t_ab <= 0 永久死循环，卡死 capture 等标定程序。
  if (const auto matched = sample_at(t)) {
    return matched->q;
  }
  return Eigen::Quaterniond::Identity();
}

bool Gimbal::send(io::VisionToGimbal command)
{
  return send_impl(command, false);
}

bool Gimbal::send_impl(const VisionToGimbal & command, bool periodic)
{
  const auto encoded = encode_vision_to_gimbal(
    command, pitch_positive_up_, tx_include_feedforward_);
  if (!encoded) {
    std::uint64_t failures = 0;
    {
      std::lock_guard<std::mutex> lock(tx_mutex_);
      failures = ++tx_write_failures_;
    }
    if (!periodic || failures == 1 || failures % 1000 == 0) {
      tools::logger()->warn("[Gimbal] Refusing non-finite command values (failures={}).", failures);
    }
    return false;
  }

  try {
    // 协议要求整帧一次写出；部分写入不能记作成功 TX 事件。
    const auto written = serial_.write(encoded->bytes.data(), encoded->length);
    if (written != encoded->length) {
      std::uint64_t failures = 0;
      {
        std::lock_guard<std::mutex> lock(tx_mutex_);
        failures = ++tx_write_failures_;
      }
      if (!periodic || failures == 1 || failures % 1000 == 0) {
        tools::logger()->warn(
          "[Gimbal] Partial serial write: {}/{} bytes (failures={})", written,
          encoded->length, failures);
      }
      return false;
    }
    const auto sent_at = std::chrono::steady_clock::now();
    {
      std::lock_guard<std::mutex> lock(tx_mutex_);
      if (!tx_write_history_.empty()) {
        last_tx_interval_ms_ = std::chrono::duration<double, std::milli>(
          sent_at - tx_write_history_.back().time).count();
      }
      tx_write_history_.push_back({sent_at, command.control});
      const auto history_cutoff = sent_at - std::chrono::seconds(2);
      while (!tx_write_history_.empty() && tx_write_history_.front().time < history_cutoff) {
        tx_write_history_.pop_front();
      }
      last_tx_yaw_deg_ = encoded->yaw_deg;
      last_tx_pitch_deg_ = encoded->pitch_deg;
      last_tx_fire_flag_ = encoded->fire_flag;
    }
    GimbalWireEvent event;
    event.kind = GimbalWireEvent::Kind::TX_TARGET;
    event.time = sent_at;
    event.yaw_deg = encoded->yaw_deg;
    event.pitch_deg = encoded->pitch_deg;
    event.yaw_vel_deg_s = encoded->yaw_vel_deg_s;
    event.pitch_vel_deg_s = encoded->pitch_vel_deg_s;
    event.yaw_acc_deg_s2 = encoded->yaw_acc_deg_s2;
    event.pitch_acc_deg_s2 = encoded->pitch_acc_deg_s2;
    event.fire_flag = encoded->fire_flag;
    push_wire_event(event);
    return true;
  } catch (const std::exception & e) {
    std::uint64_t failures = 0;
    {
      std::lock_guard<std::mutex> lock(tx_mutex_);
      failures = ++tx_write_failures_;
    }
    if (!periodic || failures == 1 || failures % 1000 == 0) {
      tools::logger()->warn("[Gimbal] Failed to write serial: {} (failures={})", e.what(), failures);
    }
    return false;
  }
}

void Gimbal::start_periodic_tx()
{
  std::lock_guard<std::mutex> lock(tx_mutex_);
  if (periodic_tx_running_ || tx_thread_.joinable()) return;
  tx_quit_ = false;
  periodic_tx_running_ = true;
  periodic_tx_started_ = true;
  try {
    tx_thread_ = std::thread(&Gimbal::periodic_tx_thread, this);
  } catch (...) {
    periodic_tx_running_ = false;
    periodic_tx_started_ = false;
    throw;
  }
  tools::logger()->info(
    "[Gimbal] Periodic TX started at {:.1f} Hz.",
    1.0 / std::chrono::duration<double>(tx_period_).count());
}

bool Gimbal::update_latest_command(const VisionToGimbal & command)
{
  if (!encode_vision_to_gimbal(command, pitch_positive_up_, tx_include_feedforward_)) {
    tools::logger()->warn("[Gimbal] Refusing invalid latest command.");
    return false;
  }

  const auto updated_at = std::chrono::steady_clock::now();
  {
    std::lock_guard<std::mutex> lock(tx_mutex_);
    latest_command_ = command;
    latest_command_time_ = updated_at;
    vision_update_history_.push_back(updated_at);
    const auto history_cutoff = updated_at - std::chrono::seconds(2);
    while (!vision_update_history_.empty() && vision_update_history_.front() < history_cutoff) {
      vision_update_history_.pop_front();
    }
  }
  tx_changed_.notify_one();
  return true;
}

GimbalTxStats Gimbal::tx_stats() const
{
  const auto now = std::chrono::steady_clock::now();
  const auto one_second_ago = now - std::chrono::seconds(1);
  GimbalTxStats stats;
  std::lock_guard<std::mutex> lock(tx_mutex_);
  std::size_t write_count = 0;
  std::size_t control_write_count = 0;
  for (const auto & sample : tx_write_history_) {
    if (sample.time >= one_second_ago) {
      ++write_count;
      if (sample.control) ++control_write_count;
    }
  }
  std::size_t update_count = 0;
  for (const auto & updated_at : vision_update_history_) {
    if (updated_at >= one_second_ago) ++update_count;
  }
  stats.host_write_rate_hz = static_cast<double>(write_count);
  stats.host_control_write_rate_hz = static_cast<double>(control_write_count);
  stats.vision_command_update_rate_hz = static_cast<double>(update_count);
  stats.host_write_interval_ms = last_tx_interval_ms_;
  stats.write_failures = tx_write_failures_;
  stats.periodic_tx_enabled = periodic_tx_running_;
  stats.last_yaw_deg = last_tx_yaw_deg_;
  stats.last_pitch_deg = last_tx_pitch_deg_;
  stats.last_fire_flag = last_tx_fire_flag_;
  if (latest_command_) {
    stats.command_age_ms = std::chrono::duration<double, std::milli>(
      now - latest_command_time_).count();
  }
  return stats;
}

void Gimbal::periodic_tx_thread()
{
  // 按 steady_clock 固定节拍发最新值；若一次写入跨过多个周期则跳过错过的 tick，避免补发突发包。
  auto next_tick = std::chrono::steady_clock::now();
  while (!tx_quit_) {
    std::optional<VisionToGimbal> command;
    const auto now = std::chrono::steady_clock::now();
    {
      std::lock_guard<std::mutex> lock(tx_mutex_);
      if (latest_command_) {
        command = latest_command_;
        // 视觉停顿时继续保持最后角度，但不让旧的开火请求无限期留在发送邮箱。
        if (now - latest_command_time_ >= command_timeout_) command->fire = false;
      }
    }
    if (command) send_impl(*command, true);

    next_tick += tx_period_;
    const auto after_write = std::chrono::steady_clock::now();
    if (after_write >= next_tick) {
      const auto missed_ticks = (after_write - next_tick) / tx_period_ + 1;
      next_tick += tx_period_ * missed_ticks;
    }
    std::unique_lock<std::mutex> lock(tx_mutex_);
    tx_changed_.wait_until(lock, next_tick, [this] { return tx_quit_.load(); });
  }
  std::lock_guard<std::mutex> lock(tx_mutex_);
  periodic_tx_running_ = false;
}

void Gimbal::stop_periodic_tx()
{
  {
    std::lock_guard<std::mutex> lock(tx_mutex_);
    if (!tx_thread_.joinable()) return;
    tx_quit_ = true;
  }
  tx_changed_.notify_all();
  tx_thread_.join();

  // 串口关闭前先结束发送线程，再发一次禁控禁火包，避免析构时遗留开火位。
  bool send_shutdown_command = false;
  std::optional<VisionToGimbal> shutdown_command;
  {
    std::lock_guard<std::mutex> lock(tx_mutex_);
    send_shutdown_command = periodic_tx_started_;
    periodic_tx_started_ = false;
    periodic_tx_running_ = false;
    shutdown_command = latest_command_;
  }
  if (send_shutdown_command && serial_.isOpen()) {
    auto command = shutdown_command.value_or(VisionToGimbal{});
    command.control = false;
    command.fire = false;
    send_impl(command, true);
  }
}

bool Gimbal::send(
  bool control, bool fire, float yaw, float yaw_vel, float yaw_acc, float pitch, float pitch_vel,
  float pitch_acc)
{
  return send(VisionToGimbal{
    control, fire, yaw, yaw_vel, yaw_acc, pitch, pitch_vel, pitch_acc});
}

std::vector<GimbalWireEvent> Gimbal::take_wire_events()
{
  std::lock_guard<std::mutex> lock(wire_events_mutex_);
  std::vector<GimbalWireEvent> events(wire_events_.begin(), wire_events_.end());
  wire_events_.clear();
  return events;
}

std::uint64_t Gimbal::dropped_wire_events() const
{
  std::lock_guard<std::mutex> lock(wire_events_mutex_);
  return dropped_wire_events_;
}

void Gimbal::push_wire_event(GimbalWireEvent event)
{
  constexpr std::size_t max_wire_events = 4096;
  std::lock_guard<std::mutex> lock(wire_events_mutex_);
  // 磁盘写入或主循环变慢时保留最新反馈；累计丢弃数供 JSONL 标明诊断缺口。
  if (wire_events_.size() == max_wire_events) {
    wire_events_.pop_front();
    ++dropped_wire_events_;
  }
  wire_events_.push_back(event);
}

bool Gimbal::open_serial()
{
  candidate_ports_ = make_candidate_ports(configured_port_);

  for (const auto & port : candidate_ports_) {
    try {
      if (serial_.isOpen()) serial_.close();
      serial_.setPort(port);
      serial_.open();
      serial_.flushInput();
      tools::logger()->info("[Gimbal] Opened serial: {}", port);
      return true;
    } catch (const std::exception & e) {
      tools::logger()->warn("[Gimbal] Failed to open {}: {}", port, e.what());
    }
  }

  return false;
}

std::vector<std::string> Gimbal::make_candidate_ports(const std::string & configured_port) const
{
  std::vector<std::string> ports;
  auto add_port = [&](const std::string & port) {
    if (port.empty()) return;
    if (std::find(ports.begin(), ports.end(), port) == ports.end()) ports.push_back(port);
  };

  add_port(configured_port);
  add_port("/dev/gimbal");

  auto by_id_ports = glob_ports("/dev/serial/by-id", "");
  for (const auto & port : by_id_ports) add_port(port);

  auto acm_ports = glob_ports("/dev", "ttyACM");
  for (const auto & port : acm_ports) add_port(port);

  return ports;
}

void Gimbal::read_thread()
{
  tools::logger()->info("[Gimbal] read_thread started.");
  int error_count = 0;
  std::array<uint8_t, 128> bytes{};
  std::optional<std::chrono::steady_clock::time_point> velocity_sample_at;
  double velocity_sample_yaw = 0.0;
  double velocity_sample_pitch = 0.0;

  while (!quit_) {
    if (error_count > 100) {
      error_count = 0;
      velocity_sample_at.reset();
      tools::logger()->warn("[Gimbal] Too many errors, attempting to reconnect...");
      reconnect();
      continue;
    }

    const auto read_started_at = std::chrono::steady_clock::now();
    std::size_t received = 0;
    try {
      // 单帧反馈包长度为 30 字节（含 2B 长度前缀 + 22B 云台 + 6B 弹速）；
      // 之前固定 read(128) 会把 4~5 帧攒成 4~6 ms 才返回，造成高速甩头时的姿态阶梯跳变。
      // 改为有缓冲字节立即读出、无字节时仅等待 1 帧（30 字节），将姿态采样间隔压到 ~1 ms。
      constexpr std::size_t kSingleFeedbackPacketBytes =
        sizeof(std::int16_t) + sizeof(std::int16_t) + sizeof(GimbalToVision) +
        sizeof(std::int16_t) + sizeof(ShootToVision);
      const std::size_t avail = serial_.available();
      const std::size_t want = avail > 0
        ? std::min(avail, bytes.size())
        : std::min(kSingleFeedbackPacketBytes, bytes.size());
      received = serial_.read(bytes.data(), want);
    } catch (const std::exception &) {
      error_count++;
      feedback_parser_.clear();
      continue;
    }
    const auto read_completed_at = std::chrono::steady_clock::now();
    if (received == 0) {
      error_count++;
      continue;
    }
    std::vector<std::vector<uint8_t>> packets;
    try {
      feedback_parser_.append(bytes.data(), received);
      packets = feedback_parser_.take_packets();
    } catch (const std::exception & e) {
      tools::logger()->warn("[Gimbal] Invalid feedback stream: {}", e.what());
      feedback_parser_.clear();
      error_count++;
      continue;
    }
    error_count = 0;
    std::vector<DecodedFeedback> frames;
    for (const auto & packet : packets) {
      if (auto frame = decode_feedback(packet)) frames.push_back(*frame);
    }
    if (frames.empty()) continue;

    // 同一 read 内没有独立的采样时间，只把最后一帧写入姿态缓存。
    const auto & latest = frames.back().gimbal;
    const auto yaw = static_cast<double>(latest.yaw * DEG_TO_RAD);
    const auto wire_pitch = static_cast<double>(latest.pitch * DEG_TO_RAD);
    const auto roll = static_cast<double>(latest.roll * DEG_TO_RAD);
    // 右手系 pitch（低头为正、抬头为负）用于构造世界四元数 q；
    // GimbalState::pitch 对外统一为抬头为正（与仿真桥接及 AimPipeline 保持一致）。
    const double pitch_rh = pitch_positive_up_ ? -wire_pitch : wire_pitch;
    const double pitch_up = -pitch_rh;
    Eigen::Quaterniond q = Eigen::AngleAxisd(yaw, Eigen::Vector3d::UnitZ()) *
                           Eigen::AngleAxisd(pitch_rh, Eigen::Vector3d::UnitY()) *
                           Eigen::AngleAxisd(roll, Eigen::Vector3d::UnitX());
    q.normalize();
    std::vector<float> event_bullet_speeds;
    event_bullet_speeds.reserve(frames.size());
    {
      std::lock_guard<std::mutex> lock(mutex_);
      state_.yaw = static_cast<float>(yaw);
      state_.pitch = static_cast<float>(pitch_up);
      state_.received_at = read_completed_at;
      // 下位机没有采样时戳或角速度；短间隔攒到 2 ms 再差分，避免量化噪声被放大。
      // 断流超过 100 ms 时废弃旧斜率，重连后重新建立速度初态。
      if (velocity_sample_at) {
        const double dt = std::chrono::duration<double>(
            read_completed_at - *velocity_sample_at).count();
        if (dt >= 0.002 && dt <= 0.1) {
          constexpr double kVelocityFilterTauSeconds = 0.02;
          const double alpha = -std::expm1(-dt / kVelocityFilterTauSeconds);
          const double yaw_rate =
              tools::limit_rad(yaw - velocity_sample_yaw) / dt;
          const double pitch_rate = (pitch_up - velocity_sample_pitch) / dt;
          if (std::isfinite(yaw_rate) && std::isfinite(pitch_rate)) {
            state_.yaw_vel = static_cast<float>(state_.velocity_valid
                ? state_.yaw_vel + alpha * (yaw_rate - state_.yaw_vel)
                : yaw_rate);
            state_.pitch_vel = static_cast<float>(state_.velocity_valid
                ? state_.pitch_vel + alpha * (pitch_rate - state_.pitch_vel)
                : pitch_rate);
            state_.velocity_valid = true;
          } else {
            state_.velocity_valid = false;
          }
          velocity_sample_at = read_completed_at;
          velocity_sample_yaw = yaw;
          velocity_sample_pitch = pitch_up;
        } else if (dt > 0.1) {
          state_.yaw_vel = 0.0F;
          state_.pitch_vel = 0.0F;
          state_.velocity_valid = false;
          velocity_sample_at = read_completed_at;
          velocity_sample_yaw = yaw;
          velocity_sample_pitch = pitch_up;
        }
      } else {
        state_.yaw_vel = 0.0F;
        state_.pitch_vel = 0.0F;
        state_.velocity_valid = false;
        velocity_sample_at = read_completed_at;
        velocity_sample_yaw = yaw;
        velocity_sample_pitch = pitch_up;
      }
      float speed = state_.bullet_speed;
      for (const auto & frame : frames) {
        if (frame.shoot) speed = frame.shoot->bullet_speed;
        event_bullet_speeds.push_back(speed);
      }
      state_.bullet_speed = speed;
      state_.color = latest.robot_id >= 100 ? 0 : 1;
      switch (latest.mode) {
        case 0:
        case 1:
          mode_ = GimbalMode::AUTO_AIM;
          break;
        case 2:
          mode_ = GimbalMode::SMALL_BUFF;
          break;
        case 3:
          mode_ = GimbalMode::BIG_BUFF;
          break;
        default:
          mode_ = GimbalMode::IDLE;
          break;
      }
      feedback_buffer_.push(read_completed_at, q);
    }
    if (latest.mode < 0 || latest.mode > 3) {
      tools::logger()->warn("[Gimbal] Invalid mode: {}", latest.mode);
    }
    queue_.push({q, read_completed_at});
    feedback_changed_.notify_all();
    for (std::size_t index = 0; index < frames.size(); ++index) {
      const auto & frame = frames[index].gimbal;
      GimbalWireEvent event;
      event.kind = GimbalWireEvent::Kind::RX_FEEDBACK;
      event.time = read_completed_at;
      event.read_started_at = read_started_at;
      event.batch_index = index;
      event.batch_frames = frames.size();
      event.yaw_deg = frame.yaw;
      event.pitch_deg = frame.pitch;
      event.roll_deg = frame.roll;
      event.bullet_speed_mps = event_bullet_speeds[index];
      event.mode = frame.mode;
      event.robot_id = frame.robot_id;
      event.color = frame.robot_id;
      push_wire_event(event);
    }
  }

  tools::logger()->info("[Gimbal] read_thread stopped.");
}

void Gimbal::reconnect()
{
  int max_retry_count = 10;
  for (int i = 0; i < max_retry_count && !quit_; ++i) {
    tools::logger()->warn("[Gimbal] Reconnecting serial, attempt {}/{}...", i + 1, max_retry_count);
    try {
      serial_.close();
      std::this_thread::sleep_for(std::chrono::seconds(1));
    } catch (...) {
    }

    try {
      if (!open_serial()) continue;
      feedback_parser_.clear();
      queue_.clear();
      {
        std::lock_guard<std::mutex> lock(mutex_);
        feedback_buffer_.clear();
      }
      feedback_changed_.notify_all();
      tools::logger()->info("[Gimbal] Reconnected serial successfully.");
      break;
    } catch (const std::exception & e) {
      tools::logger()->warn("[Gimbal] Reconnect failed: {}", e.what());
      std::this_thread::sleep_for(std::chrono::seconds(1));
    }
  }
}

}  // namespace io
