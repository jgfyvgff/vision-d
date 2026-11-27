#ifndef IO__GIMBAL__FEEDBACK_TIME_HPP
#define IO__GIMBAL__FEEDBACK_TIME_HPP

#include <chrono>

namespace io
{
// SDK 返回时刻近似曝光结束时刻；结合曝光中点估计和串口反馈对齐偏移，
// 将原始串口接收时间换算为查询姿态缓存的时刻。负偏移会让查询时刻提前。
inline std::chrono::steady_clock::time_point gimbal_feedback_query_time(
  std::chrono::steady_clock::time_point camera_buffer_return_at,
  double exposure_ms, std::chrono::microseconds serial_send_to_image_offset)
{
  using Clock = std::chrono::steady_clock;
  const auto half_exposure = std::chrono::duration_cast<Clock::duration>(
    std::chrono::duration<double, std::milli>(exposure_ms / 2.0));
  const auto feedback_offset =
    std::chrono::duration_cast<Clock::duration>(serial_send_to_image_offset);
  return camera_buffer_return_at - half_exposure + feedback_offset;
}
}  // namespace io

#endif  // IO__GIMBAL__FEEDBACK_TIME_HPP
