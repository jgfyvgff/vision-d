#ifndef IO__GIMBAL_PROTOCOL_HPP
#define IO__GIMBAL_PROTOCOL_HPP

#include <array>
#include <cstddef>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <limits>
#include <optional>

namespace io
{
// 视觉内部使用弧度；此结构不是串口布局，避免把编译器结构体填充带入协议。
struct VisionToGimbal
{
    bool control = false;
    bool fire = false;
    float yaw_rad = 0.0F;
    float yaw_vel_rad_s = 0.0F;
    float yaw_acc_rad_s2 = 0.0F;
    float pitch_rad = 0.0F;
    float pitch_vel_rad_s = 0.0F;
    float pitch_acc_rad_s2 = 0.0F;
};

struct EncodedVisionToGimbal
{
    std::array<std::uint8_t, 38> bytes{};
    std::size_t length = 38;
    float yaw_deg = 0.0F;
    float pitch_deg = 0.0F;
    float yaw_vel_deg_s = 0.0F;
    float pitch_vel_deg_s = 0.0F;
    float yaw_acc_deg_s2 = 0.0F;
    float pitch_acc_deg_s2 = 0.0F;
    std::int32_t fire_flag = 0;
};

static_assert(sizeof(float) == 4, "The gimbal protocol requires 32-bit float");
static_assert(std::numeric_limits<float>::is_iec559, "The gimbal protocol requires IEEE-754 float");

inline void put_u16_le(std::array<std::uint8_t, 38> & bytes, std::size_t offset, std::uint16_t value)
{
    bytes[offset] = static_cast<std::uint8_t>(value & 0xffU);
    bytes[offset + 1] = static_cast<std::uint8_t>((value >> 8U) & 0xffU);
}

inline void put_i32_le(std::array<std::uint8_t, 38> & bytes, std::size_t offset, std::int32_t value)
{
    const auto bits = static_cast<std::uint32_t>(value);
    for (std::size_t i = 0; i < 4; ++i) {
        bytes[offset + i] = static_cast<std::uint8_t>((bits >> (8U * i)) & 0xffU);
    }
}

inline void put_f32_le(std::array<std::uint8_t, 38> & bytes, std::size_t offset, float value)
{
    std::uint32_t bits = 0;
    std::memcpy(&bits, &value, sizeof(bits));
    for (std::size_t i = 0; i < 4; ++i) {
        bytes[offset + i] = static_cast<std::uint8_t>((bits >> (8U * i)) & 0xffU);
    }
}

// 单一编码入口确保单位、pitch 符号、小端字节序与单帧写入一致。
// pitch_positive_up=false（默认，哨兵）：串口右手系（负=抬头，正=低头）；
// pitch_positive_up=true（步兵等）：串口正=抬头、负=低头，编码时对 pitch 及其一/二阶导取反。
// include_feedforward=true（默认）：38 字节包（body_len=36，ID 1/2/3/4）；
// include_feedforward=false（SRM 18 字节协议）：仅发 ID 1（yaw/pitch）+ ID 2（fire_flag），body_len=16。
inline std::optional<EncodedVisionToGimbal> encode_vision_to_gimbal(
    const VisionToGimbal & command, bool pitch_positive_up = false,
    bool include_feedforward = true)
{
    constexpr float kRadToDeg = 57.295779513082320876F;
    const float pitch_sign = pitch_positive_up ? -1.0F : 1.0F;
    EncodedVisionToGimbal encoded;

    if (command.control) {
        if (!std::isfinite(command.yaw_rad) || !std::isfinite(command.pitch_rad)) {
            return std::nullopt;
        }
        if (include_feedforward &&
            (!std::isfinite(command.yaw_vel_rad_s) || !std::isfinite(command.yaw_acc_rad_s2) ||
             !std::isfinite(command.pitch_vel_rad_s) || !std::isfinite(command.pitch_acc_rad_s2))) {
            return std::nullopt;
        }
        encoded.yaw_deg = command.yaw_rad * kRadToDeg;
        encoded.pitch_deg = pitch_sign * command.pitch_rad * kRadToDeg;
        if (!std::isfinite(encoded.yaw_deg) || !std::isfinite(encoded.pitch_deg)) {
            return std::nullopt;
        }
        if (include_feedforward) {
            encoded.yaw_vel_deg_s = command.yaw_vel_rad_s * kRadToDeg;
            encoded.pitch_vel_deg_s = pitch_sign * command.pitch_vel_rad_s * kRadToDeg;
            encoded.yaw_acc_deg_s2 = command.yaw_acc_rad_s2 * kRadToDeg;
            encoded.pitch_acc_deg_s2 = pitch_sign * command.pitch_acc_rad_s2 * kRadToDeg;
            if (!std::isfinite(encoded.yaw_vel_deg_s) || !std::isfinite(encoded.pitch_vel_deg_s) ||
                !std::isfinite(encoded.yaw_acc_deg_s2) || !std::isfinite(encoded.pitch_acc_deg_s2)) {
                return std::nullopt;
            }
        }
        encoded.fire_flag = command.fire ? 1 : 0;
    }

    auto & bytes = encoded.bytes;
    put_u16_le(bytes, 0, include_feedforward ? 36 : 16);
    put_u16_le(bytes, 2, 1);
    put_f32_le(bytes, 4, encoded.yaw_deg);
    put_f32_le(bytes, 8, encoded.pitch_deg);
    put_u16_le(bytes, 12, 2);
    put_i32_le(bytes, 14, encoded.fire_flag);
    if (include_feedforward) {
        put_u16_le(bytes, 18, 3);
        put_f32_le(bytes, 20, encoded.yaw_vel_deg_s);
        put_f32_le(bytes, 24, encoded.pitch_vel_deg_s);
        put_u16_le(bytes, 28, 4);
        put_f32_le(bytes, 30, encoded.yaw_acc_deg_s2);
        put_f32_le(bytes, 34, encoded.pitch_acc_deg_s2);
        encoded.length = 38;
    } else {
        encoded.length = 18;
    }
    return encoded;
}
}  // namespace io

#endif  // IO__GIMBAL_PROTOCOL_HPP
