#include <cstdlib>
#include <iostream>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <limits>

#include "io/gimbal/gimbal_protocol.hpp"

namespace
{
std::uint16_t get_u16_le(const std::array<std::uint8_t, 38> & bytes, std::size_t offset)
{
    return static_cast<std::uint16_t>(bytes[offset]) |
           static_cast<std::uint16_t>(bytes[offset + 1] << 8U);
}

std::int32_t get_i32_le(const std::array<std::uint8_t, 38> & bytes, std::size_t offset)
{
    std::uint32_t bits = 0;
    for (std::size_t i = 0; i < 4; ++i) {
        bits |= static_cast<std::uint32_t>(bytes[offset + i]) << (8U * i);
    }
    return static_cast<std::int32_t>(bits);
}

float get_f32_le(const std::array<std::uint8_t, 38> & bytes, std::size_t offset)
{
    std::uint32_t bits = 0;
    for (std::size_t i = 0; i < 4; ++i) {
        bits |= static_cast<std::uint32_t>(bytes[offset + i]) << (8U * i);
    }
    float value = 0.0F;
    std::memcpy(&value, &bits, sizeof(value));
    return value;
}

void require(bool condition)
{
    if (!condition) {
        std::cerr << "gimbal protocol test failed\n";
        std::exit(EXIT_FAILURE);
    }
}

void expect_near(float actual, float expected)
{
    require(std::abs(actual - expected) < 1e-4F);
}
}  // namespace

int main()
{
    constexpr float kRadToDeg = 57.295779513082320876F;
    const auto encoded = io::encode_vision_to_gimbal(
        io::VisionToGimbal{true, true, 0.25F, 0.1F, -0.2F, 0.3F, 0.4F, 0.5F});
    require(encoded.has_value());
    require(encoded->bytes.size() == 38);
    require(get_u16_le(encoded->bytes, 0) == 36);
    require(get_u16_le(encoded->bytes, 2) == 1);
    require(get_u16_le(encoded->bytes, 12) == 2);
    require(get_u16_le(encoded->bytes, 18) == 3);
    require(get_u16_le(encoded->bytes, 28) == 4);
    require(get_i32_le(encoded->bytes, 14) == 1);
    expect_near(get_f32_le(encoded->bytes, 4), 0.25F * kRadToDeg);
    expect_near(get_f32_le(encoded->bytes, 8), -0.3F * kRadToDeg);
    expect_near(get_f32_le(encoded->bytes, 20), 0.1F * kRadToDeg);
    expect_near(get_f32_le(encoded->bytes, 24), -0.4F * kRadToDeg);
    expect_near(get_f32_le(encoded->bytes, 30), -0.2F * kRadToDeg);
    expect_near(get_f32_le(encoded->bytes, 34), -0.5F * kRadToDeg);

    const auto lost = io::encode_vision_to_gimbal(
        io::VisionToGimbal{false, true, 1.0F, 2.0F, 3.0F, 4.0F, 5.0F, 6.0F});
    require(lost.has_value());
    require(get_u16_le(lost->bytes, 0) == 36);
    require(get_u16_le(lost->bytes, 2) == 1);
    require(get_u16_le(lost->bytes, 12) == 2);
    require(get_u16_le(lost->bytes, 18) == 3);
    require(get_u16_le(lost->bytes, 28) == 4);
    require(get_f32_le(lost->bytes, 4) == 0.0F);
    require(get_f32_le(lost->bytes, 8) == 0.0F);
    require(get_i32_le(lost->bytes, 14) == 0);
    require(get_f32_le(lost->bytes, 20) == 0.0F);
    require(get_f32_le(lost->bytes, 24) == 0.0F);
    require(get_f32_le(lost->bytes, 30) == 0.0F);
    require(get_f32_le(lost->bytes, 34) == 0.0F);

    const auto invalid = io::encode_vision_to_gimbal(io::VisionToGimbal{
        true, false, std::numeric_limits<float>::quiet_NaN(), 0.0F, 0.0F, 0.0F, 0.0F, 0.0F});
    require(!invalid.has_value());
    return 0;
}
