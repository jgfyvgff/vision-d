#include <Eigen/Geometry>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <stdexcept>
#include <vector>

#include "io/gimbal/feedback_buffer.hpp"
#include "io/gimbal/feedback_stream_parser.hpp"

namespace
{
void require(bool condition, const char * message)
{
    if (!condition) throw std::runtime_error(message);
}

void test_stream_batch_and_partial_read()
{
    io::FeedbackStreamParser parser(2, 8);
    const std::vector<std::uint8_t> bytes{3, 0, 1, 2, 3, 2, 0, 4, 5};
    parser.append(bytes.data(), 4);
    require(parser.take_packets().empty(), "partial packet must wait for more bytes");
    parser.append(bytes.data() + 4, bytes.size() - 4);
    const auto packets = parser.take_packets();
    require(packets.size() == 2, "one read may complete multiple packets");
    require(packets[0] == std::vector<std::uint8_t>({1, 2, 3}), "first packet order");
    require(packets[1] == std::vector<std::uint8_t>({4, 5}), "second packet order");

    const std::vector<std::uint8_t> bad_prefix{255, 255, 2, 0, 6, 7};
    parser.append(bad_prefix.data(), bad_prefix.size());
    const auto recovered = parser.take_packets();
    require(recovered.size() == 1 &&
        recovered[0] == std::vector<std::uint8_t>({6, 7}), "invalid length recovery");
}

void test_feedback_bracket()
{
    using namespace std::chrono_literals;
    const auto origin = io::FeedbackClock::time_point{};
    io::FeedbackBuffer buffer;
    const Eigen::Quaterniond first = Eigen::Quaterniond::Identity();
    const Eigen::Quaterniond second(
        Eigen::AngleAxisd(std::acos(-1.0) / 2.0, Eigen::Vector3d::UnitZ()));
    buffer.push(origin, first);
    require(!buffer.match(origin + 10ms, origin + 10ms), "one sample has no bracket");
    buffer.push(origin + 20ms, second);
    const auto match = buffer.match(origin + 10ms, origin + 25ms);
    require(match.has_value(), "two fresh samples must bracket image time");
    require(std::abs(match->bracket_ms - 20.0) < 1e-9, "bracket duration");
    const auto rotated = match->q * Eigen::Vector3d::UnitX();
    require(std::abs(rotated.x() - std::sqrt(0.5)) < 1e-9, "slerp yaw");
    require(!buffer.match(origin, origin + 25ms), "missing earlier sample");
    require(!buffer.match(origin + 21ms, origin + 25ms), "missing later sample");
    require(!buffer.match(origin + 10ms, origin + 150ms), "stale latest sample");

    io::FeedbackBuffer wide_gap;
    wide_gap.push(origin, first);
    wide_gap.push(origin + 120ms, second);
    require(!wide_gap.match(origin + 60ms, origin + 125ms), "gap over 100 ms");
}
}  // namespace

int main()
{
    test_stream_batch_and_partial_read();
    test_feedback_bracket();
    return 0;
}
