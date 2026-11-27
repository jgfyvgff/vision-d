#ifndef IO__GIMBAL__FEEDBACK_STREAM_PARSER_HPP
#define IO__GIMBAL__FEEDBACK_STREAM_PARSER_HPP

#include <cstddef>
#include <cstdint>
#include <cstring>
#include <stdexcept>
#include <vector>

namespace io
{
// 解析现有小端长度前缀协议。协议没有校验和，长度错误时逐字节寻找下一帧。
class FeedbackStreamParser
{
public:
    FeedbackStreamParser(std::int16_t min_payload_size, std::int16_t max_payload_size)
      : min_payload_size_(min_payload_size), max_payload_size_(max_payload_size)
    {
        if (min_payload_size_ <= 0 || max_payload_size_ < min_payload_size_) {
            throw std::invalid_argument("Invalid feedback frame length policy");
        }
    }

    void append(const std::uint8_t * bytes, std::size_t count)
    {
        pending_.insert(pending_.end(), bytes, bytes + count);
        if (pending_.size() > static_cast<std::size_t>(max_payload_size_ + 2) * 4) {
            pending_.clear();
            throw std::runtime_error("Feedback stream buffer overflow");
        }
    }

    std::vector<std::vector<std::uint8_t>> take_packets()
    {
        std::vector<std::vector<std::uint8_t>> packets;
        while (pending_.size() >= sizeof(std::int16_t)) {
            std::int16_t payload_size = 0;
            std::memcpy(&payload_size, pending_.data(), sizeof(payload_size));
            if (payload_size < min_payload_size_ || payload_size > max_payload_size_) {
                pending_.erase(pending_.begin());
                continue;
            }
            const auto frame_size = sizeof(payload_size) +
                static_cast<std::size_t>(payload_size);
            if (pending_.size() < frame_size) break;
            packets.emplace_back(
                pending_.begin() + sizeof(payload_size), pending_.begin() + frame_size);
            pending_.erase(pending_.begin(), pending_.begin() + frame_size);
        }
        return packets;
    }

    void clear() { pending_.clear(); }

private:
    std::int16_t min_payload_size_;
    std::int16_t max_payload_size_;
    std::vector<std::uint8_t> pending_;
};
}  // namespace io

#endif  // IO__GIMBAL__FEEDBACK_STREAM_PARSER_HPP
