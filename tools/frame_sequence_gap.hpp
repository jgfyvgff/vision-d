#pragma once

#include <algorithm>
#include <cstdint>
#include <optional>

namespace tools
{
// 返回预期序号开始、已采集且不在任何待处理阶段的连续帧数。
// 调用者持有队列锁；pending、in_flight、completed 分别是各阶段的最小存活序号。
inline std::uint64_t known_dropped_prefix(
    std::uint64_t expected, std::uint64_t latest_captured,
    std::optional<std::uint64_t> pending,
    std::optional<std::uint64_t> in_flight,
    std::optional<std::uint64_t> completed)
{
    if (expected > latest_captured) return 0;

    std::uint64_t count = latest_captured - expected + 1;
    const auto stop_at_live_frame = [&](std::optional<std::uint64_t> sequence) {
        if (sequence && *sequence >= expected && *sequence <= latest_captured) {
            count = std::min(count, *sequence - expected);
        }
    };
    stop_at_live_frame(pending);
    stop_at_live_frame(in_flight);
    stop_at_live_frame(completed);
    return count;
}
}  // namespace tools
