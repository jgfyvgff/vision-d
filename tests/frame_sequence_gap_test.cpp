#include <cstdint>
#include <optional>
#include <stdexcept>
#include <string>

#include "tools/frame_sequence_gap.hpp"

void expect_equal(std::uint64_t actual, std::uint64_t expected)
{
    if (actual != expected) {
        throw std::runtime_error(
            "known_dropped_prefix: expected " + std::to_string(expected) +
            ", got " + std::to_string(actual));
    }
}

int main()
{
    using tools::known_dropped_prefix;
    using OptionalSequence = std::optional<std::uint64_t>;

    // 尚未采集的序号只能等待；在推理中的序号也必须保留原有有界等待。
    expect_equal(known_dropped_prefix(1, 0, {}, {}, {}), 0);
    expect_equal(known_dropped_prefix(1, 3, {}, OptionalSequence{1}, OptionalSequence{3}), 0);

    // 输入队列或结果队列淘汰后，已知缺口应立即跨过，不占用重排等待时间。
    expect_equal(known_dropped_prefix(2, 3, {}, {}, OptionalSequence{3}), 1);
    expect_equal(known_dropped_prefix(2, 5, OptionalSequence{5}, {}, {}), 3);
    expect_equal(known_dropped_prefix(2, 6, {}, OptionalSequence{4}, OptionalSequence{6}), 2);

    // 已过期的运行序号不影响当前预期序号，连续缺口可以一次跨越。
    expect_equal(known_dropped_prefix(5, 8, {}, OptionalSequence{3}, OptionalSequence{8}), 3);
    expect_equal(known_dropped_prefix(5, 8, {}, {}, {}), 4);
}
