#include "cuops/mma_layout.hpp"

#include <array>
#include <iostream>
#include <utility>

namespace layout = cuops::tf::mma_layout;
using cuops::tf::Quant;

namespace {
void check(bool valid, const char* reason) {
    if (!valid) throw std::runtime_error(reason);
}

// Independently invert the PTX layout: given a matrix position, identify the
// lane and element index that owns it. Cover every lane and every coordinate.
template<int Rows, int Cols, class Forward, class Inverse>
void check_layout(Forward forward, Inverse inverse) {
    std::array<int, Rows * Cols> count{};
    for (int lane = 0; lane < 32; ++lane) {
        for (int i = 0; i < Rows * Cols / 32; ++i) {
            const auto p = forward(lane, i);
            check(p.row >= 0 && p.row < Rows && p.col >= 0 && p.col < Cols, "out of range");
            check(inverse(p.row, p.col) == std::make_pair(lane, i), "incorrect fragment order");
            ++count[p.row * Cols + p.col];
        }
    }
    for (int owners : count) check(owners == 1, "missing or duplicated matrix element");
}

template<class Fn>
void expect_invalid(Fn fn) {
    try {
        fn();
    } catch (const std::invalid_argument&) {
        return;
    }
    throw std::runtime_error("invalid MMA arguments accepted");
}
}  // namespace

int main() try {
    check_layout<16, 32>(layout::a, [](int r, int c) {
        return std::make_pair((r % 8) * 4 + c % 16 / 4, (c / 16) * 8 + (r / 8) * 4 + c % 4);
    });
    check_layout<32, 8>(layout::b, [](int r, int c) {
        return std::make_pair(c * 4 + r % 16 / 4, (r / 16) * 4 + r % 4);
    });
    check_layout<16, 8>(layout::c, [](int r, int c) {
        return std::make_pair((r % 8) * 4 + c / 2, (r / 8) * 2 + c % 2);
    });

    alignas(4) const std::uint8_t bytes[] = {1, 2, 3, 4, 5, 0x81, 0x7f, 0x80, 0xff, 9};
    check(layout::can_load_words(bytes, bytes + 4, 16, 8, 32), "one aligned tile");
    check(layout::can_load_words(bytes, bytes, 128, 1024, 1024), "aligned matrix");
    check(!layout::can_load_words(bytes, bytes, 17, 8, 32), "partial M");
    check(!layout::can_load_words(bytes, bytes, 16, 9, 32), "partial N");
    check(!layout::can_load_words(bytes, bytes, 16, 8, 36), "partial K panel");
    for (int offset = 1; offset < 4; ++offset) {
        check(!layout::can_load_words(bytes + offset, bytes, 16, 8, 32), "unaligned X");
        check(!layout::can_load_words(bytes, bytes + offset, 16, 8, 32), "unaligned W");
    }
    for (int lane = 0; lane < 32; ++lane) {
        for (int i = 0; i < 4; ++i)
            check(layout::a(lane, 4*i).col % 4 == 0, "unaligned A fragment");
        for (int i = 0; i < 2; ++i)
            check(layout::b(lane, 4*i).row % 4 == 0, "unaligned B fragment");
    }
    check(layout::pack4(bytes, 2, 5, 1, 0) == 0xff807f81u, "packed signed byte order");
    check(layout::pack4(bytes, 2, 5, 0, 4) == 5u, "cross-row read");
    check(layout::pack4(bytes, 2, 5, 1, 4) == 9u, "last partial word");
    check(layout::pack4(bytes, 2, 5, 1, 8) == 0u, "K padding");
    check(layout::pack4(bytes, 2, 5, 2, 0) == 0u, "row padding");

    float scale = 1, out = 0;
    auto validate = [&](int k, Quant fmt) {
        layout::validate(bytes, &scale, bytes, &scale, &out, 1, 1, k, fmt);
    };
    validate(131071, Quant::Int8);
    validate(131072, Quant::FP8);
    expect_invalid([&] { validate(131072, Quant::Int8); });
    expect_invalid([&] { validate(0, Quant::FP8); });
    expect_invalid([&] { validate(32, Quant::Int4); });
    expect_invalid([&] { validate(32, Quant::FP4); });
    std::cout << "PASS m16n8k32 A/B/C, packed tails and accumulation bounds\n";
    return 0;
} catch (const std::exception& e) {
    std::cerr << e.what() << '\n';
    return 1;
}
