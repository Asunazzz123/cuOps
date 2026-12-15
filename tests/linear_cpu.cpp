#include "cuops/linear_ref.hpp"

#include <algorithm>
#include <array>
#include <cmath>
#include <iostream>
#include <stdexcept>

namespace ref = cuops::tf::ref;

namespace {
void check(bool ok, const char* reason) {
    if (!ok) throw std::runtime_error(reason);
}

template<class F>
void expect_invalid(F f) {
    try {
        f();
    } catch (const std::invalid_argument&) {
        return;
    }
    throw std::runtime_error("invalid input accepted");
}
}  // namespace

int main() try {
    const float x[] = {1, -2, 3, 4, 0, -1};
    const float w[] = {1, 2, 0, -1, 0, 3, 0, 0, 1, 2, 0, -1};
    const std::array<float, 8> expected = {-3, 8, 3, -1, 4, -7, -1, 9};
    std::array<float, 8> y{};
    ref::linear(x, w, y.data(), 2, 4, 3);
    check(y == expected, "wrong row-major projection");

    // Q, K, V widths 2, 1, 1 written into matching strided views.
    std::fill(y.begin(), y.end(), -99);
    ref::linear(x, w, y.data(), 2, 2, 3, 4);
    check(y[2] == -99 && y[3] == -99 && y[6] == -99 && y[7] == -99, "overwrote K/V");
    ref::linear(x, w + 6, y.data() + 2, 2, 1, 3, 4);
    ref::linear(x, w + 9, y.data() + 3, 2, 1, 3, 4);
    check(y == expected, "packed QKV mismatch");

    float values[] = {-2, 1, 0, 0};
    const float bias[] = {1, -1};
    ref::bias_gelu_inplace(values, bias, 2, 2);
    check(std::abs(values[0] + 0.158808f) < 1e-6f && values[1] == 0 &&
          std::abs(values[2] - 0.841192f) < 1e-6f && values[3] == values[0],
          "wrong bias broadcast or GELU");
    expect_invalid([&] { ref::linear(x, w, y.data(), 2, 4, 0); });
    expect_invalid([&] { ref::linear(x, w, y.data(), 2, 4, 3, 3); });
    expect_invalid([&] { ref::linear(nullptr, w, y.data(), 2, 4, 3); });
    expect_invalid([&] { ref::linear(y.data(), w, y.data(), 2, 4, 3); });
    expect_invalid([&] { ref::bias_gelu_inplace(values, nullptr, 2, 2); });
    std::cout << "PASS linear, packed QKV, bias + GELU\n";
    return 0;
} catch (const std::exception& e) {
    std::cerr << e.what() << '\n';
    return 1;
}
