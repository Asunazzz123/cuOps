#include "cuops/fp4_layout.hpp"

#include <array>
#include <cstdio>
#include <limits>

namespace {
namespace fp4 = cuops::tf::fp4;

void require(bool ok, const char* message) {
    if (!ok) throw std::runtime_error(message);
}

template <class F>
void expect_error(F action) {
    try { action(); }
    catch (const std::invalid_argument&) { return; }
    throw std::runtime_error("accepted invalid FP4 input");
}

void check_codes() {
    // Two rows, all signed E2M1 codes in every scale block. Scale values
    // are exact powers of two with distinct UE4M3 exponent bytes.
    const float mag[] = {0, .5f, 1, 1.5f, 2, 3, 4, 6};
    const float scales[] = {1, 2, .5f, .25f, .25f, .5f, 2, 1};
    std::vector<float> a(128);
    for (int i = 0; i < 128; ++i)
        a[i] = (i % 16 < 8 ? 1 : -1) * mag[i % 8] * scales[i / 16];
    auto packed = fp4::pack(a, 2, 64);
    require(packed.scales[0] == 0x28304038u && packed.scales[1] == 0x38403028u,
            "scale byte order or calibration");
    for (int block = 0; block < 8; ++block)
        require(packed.data[2 * block] == 0x76543210u &&
                packed.data[2 * block + 1] == 0xfedcba98u, "FP4 code order");
    require(fp4::unpack(packed) == a, "round-trip mismatch");
    packed.scales[0] |= 128u;
    expect_error([&] { fp4::unpack(packed); });

    std::vector<float> edges(64);
    edges[16] = 1.e-9f;
    edges[32] = 1.e4f;
    edges[48] = -6.f;
    const auto p = fp4::pack(edges, 1, 64);
    require(p.scales[0] == 0x387e0138u, "zero, underflow and saturation");
    const auto v = fp4::unpack(p);
    require(v[0] == 0 && v[16] == 0 && v[32] == 2688 && v[48] == -6, "edge decode");
    edges[0] = std::numeric_limits<float>::infinity();
    expect_error([&] { fp4::pack(edges, 1, 64); });
    expect_error([&] { fp4::pack(edges, 1, 63); });
}

// A tile spans 128 X words, 64 W words, 16 + 8 scale words and 128 outputs.
// Verify exact coverage and the inverse mapping back to the lane ID.
void check_layout() {
    std::array<int, 128> x{}, y{};
    std::array<int, 64> w{};
    std::array<int, 16> sx{};
    std::array<int, 8> sw{};
    for (int id = 0; id < 32; ++id) {
        const fp4::Lane lane{id};
        for (int r = 0; r < 4; ++r) {
            const int i = lane.x_row(r), j = lane.x_word(r);
            require(id == (i % 8) * 4 + j % 4 && r == i / 8 + 2 * (j / 4), "X fragment");
            ++x.at(i * 8 + j);
            const int u = lane.y_row(r), v = lane.y_col(r);
            require(id == (u % 8) * 4 + v / 2 && r == 2 * (u / 8) + v % 2, "Y fragment");
            ++y.at(u * 8 + v);
        }
        for (int r = 0; r < 2; ++r) {
            const int i = lane.w_row(), j = lane.w_word(r);
            require(id == i * 4 + j % 4 && r == j / 4, "W fragment");
            ++w.at(i * 8 + j);
        }
        if (id % 4 < 2) {
            const int row = lane.x_scale_row();
            require(id == 4 * (row % 8) + row / 8, "X scale donor");
            ++sx.at(row);
        }
        if (id % 4 == 0) {
            require(id == 4 * lane.w_scale_row(), "W scale donor");
            ++sw.at(lane.w_scale_row());
        }
    }
    const auto once = [](const auto& hits) {
        for (int count : hits) require(count == 1, "missing or duplicate fragment contribution");
    };
    once(x); once(w); once(y); once(sx); once(sw);
}
}  // namespace

int main() {
    check_codes();
    check_layout();
    fp4::validate(16, 8, 64);
    expect_error([] { fp4::validate(15, 8, 64); });
    expect_error([] { fp4::validate(16, 9, 64); });
    expect_error([] { fp4::validate(16, 8, 65); });
    std::puts("PASS FP4 block calibration, packed codes and lane coverage (CPU only)");
}
