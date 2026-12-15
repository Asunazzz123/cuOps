#include "cuops/pointwise_ref.hpp"

#include <climits>
#include <iostream>
#include <stdexcept>
#include <string>

namespace ref = cuops::tf::ref;

static void close(float got, float expected) {
    if (!(std::abs(got - expected) <= 1e-6f)) {
        throw std::runtime_error("expected " + std::to_string(expected) +
                                 ", got " + std::to_string(got));
    }
}

static void embedding() {
    const float table[]{3, 4, 5, 6, 7, 8};
    const int ids[]{2, -1, 0, 3, 2, INT_MIN, INT_MAX};
    const float expected[]{7, 8, 0, 0, 3, 4, 0, 0, 7, 8, 0, 0, 0, 0};
    float out[14];
    ref::embedding(ids, table, out, 7, 2, 3);
    for (int i = 0; i < 14; ++i) close(out[i], expected[i]);
}

static void norms() {
    const float x[]{3, 4, 2, 2, 0, 0}, gamma[]{2, -1}, beta[]{10, 0.5f};
    float out[6];
    ref::norm(x, gamma, nullptr, out, 3, 2, 0.5f);
    close(out[0], 6 / std::sqrt(13.0f));
    close(out[1], -4 / std::sqrt(13.0f));
    close(out[2], 4 / std::sqrt(4.5f));
    close(out[3], -2 / std::sqrt(4.5f));
    close(out[4], 0);
    close(out[5], 0);

    // The first row has mean 3.5 and population variance 0.25.
    ref::norm(x, gamma, beta, out, 3, 2, 0.75f);
    close(out[0], 9);
    close(out[1], 0);
    for (int i = 2; i < 6; ++i) close(out[i], beta[i % 2]);
}

static void swiglu() {
    const float g = std::log(3.0f);
    const float gate[]{g, 0, -g, 80, -80}, up[]{2, 13, -4, -1, 11};
    float out[5];
    ref::swiglu(gate, up, out, 5);
    close(out[0], 1.5f * g);  // sigmoid(log(3)) = 3/4
    close(out[1], 0);
    close(out[2], g);
    close(out[3], -80);
    close(out[4], 0);
}

int main() {
    embedding();
    norms();
    swiglu();
    std::cout << "PASS pointwise CPU: embedding bounds, RMSNorm, LayerNorm, SwiGLU\n";
}
