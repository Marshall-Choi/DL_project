#include "aconvnet_engine.hpp"

#include <algorithm>
#include <cmath>
#include <fstream>
#include <regex>
#include <stdexcept>

#include "npy_io.hpp"
#include "round.hpp"
#include "vnni_kernels.hpp"

namespace {

const char* const kConvNames[] = {"conv1", "conv2", "conv3", "conv4", "conv5"};
const char* const kActNames[] = {"in", "conv1", "conv2", "conv3", "conv4"};
// conv1..conv3 are followed by 2x2 max pool; conv4 is not; conv5 produces logits.
const bool kPoolAfter[] = {true, true, true, false, false};
const char* const kDumpKeys[] = {"after_conv1_q", "after_conv2_q", "after_conv3_q", "after_conv4_q"};

bool file_exists(const std::string& path) {
    std::ifstream f(path);
    return static_cast<bool>(f);
}

// Legacy per-tensor scales from manifest.json "act_scales": {"in": .., "conv1": ..}.
std::unordered_map<std::string, std::vector<double>> parse_act_scales(const std::string& text) {
    std::unordered_map<std::string, std::vector<double>> out;
    const auto pos = text.find("\"act_scales\"");
    if (pos == std::string::npos) return out;
    const auto lb = text.find('{', pos);
    const auto rb = text.find('}', lb);
    if (lb == std::string::npos || rb == std::string::npos) return out;
    const std::string sub = text.substr(lb, rb - lb + 1);
    std::regex re(R"re("(\w+)"\s*:\s*([0-9.eE+-]+))re");
    for (auto it = std::sregex_iterator(sub.begin(), sub.end(), re); it != std::sregex_iterator(); ++it) {
        out[(*it)[1].str()] = {std::stod((*it)[2].str())};
    }
    return out;
}

int parse_int_field(const std::string& text, const std::string& key) {
    std::regex re("\"" + key + "\"\\s*:\\s*([0-9]+)");
    std::smatch m;
    if (!std::regex_search(text, m, re)) throw std::runtime_error("manifest missing " + key);
    return std::stoi(m[1].str());
}

LayerParams load_layer(const std::string& dir, const std::string& name) {
    LayerParams p;
    std::vector<size_t> shape_w, shape_sw, shape_b;
    p.weight_q = npy::load<int8_t>(dir + "/" + name + "/weight_q.npy", shape_w);
    p.scale_w = npy::load<float>(dir + "/" + name + "/scale_w.npy", shape_sw);
    p.bias_fp = npy::load<float>(dir + "/" + name + "/bias_fp.npy", shape_b);
    if (shape_w.size() != 4) throw std::runtime_error("bad weight shape: " + name);
    p.out_c = static_cast<int>(shape_w[0]);
    p.in_c = static_cast<int>(shape_w[1]);
    p.kh = static_cast<int>(shape_w[2]);
    p.kw = static_cast<int>(shape_w[3]);
    if (static_cast<int>(p.bias_fp.size()) != p.out_c) throw std::runtime_error("bad bias: " + name);
    if (p.scale_w.size() != 1 && static_cast<int>(p.scale_w.size()) != p.out_c)
        throw std::runtime_error("bad scale_w: " + name);

    p.weight_deq.resize(p.weight_q.size());
    const size_t per_oc = static_cast<size_t>(p.in_c) * p.kh * p.kw;
    for (size_t i = 0; i < p.weight_q.size(); ++i) {
        const size_t oc = i / per_oc;
        const float sw = p.scale_w.size() > 1 ? p.scale_w[oc] : p.scale_w[0];
        p.weight_deq[i] = quant::dequantize(p.weight_q[i], sw);
    }
    // Transposed copies [k][oc] for the channel-vectorized kernels (small output planes).
    const size_t K = per_oc;
    p.weight_qT.resize(p.weight_q.size());
    p.weight_deqT.resize(p.weight_q.size());
    for (int oc = 0; oc < p.out_c; ++oc) {
        for (size_t k = 0; k < K; ++k) {
            p.weight_qT[k * p.out_c + oc] = p.weight_q[oc * K + k];
            p.weight_deqT[k * p.out_c + oc] = p.weight_deq[oc * K + k];
        }
    }
#ifdef ACONV_VNNI
    vnni::pack_weights(p.weight_q.data(), p.out_c, p.in_c, p.kh * p.kw, p.wq_oc, p.wq_k, p.kq, p.ocp);
    vnni::pack_weights_pairs(p.weight_q.data(), p.out_c, p.in_c, p.kh * p.kw, p.wp_oc, p.kp);
#endif
    return p;
}

inline float weight_scale(const LayerParams& lp, int oc) {
    return lp.scale_w.size() > 1 ? lp.scale_w[oc] : lp.scale_w[0];
}

void max_pool2x2(const float* in, int c, int h, int w, float* out) {
    const int ho = h / 2;
    const int wo = w / 2;
    for (int ic = 0; ic < c; ++ic) {
        for (int i = 0; i < ho; ++i) {
            for (int j = 0; j < wo; ++j) {
                const float* p = in + static_cast<size_t>(ic) * h * w + (i * 2) * w + j * 2;
                out[static_cast<size_t>(ic) * ho * wo + i * wo + j] =
                    std::max(std::max(p[0], p[1]), std::max(p[w], p[w + 1]));
            }
        }
    }
}

void relu_inplace(float* x, size_t n) {
    for (size_t i = 0; i < n; ++i) x[i] = std::max(0.f, x[i]);
}

// Convolutions use im2col (cols[k * P + p], k = (ic*kh + dy)*kw + dx, p = i*yw + j) and
// then update OB output channels at once over the contiguous p axis, which the compiler
// vectorizes. Each output element still receives its terms in ascending k order, i.e.
// the same order as the naive (ic, dy, dx) loop, so results do not change bit for bit:
// integer sums are exact, and float sums keep their per-element order.

constexpr int kOB = 4;  // output channels per block

template <typename Tin, typename Tout>
void im2col(const Tin* x, int c, int xh, int xw, int kh, int kw, Tout* cols) {
    const int yh = xh - kh + 1;
    const int yw = xw - kw + 1;
    const size_t P = static_cast<size_t>(yh) * yw;
    size_t k = 0;
    for (int ic = 0; ic < c; ++ic) {
        const Tin* xc = x + static_cast<size_t>(ic) * xh * xw;
        for (int dy = 0; dy < kh; ++dy) {
            for (int dx = 0; dx < kw; ++dx, ++k) {
                Tout* dst = cols + k * P;
                for (int i = 0; i < yh; ++i) {
                    const Tin* src = xc + static_cast<size_t>(i + dy) * xw + dx;
                    Tout* d = dst + static_cast<size_t>(i) * yw;
                    for (int j = 0; j < yw; ++j) d[j] = static_cast<Tout>(src[j]);
                }
            }
        }
    }
}

// Output positions are processed in tiles of kTile so the accumulators of one block
// (kOB channels x kTile positions) stay in L1 while all k are swept.
#ifndef ACONV_TILE
#define ACONV_TILE 128
#endif
constexpr size_t kTile = ACONV_TILE;

// ---- FP32 (weight_only path): y = bias + sum_k x[k] * w_deq[k], k ascending, float32.
template <int OB>
void fp_block(const float* cols, size_t P, int K, const LayerParams& lp, int oc, float* y) {
    const float* w[OB];
    for (int o = 0; o < OB; ++o) w[o] = lp.weight_deq.data() + static_cast<size_t>(oc + o) * K;
    for (size_t p0 = 0; p0 < P; p0 += kTile) {
        const size_t T = std::min(kTile, P - p0);
        float acc[OB][kTile];
        for (int o = 0; o < OB; ++o) std::fill(acc[o], acc[o] + T, lp.bias_fp[oc + o]);
        for (int k = 0; k < K; ++k) {
            const float* cp = cols + static_cast<size_t>(k) * P + p0;
            float wv[OB];
            for (int o = 0; o < OB; ++o) wv[o] = w[o][k];
            for (size_t p = 0; p < T; ++p) {
                const float v = cp[p];
                for (int o = 0; o < OB; ++o) acc[o][p] += v * wv[o];
            }
        }
        for (int o = 0; o < OB; ++o) std::copy(acc[o], acc[o] + T, y + static_cast<size_t>(oc + o) * P + p0);
    }
}

// ---- Channel-vectorized kernels for small output planes (conv3..conv5, P <= kSmallP).
// For each output position the inner loop runs over output channels with transposed
// weights. The per-element term order is still k ascending (and ic ascending), so the
// result equals the kernels above bit for bit. INT8 terms whose input is 0 (common
// after ReLU) are skipped: adding an exact integer 0 changes nothing.
#ifndef ACONV_SMALL_P
#define ACONV_SMALL_P 256
#endif
constexpr size_t kSmallP = ACONV_SMALL_P;
constexpr int kMaxOut = 256;

void fp_small(const float* cols, size_t P, int K, const LayerParams& lp, float* y) {
    const int OC = lp.out_c;
    float acc[kMaxOut];
    for (size_t p = 0; p < P; ++p) {
        std::copy(lp.bias_fp.begin(), lp.bias_fp.end(), acc);
        for (int k = 0; k < K; ++k) {
            const float v = cols[static_cast<size_t>(k) * P + p];
            const float* wk = lp.weight_deqT.data() + static_cast<size_t>(k) * OC;
            for (int oc = 0; oc < OC; ++oc) acc[oc] += v * wk[oc];
        }
        for (int oc = 0; oc < OC; ++oc) y[static_cast<size_t>(oc) * P + p] = acc[oc];
    }
}

inline void int8_small_accumulate(const int16_t* cols, size_t P, size_t p, const LayerParams& lp,
                                  int k0, int k1, int32_t* acc) {
    const int OC = lp.out_c;
    for (int k = k0; k < k1; ++k) {
        const int32_t v = cols[static_cast<size_t>(k) * P + p];
        if (v == 0) continue;
        const int8_t* wk = lp.weight_qT.data() + static_cast<size_t>(k) * OC;
        for (int oc = 0; oc < OC; ++oc) acc[oc] += v * static_cast<int32_t>(wk[oc]);
    }
}

// mult: per-tensor -> mult[oc]; per-channel -> mult[ic * OC + oc] (both float32(s_in * s_w)).
void int8_small(const int16_t* cols, size_t P, const LayerParams& lp, bool per_channel,
                const float* mult, float* y) {
    const int OC = lp.out_c;
    const int kk = lp.kh * lp.kw;
    int32_t acc[kMaxOut];
    float total[kMaxOut];
    for (size_t p = 0; p < P; ++p) {
        if (!per_channel) {
            std::fill(acc, acc + OC, 0);
            int8_small_accumulate(cols, P, p, lp, 0, lp.in_c * kk, acc);
            for (int oc = 0; oc < OC; ++oc)
                y[static_cast<size_t>(oc) * P + p] = static_cast<float>(acc[oc]) * mult[oc] + lp.bias_fp[oc];
            continue;
        }
        std::fill(total, total + OC, 0.f);
        for (int ic = 0; ic < lp.in_c; ++ic) {
            std::fill(acc, acc + OC, 0);
            int8_small_accumulate(cols, P, p, lp, ic * kk, (ic + 1) * kk, acc);
            const float* m = mult + static_cast<size_t>(ic) * OC;
            for (int oc = 0; oc < OC; ++oc) total[oc] = total[oc] + static_cast<float>(acc[oc]) * m[oc];
        }
        for (int oc = 0; oc < OC; ++oc) y[static_cast<size_t>(oc) * P + p] = total[oc] + lp.bias_fp[oc];
    }
}

void conv2d_fp_valid(const float* x, int xh, int xw, const LayerParams& lp, float* cols, float* y) {
    im2col(x, lp.in_c, xh, xw, lp.kh, lp.kw, cols);
    const size_t P = static_cast<size_t>(xh - lp.kh + 1) * (xw - lp.kw + 1);
    const int K = lp.in_c * lp.kh * lp.kw;
    if (P <= kSmallP) {
        fp_small(cols, P, K, lp, y);
        return;
    }
    int oc = 0;
    for (; oc + kOB <= lp.out_c; oc += kOB) fp_block<kOB>(cols, P, K, lp, oc, y);
    for (; oc < lp.out_c; ++oc) fp_block<1>(cols, P, K, lp, oc, y);
}

// ---- INT8: acc[o][p] += x_q[k][p0 + p] * w_q[o][k] over k in [k0, k1)   (int32, exact)
template <int OB>
inline void int8_accumulate(const int16_t* cols, size_t P, size_t p0, size_t T, const int8_t* const* w,
                            int k0, int k1, int32_t (*acc)[kTile]) {
    for (int k = k0; k < k1; ++k) {
        const int16_t* cp = cols + static_cast<size_t>(k) * P + p0;
        int32_t wv[OB];
        for (int o = 0; o < OB; ++o) wv[o] = w[o][k];
        for (size_t p = 0; p < T; ++p) {
            const int32_t v = cp[p];
            for (int o = 0; o < OB; ++o) acc[o][p] += v * wv[o];
        }
    }
}

// Per-tensor input scale (legacy; matches quantize/int_ref.py::conv2d_int32):
//   y = float32(acc_int32) * float32(s_in * s_w[oc]) + bias[oc]
template <int OB>
void int8_block_per_tensor(const int16_t* cols, size_t P, int K, const LayerParams& lp, int oc,
                           double s_in, float* y) {
    const int8_t* w[OB];
    float mult[OB];
    for (int o = 0; o < OB; ++o) {
        w[o] = lp.weight_q.data() + static_cast<size_t>(oc + o) * K;
        mult[o] = static_cast<float>(s_in * static_cast<double>(weight_scale(lp, oc + o)));
    }
    for (size_t p0 = 0; p0 < P; p0 += kTile) {
        const size_t T = std::min(kTile, P - p0);
        int32_t acc[OB][kTile];
        for (int o = 0; o < OB; ++o) std::fill(acc[o], acc[o] + T, 0);
        int8_accumulate<OB>(cols, P, p0, T, w, 0, K, acc);
        for (int o = 0; o < OB; ++o) {
            const float b = lp.bias_fp[oc + o];
            float* yo = y + static_cast<size_t>(oc + o) * P + p0;
            for (size_t p = 0; p < T; ++p) yo[p] = static_cast<float>(acc[o][p]) * mult[o] + b;
        }
    }
}

// Per-channel input scale (docs/ROUNDING.md step 5; same order as
// scripts/int_ref_per_channel.py):
//   total = 0f; for c ascending: total += float32(acc_c) * float32(s_in[c] * s_w[oc])
//   y = total + bias[oc]
template <int OB>
void int8_block_per_channel(const int16_t* cols, size_t P, const LayerParams& lp, int oc,
                            const std::vector<double>& s_in, float* mult, float* y) {
    const int kk = lp.kh * lp.kw;
    const int K = lp.in_c * kk;
    const int8_t* w[OB];
    for (int o = 0; o < OB; ++o) {
        w[o] = lp.weight_q.data() + static_cast<size_t>(oc + o) * K;
        const double sw = static_cast<double>(weight_scale(lp, oc + o));
        for (int ic = 0; ic < lp.in_c; ++ic) mult[o * lp.in_c + ic] = static_cast<float>(s_in[ic] * sw);
    }
    for (size_t p0 = 0; p0 < P; p0 += kTile) {
        const size_t T = std::min(kTile, P - p0);
        float total[OB][kTile];
        int32_t acc[OB][kTile];
        for (int o = 0; o < OB; ++o) std::fill(total[o], total[o] + T, 0.f);
        for (int ic = 0; ic < lp.in_c; ++ic) {
            for (int o = 0; o < OB; ++o) std::fill(acc[o], acc[o] + T, 0);
            int8_accumulate<OB>(cols, P, p0, T, w, ic * kk, (ic + 1) * kk, acc);
            for (int o = 0; o < OB; ++o) {
                const float m = mult[o * lp.in_c + ic];
                for (size_t p = 0; p < T; ++p) total[o][p] = total[o][p] + static_cast<float>(acc[o][p]) * m;
            }
        }
        for (int o = 0; o < OB; ++o) {
            const float b = lp.bias_fp[oc + o];
            float* yo = y + static_cast<size_t>(oc + o) * P + p0;
            for (size_t p = 0; p < T; ++p) yo[p] = total[o][p] + b;
        }
    }
}

#ifdef ACONV_VNNI
constexpr int kVnniMinP = 64;  // P >= this: vectorize over positions (kernel A), else over channels (B)

// signed_in: input may be negative (conv1) -> int16 pairs + vpdpwssd, positions-vectorized.
void conv2d_int8_vnni(const int8_t* x, int xh, int xw, const std::vector<double>& s_in, bool per_channel,
                      bool signed_in, const LayerParams& lp, uint32_t* cols, float* mult, float* y) {
    const int P = (xh - lp.kh + 1) * (xw - lp.kw + 1);
    const int Pp = vnni::round_up(P, 16);
    const int qpc = signed_in ? vnni::round_up(lp.kh * lp.kw, 2) / 2 : vnni::round_up(lp.kh * lp.kw, 4) / 4;
    const int OC = lp.out_c;
    const bool layout_a = signed_in || P >= kVnniMinP;
    if (signed_in) vnni::pack_cols_pairs(x, lp.in_c, xh, xw, lp.kh, lp.kw, cols);
    else vnni::pack_cols(x, lp.in_c, xh, xw, lp.kh, lp.kw, layout_a, cols);
    auto m_of = [&](int ic, int oc) {
        return static_cast<float>(s_in[ic] * static_cast<double>(weight_scale(lp, oc)));
    };
    if (layout_a) {
        for (int oc = 0; oc < OC; ++oc) {
            if (per_channel) {
                for (int ic = 0; ic < lp.in_c; ++ic) mult[static_cast<size_t>(oc) * lp.in_c + ic] = m_of(ic, oc);
            } else {
                mult[oc] = m_of(0, oc);
            }
        }
        int oc = 0;
        if (signed_in) {
            for (; oc + 4 <= OC; oc += 4)
                vnni::kernel_a_block<4, true>(cols, P, Pp, lp.kp, qpc, lp.in_c, lp.wp_oc.data(), oc, per_channel,
                                              mult, lp.bias_fp.data(), y);
            for (; oc < OC; ++oc)
                vnni::kernel_a_block<1, true>(cols, P, Pp, lp.kp, qpc, lp.in_c, lp.wp_oc.data(), oc, per_channel,
                                              mult, lp.bias_fp.data(), y);
            return;
        }
        for (; oc + 4 <= OC; oc += 4)
            vnni::kernel_a_block<4>(cols, P, Pp, lp.kq, qpc, lp.in_c, lp.wq_oc.data(), oc, per_channel, mult,
                                    lp.bias_fp.data(), y);
        for (; oc < OC; ++oc)
            vnni::kernel_a_block<1>(cols, P, Pp, lp.kq, qpc, lp.in_c, lp.wq_oc.data(), oc, per_channel, mult,
                                    lp.bias_fp.data(), y);
        return;
    }
    const int ocp = lp.ocp;
    const int groups = per_channel ? lp.in_c : 1;
    for (int g = 0; g < groups; ++g)
        for (int oc = 0; oc < ocp; ++oc) mult[static_cast<size_t>(g) * ocp + oc] = oc < OC ? m_of(g, oc) : 0.f;
    float bias_pad[kMaxOut] = {};
    std::copy(lp.bias_fp.begin(), lp.bias_fp.end(), bias_pad);
    switch (ocp / 16) {
#define ACONV_KB(nv) \
    case nv: vnni::kernel_b<nv>(cols, P, lp.kq, qpc, lp.in_c, OC, ocp, lp.wq_k.data(), per_channel, mult, bias_pad, y); break;
        ACONV_KB(1) ACONV_KB(2) ACONV_KB(3) ACONV_KB(4) ACONV_KB(5) ACONV_KB(6) ACONV_KB(7) ACONV_KB(8)
#undef ACONV_KB
        default: throw std::runtime_error("vnni: out_c above 128");
    }
}
#endif

[[maybe_unused]] void conv2d_int8(const int8_t* x, int xh, int xw, const std::vector<double>& s_in, bool per_channel,
                 const LayerParams& lp, int16_t* cols, float* mult, float* y) {
    im2col(x, lp.in_c, xh, xw, lp.kh, lp.kw, cols);
    const size_t P = static_cast<size_t>(xh - lp.kh + 1) * (xw - lp.kw + 1);
    const int K = lp.in_c * lp.kh * lp.kw;
    if (P <= kSmallP) {
        const int OC = lp.out_c;
        if (per_channel) {
            for (int ic = 0; ic < lp.in_c; ++ic)
                for (int o = 0; o < OC; ++o)
                    mult[static_cast<size_t>(ic) * OC + o] =
                        static_cast<float>(s_in[ic] * static_cast<double>(weight_scale(lp, o)));
        } else {
            for (int o = 0; o < OC; ++o)
                mult[o] = static_cast<float>(s_in[0] * static_cast<double>(weight_scale(lp, o)));
        }
        int8_small(cols, P, lp, per_channel, mult, y);
        return;
    }
    int oc = 0;
    if (per_channel) {
        for (; oc + kOB <= lp.out_c; oc += kOB) int8_block_per_channel<kOB>(cols, P, lp, oc, s_in, mult, y);
        for (; oc < lp.out_c; ++oc) int8_block_per_channel<1>(cols, P, lp, oc, s_in, mult, y);
    } else {
        for (; oc + kOB <= lp.out_c; oc += kOB) int8_block_per_tensor<kOB>(cols, P, K, lp, oc, s_in[0], y);
        for (; oc < lp.out_c; ++oc) int8_block_per_tensor<1>(cols, P, K, lp, oc, s_in[0], y);
    }
}

void quantize_map(const float* x, int c, size_t hw, const std::vector<double>& scale, int8_t* q) {
    for (int ic = 0; ic < c; ++ic) {
        const double s = scale.size() > 1 ? scale[ic] : scale[0];
        const float* xc = x + static_cast<size_t>(ic) * hw;
        int8_t* qc = q + static_cast<size_t>(ic) * hw;
        for (size_t i = 0; i < hw; ++i) qc[i] = quant::quantize_symmetric(xc[i], s);
    }
}

void append_dump(Int8Dump* dump, const char* key, const int8_t* q, size_t n) {
    if (!dump) return;
    auto& v = (*dump)[key];
    v.insert(v.end(), q, q + n);
}

}  // namespace

EnginePackage load_package(const std::string& root) {
    std::ifstream mf(root + "/manifest.json");
    if (!mf) throw std::runtime_error("missing " + root + "/manifest.json");
    std::string text((std::istreambuf_iterator<char>(mf)), std::istreambuf_iterator<char>());
    EnginePackage pkg;
    pkg.in_channels = parse_int_field(text, "in_channels");
    pkg.num_classes = parse_int_field(text, "num_classes");
    for (const char* name : kConvNames) pkg.layers[name] = load_layer(root, name);

    const std::string act_dir = root + "/act_scales";
    if (file_exists(act_dir + "/in.npy")) {
        pkg.per_channel_act = true;
        for (const char* name : kActNames) {
            std::vector<size_t> shape;
            const auto s = npy::load<float>(act_dir + "/" + name + ".npy", shape);
            pkg.act_scales[name] = std::vector<double>(s.begin(), s.end());
        }
        // Check that each scale vector matches the channel count it is applied to.
        const auto& in = pkg.act_scales.at("in");
        if (static_cast<int>(in.size()) != pkg.in_channels) throw std::runtime_error("act scale 'in' size");
        for (int k = 1; k < 5; ++k) {
            if (static_cast<int>(pkg.act_scales.at(kActNames[k]).size()) != pkg.layers.at(kConvNames[k - 1]).out_c)
                throw std::runtime_error(std::string("act scale size: ") + kActNames[k]);
        }
    } else {
        pkg.act_scales = parse_act_scales(text);
    }
    return pkg;
}

Engine::Engine(EnginePackage pkg) : pkg_(std::move(pkg)) {
    size_t max_f = static_cast<size_t>(pkg_.in_channels) * kInH * kInW;
    size_t max_q = max_f;
    int c = pkg_.in_channels, h = kInH, w = kInW, max_in_c = c;
    size_t max_cols = 1, max_mult = 1, max_colsv = 1;
    for (int k = 0; k < 5; ++k) {
        const auto& lp = pkg_.layers.at(kConvNames[k]);
        if (lp.in_c != c) throw std::runtime_error(std::string("channel mismatch at ") + kConvNames[k]);
        max_in_c = std::max(max_in_c, lp.in_c);
        if (lp.out_c > kMaxOut) throw std::runtime_error("out_c above kMaxOut");
        max_mult = std::max(max_mult, static_cast<size_t>(lp.in_c) * ((lp.out_c + 15) / 16 * 16));
        h = h - lp.kh + 1;
        w = w - lp.kw + 1;
        c = lp.out_c;
        max_f = std::max(max_f, static_cast<size_t>(c) * h * w);
        max_cols = std::max(max_cols, static_cast<size_t>(lp.in_c) * lp.kh * lp.kw * h * w);
        // quad-packed im2col for the VNNI kernels: Kq * round_up(P, 16) uint32 at most
        max_colsv = std::max(max_colsv, static_cast<size_t>(lp.in_c) * ((lp.kh * lp.kw + 1) / 2) *
                                            ((static_cast<size_t>(h) * w + 15) / 16 * 16));  // pairs >= quads
        if (kPoolAfter[k]) {
            h /= 2;
            w /= 2;
        }
        max_q = std::max(max_q, static_cast<size_t>(c) * h * w);
    }
    if (c != pkg_.num_classes || h != 1 || w != 1) throw std::runtime_error("unexpected output shape");
    fa_.assign(max_f, 0.f);
    fb_.assign(max_f, 0.f);
    qa_.assign(max_q, 0);
    colsf_.assign(max_cols, 0.f);
    colsq_.assign(max_cols, 0);
    multp_.assign(std::max(static_cast<size_t>(kOB) * max_in_c, max_mult), 0.f);
#ifdef ACONV_VNNI
    colsv_.assign(max_colsv, 0);
#else
    (void)max_colsv;
#endif
}

size_t Engine::workspace_bytes() const {
    return (fa_.size() + fb_.size() + colsf_.size()) * sizeof(float) + qa_.size() +
           colsq_.size() * sizeof(int16_t) + multp_.size() * sizeof(float) + colsv_.size() * sizeof(uint32_t);
}

size_t Engine::parameter_bytes() const {
    size_t b = 0;
    for (const auto& kv : pkg_.layers) {
        b += kv.second.weight_q.size() + (kv.second.scale_w.size() + kv.second.bias_fp.size()) * sizeof(float);
    }
    for (const auto& kv : pkg_.act_scales) b += kv.second.size() * sizeof(float);
    return b;
}

void Engine::infer_weight_only(const float* input_chw, float* logits) {
    const float* src = input_chw;
    int h = kInH, w = kInW;
    for (int k = 0; k < 5; ++k) {
        const auto& lp = pkg_.layers.at(kConvNames[k]);
        conv2d_fp_valid(src, h, w, lp, colsf_.data(), fa_.data());
        h = h - lp.kh + 1;
        w = w - lp.kw + 1;
        if (k == 4) break;
        relu_inplace(fa_.data(), static_cast<size_t>(lp.out_c) * h * w);
        if (kPoolAfter[k]) {
            max_pool2x2(fa_.data(), lp.out_c, h, w, fb_.data());
            h /= 2;
            w /= 2;
            src = fb_.data();
        } else {
            std::copy(fa_.begin(), fa_.begin() + static_cast<long>(lp.out_c) * h * w, fb_.begin());
            src = fb_.data();
        }
    }
    std::copy(fa_.begin(), fa_.begin() + pkg_.num_classes, logits);
}

void Engine::infer_full_int8(const float* input_chw, float* logits, Int8Dump* dump) {
    if (pkg_.act_scales.empty()) throw std::runtime_error("package has no activation scales");
    int c = pkg_.in_channels, h = kInH, w = kInW;
    const std::vector<double>* s_act = &pkg_.act_scales.at("in");
    quantize_map(input_chw, c, static_cast<size_t>(h) * w, *s_act, qa_.data());
    append_dump(dump, "input_q", qa_.data(), static_cast<size_t>(c) * h * w);

    for (int k = 0; k < 5; ++k) {
        const auto& lp = pkg_.layers.at(kConvNames[k]);
#ifdef ACONV_VNNI
        // conv2..conv5 inputs are quantized ReLU outputs (>= 0), as vpdpbusd needs; conv1's input
        // may be negative and takes the signed int16 path.
        conv2d_int8_vnni(qa_.data(), h, w, *s_act, pkg_.per_channel_act, /*signed_in=*/k == 0, lp, colsv_.data(),
                         multp_.data(), fa_.data());
#else
        conv2d_int8(qa_.data(), h, w, *s_act, pkg_.per_channel_act, lp, colsq_.data(), multp_.data(), fa_.data());
#endif
        h = h - lp.kh + 1;
        w = w - lp.kw + 1;
        c = lp.out_c;
        if (k == 4) break;

        relu_inplace(fa_.data(), static_cast<size_t>(c) * h * w);
        const float* y = fa_.data();
        if (kPoolAfter[k]) {
            max_pool2x2(fa_.data(), c, h, w, fb_.data());
            h /= 2;
            w /= 2;
            y = fb_.data();
        }
        s_act = &pkg_.act_scales.at(kActNames[k + 1]);
        quantize_map(y, c, static_cast<size_t>(h) * w, *s_act, qa_.data());
        append_dump(dump, kDumpKeys[k], qa_.data(), static_cast<size_t>(c) * h * w);
    }
    std::copy(fa_.begin(), fa_.begin() + pkg_.num_classes, logits);
}

std::vector<float> forward_weight_only(Engine& eng, const float* input_nchw, int n) {
    const int nc = eng.package().num_classes;
    const size_t stride = static_cast<size_t>(eng.package().in_channels) * Engine::kInH * Engine::kInW;
    std::vector<float> logits(static_cast<size_t>(n) * nc);
    for (int b = 0; b < n; ++b) eng.infer_weight_only(input_nchw + b * stride, logits.data() + b * nc);
    return logits;
}

std::vector<float> forward_full_int8(Engine& eng, const float* input_nchw, int n, Int8Dump* dump) {
    const int nc = eng.package().num_classes;
    const size_t stride = static_cast<size_t>(eng.package().in_channels) * Engine::kInH * Engine::kInW;
    std::vector<float> logits(static_cast<size_t>(n) * nc);
    for (int b = 0; b < n; ++b) eng.infer_full_int8(input_nchw + b * stride, logits.data() + b * nc, dump);
    return logits;
}
