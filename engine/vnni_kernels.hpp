#pragma once
// AVX-512 VNNI kernels for the INT8 convolutions whose input is non-negative
// (conv2..conv5: their inputs are quantized ReLU outputs, so x_q is in [0, 127]).
//
// vpdpbusd multiplies 4 unsigned bytes by 4 signed bytes and adds the 4 products to an
// int32 lane, exactly (no saturation in the non-"S" form). The int32 accumulators are
// therefore identical to the scalar kernels'. Converting and combining them into float32
// follows the same contract and order as the scalar code (docs/HANDOFF_CPP.md), with
// separate mul and add (no FMA), so results stay bit-exact with the NumPy reference.
//
// conv1's input can be negative, so it uses int16 pairs with vpdpwssd instead (see below).
//
// Data layout: within each input channel, the kh*kw kernel taps are padded with zeros to
// a multiple of 4 (kkp) and grouped in "quads" of 4 bytes. Kq = in_c * kkp / 4 quads.
//   wq_oc[oc][q]   int32 = 4 packed int8 weights      (kernel A, vectorized over positions)
//   wq_k [q][ocp]  int32 = 4 packed int8 weights      (kernel B, vectorized over channels)
//   colsA[q][Pp]   uint32 = 4 packed uint8 activations, Pp = P rounded up to 16
//   colsB[p][Kq]   uint32 = 4 packed uint8 activations

#if defined(__AVX512VNNI__) && defined(__AVX512BW__) && defined(__AVX512F__) && !defined(ACONV_NO_VNNI)
#define ACONV_VNNI 1
#include <immintrin.h>

#include <cstdint>
#include <cstring>
#include <vector>

namespace vnni {

inline int round_up(int v, int m) { return (v + m - 1) / m * m; }

// Pack weights of one layer (called once at load).
inline void pack_weights(const int8_t* w, int out_c, int in_c, int kk, std::vector<int32_t>& wq_oc,
                         std::vector<int32_t>& wq_k, int& kq, int& ocp) {
    const int kkp = round_up(kk, 4);
    kq = in_c * kkp / 4;
    ocp = round_up(out_c, 16);
    std::vector<int8_t> bytes(static_cast<size_t>(out_c) * kq * 4, 0);
    for (int oc = 0; oc < out_c; ++oc)
        for (int ic = 0; ic < in_c; ++ic)
            for (int t = 0; t < kk; ++t)
                bytes[(static_cast<size_t>(oc) * in_c + ic) * kkp + t] = w[(static_cast<size_t>(oc) * in_c + ic) * kk + t];
    wq_oc.assign(static_cast<size_t>(out_c) * kq, 0);
    std::memcpy(wq_oc.data(), bytes.data(), bytes.size());
    wq_k.assign(static_cast<size_t>(kq) * ocp, 0);
    for (int oc = 0; oc < out_c; ++oc)
        for (int q = 0; q < kq; ++q) wq_k[static_cast<size_t>(q) * ocp + oc] = wq_oc[static_cast<size_t>(oc) * kq + q];
}

// im2col into quads. layout_a: colsA[q][Pp]; otherwise colsB[p][Kq]. x must be >= 0.
inline void pack_cols(const int8_t* x, int in_c, int xh, int xw, int kh, int kw, bool layout_a, uint32_t* cols) {
    const int yh = xh - kh + 1, yw = xw - kw + 1;
    const int P = yh * yw, Pp = round_up(P, 16);
    const int kk = kh * kw, kkp = round_up(kk, 4), kq = in_c * kkp / 4;
    const size_t n = layout_a ? static_cast<size_t>(kq) * Pp : static_cast<size_t>(P) * kq;
    std::memset(cols, 0, n * 4);
    uint8_t* b = reinterpret_cast<uint8_t*>(cols);
    for (int ic = 0; ic < in_c; ++ic) {
        const int8_t* xc = x + static_cast<size_t>(ic) * xh * xw;
        for (int t = 0; t < kk; ++t) {
            const int dy = t / kw, dx = t % kw;
            const int q = ic * kkp / 4 + t / 4, lane = t % 4;
            for (int i = 0; i < yh; ++i) {
                const int8_t* src = xc + static_cast<size_t>(i + dy) * xw + dx;
                for (int j = 0; j < yw; ++j) {
                    const int p = i * yw + j;
                    const size_t idx = layout_a ? static_cast<size_t>(q) * Pp + p : static_cast<size_t>(p) * kq + q;
                    b[idx * 4 + lane] = static_cast<uint8_t>(src[j]);
                }
            }
        }
    }
}

// Signed variant for inputs that may be negative (conv1): taps padded to a multiple of 2,
// "pairs" of int16 in one int32, multiplied with vpdpwssd (exact, no saturation).
//   wp_oc[oc][q] int32 = 2 packed int16 weights;  colsP[q][Pp] int32 = 2 packed int16 inputs
inline void pack_weights_pairs(const int8_t* w, int out_c, int in_c, int kk, std::vector<int32_t>& wp_oc, int& kp) {
    const int kkp = round_up(kk, 2);
    kp = in_c * kkp / 2;
    std::vector<int16_t> h(static_cast<size_t>(out_c) * kp * 2, 0);
    for (int oc = 0; oc < out_c; ++oc)
        for (int ic = 0; ic < in_c; ++ic)
            for (int t = 0; t < kk; ++t)
                h[(static_cast<size_t>(oc) * in_c + ic) * kkp + t] = w[(static_cast<size_t>(oc) * in_c + ic) * kk + t];
    wp_oc.assign(static_cast<size_t>(out_c) * kp, 0);
    std::memcpy(wp_oc.data(), h.data(), h.size() * 2);
}

inline void pack_cols_pairs(const int8_t* x, int in_c, int xh, int xw, int kh, int kw, uint32_t* cols) {
    const int yh = xh - kh + 1, yw = xw - kw + 1;
    const int P = yh * yw, Pp = round_up(P, 16);
    const int kk = kh * kw, kkp = round_up(kk, 2), kp = in_c * kkp / 2;
    std::memset(cols, 0, static_cast<size_t>(kp) * Pp * 4);
    int16_t* hcols = reinterpret_cast<int16_t*>(cols);
    for (int ic = 0; ic < in_c; ++ic) {
        const int8_t* xc = x + static_cast<size_t>(ic) * xh * xw;
        for (int t = 0; t < kk; ++t) {
            const int dy = t / kw, dx = t % kw;
            const int q = ic * kkp / 2 + t / 2, lane = t % 2;
            int16_t* dst = hcols + static_cast<size_t>(q) * Pp * 2 + lane;
            for (int i = 0; i < yh; ++i) {
                const int8_t* src = xc + static_cast<size_t>(i + dy) * xw + dx;
                for (int j = 0; j < yw; ++j) dst[static_cast<size_t>(i * yw + j) * 2] = src[j];
            }
        }
    }
}

inline __m512 cvt_mul_add(__m512 total, __m512i acc, __m512 m) {
    return _mm512_add_ps(total, _mm512_mul_ps(_mm512_cvtepi32_ps(acc), m));
}

// Kernel A: OB output channels x (16*PV) positions starting at p0, vectorized over positions.
// mult: per-channel -> mult[oc * in_c + ic]; per-tensor -> mult[oc].
template <int OB, int PV, bool W16 = false>
inline void kernel_a_step(const uint32_t* cols, int P, int Pp, int kq, int qpc, int in_c, const int32_t* wq_oc,
                          int oc0, int p0, bool per_channel, const float* mult, const float* bias, float* y) {
    __m512 total[OB][PV];
    __m512i acc[OB][PV];
    for (int o = 0; o < OB; ++o)
        for (int v = 0; v < PV; ++v) total[o][v] = _mm512_setzero_ps();
    const int groups = per_channel ? in_c : 1;
    const int qn = per_channel ? qpc : kq;
    for (int g = 0; g < groups; ++g) {
        for (int o = 0; o < OB; ++o)
            for (int v = 0; v < PV; ++v) acc[o][v] = _mm512_setzero_si512();
        for (int q = g * qn; q < (g + 1) * qn; ++q) {
            __m512i a[PV];
            for (int v = 0; v < PV; ++v) a[v] = _mm512_loadu_si512(cols + static_cast<size_t>(q) * Pp + p0 + 16 * v);
            for (int o = 0; o < OB; ++o) {
                const __m512i wv = _mm512_set1_epi32(wq_oc[static_cast<size_t>(oc0 + o) * kq + q]);
                for (int v = 0; v < PV; ++v)
                    acc[o][v] = W16 ? _mm512_dpwssd_epi32(acc[o][v], a[v], wv) : _mm512_dpbusd_epi32(acc[o][v], a[v], wv);
            }
        }
        for (int o = 0; o < OB; ++o) {
            const __m512 m =
                _mm512_set1_ps(per_channel ? mult[static_cast<size_t>(oc0 + o) * in_c + g] : mult[oc0 + o]);
            for (int v = 0; v < PV; ++v) total[o][v] = cvt_mul_add(total[o][v], acc[o][v], m);
        }
    }
    for (int o = 0; o < OB; ++o) {
        const __m512 b = _mm512_set1_ps(bias[oc0 + o]);
        float* yo = y + static_cast<size_t>(oc0 + o) * P;
        for (int v = 0; v < PV; ++v) {
            const int base = p0 + 16 * v;
            if (base >= P) break;
            const int left = P - base;
            const __mmask16 k = left >= 16 ? static_cast<__mmask16>(0xFFFF) : static_cast<__mmask16>((1u << left) - 1);
            _mm512_mask_storeu_ps(yo + base, k, _mm512_add_ps(total[o][v], b));
        }
    }
}

template <int OB, bool W16 = false>
void kernel_a_block(const uint32_t* cols, int P, int Pp, int kq, int qpc, int in_c, const int32_t* wq_oc, int oc0,
                    bool per_channel, const float* mult, const float* bias, float* y) {
    int p0 = 0;
    for (; p0 + 32 <= Pp; p0 += 32)
        kernel_a_step<OB, 2, W16>(cols, P, Pp, kq, qpc, in_c, wq_oc, oc0, p0, per_channel, mult, bias, y);
    if (p0 < Pp) kernel_a_step<OB, 1, W16>(cols, P, Pp, kq, qpc, in_c, wq_oc, oc0, p0, per_channel, mult, bias, y);
}

// Kernel B: one position at a time, vectorized over output channels (NV vectors of 16).
// mult: per-channel -> multT[ic * ocp + oc]; per-tensor -> mult[oc] (padded to ocp).
template <int NV>
void kernel_b(const uint32_t* cols, int P, int kq, int qpc, int in_c, int out_c, int ocp, const int32_t* wq_k,
              bool per_channel, const float* mult, const float* bias_pad, float* y) {
    alignas(64) float out[16 * NV];
    for (int p = 0; p < P; ++p) {
        const uint32_t* cp = cols + static_cast<size_t>(p) * kq;
        __m512 total[NV];
        __m512i acc[NV];
        for (int v = 0; v < NV; ++v) total[v] = _mm512_setzero_ps();
        const int groups = per_channel ? in_c : 1;
        const int qn = per_channel ? qpc : kq;
        for (int g = 0; g < groups; ++g) {
            for (int v = 0; v < NV; ++v) acc[v] = _mm512_setzero_si512();
            for (int q = g * qn; q < (g + 1) * qn; ++q) {
                if (cp[q] == 0) continue;  // all four inputs are 0: adds exactly 0
                const __m512i a = _mm512_set1_epi32(static_cast<int>(cp[q]));
                const int32_t* wk = wq_k + static_cast<size_t>(q) * ocp;
                for (int v = 0; v < NV; ++v) acc[v] = _mm512_dpbusd_epi32(acc[v], a, _mm512_loadu_si512(wk + 16 * v));
            }
            const float* m = per_channel ? mult + static_cast<size_t>(g) * ocp : mult;
            for (int v = 0; v < NV; ++v) total[v] = cvt_mul_add(total[v], acc[v], _mm512_loadu_ps(m + 16 * v));
        }
        for (int v = 0; v < NV; ++v) _mm512_store_ps(out + 16 * v, _mm512_add_ps(total[v], _mm512_loadu_ps(bias_pad + 16 * v)));
        for (int oc = 0; oc < out_c; ++oc) y[static_cast<size_t>(oc) * P + p] = out[oc];
    }
}

}  // namespace vnni
#endif
