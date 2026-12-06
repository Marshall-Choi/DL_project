#pragma once

#include <cstdint>
#include <string>
#include <unordered_map>
#include <vector>

struct LayerParams {
    std::vector<int8_t> weight_q;
    std::vector<float> scale_w;
    std::vector<float> bias_fp;
    std::vector<float> weight_deq;  // weight_q * scale_w, precomputed for weight_only
    std::vector<int8_t> weight_qT;  // [k][oc] transposed copies for small output planes
    std::vector<float> weight_deqT;
    std::vector<int32_t> wq_oc, wq_k, wp_oc;  // VNNI-packed weights (see vnni_kernels.hpp)
    int kq = 0, ocp = 0, kp = 0;
    int out_c = 0;
    int in_c = 0;
    int kh = 0;
    int kw = 0;
};

struct EnginePackage {
    int in_channels = 2;
    int num_classes = 10;
    // Activation scales by name ("in", "conv1".."conv4"). One value = per-tensor
    // (legacy manifest.json); in_c/out_c values = per-channel (act_scales/*.npy).
    std::unordered_map<std::string, std::vector<double>> act_scales;
    bool per_channel_act = false;
    std::unordered_map<std::string, LayerParams> layers;
};

EnginePackage load_package(const std::string& root);

// Integer tensors after each quantize step, keyed like quantize/int_ref.py dumps
// (input_q, after_conv1_q, ..., after_conv4_q). Values are appended per sample.
using Int8Dump = std::unordered_map<std::string, std::vector<int8_t>>;

// Fixed-size inference engine: every buffer is allocated once in the constructor,
// so infer_* performs no heap allocation. Input is one (C, 88, 88) float sample.
class Engine {
public:
    static constexpr int kInH = 88;
    static constexpr int kInW = 88;

    explicit Engine(EnginePackage pkg);

    void infer_weight_only(const float* input_chw, float* logits);
    void infer_full_int8(const float* input_chw, float* logits, Int8Dump* dump = nullptr);

    const EnginePackage& package() const { return pkg_; }
    size_t workspace_bytes() const;
    size_t parameter_bytes() const;

private:
    EnginePackage pkg_;
    std::vector<float> fa_, fb_;     // float ping-pong buffers
    std::vector<int8_t> qa_;         // int8 activations
    std::vector<float> colsf_;       // im2col buffer, float (weight_only)
    std::vector<int16_t> colsq_;     // im2col buffer, int8 values widened to int16 (full_int8)
    std::vector<uint32_t> colsv_;    // quad-packed im2col for the VNNI kernels
    std::vector<float> multp_;       // float32(s_in * s_w) multipliers for the current layer
    // Tile accumulators live on the stack (a few KiB); see kTile in aconvnet_engine.cpp.
};

// Batch helpers (N samples, NCHW), used by the CLI.
std::vector<float> forward_weight_only(Engine& eng, const float* input_nchw, int n);
std::vector<float> forward_full_int8(Engine& eng, const float* input_nchw, int n, Int8Dump* dump = nullptr);
