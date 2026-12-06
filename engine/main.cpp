#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstring>
#include <fstream>
#include <iostream>
#include <numeric>
#include <string>
#include <vector>

#include "aconvnet_engine.hpp"
#include "npy_io.hpp"

namespace {

void usage() {
    std::cerr << "usage: aconvnet_int8 --package DIR --input IN.npy [--output OUT.npy]\n"
                 "                     [--mode weight_only|full_int8] [--dump-dir DIR]\n"
                 "                     [--bench N] [--warmup W] [--bench-out OUT.json]\n"
                 "  --dump-dir  write int8 tensors after each quantize step (full_int8 only)\n"
                 "  --bench N   time N batch-1 inferences (cycling over input samples)\n";
}

void save_int8_npy(const std::string& path, const std::vector<int8_t>& data, const std::vector<size_t>& shape) {
    std::ofstream f(path, std::ios::binary);
    if (!f) throw std::runtime_error("cannot write " + path);
    std::string header = "{'descr': '|i1', 'fortran_order': False, 'shape': (";
    for (size_t i = 0; i < shape.size(); ++i) header += (i ? ", " : "") + std::to_string(shape[i]);
    if (shape.size() == 1) header += ",";
    header += "), }";
    while ((10 + header.size() + 1) % 16 != 0) header.push_back(' ');
    header.push_back('\n');
    f.write("\x93NUMPY\x01\x00", 8);
    const uint16_t hl = static_cast<uint16_t>(header.size());
    f.write(reinterpret_cast<const char*>(&hl), 2);
    f.write(header.data(), static_cast<std::streamsize>(header.size()));
    f.write(reinterpret_cast<const char*>(data.data()), static_cast<std::streamsize>(data.size()));
}

}  // namespace

int main(int argc, char** argv) {
    std::string package, input, output, dump_dir, bench_out;
    std::string mode = "weight_only";
    long bench = 0, warmup = 50;
    for (int i = 1; i < argc; ++i) {
        auto next = [&](const char* flag) -> bool { return std::strcmp(argv[i], flag) == 0 && i + 1 < argc; };
        if (next("--package")) package = argv[++i];
        else if (next("--input")) input = argv[++i];
        else if (next("--output")) output = argv[++i];
        else if (next("--mode")) mode = argv[++i];
        else if (next("--dump-dir")) dump_dir = argv[++i];
        else if (next("--bench")) bench = std::stol(argv[++i]);
        else if (next("--warmup")) warmup = std::stol(argv[++i]);
        else if (next("--bench-out")) bench_out = argv[++i];
        else {
            usage();
            return 1;
        }
    }
    if (package.empty() || input.empty() || (output.empty() && bench <= 0) ||
        (mode != "weight_only" && mode != "full_int8")) {
        usage();
        return 1;
    }

    try {
        std::vector<size_t> shape;
        const auto data = npy::load<float>(input, shape);
        if (shape.size() != 4) throw std::runtime_error("expected input shape (N,C,H,W)");
        const int n = static_cast<int>(shape[0]);

        const auto t_load0 = std::chrono::steady_clock::now();
        Engine eng(load_package(package));
        const double load_ms =
            std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t_load0).count();
        const auto& pkg = eng.package();
        if (static_cast<int>(shape[1]) != pkg.in_channels || shape[2] != Engine::kInH || shape[3] != Engine::kInW)
            throw std::runtime_error("input must be (N, in_channels, 88, 88)");
        const bool full = mode == "full_int8";

        if (!output.empty()) {
            Int8Dump dump;
            Int8Dump* dp = (full && !dump_dir.empty()) ? &dump : nullptr;
            const auto logits = full ? forward_full_int8(eng, data.data(), n, dp)
                                     : forward_weight_only(eng, data.data(), n);
            npy::save(output, logits.data(), {shape[0], static_cast<size_t>(pkg.num_classes)});
            std::cout << "wrote " << output << " mode=" << mode << " N=" << n
                      << " act=" << (pkg.per_channel_act ? "per_channel" : "per_tensor") << "\n";
            if (dp) {
                for (const auto& kv : dump) {
                    const size_t per = kv.second.size() / static_cast<size_t>(n);
                    save_int8_npy(dump_dir + "/cpp_" + kv.first + ".npy", kv.second, {static_cast<size_t>(n), per});
                }
                std::cout << "dumped " << dump.size() << " tensors to " << dump_dir << "\n";
            }
        }

        if (bench > 0) {
            const size_t stride = static_cast<size_t>(pkg.in_channels) * Engine::kInH * Engine::kInW;
            std::vector<float> logit(static_cast<size_t>(pkg.num_classes));
            auto run = [&](long k) {
                const float* x = data.data() + static_cast<size_t>(k % n) * stride;
                if (full) eng.infer_full_int8(x, logit.data());
                else eng.infer_weight_only(x, logit.data());
            };
            for (long k = 0; k < warmup; ++k) run(k);
            std::vector<double> ms(static_cast<size_t>(bench));
            for (long k = 0; k < bench; ++k) {
                const auto t0 = std::chrono::steady_clock::now();
                run(k);
                ms[static_cast<size_t>(k)] =
                    std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
            }
            std::vector<double> sorted = ms;
            std::sort(sorted.begin(), sorted.end());
            auto pct = [&](double p) { return sorted[static_cast<size_t>(p * static_cast<double>(sorted.size() - 1))]; };
            const double mean = std::accumulate(ms.begin(), ms.end(), 0.0) / static_cast<double>(ms.size());
            double var = 0;
            for (double v : ms) var += (v - mean) * (v - mean);
            const double stdev = std::sqrt(var / static_cast<double>(ms.size()));

            std::string json = "{\n";
            json += "  \"engine\": \"cpp\",\n  \"mode\": \"" + mode + "\",\n";
            json += std::string("  \"act_granularity\": \"") + (pkg.per_channel_act ? "per_channel" : "per_tensor") + "\",\n";
            json += "  \"threads\": 1,\n  \"batch_size\": 1,\n";
            json += "  \"warmup\": " + std::to_string(warmup) + ",\n  \"repeats\": " + std::to_string(bench) + ",\n";
            json += "  \"latency_ms_mean\": " + std::to_string(mean) + ",\n";
            json += "  \"latency_ms_std\": " + std::to_string(stdev) + ",\n";
            json += "  \"latency_ms_p50\": " + std::to_string(pct(0.50)) + ",\n";
            json += "  \"latency_ms_p95\": " + std::to_string(pct(0.95)) + ",\n";
            json += "  \"latency_ms_p99\": " + std::to_string(pct(0.99)) + ",\n";
            json += "  \"latency_ms_max\": " + std::to_string(sorted.back()) + ",\n";
            json += "  \"package_load_ms\": " + std::to_string(load_ms) + ",\n";
            json += "  \"parameter_bytes\": " + std::to_string(eng.parameter_bytes()) + ",\n";
            json += "  \"workspace_bytes\": " + std::to_string(eng.workspace_bytes()) + "\n}\n";
            std::cout << json;
            if (!bench_out.empty()) std::ofstream(bench_out) << json;
        }
    } catch (const std::exception& ex) {
        std::cerr << "error: " << ex.what() << "\n";
        return 2;
    }
    return 0;
}
