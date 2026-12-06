#include "NeuralOptimizer.hpp"
#include <cmath>
#include <cstring>
#include <iostream>
using namespace nc;

template <class T> std::vector<T> readN(std::ifstream &f, size_t n) {
    std::vector<T> v(n);
    if (!f.read((char *)v.data(), sizeof(T) * n))
        throw std::runtime_error("Incomplete fixture");
    return v;
}
int main(int argc, char **argv) {
    @autoreleasepool {
        try {
            if (argc != 4 && (argc != 5 || std::string(argv[4]) != "--mixed"))
                throw std::runtime_error("usage: numi-nedo-parity library weights fixture");
            std::ifstream f(argv[3], std::ios::binary);
            auto tag = readN<char>(f, 8);
            if (memcmp(tag.data(), "NEDOTST1", 8))
                throw std::runtime_error("Invalid fixture");
            auto shape = readN<uint32_t>(f, 3);
            auto n = shape[0];
            if (n > 10000 || shape[1] > 100000 || shape[2] > 100)
                throw std::runtime_error("Invalid sizes");
            Graph graph{readN<uint32_t>(f, n + 1), readN<uint32_t>(f, shape[1]), readN<uint32_t>(f, n)};
            Device gpu(MTLCreateSystemDefaultDevice(), [NSString stringWithUTF8String:argv[1]]);
            Optimizer solver(gpu, graph, argv[2], argc == 5);
            auto history = solver.newHistory();
            auto queue = [gpu.device newCommandQueue];
            Buffer grad = gpu.allocate(n * 16), delta = gpu.allocate(n * 16);
            float worst = 0, worstScale = 0, relative = 0;
            for (uint32_t it = 0; it < shape[2]; ++it) {
                auto g = readN<float>(f, n * 3), expected = readN<float>(f, n * 3), sc = readN<float>(f, 3),
                     frac = readN<float>(f, n);
                for (unsigned i = 0; i < n; ++i)
                    ((simd_float4 *)grad.contents)[i] = {g[3 * i], g[3 * i + 1], g[3 * i + 2], 0};
                auto cmd = [queue commandBuffer];
                solver.propose(cmd, grad, history);
                [cmd commit];
                [cmd waitUntilCompleted];
                if (cmd.error)
                    throw std::runtime_error(cmd.error.localizedDescription.UTF8String);
                double diff2 = 0, norm2 = 0;
                for (unsigned i = 0; i < n; ++i) {
                    auto v = ((simd_float4 *)solver.proposal.contents)[i];
                    ((simd_float4 *)delta.contents)[i] = v * frac[i];
                    for (unsigned j = 0; j < 3; ++j) {
                        auto d = std::abs(v[j] - expected[3 * i + j]);
                        if (!std::isfinite(d))
                            throw std::runtime_error("Nonfinite network proposal");
                        worst = std::max(worst, d);
                        diff2 += double(d) * d;
                        norm2 += double(expected[3 * i + j]) * expected[3 * i + j];
                    }
                }
                relative = std::max(relative, float(std::sqrt(diff2 / std::max(1e-24, norm2))));
                for (unsigned j = 0; j < 3; ++j)
                    worstScale = std::max(worstScale, std::abs(((float *)history.logScale.contents)[j] - sc[j]));
                cmd = [queue commandBuffer];
                solver.accept(cmd, grad, delta, history);
                [cmd commit];
                [cmd waitUntilCompleted];
                if (cmd.error)
                    throw std::runtime_error(cmd.error.localizedDescription.UTF8String);
            }
            std::cout << "{\"device\":\"" << gpu.device.name.UTF8String << "\",\"iterations\":" << shape[2]
                      << ",\"maxUpdateAbs\":" << worst << ",\"maxRelativeL2\":" << relative
                      << ",\"maxLogScaleAbs\":" << worstScale << "}\n";
            if (argc == 5)
                return relative < .02f && worstScale < .04f ? 0 : 1;
            return worst < 1e-6 && relative < 1e-4 && worstScale < 2e-5 ? 0 : 1;
        } catch (const std::exception &e) {
            std::cerr << e.what() << '\n';
            return 2;
        }
    }
}
