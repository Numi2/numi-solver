#import <CommonCrypto/CommonDigest.h>
#include "NeuralOptimizer.hpp"
#include <cmath>
#include <cstring>

namespace nc {
static std::vector<float> readCheckpoint(const std::string &path) {
    std::ifstream f(path, std::ios::binary | std::ios::ate);
    constexpr size_t bytes = 8 + 113574 * sizeof(float);
    if (f.tellg() != std::streamoff(bytes))
        throw std::runtime_error("Wrong NeDO model byte count");
    std::vector<float> raw(bytes / sizeof(float));
    f.seekg(0);
    if (!f.read(reinterpret_cast<char *>(raw.data()), bytes))
        throw std::runtime_error("Wrong NeDO model byte count");
    unsigned char digest[CC_SHA256_DIGEST_LENGTH];
    CC_SHA256(raw.data(), (CC_LONG)bytes, digest);
    const unsigned char expected[] = {0x80, 0xf4, 0x93, 0x05, 0xb1, 0x5d, 0xa9, 0x96, 0xd8, 0x77, 0xe9,
                                      0x10, 0x44, 0xf1, 0xc0, 0x1e, 0x92, 0xff, 0xbd, 0x6b, 0x28, 0xee,
                                      0x97, 0xb0, 0xfa, 0x3d, 0x75, 0x7a, 0x4d, 0x63, 0xe5, 0x82};
    if (std::memcmp(digest, expected, sizeof(expected)))
        throw std::runtime_error("Unrecognized NeDO checkpoint");
    if (std::memcmp(raw.data(), "NUMINED1", 8))
        throw std::runtime_error("Invalid NeDO weight header");
    return raw;
}
void Optimizer::validateCheckpoint(const std::string &path) {
    readCheckpoint(path);
}
Optimizer::Optimizer(Device &gpu, const Graph &g, const std::string &path, bool mixed)
    : gpu_(gpu), n_((uint32_t)g.pins.size()) {
    g.validate();
    auto raw = readCheckpoint(path);
    size_t cursor = 8 / sizeof(float);
    auto read = [&](unsigned count) {
        if (count > raw.size() - cursor)
            throw std::runtime_error("Incomplete NeDO weights");
        const float *values = raw.data() + cursor;
        if (!std::all_of(values, values + count, [](float v) { return std::isfinite(v); }))
            throw std::runtime_error("Invalid NeDO weights");
        cursor += count;
        return gpu.allocate(count * sizeof(float), values);
    };
    for (auto shape : std::initializer_list<std::array<unsigned, 2>>{{9, 96},
                                                                     {96, 96},
                                                                     {1, 96},
                                                                     {96, 96},
                                                                     {1, 96},
                                                                     {96, 384},
                                                                     {384, 96},
                                                                     {1, 96},
                                                                     {96, 96},
                                                                     {96, 3},
                                                                     {96, 96},
                                                                     {96, 3}}) {
        layers_.push_back({shape[0], shape[1], read(shape[0] * shape[1]), read(shape[1]), nil});
        if (mixed && shape[0] % 4 == 0 && shape[1] % 4 == 0) {
            auto &layer = layers_.back();
            auto values = (const float *)layer.weights.contents;
            std::vector<__fp16> half(shape[0] * shape[1]);
            for (size_t j = 0; j < half.size(); ++j)
                half[j] = values[j];
            layer.halfWeights = gpu.allocate(half.size() * 2, half.data());
        }
    }
    if (cursor != raw.size())
        throw std::runtime_error("Unexpected trailing NeDO weights");
    rows = gpu.allocate(g.rows.size() * 4, g.rows.data());
    neighbors = gpu.allocate(std::max<size_t>(4, g.neighbors.size() * 4),
                             g.neighbors.empty() ? nullptr : g.neighbors.data());
    pins = gpu.allocate(n_ * 4, g.pins.data());
    auto nodes = [&](unsigned width) { return gpu.allocate(size_t(n_) * width * 4); };
    if (mixed) {
        halfInput_ = gpu.allocate(size_t(n_) * 384 * 2);
        halfOutput_ = gpu.allocate(size_t(n_) * 384 * 2);
    }
    features_ = nodes(9);
    hidden_ = nodes(96);
    normalized_ = nodes(96);
    gathered_ = nodes(96);
    tmp_ = nodes(96);
    wide_ = nodes(384);
    direction_ = nodes(3);
    pool_ = gpu.allocate(96 * 4);
    controller_ = gpu.allocate(96 * 4);
    scale_ = gpu.allocate(3 * 4);
    rms_ = gpu.allocate(4);
    proposal = nodes(4);
}

MPSMatrix *Optimizer::matrix(Buffer b, unsigned rows, unsigned cols, bool half) {
    std::array<uintptr_t, 3> key{(uintptr_t)(__bridge void *)b, rows, cols};
    auto it = matrices_.find(key);
    if (it != matrices_.end())
        return it->second;
    auto desc = [MPSMatrixDescriptor
        matrixDescriptorWithRows:rows
                         columns:cols
                        rowBytes:cols * (half ? 2 : 4)dataType:(half ? MPSDataTypeFloat16 : MPSDataTypeFloat32)];
    auto m = [[MPSMatrix alloc] initWithBuffer:b descriptor:desc];
    matrices_[key] = m;
    return m;
}
void Optimizer::linear(Command cmd, unsigned index, unsigned rows, Buffer input, Buffer output,
                       unsigned activation, Buffer residual) {
    const auto &l = layers_.at(index);
    if (!l.halfWeights) {
        simd_uint4 shape = {l.in, l.out, activation, 0};
        gpu_.encode(cmd, "nc_dense_fixed", rows * l.out, {input, l.weights, l.bias, residual ?: l.bias, output},
                    &shape, sizeof(shape));
        return;
    }
    auto &op = multipliers_[{rows, l.in, l.out}];
    if (!op)
        op = [[MPSMatrixMultiplication alloc] initWithDevice:gpu_.device
                                               transposeLeft:NO
                                              transposeRight:NO
                                                  resultRows:rows
                                               resultColumns:l.out
                                             interiorColumns:l.in
                                                       alpha:1
                                                        beta:0];
    gpu_.encode(cmd, "nc_pack_half", rows * l.in, {input, halfInput_});
    [op encodeToCommandBuffer:cmd
                   leftMatrix:matrix(halfInput_, rows, l.in, true)
                  rightMatrix:matrix(l.halfWeights, l.in, l.out, true)
                 resultMatrix:matrix(halfOutput_, rows, l.out, true)];
    gpu_.encode(cmd, "nc_unpack_half", rows * l.out, {halfOutput_, output});
    const simd_uint2 spec = {l.out, activation};
    gpu_.encode(cmd, "nc_bias", rows * l.out, {output, l.bias, residual ?: l.bias}, &spec, sizeof(spec));
}
void Optimizer::norm(Command cmd, unsigned index, Buffer src, Buffer dst) {
    const auto &l = layers_[index];
    gpu_.encode(cmd, "nc_normalize", n_ * 32, {src, l.weights, l.bias, dst}, nullptr, 0, 32);
}
History Optimizer::newHistory() const {
    simd_float4 start = {std::log(.0001f), std::log(.0001f), std::log(.0001f), 0};
    return {gpu_.allocate(n_ * 16), gpu_.allocate(n_ * 16), gpu_.allocate(16, &start)};
}
void Optimizer::propose(Command cmd, Buffer grad, History &h) {
    gpu_.encode(cmd, "nc_gradient_rms", 32, {grad, pins, rms_}, &n_, 4, 32);
    gpu_.encode(cmd, "nc_features", n_, {grad, h.gradient, h.applied, h.logScale, pins, rms_, features_});
    linear(cmd, 0, n_, features_, tmp_, 1);
    linear(cmd, 1, n_, tmp_, hidden_, 0);
    norm(cmd, 2, hidden_, normalized_);
    gpu_.encode(cmd, "nc_neighbors", n_ * 96, {normalized_, rows, neighbors, gathered_});
    linear(cmd, 3, n_, gathered_, tmp_, 3, hidden_);
    norm(cmd, 4, tmp_, normalized_);
    linear(cmd, 5, n_, normalized_, wide_, 2);
    linear(cmd, 6, n_, wide_, hidden_, 3, tmp_);
    norm(cmd, 7, hidden_, normalized_);
    linear(cmd, 8, n_, normalized_, tmp_, 1);
    linear(cmd, 9, n_, tmp_, direction_, 4);
    gpu_.encode(cmd, "nc_pool", 96 * 32, {normalized_, pool_}, &n_, 4, 32);
    linear(cmd, 10, 1, pool_, controller_, 1);
    linear(cmd, 11, 1, controller_, scale_, 0);
    gpu_.encode(cmd, "nc_scale", 1, {scale_, h.logScale});
    gpu_.encode(cmd, "nc_proposal", n_, {direction_, h.logScale, proposal});
}
void Optimizer::accept(Command cmd, Buffer grad, Buffer applied, History &h) {
    gpu_.encode(cmd, "nc_accept_history", n_, {grad, applied, pins, h.gradient, h.applied});
}
} // namespace nc
