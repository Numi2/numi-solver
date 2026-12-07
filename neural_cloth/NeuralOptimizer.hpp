#pragma once
#include "ClothPipelineDescriptor.hpp"
#import <Foundation/Foundation.h>
#import <Metal/Metal.h>
#import <MetalPerformanceShaders/MetalPerformanceShaders.h>
#include <simd/simd.h>
#include <algorithm>
#include <array>
#include <cstdint>
#include <fstream>
#include <map>
#include <mutex>
#include <stdexcept>
#include <string>
#include <vector>

namespace nc {
using Buffer = id<MTLBuffer>;
using Command = id<MTLCommandBuffer>;
class Device {
    mutable std::mutex residencyMutex_;
    id<MTLBinaryArchive> archive_ = nil;
    std::map<std::string, id<MTLComputePipelineState>> pipelines_;

  public:
    size_t archiveHits = 0;
    id<MTLResidencySet> residency = nil;
    id<MTLDevice> device;
    id<MTLLibrary> library;
    Device(id<MTLDevice> device, NSString *path) : device(device) {
        NSError *err = nil;
        if (@available(macOS 15.0, iOS 18.0, *)) {
            if ([device supportsFamily:MTLGPUFamilyApple6]) {
                auto desc = [MTLResidencySetDescriptor new];
                desc.label = @"Cloth programs and working storage";
                residency = [device newResidencySetWithDescriptor:desc error:nil];
            }
        }
        library = [device newLibraryWithURL:[NSURL fileURLWithPath:path] error:&err];
        NSString *compiled = [[path stringByDeletingPathExtension] stringByAppendingPathExtension:@"binary.metallib"];
        if ([[NSFileManager defaultManager] fileExistsAtPath:compiled]) {
            auto archiveDescriptor = [MTLBinaryArchiveDescriptor new];
            archiveDescriptor.url = [NSURL fileURLWithPath:compiled];
            archive_ = [device newBinaryArchiveWithDescriptor:archiveDescriptor error:nil];
        }
        if (!library)
            throw std::runtime_error(err.localizedDescription.UTF8String ?: "Metal library unavailable");
    }
    // The startup worker loads pipelines while the simulation owner allocates buffers.
    // Metal requires callers to serialize mutations to a shared residency set.
    void trackAllocation(id<MTLAllocation> allocation, id<MTLAllocation> replacing = nil) const {
        if (@available(macOS 15.0, iOS 18.0, *)) {
            if (!residency) return;
            std::lock_guard lock(residencyMutex_);
            if (replacing) [residency removeAllocation:replacing];
            [residency addAllocation:allocation];
        }
    }
    void requestResidency() const {
        if (@available(macOS 15.0, iOS 18.0, *)) {
            if (!residency) return;
            std::lock_guard lock(residencyMutex_);
            [residency commit];
            [residency requestResidency];
        }
    }
    Buffer allocate(size_t bytes, const void *init = nullptr) const {
        Buffer b = init ? [device newBufferWithBytes:init length:bytes options:MTLResourceStorageModeShared]
                        : [device newBufferWithLength:bytes options:MTLResourceStorageModeShared];
        if (!b)
            throw std::runtime_error("Could not allocate cloth GPU buffer");
        trackAllocation(b);
        return b;
    }
    id<MTLComputePipelineState> pipeline(const char *name) {
        auto it = pipelines_.find(name);
        if (it != pipelines_.end())
            return it->second;
        NSError *err = nil;
        auto fn = [library newFunctionWithName:[NSString stringWithUTF8String:name]];
        if (!fn)
            throw std::runtime_error(std::string("Missing Metal function ") + name);
        auto descriptor = clothPipelineDescriptor(device, fn);
        NSString *entry = fn.name;
        id<MTLComputePipelineState> p = nil;
        if (archive_) {
            descriptor.binaryArchives = @[archive_];
            p = [device newComputePipelineStateWithDescriptor:descriptor options:MTLPipelineOptionFailOnBinaryArchiveMiss
                                                  reflection:nil error:nil];
            if (p) ++archiveHits;
            descriptor.binaryArchives = @[];
        }
        if (!p) p = [device newComputePipelineStateWithDescriptor:descriptor options:MTLPipelineOptionNone
                                                   reflection:nil error:&err];
        if (!p && [entry isEqualToString:@"cloth_krylov_group"] && descriptor.maxTotalThreadsPerThreadgroup > 512) {
            // A device can support a larger group than this specific pipeline can compile.
            descriptor.maxTotalThreadsPerThreadgroup = 512;
            p = [device newComputePipelineStateWithDescriptor:descriptor options:MTLPipelineOptionNone
                                                   reflection:nil error:&err];
        }
        if (!p || p.threadExecutionWidth != 32)
            throw std::runtime_error(err.localizedDescription.UTF8String ?: "Requires 32-wide Metal SIMD groups");
        trackAllocation(p);
        pipelines_[name] = p;
        return p;
    }
    void encode(Command cmd, const char *name, size_t threads, std::initializer_list<Buffer> buffers,
                const void *constant = nullptr, size_t bytes = 0, size_t group = 128) {
        auto p = pipeline(name);
        auto enc = [cmd computeCommandEncoder];
        enc.label = [NSString stringWithUTF8String:name];
        [enc setComputePipelineState:p];
        NSUInteger i = 0;
        for (Buffer b : buffers)
            [enc setBuffer:b offset:0 atIndex:i++];
        if (bytes)
            [enc setBytes:constant length:bytes atIndex:i];
        [enc dispatchThreads:MTLSizeMake(threads, 1, 1)
            threadsPerThreadgroup:MTLSizeMake(std::min<size_t>(group, threads), 1, 1)];
        [enc endEncoding];
    }
};
struct Graph {
    std::vector<uint32_t> rows, neighbors, pins;
    void validate() const {
        if (pins.empty() || pins.size() > 1000000 || rows.size() != pins.size() + 1 || rows.front() != 0 ||
            rows.back() != neighbors.size() || !std::is_sorted(rows.begin(), rows.end()) ||
            std::any_of(neighbors.begin(), neighbors.end(), [&](uint32_t v) { return v >= pins.size(); }))
            throw std::runtime_error("Invalid cloth graph");
    }
};
struct History {
    Buffer gradient, applied, logScale;
};
class Optimizer {
    struct Layer {
        unsigned in, out;
        Buffer weights, bias, halfWeights;
    };
    Device &gpu_;
    uint32_t n_;
    Buffer halfInput_, halfOutput_;
    std::vector<Layer> layers_;
    std::map<std::array<unsigned, 3>, MPSMatrixMultiplication *> multipliers_;
    std::map<std::array<uintptr_t, 3>, MPSMatrix *> matrices_;
    Buffer features_, hidden_, normalized_, gathered_, tmp_, wide_, direction_, pool_, controller_, scale_, rms_;
    MPSMatrix *matrix(Buffer b, unsigned rows, unsigned cols, bool half = false);
    void linear(Command cmd, unsigned layer, unsigned rows, Buffer input, Buffer output, unsigned activation,
                Buffer residual = nil);
    void norm(Command cmd, unsigned layer, Buffer src, Buffer dst);

  public:
    Buffer rows, neighbors, pins, proposal;
    Optimizer(Device &gpu, const Graph &graph, const std::string &weightFile, bool mixed = false);
    static void validateCheckpoint(const std::string &path);
    History newHistory() const;
    void propose(Command cmd, Buffer gradient, History &history);
    void accept(Command cmd, Buffer gradient, Buffer applied, History &history);
};
} // namespace nc
