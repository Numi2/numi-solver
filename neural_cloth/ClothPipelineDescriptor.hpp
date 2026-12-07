#pragma once
#import <Metal/Metal.h>
#include <algorithm>

namespace nc {
inline MTLComputePipelineDescriptor *clothPipelineDescriptor(id<MTLDevice> device, id<MTLFunction> fn) {
    auto descriptor = [MTLComputePipelineDescriptor new];
    descriptor.computeFunction = fn;
    NSString *entry = fn.name;
    if ([entry isEqualToString:@"cloth_vertex_descent_parallel"] || [entry isEqualToString:@"cloth_color_apply"])
        descriptor.supportIndirectCommandBuffers = YES;
    if ([entry isEqualToString:@"cloth_vertex_descent_parallel"]) {
        descriptor.maxTotalThreadsPerThreadgroup = 224;
        descriptor.threadGroupSizeIsMultipleOfThreadExecutionWidth = YES;
    } else if ([entry isEqualToString:@"cloth_krylov_group"]) {
        descriptor.maxTotalThreadsPerThreadgroup = std::min<NSUInteger>(1024, device.maxThreadsPerThreadgroup.width);
        descriptor.threadGroupSizeIsMultipleOfThreadExecutionWidth = YES;
    } else if ([entry hasPrefix:@"cloth_"]) {
        descriptor.maxTotalThreadsPerThreadgroup = 128;
    }
    return descriptor;
}
}
