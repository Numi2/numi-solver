#include "ClothPipelineDescriptor.hpp"
#import <Foundation/Foundation.h>

int main(int argc, const char *argv[]) {
    @autoreleasepool {
        if (argc != 3) {
            fprintf(stderr, "Usage: %s LIBRARY OUTPUT_ARCHIVE\n", argv[0]);
            return 2;
        }
        auto device = MTLCreateSystemDefaultDevice();
        NSError *error = nil;
        auto library = [device newLibraryWithURL:[NSURL fileURLWithPath:@(argv[1])] error:&error];
        auto archive = [device newBinaryArchiveWithDescriptor:[MTLBinaryArchiveDescriptor new] error:&error];
        if (!archive || !library.functionNames.count) {
            fprintf(stderr, "Cannot open GPU library: %s\n", error.localizedDescription.UTF8String ?: "Metal unavailable");
            return 1;
        }
        for (NSString *name in library.functionNames) {
            auto function = [library newFunctionWithName:name];
            auto descriptor = nc::clothPipelineDescriptor(device, function);
            if (![archive addComputePipelineFunctionsWithDescriptor:descriptor error:&error]) {
                if ([name isEqualToString:@"cloth_krylov_group"] && descriptor.maxTotalThreadsPerThreadgroup > 512) {
                    descriptor.maxTotalThreadsPerThreadgroup = 512;
                    if ([archive addComputePipelineFunctionsWithDescriptor:descriptor error:&error]) continue;
                }
                fprintf(stderr, "%s: %s\n", name.UTF8String, error.localizedDescription.UTF8String);
                return 1;
            }
        }
        if (![archive serializeToURL:[NSURL fileURLWithPath:@(argv[2])] error:&error]) {
            fprintf(stderr, "%s\n", error.localizedDescription.UTF8String);
            return 1;
        }
        printf("%s: %lu pipelines\n", device.name.UTF8String, (unsigned long)library.functionNames.count);
        return 0;
    }
}
