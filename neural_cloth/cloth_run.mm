#include "ClothCapture.hpp"
#include "PlatenProbe.hpp"
#include <chrono>
#include <cstdlib>
#include <iomanip>
#include <iostream>
using namespace nc;
static unsigned positive(const char *text, unsigned limit) {
    char *end = nullptr;
    long n = std::strtol(text, &end, 10);
    if (end == text || *end || n < 1 || n > limit)
        throw std::runtime_error("Invalid positive integer");
    return unsigned(n);
}
int main(int argc, char **argv) {
    @autoreleasepool {
        try {
            if (argc > 1 && std::string(argv[1]) == "--platen") return runPlaten(argc, argv);
            if (argc < 8 || argc > 11)
                throw std::runtime_error(
                    "usage: numi-cloth library weights drop|drape|layers|overflow|cross|rollback|press|fast-pad "
                    "neural|lbfgs|vbd side steps iterations [record.json [stiffness-multiplier [pad-friction]]]");
            std::string scene = argv[3], method = argv[4];
            if (method != "lbfgs" && method != "neural" && method != "vbd")
                throw std::runtime_error("Unknown optimizer");
            if (scene != "drop" && scene != "drape" && scene != "layers" && scene != "overflow" &&
                scene != "cross" && scene != "rollback" && scene != "press" && scene != "fast-pad")
                throw std::runtime_error("Unknown test scene");
            unsigned side = positive(argv[5], 64), steps = positive(argv[6], 1800), iters = positive(argv[7], 100);
            auto parameter = [](const char *value) {
                char *end = nullptr;
                float f = strtof(value, &end);
                if (end == value || *end || !std::isfinite(f) || f < 0 || f > 10)
                    throw std::runtime_error("Invalid material parameter");
                return f;
            };
            Material material;
            float stiffness = argc > 9 ? parameter(argv[9]) : 1.f,
                  friction = argc > 10 ? parameter(argv[10]) : .5f;
            if (stiffness <= 0)
                throw std::runtime_error("Stiffness must be positive");
            material.shear *= stiffness;
            material.bulk *= stiffness;
            material.bending *= stiffness;
            auto mesh = (scene == "layers" || scene == "overflow") ? stackedSheets(side, .4f, material)
                                                                   : square(side, .4f, material, scene == "drape");
            const bool padScene = scene == "press" || scene == "fast-pad";
            if (padScene)
                for (auto &point : mesh.rest)
                    point.z = .0015f - point.w * 9.81f / 180.f;
            if (scene == "cross")
                mesh.rest.back().xyz = mesh.rest.front().xyz;
            Device gpu(MTLCreateSystemDefaultDevice(), [NSString stringWithUTF8String:argv[1]]);
            ClothSolver cloth(gpu, mesh, argv[2], iters, 1.f / 300, scene == "overflow" ? 1 : 96);
            cloth.vertexOnly = method == "vbd";
            if (cloth.vertexOnly)
                cloth.repairSweeps = iters;
            auto queue = [gpu.device newCommandQueue];
            auto original = mesh.rest;
            Capture capture(argc > 8 ? argv[8] : "", mesh, scene, 1.f / 300, material, method, friction, iters);
            capture.frame(cloth);
            double peakLoad = 0;
            unsigned retries = 0, flightSteps = 0;
            double sum = 0;
            std::vector<double> times;
            unsigned rejected = 0, maxStatus = 0;
            std::cout << std::setprecision(10);
            for (unsigned i = 0; i < steps; ++i) {
                @autoreleasepool {
                    if (padScene) {
                        auto height = [&](unsigned k) {
                            return scene == "fast-pad" ? (k ? -.02f : .025f)
                                                       : .0165f + .0018f - .0021f * std::min(1.f, float(k) / 40.f);
                        };
                        nccloth::Q start = {.012f, .008f, height(i), .015f},
                                   end = {.012f, .008f, height(i + 1), .015f};
                        ((nccloth::PadMotion *)cloth.pads.contents)[0] = {start, end, end, {friction, 180, 1, 0}};
                    }
                    auto t = std::chrono::steady_clock::now();
                    bool translated = cloth.advance(queue, method == "lbfgs", scene == "rollback" ? 0.f : .0005f,
                                                    scene == "rollback" ? 0.f : .03f);
                    flightSteps += unsigned(translated);
                    auto result = *(Receipt *)cloth.receipt.contents;
                    if (result.status == 32 && !cloth.vertexOnly && scene != "rollback" && iters < 80) {
                        ++retries;
                        cloth.budget(80);
                        auto retry = [queue commandBuffer];
                        cloth.prepare(retry, true, .0005f, .03f);
                        cloth.commit(retry);
                        [retry commit];
                        [retry waitUntilCompleted];
                        if (retry.error)
                            throw std::runtime_error(retry.error.localizedDescription.UTF8String);
                        cloth.budget(iters);
                    }
                    double ms =
                        std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t).count();
                    times.push_back(ms);
                    sum += ms;
                    auto r = *(Receipt *)cloth.receipt.contents;
                    maxStatus |= r.status;
                    if (r.status) {
                        ++rejected;
                        break;
                    }
                    peakLoad = std::max(
                        peakLoad,
                        double(simd_length(((nccloth::PadResult *)cloth.reactions.contents)[0].force.xyz)));
                    capture.frame(cloth);
                }
            }
            capture.finish();
            auto r = *(Receipt *)cloth.receipt.contents;
            const auto x = (const simd_float4 *)cloth.positions.contents;
            float motion = 0, center = 0, mass = 0, support = 0;
            for (unsigned i = 0; i < mesh.rest.size(); ++i) {
                motion = std::max(motion, simd_length(x[i].xyz - original[i].xyz));
                center += x[i].z;
                mass += x[i].w;
                support += cloth.config().material.z * std::max(0.f, cloth.config().material.y - x[i].z);
            }
            double cold = times.front();
            if (times.size() > 1)
                times.erase(times.begin());
            std::sort(times.begin(), times.end());
            double p95 = times[std::ceil(.95 * times.size()) - 1];
            uint64_t hash = 14695981039346656037ULL;
            const auto *bytes = (const uint8_t *)x;
            for (size_t i = 0; i < cloth.positions.length; ++i)
                hash = (hash ^ bytes[i]) * 1099511628211ULL;
            std::cout << "{\"device\":\"" << gpu.device.name.UTF8String << "\",\"scene\":\"" << scene
                      << "\",\"solver\":\"" << method << "\",\"vertices\":" << mesh.rest.size()
                      << ",\"triangles\":" << mesh.triangles << ",\"acceptedSteps\":" << r.steps
                      << ",\"translationSteps\":" << flightSteps << ",\"requestedSteps\":" << steps << ",\"retryCount\":" << retries
                      << ",\"totalSubstepMs\":" << sum << ",\"coldSubstepMs\":" << cold << ",\"peakPadForceN\":" << peakLoad
                      << ",\"rejections\":" << rejected << ",\"failureBits\":" << maxStatus
                      << ",\"initialGradientRmsN\":" << r.initialRms << ",\"finalGradientRmsN\":" << r.rms
                      << ",\"peakMotionM\":" << motion << ",\"meanHeightM\":" << center / mesh.rest.size()
                      << ",\"weightN\":" << mass * 9.81f << ",\"floorSupportN\":" << support
                      << ",\"lastPadVerticalN\":" << ((nccloth::PadResult *)cloth.reactions.contents)[0].force.z
                      << ",\"minHeightM\":" << r.minimumHeight << ",\"p95SubstepMs\":" << p95
                      << ",\"positionHash\":\"" << std::hex << hash << "\"}\n";
            bool negative = scene == "overflow" || scene == "rollback" || scene == "cross" || scene == "fast-pad";
            return negative ? (rejected == 1 && motion == 0 && (scene != "overflow" || (maxStatus & 2u)) ? 0 : 1)
                            : (r.steps == steps && !rejected && motion > 0 ? 0 : 1);
        } catch (const std::exception &e) {
            std::cerr << e.what() << '\n';
            return 2;
        }
    }
}
