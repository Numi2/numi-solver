#include "ClothSolver.hpp"
#include <iostream>
#include <cstring>
using namespace nc;
// The fixed tangent solver must keep the same accepted state without the neural
// weights and per-vertex proposal storage used by the configurable solver.
static void verifyFixedTangent(id<MTLDevice> metal, NSString *library, const char *weights) {
  Device generalDevice(metal, library), fixedDevice(metal, library);
  auto mesh = square(11, .4f, {});
  ClothSolver general(generalDevice, mesh, weights, 4, 1.f / 300);
  general.useFixedTangentMode();
  ClothSolver fixed(fixedDevice, mesh, weights, 4, 1.f / 300, 96, ProposalMode::fixedTangent);
  if (@available(macOS 15.0, iOS 18.0, *)) {
    if (generalDevice.residency && fixedDevice.residency) {
      [generalDevice.residency commit];
      [fixedDevice.residency commit];
      // The checkpoint alone contains 113,574 single-precision weights.
      if (generalDevice.residency.allocatedSize < fixedDevice.residency.allocatedSize + 113574 * sizeof(float))
        throw std::runtime_error("Fixed tangent retained the proposal workspace");
    }
  }
  auto queue = [metal newCommandQueue];
  for (bool disturb : {false, true}) {
    if (disturb) {
      static_cast<simd_float4 *>(general.positions.contents)[0].z += .001f;
      static_cast<simd_float4 *>(fixed.positions.contents)[0].z += .001f;
    }
    bool translated = general.advance(queue, false, .0005f, .03f);
    if (fixed.advance(queue, false, .0005f, .03f) != translated || translated == disturb)
      throw std::runtime_error("Fixed tangent selected a different integration path");
    for (auto [a, b] : {std::pair<Buffer, Buffer>{general.positions, fixed.positions},
                        {general.velocity, fixed.velocity}, {general.reactions, fixed.reactions},
                        {general.receipt, fixed.receipt}}) {
      if (a.length != b.length || std::memcmp(a.contents, b.contents, a.length))
        throw std::runtime_error("Fixed tangent changed the accepted state");
    }
    if (static_cast<Receipt *>(fixed.receipt.contents)->status)
      throw std::runtime_error("Fixed tangent failed the reference step");
  }
}
int main(int argc, char **argv) {
  @autoreleasepool {
    try {
      if (argc != 3)
        throw std::runtime_error(
            "Expected Metal library and optimizer checkpoint");
      Device gpu(MTLCreateSystemDefaultDevice(), @(argv[1]));
      verifyFixedTangent(gpu.device, @(argv[1]), argv[2]);
      auto queue = [gpu.device newCommandQueue];
      for (std::string scene : {"clear", "disturbed", "moving", "pad", "floor",
                                "pinned", "strained", "cross"}) {
        auto mesh = square(5, .4f, {}, scene == "pinned");
        if (scene == "strained")
          for (auto &point : mesh.rest)
            point.x *= 1.1f;
        if (scene == "cross")
          mesh.rest.back().xyz = mesh.rest.front().xyz;
        ClothSolver c(gpu, mesh, argv[2], 4, 1.f / 300);
        if (scene == "disturbed" || scene == "moving" || scene == "pad" ||
            scene == "floor") {
          if (!c.advance(queue, false, .0005f, .03f))
            throw std::runtime_error("Missing initial certificate");
          auto x = static_cast<simd_float4 *>(c.positions.contents);
          if (scene == "disturbed")
            x[7].x += .002f;
          if (scene == "moving")
            static_cast<simd_float4 *>(c.velocity.contents)[3].x = .01f;
          if (scene == "pad")
            static_cast<nccloth::PadMotion *>(c.pads.contents)[0] = {
                {0, 0, 1, .01f}, {0, 0, 1, .01f}, {}, {.5f, 180, 1, 0}};
          if (scene == "floor")
            for (unsigned i = 0; i < mesh.rest.size(); ++i)
              x[i].z = .00151f;
        }
        bool flight = c.advance(queue, false, .0005f, .03f);
        auto receipt = *static_cast<const Receipt *>(c.receipt.contents);
        if (flight != (scene == "clear") ||
            (scene == "cross" && receipt.status == 0))
          throw std::runtime_error("Incorrect translation admission: " + scene);
      }
      std::cout << "Certified clear translation and rejected seven ineligible "
                   "states\n";
      return 0;
    } catch (const std::exception &e) {
      std::cerr << e.what() << '\n';
      return 1;
    }
  }
}
