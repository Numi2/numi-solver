#include "ClothSolver.hpp"
#include <iostream>
using namespace nc;
int main(int argc, char **argv) {
  @autoreleasepool {
    try {
      if (argc != 3)
        throw std::runtime_error(
            "Expected Metal library and optimizer checkpoint");
      Device gpu(MTLCreateSystemDefaultDevice(), @(argv[1]));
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
