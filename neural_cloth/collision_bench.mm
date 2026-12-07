#include "ClothMesh.hpp"
#include <cstring>
#include <iomanip>
#include <iostream>
#include <memory>
using namespace nc;
using namespace nccloth;
static bool samePair(const Pair &a, const Pair &b) {
  return !memcmp(&a.nodes, &b.nodes, sizeof(a.nodes)) &&
         !memcmp(&a.weights, &b.weights, sizeof(a.weights)) &&
         !memcmp(&a.normalPrior, &b.normalPrior, sizeof(a.normalPrior)) &&
         a.strength == b.strength;
}
static void compare(Device &gpu, Device *previous, const Mesh &m, const char *scene,
                    unsigned side, unsigned limit) {
  unsigned n = m.rest.size(), e = m.edges.size(), rows = n + e,
           blocks = (m.triangles + packetWidth - 1) / packetWidth +
                    (e + packetWidth - 1) / packetWidth;
  Config c = {{n, m.triangles, e, unsigned(m.elements.size())},
              {limit, 384, 4, 0},
              {.005f, .0015f, 180, .5f},
              {0, -9.81f, .01f, .0001f}};
  auto x = gpu.allocate(n * 16, m.rest.data()),
       faces =
           gpu.allocate(m.elements.size() * sizeof(Element), m.elements.data());
  auto edges = gpu.allocate(e * sizeof(simd_uint2), m.edges.data()),
       pairs = gpu.allocate(size_t(rows) * limit * sizeof(Pair));
  auto counts = gpu.allocate(rows * 4), status = gpu.allocate(4),
       boxes = gpu.allocate(blocks * 32);
  auto queue = [gpu.device newCommandQueue];
  std::vector<unsigned> refCounts;
  std::vector<Pair> refPairs;
  unsigned refStatus = 0;
  enum { exhaustive, grouped, previousGrouped };
  const unsigned modes = previous ? 3 : 2;
  std::array<std::vector<double>, 3> times;
  for (unsigned repeat = 0; repeat < 10; ++repeat)
    for (unsigned turn = 0; turn < modes; ++turn) {
      unsigned mode = (turn + repeat) % modes;
      bool full = mode == exhaustive;
      Device &engine = previous && mode != grouped ? *previous : gpu;
      c.limits.w = full;
      *static_cast<unsigned *>(status.contents) = 0;
      auto cmd = [queue commandBuffer];
      if (!full)
        engine.encode(cmd, "cloth_packet_bounds", blocks, {x, faces, edges, boxes},
                   &c, sizeof(c));
      engine.encode(cmd, "cloth_pairs", size_t(rows) * 32,
                 {x, faces, edges, pairs, counts, status, boxes}, &c,
                 sizeof(c));
      [cmd commit];
      [cmd waitUntilCompleted];
      if (cmd.error)
        throw std::runtime_error(cmd.error.localizedDescription.UTF8String);
      if (repeat)
        times[mode].push_back(1000. * (cmd.GPUEndTime - cmd.GPUStartTime));
      auto rowCounts = static_cast<const unsigned *>(counts.contents);
      auto records = static_cast<const Pair *>(pairs.contents);
      std::vector<Pair> active;
      for (unsigned r = 0; r < rows; ++r)
        for (unsigned k = 0; k < rowCounts[r]; ++k)
          active.push_back(records[size_t(r) * limit + k]);
      unsigned bits = *static_cast<unsigned *>(status.contents);
      if (!repeat && !turn) {
        refCounts.assign(rowCounts, rowCounts + rows);
        refPairs = active;
        refStatus = bits;
      } else if (!std::equal(refCounts.begin(), refCounts.end(), rowCounts) ||
                 refPairs.size() != active.size() ||
                 !std::equal(refPairs.begin(), refPairs.end(), active.begin(), samePair) ||
                 bits != refStatus)
        throw std::runtime_error("Exhaustive and packet scans disagree");
    }
  if ((std::string(scene) == "overflow" && !(refStatus & 2)) ||
      (std::string(scene) == "intersecting" && !(refStatus & 8)))
    throw std::runtime_error("Expected contact rejection was absent");
  for (auto &v : times)
    std::sort(v.begin(), v.end());
  std::cout << "{\"scene\":\"" << scene << "\",\"side\":" << side
            << ",\"pairs\":" << refPairs.size() << ",\"status\":" << refStatus
            << ",\"exhaustiveMs\":" << times[exhaustive][4]
            << ",\"packetMs\":" << times[grouped][4]
            << ",\"speedup\":" << times[exhaustive][4] / times[grouped][4];
  if (previous)
    std::cout << ",\"previousPacketMs\":" << times[previousGrouped][4]
              << ",\"previousPacketSpeedup\":" << times[previousGrouped][4] / times[grouped][4];
  std::cout << "}\n";
}
int main(int argc, char **argv) {
  @autoreleasepool {
    try {
      if (argc != 3 && argc != 4)
        throw std::runtime_error("usage: numi-cloth-collisions library side [reference-library]");
      unsigned side = std::stoul(argv[2]);
      if (side < 3 || side > 48)
        throw std::runtime_error("Invalid mesh size");
      Device gpu(MTLCreateSystemDefaultDevice(), @(argv[1]));
      std::unique_ptr<Device> previous;
      if (argc == 4)
        previous = std::make_unique<Device>(gpu.device, @(argv[3]));
      auto sheet = square(side, .4f, {});
      compare(gpu, previous.get(), sheet, "flat", side, 96);
      auto layers = stackedSheets(side, .4f, {});
      compare(gpu, previous.get(), layers, "layers", side, 96);
      for (auto &v : sheet.rest)
        if (v.y < 0) {
          v.z -= .12f * v.y;
          v.y = -.99277f * v.y;
        }
      compare(gpu, previous.get(), sheet, "fold", side, 96);
      if (side >= 32)
        compare(gpu, previous.get(), layers, "layers-capacity256", side, 256);
      compare(gpu, previous.get(), layers, "overflow", side, 1);
      if (side == 11) {
        layers.rest[side * side].xyz = layers.rest[0].xyz;
        compare(gpu, previous.get(), layers, "intersecting", side, 96);
      }
      return 0;
    } catch (const std::exception &e) {
      std::cerr << e.what() << '\n';
      return 1;
    }
  }
}
