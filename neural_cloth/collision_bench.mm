#include "ClothSolver.hpp"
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
// Conservative contact graphs can contain zero tangents before, between and after
// active corners. Preserve their original SIMD lanes and their order.
static void checkActiveTangentDegrees(Device &gpu) {
  constexpr unsigned nodes=5, width=74;
  std::vector<unsigned> incidence(nodes+width*nodes), degrees{0,5,32,74,74};
  std::vector<PairResult> tangents(width*nodes);
  for (unsigned i=0;i<nodes;++i) {
    incidence[i]=nodes+i*width;
    for (unsigned k=0;k<degrees[i];++k) {
      unsigned pair=i*width+k;
      incidence[incidence[i]+k]=4*pair+(k%4);
      bool active=(i==2 && (k==0 || k==31)) || (i==3 && (k==2 || k==34)) || (i==4 && k==73);
      tangents[pair].slipWeights.x=active?1.f:0.f;
    }
  }
  auto input=gpu.allocate(sizeof(PairResult)*tangents.size(),tangents.data());
  auto corners=gpu.allocate(sizeof(unsigned)*incidence.size(),incidence.data());
  auto degree=gpu.allocate(sizeof(unsigned)*nodes,degrees.data());
  auto output=gpu.allocate(sizeof(unsigned)*nodes);
  auto queue=[gpu.device newCommandQueue];
  auto cmd=[queue commandBuffer];
  gpu.encode(cmd,"cloth_active_tangent_degrees",8*32,{input,corners,degree,output},&nodes,sizeof(nodes));
  [cmd commit]; [cmd waitUntilCompleted];
  const unsigned expected[]={0,0,32,35,74};
  if (cmd.error || !std::equal(expected,expected+nodes,static_cast<const unsigned *>(output.contents)))
    throw std::runtime_error("Incorrect active tangent range");
}
static void checkCornerLists(Device &gpu, unsigned columns) {
  constexpr unsigned nodes = 12, rowLimit = 96, pairCapacity = nodes * rowLimit;
  std::vector<Pair> records(pairCapacity);
  for (unsigned i = 0; i < pairCapacity; ++i)
    records[i].nodes = simd_uint4{0, 1+i%3, 4+i%4, 8+i%4};
  auto pairs = gpu.allocate(records.size()*sizeof(Pair),records.data());
  auto counts = gpu.allocate(nodes*sizeof(unsigned));
  auto slots = gpu.allocate(pairCapacity*sizeof(unsigned));
  auto lists = gpu.allocate((nodes+4*pairCapacity)*sizeof(unsigned));
  auto degrees = gpu.allocate(nodes*sizeof(unsigned)), total = gpu.allocate(4*sizeof(unsigned));
  auto layout = gpu.allocate((nodes+4)*sizeof(unsigned));
  auto cursors = gpu.allocate(columns*nodes*sizeof(unsigned)), status = gpu.allocate(sizeof(unsigned));
  auto queue = [gpu.device newCommandQueue];
  // Reuse the same storage across dense, empty and deliberately insufficient pools.
  for (unsigned test : {0u,1u,2u,3u,0u}) {
    std::vector<std::vector<unsigned>> expected(nodes);
    std::vector<unsigned> expectedSlots;
    for (unsigned row = 0; row < nodes; ++row) {
      unsigned count = test==3 ? unsigned(row==nodes-1) : (test==1 || row%3==0 ? 0 : rowLimit-row);
      static_cast<unsigned *>(counts.contents)[row] = count;
      for (unsigned j=0; j<count; ++j) {
        unsigned slot=row*rowLimit+j,index=expectedSlots.size();
        expectedSlots.push_back(slot);
        for (unsigned k=0; k<4; ++k) expected[records[slot].nodes[k]].push_back(4*index+k);
      }
    }
    Config config{};
    config.counts.x=nodes;
    config.limits.x=rowLimit;
    config.limits.y=test==2 ? 4 : 4*pairCapacity;
    *static_cast<unsigned *>(status.contents)=0;
    auto cmd=[queue commandBuffer];
    if (columns>32)
      gpu.encode(cmd,"cloth_pair_layout",32,{counts,layout,status},&config,sizeof(config),32);
    encodeContactIncidence(gpu,cmd,config,{pairs,counts,slots,lists,degrees,total,status,cursors,layout},columns);
    [cmd commit]; [cmd waitUntilCompleted];
    auto sizes=static_cast<const unsigned *>(degrees.contents);
    auto indices=static_cast<const unsigned *>(lists.contents);
    auto dispatch=static_cast<const unsigned *>(total.contents);
    unsigned failure=*static_cast<const unsigned *>(status.contents);
    if (cmd.error || failure!=(test==2 ? 4u : 0u) ||
        dispatch[0]!=(test==2 ? 0u : expectedSlots.size()) ||
        dispatch[1]!=(dispatch[0]+63)/64 || dispatch[2]!=1 || dispatch[3]!=1)
      throw std::runtime_error("Unexpected cloth corner-list status or dispatch size");
    if (test!=2 && !std::equal(expectedSlots.begin(),expectedSlots.end(),static_cast<const unsigned *>(slots.contents)))
      throw std::runtime_error("Contact pair order changed");
    unsigned next = nodes;
    for (unsigned node=0; node<nodes; ++node) {
      unsigned size=test==2 ? 0u : expected[node].size();
      if (sizes[node]!=size || (size && (indices[node]!=next ||
          !std::equal(expected[node].begin(),expected[node].end(),indices+next))))
        throw std::runtime_error("Incorrect ordered contact corners");
      next+=size;
    }
  }
}
static void checkPackedPairs(Device &gpu, Config c, Buffer x, Buffer faces, Buffer edges, Buffer boxes,
                             const std::vector<unsigned> &referenceCounts, const std::vector<Pair> &reference) {
  const unsigned rows = referenceCounts.size(), nodes = c.counts.x;
  const unsigned average = (reference.size()+rows-1)/rows;
  if (!average || *std::max_element(referenceCounts.begin(),referenceCounts.end())<=average) return;
  auto queue = [gpu.device newCommandQueue];
  for (unsigned budget : {average, average-1}) {
    if (!budget) continue;
    const unsigned capacity=rows*budget;
    c.limits={budget,4*capacity,c.limits.z,2};
    auto pairs=gpu.allocate(size_t(capacity)*sizeof(Pair)), counts=gpu.allocate(rows*4);
    auto layout=gpu.allocate((rows+4)*4), status=gpu.allocate(4);
    auto slots=gpu.allocate(capacity*4), lists=gpu.allocate((nodes+4*capacity)*4);
    auto degrees=gpu.allocate(nodes*4), total=gpu.allocate(16), cursors=gpu.allocate(nodes*256*4);
    auto cmd=[queue commandBuffer];
    gpu.encode(cmd,"cloth_pairs",size_t(rows)*32,{x,faces,edges,pairs,counts,status,boxes},&c,sizeof(c));
    gpu.encode(cmd,"cloth_pair_layout",32,{counts,layout,status},&c,sizeof(c),32);
    auto enc=[cmd computeCommandEncoder];
    [enc setComputePipelineState:gpu.pipeline("cloth_pairs_packed")];
    unsigned index=0;
    for (Buffer b : {x,faces,edges,pairs,counts,status,boxes,layout}) [enc setBuffer:b offset:0 atIndex:index++];
    [enc setBytes:&c length:sizeof(c) atIndex:index];
    [enc dispatchThreadgroupsWithIndirectBuffer:layout indirectBufferOffset:0 threadsPerThreadgroup:MTLSizeMake(32,1,1)];
    [enc endEncoding];
    encodeContactIncidence(gpu,cmd,c,{pairs,counts,slots,lists,degrees,total,status,cursors,layout},256);
    [cmd commit]; [cmd waitUntilCompleted];
    const bool full=reference.size()>capacity;
    if (cmd.error || static_cast<const unsigned *>(layout.contents)[3]!=(full ? 2u : 1u) ||
        *static_cast<const unsigned *>(status.contents)!=(full ? 2u : 0u) ||
        *static_cast<const unsigned *>(total.contents)!=(full ? 0u : reference.size()))
      throw std::runtime_error("Incorrect pooled contact capacity decision");
    if (!full) {
      const auto records=static_cast<const Pair *>(pairs.contents);
      const auto ordered=static_cast<const unsigned *>(slots.contents);
      std::vector<std::vector<unsigned>> expected(nodes);
      for (unsigned i=0;i<reference.size();++i)
        for (unsigned corner=0;corner<4;++corner)
          expected[reference[i].nodes[corner]].push_back(4*i+corner);
      auto sizes=static_cast<const unsigned *>(degrees.contents);
      auto list=static_cast<const unsigned *>(lists.contents);
      unsigned next=nodes;
      for (unsigned node=0;node<nodes;++node) {
        if (sizes[node]!=expected[node].size() || (sizes[node] && (list[node]!=next ||
            !std::equal(expected[node].begin(),expected[node].end(),list+next))))
          throw std::runtime_error("Packed contact corners differ from the ordered reference");
        next+=sizes[node];
      }
      unsigned k=0;
      for (unsigned row=0; row<rows; ++row) {
        for (unsigned j=0; j<referenceCounts[row]; ++j,++k) {
          if (ordered[k]!=k || records[k].vertexTriangle!=unsigned(row<nodes) || !samePair(reference[k],records[k]))
            throw std::runtime_error("Packed contact geometry or feature type differs from its query row");
        }
      }
    }
  }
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
  if (!refStatus) checkPackedPairs(gpu,c,x,faces,edges,boxes,refCounts,refPairs);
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
      checkActiveTangentDegrees(gpu);
      for (unsigned columns : {32u,64u,448u,512u}) checkCornerLists(gpu,columns);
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
