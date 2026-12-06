#pragma once
#include <fstream>
#include <iomanip>
#include <iostream>
#include <sstream>
// Evaluate a calibrated through-thickness contact law on a flat, fully covered
// platen.
inline int runPlaten(int argc, char **argv) {
  using namespace nc;
  if (argc < 6)
    throw std::runtime_error(
        "usage: numi-cloth --platen library profile.tsv diameter_m gap_m ...");
  auto positive = [](const char *s) {
    char *end;
    float v = strtof(s, &end);
    if (end == s || *end || !std::isfinite(v) || v <= 0)
      throw std::runtime_error("Expected positive SI length");
    return v;
  };
  std::ifstream file(argv[3]);
  if (!file)
    throw std::runtime_error("Cannot open compression calibration");
  std::vector<simd_float2> knots;
  std::string line;
  while (std::getline(file, line)) {
    if (line.empty() || line[0] == '#')
      continue;
    std::istringstream row(line);
    float h, p;
    std::string extra;
    if (!(row >> h >> p) || (row >> extra) || !std::isfinite(h) ||
        !std::isfinite(p) || h <= 0 || p < 0 ||
        (!knots.empty() && (h >= knots.back().x || p <= knots.back().y)))
      throw std::runtime_error(
          "Invalid thickness/pressure calibration (metres and pascals)");
    knots.push_back(simd_float2{h, p});
  }
  if (knots.size() < 2)
    throw std::runtime_error("Need at least two compression knots");
  float radius = .5f * positive(argv[4]),
        area = 3.14159265358979323846f * radius * radius;
  std::vector<float> gaps;
  for (int i = 5; i < argc; ++i) {
    float h = positive(argv[i]);
    if (h > knots.front().x || h < knots.back().x)
      throw std::runtime_error("Thickness outside measured material range");
    gaps.push_back(h);
  }
  Device gpu(MTLCreateSystemDefaultDevice(), @(argv[2]));
  auto curve = gpu.allocate(knots.size() * sizeof(simd_float2), knots.data());
  auto gap = gpu.allocate(gaps.size() * sizeof(float), gaps.data()),
       loads = gpu.allocate(gaps.size() * sizeof(float));
  auto queue = [gpu.device newCommandQueue];
  auto cmd = [queue commandBuffer];
  simd_float2 spec = {float(knots.size()), area};
  gpu.encode(cmd, "cloth_platen_load", gaps.size(), {curve, gap, loads}, &spec,
             sizeof(spec));
  [cmd commit];
  [cmd waitUntilCompleted];
  if (cmd.error)
    throw std::runtime_error(cmd.error.localizedDescription.UTF8String);
  std::cout << std::setprecision(10) << "{\"areaM2\":" << area
            << ",\"loadsN\":[";
  auto f = static_cast<const float *>(loads.contents);
  for (size_t i = 0; i < gaps.size(); ++i)
    std::cout << (i ? "," : "") << f[i];
  std::cout << "]}\n";
  return 0;
}
