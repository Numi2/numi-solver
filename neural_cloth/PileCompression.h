#pragma once
#include "ClothEnergy.h"
namespace nccloth {
// Interpolate pressure in inverse-cubic thickness (Van Wyk compression).
// Input knots are increasing in compression. Callers enforce the calibrated
// domain.
inline float pilePressure(float gap, float thick, float p0, float thin,
                          float p1) {
  float a = thick / gap, b = thick / thin;
  float fraction = (a * a * a - 1.f) / (b * b * b - 1.f);
  return p0 + fraction * (p1 - p0);
}
} // namespace nccloth
