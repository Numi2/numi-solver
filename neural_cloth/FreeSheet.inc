// A uniformly translating horizontal sheet keeps every material and
// self-contact coordinate fixed. Certify its rest geometry once, then check the
// actual state, swept floor clearance and implicit residual before each
// synchronous commit.
bool ClothSolver::translateFreeSheet(float absolute, float relative) {
  using namespace nccloth;
  auto x = static_cast<Q *>(positions.contents),
       v = static_cast<Q *>(velocity.contents);
  auto ref = static_cast<const Q *>(initial_[0].contents);
  auto finger = static_cast<const PadMotion *>(pads.contents);
  if (finger[0].properties.z || finger[1].properties.z ||
      (flightChecked_ && flightElastic_.empty()))
    return false;
  float dt = config_.material.x, gravity = config_.world.y, z = x[0].z,
        vz = v[0].z;
  float next = z + dt * (vz + dt * gravity), dz = next - z;
  if (!std::isfinite(next) ||
      std::min(z, next) <= config_.world.x + config_.material.y ||
      std::abs(dz) >= config_.world.z)
    return false;
  auto pins = static_cast<const uint32_t *>(pins_.contents);
  for (unsigned i = 0; i < n_; ++i) {
    if (pins[i] || !std::isfinite(x[i].w) || x[i].w <= 0 ||
        x[i].x != ref[i].x || x[i].y != ref[i].y || x[i].w != ref[i].w ||
        x[i].z != z || v[i].x != 0 || v[i].y != 0 || v[i].z != vz)
      return false;
  }
  if (!flightChecked_) {
    flightChecked_ = true;
    // All feature heights coincide and remain equal. In this plane any piercing
    // overlaps an edge or contains a vertex; reject both, including the skin.
    // Sort projected intervals once so the first real step includes
    // certification.
    struct Feature {
      U ids;
      simd_float2 lo, hi;
    };
    auto feature = [&](unsigned a, unsigned b, unsigned d) {
      return Feature{U{a, b, d, 0},
                     simd_min(x[a].xy, simd_min(x[b].xy, x[d].xy)),
                     simd_max(x[a].xy, simd_max(x[b].xy, x[d].xy))};
    };
    const float skin = config_.material.y + 1.e-6f;
    auto near = [&](const Feature &a, const Feature &b) {
      return a.lo.x <= b.hi.x + skin && a.lo.y <= b.hi.y + skin &&
             b.lo.y <= a.hi.y + skin;
    };
    auto order = [](const Feature &a, const Feature &b) {
      return a.lo.x < b.lo.x;
    };
    std::vector<Feature> faces, segments;
    auto elems = static_cast<const Element *>(elements_.contents);
    auto edge = static_cast<const simd_uint2 *>(edges_.contents);
    for (unsigned j = 0; j < config_.counts.y; ++j) {
      auto id = elems[j].nodes;
      faces.push_back(feature(id.x, id.y, id.z));
    }
    for (unsigned j = 0; j < config_.counts.z; ++j)
      segments.push_back(feature(edge[j].x, edge[j].y, edge[j].y));
    std::sort(faces.begin(), faces.end(), order);
    std::sort(segments.begin(), segments.end(), order);
    for (unsigned a = 0; a < n_; ++a) {
      Feature point = feature(a, a, a);
      for (const auto &b : faces) {
        if (b.lo.x > point.hi.x + skin)
          break;
        auto id = b.ids;
        if (!near(point, b) || a == id.x || a == id.y || a == id.z)
          continue;
        if (!(length(vertexTriangle(x[a].xyz, x[id.x].xyz, x[id.y].xyz,
                                    x[id.z].xyz)
                         .difference) > skin))
          return false;
      }
    }
    for (size_t i = 0; i < segments.size(); ++i) {
      const auto &a = segments[i];
      for (size_t j = i + 1; j < segments.size(); ++j) {
        const auto &b = segments[j];
        if (b.lo.x > a.hi.x + skin)
          break;
        if (!near(a, b) || a.ids.x == b.ids.x || a.ids.x == b.ids.y ||
            a.ids.y == b.ids.x || a.ids.y == b.ids.y)
          continue;
        if (!(length(edgeEdge(x[a.ids.x].xyz, x[a.ids.y].xyz, x[b.ids.x].xyz,
                              x[b.ids.y].xyz)
                         .difference) > skin))
          return false;
      }
    }
    std::vector<Q> elastic(n_, Q{});
    auto elements = static_cast<const Element *>(elements_.contents);
    for (unsigned j = 0; j < config_.counts.w; ++j) {
      Element e = elements[j];
      auto ids = e.nodes;
      bool face = j < config_.counts.y;
      auto term = face ? membrane(e, x[ids.x].xyz, x[ids.y].xyz, x[ids.z].xyz)
                       : bending(e, x[ids.x].xyz, x[ids.y].xyz, x[ids.z].xyz,
                                 x[ids.w].xyz);
      if (!term.valid || !std::isfinite(term.energy))
        return false;
      for (unsigned k = 0; k < (face ? 3u : 4u); ++k)
        elastic[ids[k]].xyz += term.g[k];
      elastic[ids.x].w += term.energy;
    }
    for (const auto &f : elastic)
      if (!(simd_length(f.xyz) < 1.e-6f))
        return false;
    flightElastic_ = std::move(elastic);
  }
  Receipt r{};
  r.minimumHeight = next;
  r.maxMotion = std::abs(dz);
  auto residual = static_cast<Q *>(trialGradient_.contents);
  float deviation = dz - dt * vz;
  double squared = 0;
  for (unsigned i = 0; i < n_; ++i) {
    Q term = flightElastic_[i];
    float m = x[i].w;
    term.z += m * (deviation / (dt * dt) - gravity);
    term.w += .5f * m * deviation * deviation / (dt * dt) - m * gravity * dz;
    residual[i] = term;
    float magnitude = simd_length(term.xyz);
    if (magnitude > r.maxForce) {
      r.maxForce = magnitude;
      r.worstNode = i;
    }
    squared += simd_length_squared(term.xyz);
    r.energy += term.w;
  }
  r.initialRms = r.rms = float(std::sqrt(squared / (3. * n_)));
  if (!std::isfinite(r.energy) ||
      !(r.rms <= absolute + relative * r.initialRms))
    return false;
  r.steps = static_cast<Receipt *>(receipt.contents)->steps + 1;
  auto trial = static_cast<Q *>(candidate.contents);
  for (unsigned i = 0; i < n_; ++i) {
    x[i].z = next;
    trial[i] = x[i];
    v[i] = Q{0, 0, dz / dt, 0};
  }
  if (keepProposalHistory_) {
    memcpy(hist_.gradient.contents, residual, n_ * sizeof(Q));
    memset(hist_.applied.contents, 0, hist_.applied.length);
  }
  memset(reactions.contents, 0, reactions.length);
  *static_cast<uint32_t *>(status_.contents) = 0;
  *static_cast<uint32_t *>(repaired_.contents) = 0;
  *static_cast<float *>(fraction_.contents) = 1;
  *static_cast<Receipt *>(receipt.contents) = r;
  return true;
}
bool ClothSolver::advance(id<MTLCommandQueue> queue, bool numerical,
                          float absolute, float relative) {
  if (!std::isfinite(absolute) || !std::isfinite(relative) || absolute < 0 ||
      relative < 0)
    throw std::runtime_error("Invalid residual tolerance");
  if (!vertexOnly && translateFreeSheet(absolute, relative))
    return true;
  auto cmd = [queue commandBuffer];
  prepare(cmd, numerical, absolute, relative);
  commit(cmd);
  [cmd commit];
  [cmd waitUntilCompleted];
  if (cmd.error)
    throw std::runtime_error(cmd.error.localizedDescription.UTF8String);
  return false;
}
