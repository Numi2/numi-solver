#include "ClothSolver.hpp"
#include <cstring>
namespace nc {
static void copy(Command cmd, std::initializer_list<std::pair<Buffer, Buffer>> pairs) {
    auto blit = [cmd blitCommandEncoder];
    for (auto [a, b] : pairs)
        [blit copyFromBuffer:a sourceOffset:0 toBuffer:b destinationOffset:0 size:a.length];
    [blit endEncoding];
}
template <class T> Buffer upload(Device &gpu, const std::vector<T> &values) {
    return gpu.allocate(sizeof(T) * values.size(), values.data());
}
ClothSolver::ClothSolver(Device &gpu, const Mesh &mesh, const std::string &weights, unsigned iterations, float dt,
                         unsigned pairsPerQuery)
    : gpu_(gpu), net_(gpu, mesh.graph, weights), n_((unsigned)mesh.rest.size()),
      rows_(n_ + (unsigned)mesh.edges.size()) {
    if (!pairsPerQuery || pairsPerQuery > 256 || !std::isfinite(dt) || dt <= 0 || dt > .02f || !iterations ||
        iterations > 128)
        throw std::runtime_error("Invalid cloth integration settings");
    config_ = {{n_, mesh.triangles, (unsigned)mesh.edges.size(), (unsigned)mesh.elements.size()},
               {pairsPerQuery, 384, iterations, 0},
               {dt, .0015f, 180, .5f},
               {0, -9.81f, .010f, 1.e-4f}};
    std::vector<uint32_t> byColor;
    for (unsigned c = 0; c < mesh.colorCount; ++c) {
        colorOffsets_.push_back(unsigned(byColor.size()));
        for (unsigned v = 0; v < n_; ++v)
            if (mesh.colors[v] == c)
                byColor.push_back(v);
    }
    colorOffsets_.push_back(unsigned(byColor.size()));
    colorNodes_ = upload(gpu, byColor);
    colorIndices_ = upload(gpu, colorOffsets_);
    repairDispatch_ = gpu.allocate((mesh.colorCount * 6 + 3) * 4);
    repaired_ = gpu.allocate(4);
    capacity_ = rows_ * config_.limits.x;
    size_t bytes =
        size_t(capacity_) * (sizeof(nccloth::Pair) + 4 + sizeof(nccloth::PairResult)) + size_t(n_) * 384 * 4;
    if (bytes > gpu.device.recommendedMaxWorkingSetSize / 3)
        throw std::runtime_error("Cloth contact workspace exceeds the device working set");
    positions = upload(gpu, mesh.rest);
    velocity = gpu.allocate(n_ * 16);
    candidate = gpu.allocate(n_ * 16);
    receipt = gpu.allocate(sizeof(Receipt));
    elements_ = upload(gpu, mesh.elements);
    edges_ = upload(gpu, mesh.edges);
    offsets_ = upload(gpu, mesh.offsets);
    entries_ = upload(gpu, mesh.entries);
    diagonal_ = gpu.allocate(n_ * 48);
    parts_ = gpu.allocate(mesh.elements.size() * 64);
    packetBounds_ = gpu.allocate(32 * ((mesh.triangles + nccloth::packetWidth - 1) / nccloth::packetWidth +
                                      (mesh.edges.size() + nccloth::packetWidth - 1) / nccloth::packetWidth));
    pairs_ = gpu.allocate(size_t(capacity_) * sizeof(nccloth::Pair));
    counts_ = gpu.allocate(rows_ * 4);
    slots_ = gpu.allocate(capacity_ * 4);
    incidence_ = gpu.allocate(size_t(n_) * config_.limits.y * 4);
    degrees_ = gpu.allocate(n_ * 4);
    total_ = gpu.allocate(16);
    pairResult_ = gpu.allocate(size_t(capacity_) * sizeof(nccloth::PairResult));
    lbS_ = gpu.allocate(n_ * 5 * 16);
    lbY_ = gpu.allocate(n_ * 5 * 16);
    lbCount_ = gpu.allocate(4);
    lbPrev_ = gpu.allocate(n_ * 16);
    newtonArgs_ = gpu.allocate(24);
    newtonState_ = gpu.allocate(64);
    newtonTrial_ = gpu.allocate(n_ * 16);
    newtonGradient_ = gpu.allocate(n_ * 16);
    krylov_ = gpu.allocate(n_ * 64);
    pads = gpu.allocate(2 * sizeof(nccloth::PadMotion));
    reactions = gpu.allocate(2 * sizeof(nccloth::PadResult));
    padParts_ = gpu.allocate(size_t(mesh.triangles) * 6 * 16);
    padWrenches_ = gpu.allocate(size_t(mesh.triangles) * 2 * sizeof(nccloth::PadResult));
    status_ = gpu.allocate(4);
    iter_ = gpu.allocate(64);
    gradient_ = gpu.allocate(n_ * 16);
    trialGradient_ = gpu.allocate(n_ * 16);
    jacobi_ = gpu.allocate(n_ * 16);
    choice_ = gpu.allocate(n_ * 16);
    delta_ = gpu.allocate(n_ * 16);
    fraction_ = gpu.allocate(4);
    before_ = gpu.allocate(n_ * 16);
    oldScale_ = gpu.allocate(16);
    hist_ = net_.newHistory();
    nextHist_ = net_.newHistory();
    for (Buffer b : acceptedState()) {
        checkpoint_.push_back(gpu_.allocate(b.length));
        initial_.push_back(gpu_.allocate(b.length, b.contents));
    }
}
std::array<Buffer, 6> ClothSolver::acceptedState() const {
    return {positions, velocity, hist_.gradient, hist_.applied, hist_.logScale, receipt};
}
void ClothSolver::beginTick(Command cmd, Buffer resetMask, unsigned maskIndex) {
    auto buffers = acceptedState();
    for (unsigned i = 0; i < buffers.size(); ++i) {
        Buffer target = buffers[i];
        gpu_.encode(cmd, "cloth_copy_if", target.length / 4, {initial_[i], target, resetMask}, &maskIndex, 4);
        copy(cmd, {{target, checkpoint_[i]}});
    }
}
void ClothSolver::restoreTickOnFailure(Command cmd) {
    unsigned index = 0;
    auto buffers = acceptedState();
    for (unsigned i = 0; i + 1 < buffers.size(); ++i) {
        Buffer target = buffers[i];
        gpu_.encode(cmd, "cloth_copy_if", target.length / 4, {checkpoint_[i], target, status_}, &index, 4);
    }
    gpu_.encode(cmd, "cloth_restore_count", 1, {checkpoint_.back(), receipt, status_});
}
void ClothSolver::indirect(Command cmd, const char *name, std::initializer_list<Buffer> buffers) {
    auto p = gpu_.pipeline(name);
    auto enc = [cmd computeCommandEncoder];
    [enc setComputePipelineState:p];
    NSUInteger i = 0;
    for (Buffer b : buffers)
        [enc setBuffer:b offset:0 atIndex:i++];
    [enc setBytes:&config_ length:sizeof(config_) atIndex:i];
    [enc dispatchThreadgroupsWithIndirectBuffer:total_
                           indirectBufferOffset:4
                          threadsPerThreadgroup:MTLSizeMake(64, 1, 1)];
    [enc endEncoding];
}
void ClothSolver::buildPairs(Command cmd) {
    gpu_.encode(cmd, "cloth_packet_bounds", packetBounds_.length / 32, {positions, elements_, edges_, packetBounds_},
                &config_, sizeof(config_));
    gpu_.encode(cmd, "cloth_pairs", rows_, {positions, elements_, edges_, pairs_, counts_, status_, packetBounds_}, &config_,
                sizeof(config_));
    gpu_.encode(cmd, "cloth_incidence", 1, {pairs_, counts_, slots_, incidence_, degrees_, total_, status_},
                &config_, sizeof(config_));
}
void ClothSolver::force(Command cmd, Buffer x, Buffer dst) {
    gpu_.encode(cmd, "cloth_elements", config_.counts.w, {x, elements_, parts_, status_}, &config_,
                sizeof(config_));
    gpu_.encode(cmd, "cloth_pad_terms", config_.counts.y, {x, positions, elements_, pads, padParts_, padWrenches_},
                &config_, sizeof(config_));
    indirect(cmd, "cloth_pair_force", {x, positions, pairs_, slots_, total_, pairResult_, status_});
    gpu_.encode(cmd, "cloth_gradient", n_,
                {x, positions, velocity, parts_, offsets_, entries_, degrees_, incidence_, pairResult_, dst,
                 net_.pins, padParts_},
                &config_, sizeof(config_));
    gpu_.encode(cmd, "cloth_stats", 32, {dst, iter_, net_.pins}, &n_, 4, 32);
}
Buffer ClothSolver::prepareContacts(Command cmd) {
    if (assembled) allocateTangent();
    auto receipt = gpu_.allocate(status_.length);
    auto clear = [cmd blitCommandEncoder];
    [clear fillBuffer:status_ range:NSMakeRange(0, status_.length) value:0];
    [clear endEncoding];
    buildPairs(cmd);
    copy(cmd, {{status_, receipt}});
    return receipt;
}
void ClothSolver::prepare(Command cmd, bool numerical, float absRms, float relRms, Buffer preparedContactStatus) {
    if (!std::isfinite(absRms) || !std::isfinite(relRms) || absRms < 0 || relRms < 0)
        throw std::runtime_error("Invalid residual tolerance");
    auto clear = [cmd blitCommandEncoder];
    for (Buffer b : {status_, iter_})
        [clear fillBuffer:b range:NSMakeRange(0, b.length) value:0];
    [clear endEncoding];
    copy(cmd, {{positions, candidate},
               {hist_.gradient, nextHist_.gradient},
               {hist_.applied, nextHist_.applied},
               {hist_.logScale, nextHist_.logScale}});
    if (preparedContactStatus) copy(cmd, {{preparedContactStatus, status_}});
    else buildPairs(cmd);
    gpu_.encode(cmd, "cloth_predict", n_, {velocity, choice_}, &config_, sizeof(config_));
    gpu_.encode(cmd, "cloth_bound", n_, {candidate, positions, choice_, delta_, net_.pins, status_}, &config_,
                sizeof(config_));
    gpu_.encode(cmd, "cloth_one", 1, {fraction_});
    indirect(cmd, "cloth_pair_limit", {candidate, delta_, pairs_, slots_, total_, fraction_});
    gpu_.encode(cmd, "cloth_apply", n_, {candidate, delta_, fraction_});
    force(cmd, candidate, newtonFirst ? trialGradient_ : gradient_);
    simd_float2 threshold = {absRms, relRms};
    if (newtonFirst)
        gpu_.encode(cmd, "cloth_precondition", n_,
                    {candidate, elements_, offsets_, entries_, diagonal_, positions, pads}, &config_, sizeof(config_));
    if (vertexOnly || newtonFirst)
        gpu_.encode(cmd, "cloth_save", 1, {iter_, lbCount_}, &threshold, sizeof(threshold));
    for (unsigned j = 0; !vertexOnly && !newtonFirst && j < config_.limits.z; ++j) {
        if (j % 6 == 0)
            gpu_.encode(cmd, "cloth_precondition", n_,
                        {candidate, elements_, offsets_, entries_, diagonal_, positions, pads}, &config_,
                        sizeof(config_));
        gpu_.encode(cmd, "cloth_save", 1, {iter_, lbCount_}, &threshold, sizeof(threshold));
        copy(cmd, {{candidate, before_}, {nextHist_.logScale, oldScale_}});
        // Use the configured number of learned proposals, then polish the residual
        // with the local numerical model without encoding discarded network evaluations.
        const bool useNumerical = numerical || j >= learnedIterations;
        if (!useNumerical)
            net_.propose(cmd, gradient_, nextHist_);
        simd_uint2 spec = {n_, j};
        gpu_.encode(cmd, "cloth_lbfgs", 32, {gradient_, lbPrev_, delta_, diagonal_, jacobi_, lbS_, lbY_, lbCount_},
                    &spec, sizeof(spec), 32);
        copy(cmd, {{gradient_, lbPrev_}});
        uint32_t baseline = useNumerical;
        gpu_.encode(cmd, "cloth_choice", n_, {net_.proposal, jacobi_, choice_, iter_}, &baseline, 4);
        gpu_.encode(cmd, "cloth_bound", n_, {candidate, positions, choice_, delta_, net_.pins, status_}, &config_,
                    sizeof(config_));
        gpu_.encode(cmd, "cloth_one", 1, {fraction_});
        indirect(cmd, "cloth_pair_limit", {candidate, delta_, pairs_, slots_, total_, fraction_});
        gpu_.encode(cmd, "cloth_apply", n_, {candidate, delta_, fraction_});
        force(cmd, candidate, trialGradient_);
        gpu_.encode(cmd, "cloth_decide", 1, {iter_});
        gpu_.encode(cmd, "cloth_restore_iter", n_,
                    {candidate, before_, delta_, nextHist_.logScale, oldScale_, iter_});
        net_.accept(cmd, gradient_, delta_, nextHist_);
        gpu_.encode(cmd, "cloth_keep_gradient", n_, {trialGradient_, gradient_, iter_});
    }
    if (!newtonFirst) force(cmd, candidate, trialGradient_);
    simd_float4 check = {float(n_), absRms, relRms, 0};
    gpu_.encode(cmd, "cloth_accept_step", 32, {candidate, positions, iter_, status_, receipt, trialGradient_},
                &check, sizeof(check), 32);
    copy(cmd, {{candidate, before_}});
    if (newtonEnabled && !vertexOnly)
        newton(cmd, threshold);
    else {
        auto b = [cmd blitCommandEncoder];
        [b fillBuffer:repaired_ range:NSMakeRange(0, 4) value:0];
        [b endEncoding];
    }
    repair(cmd, repairSweeps, threshold);
    gpu_.encode(cmd, "cloth_repair_history", n_,
                {candidate, before_, trialGradient_, nextHist_.applied, nextHist_.gradient, repaired_});
    force(cmd, candidate, trialGradient_);
    gpu_.encode(cmd, "cloth_sum_reactions", 64, {padWrenches_, reactions}, &config_, sizeof(config_), 32);
    indirect(cmd, "cloth_self_sweep", {positions, candidate, pairs_, slots_, total_, status_});
    validatePads(cmd, pads);
    gpu_.encode(cmd, "cloth_accept_step", 32, {candidate, positions, iter_, status_, receipt, trialGradient_},
                &check, sizeof(check), 32);
}
#include "FreeSheet.inc"
#include "NewtonEncoder.inc"
void ClothSolver::repair(Command cmd, unsigned sweeps, simd_float2 tolerance) {
    unsigned colors = unsigned(colorOffsets_.size() - 1);
    gpu_.encode(cmd, "cloth_repair_setup", 1, {status_, repaired_, repairDispatch_, colorIndices_}, &colors, 4);
    auto solve = gpu_.pipeline("cloth_vertex_descent"), apply = gpu_.pipeline("cloth_color_apply");
    auto enc = [cmd computeCommandEncoder];
    enc.label = @"Colored cloth vertex block descent";
    unsigned j = 0;
    for (Buffer b : {candidate, positions, velocity, elements_, offsets_, entries_, pads, pairs_, slots_,
                     incidence_, degrees_, colorNodes_, net_.pins, choice_, colorNodes_})
        [enc setBuffer:b offset:0 atIndex:j++];
    [enc setBytes:&config_ length:sizeof(config_) atIndex:15];
    [enc setBuffer:repairDispatch_ offset:0 atIndex:17];
    [enc setBuffer:receipt offset:0 atIndex:18];
    [enc setBytes:&tolerance length:sizeof(tolerance) atIndex:19];
    simd_uint2 dim = {colors, n_};
    [enc setBytes:&dim length:8 atIndex:20];
    auto residual = gpu_.pipeline("cloth_vertex_residual"), stop = gpu_.pipeline("cloth_repair_stop");
    for (unsigned s = 0; s < sweeps; ++s) {
        for (unsigned c = 0; c < colors; ++c) {
            simd_uint2 interval = {colorOffsets_[c], colorOffsets_[c + 1] - colorOffsets_[c]};
            [enc setBytes:&interval length:8 atIndex:16];
            [enc setComputePipelineState:solve];
            [enc dispatchThreadgroupsWithIndirectBuffer:repairDispatch_
                                   indirectBufferOffset:c * 24
                                  threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
            [enc memoryBarrierWithScope:MTLBarrierScopeBuffers];
            [enc setComputePipelineState:apply];
            [enc dispatchThreadgroupsWithIndirectBuffer:repairDispatch_
                                   indirectBufferOffset:c * 24 + 12
                                  threadsPerThreadgroup:MTLSizeMake(64, 1, 1)];
            [enc memoryBarrierWithScope:MTLBarrierScopeBuffers];
        }
        if (s % 4 == 3 && s + 1 < sweeps) {
            simd_uint2 all = {0, n_};
            [enc setBytes:&all length:8 atIndex:16];
            [enc setComputePipelineState:residual];
            [enc dispatchThreadgroupsWithIndirectBuffer:repairDispatch_
                                   indirectBufferOffset:colors * 24
                                  threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
            [enc memoryBarrierWithScope:MTLBarrierScopeBuffers];
            [enc setComputePipelineState:stop];
            [enc dispatchThreads:MTLSizeMake(32, 1, 1) threadsPerThreadgroup:MTLSizeMake(32, 1, 1)];
            [enc memoryBarrierWithScope:MTLBarrierScopeBuffers];
        }
    }
    [enc endEncoding];
}
void ClothSolver::validatePads(Command cmd, Buffer actualPads) {
    gpu_.encode(cmd, "cloth_pad_sweep", config_.counts.y, {positions, candidate, elements_, actualPads, status_},
                &config_, sizeof(config_));
}
void ClothSolver::commit(Command cmd) {
    gpu_.encode(cmd, "cloth_commit_step", n_, {candidate, positions, velocity, status_, receipt}, &config_,
                sizeof(config_));
    gpu_.encode(cmd, "cloth_commit_history", n_,
                {nextHist_.gradient, nextHist_.applied, nextHist_.logScale, hist_.gradient, hist_.applied,
                 hist_.logScale, status_});
}
} // namespace nc
