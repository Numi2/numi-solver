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
                         unsigned pairsPerQuery, ProposalMode mode, FrictionLaw frictionLaw)
    : gpu_(gpu), n_((unsigned)mesh.rest.size()),
      rows_(n_ + (unsigned)mesh.edges.size()) {
    if (!pairsPerQuery || pairsPerQuery > 256 || !std::isfinite(dt) || dt <= 0 || dt > .02f || !iterations ||
        iterations > 128)
        throw std::runtime_error("Invalid cloth integration settings");
    if (mode == ProposalMode::fixedTangent) {
        useFixedTangentMode();
        mesh.graph.validate();
        Optimizer::validateCheckpoint(weights);
        pins_ = upload(gpu, mesh.graph.pins);
    } else {
        net_.emplace(gpu, mesh.graph, weights);
        pins_ = net_->pins;
    }
    config_ = {{n_, mesh.triangles, (unsigned)mesh.edges.size(), (unsigned)mesh.elements.size()},
               {pairsPerQuery, 0, iterations, 0},
               {dt, .0015f, 180, .5f},
               {0, -9.81f, .010f, 1.e-4f}};
    // world.w smooths tangential slip in metres. Scale that distance with dt
    // to preserve a 0.02 m/s transition speed at all temporal resolutions.
    // The authored 5 ms step retains its original floating-point coefficient.
    if (frictionLaw == FrictionLaw::fixedSpeed && dt != .005f)
        config_.world.w = dt * .02f;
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
    motionEpoch_ = gpu.allocate(n_ * sizeof(uint32_t));
    stableEpoch_ = gpu.allocate(n_ * sizeof(uint32_t));
    repairDispatch_ = gpu.allocate((mesh.colorCount * 6 + 3) * 4);
    repaired_ = gpu.allocate(4);
    const size_t pairCapacity = size_t(rows_) * pairsPerQuery;
    if (pairCapacity > (UINT32_MAX - n_) / 4u)
        throw std::runtime_error("Cloth contact indices exceed the device index range");
    capacity_ = static_cast<unsigned>(pairCapacity);
    config_.limits.y = 4u * capacity_;
    // One offset per vertex and four ordered corner references per admitted pair.
    const size_t incidenceWords = size_t(n_) + config_.limits.y;
    // Keep the compact path on small sheets. Extra columns fit within four MiB of scratch.
    incidenceColumns_ = n_ < 256 ? 32 : std::clamp((1u<<20)/n_/32u,1u,16u)*32u;
    const size_t bytes = pairCapacity * (sizeof(nccloth::Pair) + sizeof(uint32_t) + sizeof(nccloth::PairResult))
                       + (incidenceWords + (1u + incidenceColumns_) * size_t(n_)) * sizeof(uint32_t);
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
    incidence_ = gpu.allocate(incidenceWords * sizeof(uint32_t));
    degrees_ = gpu.allocate(n_ * 4);
    cornerCursors_ = gpu.allocate(size_t(n_) * incidenceColumns_ * sizeof(uint32_t));
    total_ = gpu.allocate(16);
    pairResult_ = gpu.allocate(size_t(capacity_) * sizeof(nccloth::PairResult));
    lbCount_ = gpu.allocate(4);
    newtonArgs_ = gpu.allocate(11 * 3 * sizeof(uint32_t));
    newtonState_ = gpu.allocate(64);
    newtonTrial_ = gpu.allocate(n_ * 16);
    newtonGradient_ = gpu.allocate(n_ * 16);
    krylov_ = gpu.allocate(n_ * 64);
    lastTangentPosition_ = gpu.allocate(positions.length);
    pads = gpu.allocate(2 * sizeof(nccloth::PadMotion));
    reactions = gpu.allocate(2 * sizeof(nccloth::PadResult));
    padMask_ = gpu.allocate(mesh.triangles * sizeof(nccloth::PadCandidates));
    padParts_ = gpu.allocate(size_t(mesh.triangles) * 6 * 16);
    padWrenches_ = gpu.allocate(size_t(mesh.triangles) * 2 * sizeof(nccloth::PadResult));
    status_ = gpu.allocate(4);
    iter_ = gpu.allocate(64);
    gradient_ = gpu.allocate(n_ * 16);
    trialGradient_ = gpu.allocate(n_ * 16);
    choice_ = gpu.allocate(n_ * 16);
    delta_ = gpu.allocate(n_ * 16);
    fraction_ = gpu.allocate(4);
    if (net_) {
        lbS_ = gpu.allocate(n_ * 5 * 16);
        lbY_ = gpu.allocate(n_ * 5 * 16);
        lbPrev_ = gpu.allocate(n_ * 16);
        jacobi_ = gpu.allocate(n_ * 16);
        before_ = gpu.allocate(n_ * 16);
        oldScale_ = gpu.allocate(16);
        hist_ = net_->newHistory();
        nextHist_ = net_->newHistory();
    }
    for (Buffer b : acceptedState()) {
        if (!b) continue;
        checkpoint_.push_back(gpu_.allocate(b.length));
        initial_.push_back(gpu_.allocate(b.length, b.contents));
    }
}
std::array<Buffer, 6> ClothSolver::acceptedState() const {
    return {positions, velocity, hist_.gradient, hist_.applied, hist_.logScale, receipt};
}
void ClothSolver::beginTick(Command cmd, Buffer resetMask, unsigned maskIndex) {
    if (!keepProposalHistory_) {
        gpu_.encode(cmd, "cloth_checkpoint_physical", n_, {positions, velocity, receipt, initial_[0], initial_[1],
                    initial_.back(), checkpoint_[0], checkpoint_[1], checkpoint_.back(), resetMask}, &maskIndex, 4);
        return;
    }
    auto buffers = acceptedState();
    for (unsigned i = 0; i < buffers.size(); ++i) {
        Buffer target = buffers[i];
        gpu_.encode(cmd, "cloth_copy_if", target.length / 4, {initial_[i], target, resetMask}, &maskIndex, 4);
        copy(cmd, {{target, checkpoint_[i]}});
    }
}
void ClothSolver::restoreTickOnFailure(Command cmd) {
    if (!keepProposalHistory_) {
        gpu_.encode(cmd, "cloth_restore_physical", n_, {positions, velocity, receipt, checkpoint_[0],
                    checkpoint_[1], checkpoint_.back(), status_});
        return;
    }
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
void encodeContactIncidence(Device &gpu, Command cmd, const nccloth::Config &config,
                            const IncidenceBuffers &buffers, unsigned columns) {
    const auto &[pairs,counts,slots,incidence,degrees,total,status,cursors,layout] = buffers;
    if (columns==32) {
        gpu.encode(cmd,"cloth_incidence",32,{pairs,counts,slots,incidence,degrees,total,status,cursors,layout},
                   &config,sizeof(config),32);
        return;
    }
    const unsigned nodes=config.counts.x;
    gpu.encode(cmd,"cloth_incidence_slots",nodes+config.counts.z,{counts,layout,slots,total},&config,sizeof(config));
    auto clear=[cmd blitCommandEncoder];
    [clear fillBuffer:cursors range:NSMakeRange(0,cursors.length) value:0];
    [clear endEncoding];
    simd_uint2 rangeMode={columns,0};
    gpu.encode(cmd,"cloth_incidence_ranges",columns,{pairs,slots,total,cursors,incidence},&rangeMode,sizeof(rangeMode),32);
    gpu.encode(cmd,"cloth_incidence_prefix",size_t(nodes)*32,{cursors,degrees},&columns,sizeof(columns));
    gpu.encode(cmd,"cloth_incidence_offsets",32,{degrees,incidence},&nodes,sizeof(nodes),32);
    rangeMode.y=1;
    gpu.encode(cmd,"cloth_incidence_ranges",columns,{pairs,slots,total,cursors,incidence},&rangeMode,sizeof(rangeMode),32);
}
void ClothSolver::buildPairs(Command cmd) {
    gpu_.encode(cmd, "cloth_packet_bounds", packetBounds_.length / 32, {positions, elements_, edges_, packetBounds_},
                &config_, sizeof(config_));
    gpu_.encode(cmd, "cloth_pairs", size_t(rows_) * 32, {positions, elements_, edges_, pairs_, counts_, status_, packetBounds_}, &config_,
                sizeof(config_));
    if ((config_.limits.w & 2u) || incidenceColumns_>32) {
        if (!pairLayout_) pairLayout_ = gpu_.allocate((size_t(rows_)+4)*sizeof(uint32_t));
        gpu_.encode(cmd,"cloth_pair_layout",32,{counts_,pairLayout_,status_},&config_,sizeof(config_),32);
        auto enc=[cmd computeCommandEncoder];
        [enc setComputePipelineState:gpu_.pipeline("cloth_pairs_packed")];
        unsigned index=0;
        for (Buffer b : {positions,elements_,edges_,pairs_,counts_,status_,packetBounds_,pairLayout_})
            [enc setBuffer:b offset:0 atIndex:index++];
        [enc setBytes:&config_ length:sizeof(config_) atIndex:index];
        [enc dispatchThreadgroupsWithIndirectBuffer:pairLayout_ indirectBufferOffset:0 threadsPerThreadgroup:MTLSizeMake(32,1,1)];
        [enc endEncoding];
    }
    encodeContactIncidence(gpu_,cmd,config_,{pairs_,counts_,slots_,incidence_,degrees_,total_,status_,
                                           cornerCursors_,pairLayout_ ?: counts_},incidenceColumns_);
}
void ClothSolver::precondition(Command cmd, unsigned mode) {
    auto enc = [cmd computeCommandEncoder];
    [enc setComputePipelineState:gpu_.pipeline("cloth_precondition")];
    unsigned index=0;
    for (Buffer b : {candidate, elements_, offsets_, entries_, diagonal_, positions, pads, padMask_})
        [enc setBuffer:b offset:0 atIndex:index++];
    [enc setBytes:&config_ length:sizeof(config_) atIndex:8];
    [enc setBuffer:(initialLinearization_ ?: positions) offset:0 atIndex:9];
    [enc setBytes:&mode length:sizeof(mode) atIndex:10];
    [enc dispatchThreads:MTLSizeMake(n_,1,1) threadsPerThreadgroup:MTLSizeMake(n_<=256?32:128,1,1)];
    [enc endEncoding];
}
void ClothSolver::elasticTerms(Command cmd, Buffer x, unsigned mode) {
    auto enc = [cmd computeCommandEncoder];
    [enc setComputePipelineState:gpu_.pipeline("cloth_elements")];
    unsigned index=0;
    Buffer error=mode==1?initialElementStatus_:status_;
    for (Buffer b : {x,elements_,parts_,error,positions,pads,padParts_,padWrenches_,padMask_})
        [enc setBuffer:b offset:0 atIndex:index++];
    [enc setBytes:&config_ length:sizeof(config_) atIndex:9];
    [enc setBuffer:(initialLinearization_ ?: positions) offset:0 atIndex:10];
    [enc setBytes:&mode length:sizeof(mode) atIndex:11];
    [enc setBuffer:(initialElementStatus_ ?: status_) offset:0 atIndex:12];
    [enc dispatchThreads:MTLSizeMake(config_.counts.w,1,1) threadsPerThreadgroup:MTLSizeMake(n_<=256?32:128,1,1)];
    [enc endEncoding];
}
void ClothSolver::force(Command cmd, Buffer x, Buffer dst) {
    elasticTerms(cmd,x,initialLinearization_ ? 2u : 0u);
    indirect(cmd, "cloth_pair_force", {x, positions, pairs_, slots_, total_, pairResult_, status_});
    gpu_.encode(cmd, "cloth_gradient", n_,
                {x, positions, velocity, parts_, offsets_, entries_, degrees_, incidence_, pairResult_, dst,
                 pins_, padParts_},
                &config_, sizeof(config_), n_ <= 256 ? 32 : 128);
    gpu_.encode(cmd, "cloth_stats", 32, {dst, iter_, pins_}, &n_, 4, 32);
}
void ClothSolver::encodePredictor(Command cmd) {
    gpu_.encode(cmd, "cloth_inertial_direction", n_, {positions,velocity,candidate,delta_,pins_,status_,fraction_},
                &config_,sizeof(config_));
    indirect(cmd, "cloth_pair_limit", {candidate, delta_, pairs_, slots_, total_, fraction_});
    gpu_.encode(cmd, "cloth_apply", n_, {candidate, delta_, fraction_});
}
Buffer ClothSolver::prepareContacts(Command cmd) {
    if (assembled) allocateTangent();
    if (!keepProposalHistory_ && gpu_.pipeline("cloth_vertex_descent_parallel").maxTotalThreadsPerThreadgroup>=224)
        prepareRepairCommands(repairSweeps);
    auto receipt = gpu_.allocate(status_.length);
    auto clear = [cmd blitCommandEncoder];
    [clear fillBuffer:status_ range:NSMakeRange(0, status_.length) value:0];
    [clear endEncoding];
    buildPairs(cmd);
    copy(cmd, {{status_, receipt}});
    if (assembled && newtonFirst) {
        // Only the elastic tangent at the inertial predictor is prepared.
        // Live pad forces, nonlinear iterations and all accepted state await the control.
        initialLinearization_ = gpu_.allocate(positions.length);
        encodePredictor(cmd);
        copy(cmd, {{candidate, initialLinearization_}});
        uint32_t clean=0;
        initialElementStatus_ = gpu_.allocate(sizeof(clean), &clean);
        elasticTerms(cmd,candidate,1);
        precondition(cmd,1);
        auto enc = [cmd computeCommandEncoder];
        auto pipeline = gpu_.pipeline("cloth_tangent_build");
        [enc setComputePipelineState:pipeline];
        unsigned index = 0;
        for (Buffer b : {candidate, positions, elements_, pads, tangent_, newtonState_})
            [enc setBuffer:b offset:0 atIndex:index++];
        [enc setBytes:&config_ length:sizeof(config_) atIndex:6];
        [enc setBuffer:padMask_ offset:0 atIndex:7];
        [enc setBuffer:initialLinearization_ offset:0 atIndex:8];
        unsigned elasticOnly = 1;
        [enc setBytes:&elasticOnly length:4 atIndex:9];
        [enc dispatchThreads:MTLSizeMake(config_.counts.w*12,1,1) threadsPerThreadgroup:MTLSizeMake(64,1,1)];
        [enc endEncoding];
    }
    return receipt;
}
void ClothSolver::prepare(Command cmd, bool numerical, float absRms, float relRms, Buffer preparedContactStatus) {
    if (!std::isfinite(absRms) || !std::isfinite(relRms) || absRms < 0 || relRms < 0)
        throw std::runtime_error("Invalid residual tolerance");
    auto clear = [cmd blitCommandEncoder];
    for (Buffer b : {status_, iter_})
        [clear fillBuffer:b range:NSMakeRange(0, b.length) value:0];
    [clear endEncoding];
    if (!keepProposalHistory_ && (!newtonFirst || !assembled || vertexOnly))
        throw std::runtime_error("Fixed tangent solver cannot switch proposal history during a run");
    if (keepProposalHistory_) copy(cmd, {{hist_.gradient, nextHist_.gradient},
               {hist_.applied, nextHist_.applied},
               {hist_.logScale, nextHist_.logScale}});
    if (!preparedContactStatus) initialLinearization_ = nil;
    if (preparedContactStatus) copy(cmd, {{preparedContactStatus, status_}});
    else buildPairs(cmd);
    gpu_.encode(cmd, "cloth_pad_mask", config_.counts.y, {positions, elements_, pads, padMask_}, &config_, sizeof(config_));
    encodePredictor(cmd);
    force(cmd, candidate, newtonFirst ? trialGradient_ : gradient_);
    simd_float2 threshold = {absRms, relRms};
    if (newtonFirst)
        precondition(cmd, initialLinearization_ ? 2u : 0u);
    if (vertexOnly || newtonFirst)
        gpu_.encode(cmd, "cloth_save", 1, {iter_, lbCount_}, &threshold, sizeof(threshold));
    for (unsigned j = 0; !vertexOnly && !newtonFirst && j < config_.limits.z; ++j) {
        if (j % 6 == 0)
            precondition(cmd, 0);
        gpu_.encode(cmd, "cloth_save", 1, {iter_, lbCount_}, &threshold, sizeof(threshold));
        copy(cmd, {{candidate, before_}, {nextHist_.logScale, oldScale_}});
        // Use the configured number of learned proposals, then polish the residual
        // with the local numerical model without encoding discarded network evaluations.
        const bool useNumerical = numerical || j >= learnedIterations;
        if (!useNumerical)
            net_->propose(cmd, gradient_, nextHist_);
        simd_uint2 spec = {n_, j};
        gpu_.encode(cmd, "cloth_lbfgs", 32, {gradient_, lbPrev_, delta_, diagonal_, jacobi_, lbS_, lbY_, lbCount_},
                    &spec, sizeof(spec), 32);
        copy(cmd, {{gradient_, lbPrev_}});
        uint32_t baseline = useNumerical;
        gpu_.encode(cmd, "cloth_choice", n_, {net_->proposal, jacobi_, choice_, iter_}, &baseline, 4);
        gpu_.encode(cmd, "cloth_bound", n_, {candidate, positions, choice_, delta_, pins_, status_}, &config_,
                    sizeof(config_));
        gpu_.encode(cmd, "cloth_one", 1, {fraction_});
        indirect(cmd, "cloth_pair_limit", {candidate, delta_, pairs_, slots_, total_, fraction_});
        gpu_.encode(cmd, "cloth_apply", n_, {candidate, delta_, fraction_});
        force(cmd, candidate, trialGradient_);
        gpu_.encode(cmd, "cloth_decide", 1, {iter_});
        gpu_.encode(cmd, "cloth_restore_iter", n_,
                    {candidate, before_, delta_, nextHist_.logScale, oldScale_, iter_});
        net_->accept(cmd, gradient_, delta_, nextHist_);
        gpu_.encode(cmd, "cloth_keep_gradient", n_, {trialGradient_, gradient_, iter_});
    }
    if (!newtonFirst) force(cmd, candidate, trialGradient_);
    simd_float4 check = {float(n_), absRms, relRms, 0};
    gpu_.encode(cmd, "cloth_accept_step", 32, {candidate, positions, iter_, status_, receipt, trialGradient_},
                &check, sizeof(check), 32);
    if (keepProposalHistory_) copy(cmd, {{candidate, before_}});
    if (newtonEnabled && !vertexOnly)
        newton(cmd, threshold);
    else {
        auto b = [cmd blitCommandEncoder];
        [b fillBuffer:repaired_ range:NSMakeRange(0, 4) value:0];
        [b endEncoding];
    }
    initialLinearization_ = nil;
    initialElementStatus_ = nil;
    repair(cmd, repairSweeps, threshold);
    if (keepProposalHistory_) gpu_.encode(cmd, "cloth_repair_history", n_,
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
// Store the immutable color order once. The device selects complete four-sweep
// ranges at the same residual checkpoints as the direct-dispatch implementation.
bool ClothSolver::prepareRepairCommands(unsigned sweeps) {
    if (keepProposalHistory_ || !sweeps || sweeps>128 || ![gpu_.device supportsFamily:MTLGPUFamilyApple6]) return false;
    if (preparedSweeps_==sweeps && repairCommands_ && !std::memcmp(&config_,&repairConfig_,sizeof(config_))) return true;
    const unsigned colors=unsigned(colorOffsets_.size()-1);
    const unsigned count=2*colors*sweeps;
    auto desc=[MTLIndirectCommandBufferDescriptor new];
    desc.commandTypes=MTLIndirectCommandTypeConcurrentDispatch;
    desc.inheritPipelineState=NO;
    desc.inheritBuffers=NO;
    desc.maxKernelBufferBindCount=25;
    auto commands=[gpu_.device newIndirectCommandBufferWithDescriptor:desc maxCommandCount:count options:MTLResourceStorageModeShared];
    if (!commands) return false;
    struct alignas(16) Parameters { simd_uint2 interval; unsigned epoch, pad; };
    std::vector<Parameters> params;
    for (unsigned sweep=0;sweep<sweeps;++sweep)
        for (unsigned color=0;color<colors;++color)
            params.push_back({{colorOffsets_[color],colorOffsets_[color+1]-colorOffsets_[color]},1+sweep*colors+color,0});
    const size_t prefix=(sizeof(config_)+15)&~size_t(15);
    repairConstants_=gpu_.allocate(prefix+params.size()*sizeof(Parameters));
    std::memcpy(repairConstants_.contents,&config_,sizeof(config_));
    std::memcpy(static_cast<char*>(repairConstants_.contents)+prefix,params.data(),params.size()*sizeof(Parameters));
    auto solve=gpu_.pipeline("cloth_vertex_descent_parallel"), apply=gpu_.pipeline("cloth_color_apply");
    for (unsigned i=0;i<params.size();++i) {
        const size_t offset=prefix+i*sizeof(Parameters);
        const unsigned nodes=params[i].interval.y;
        for (unsigned part=0;part<2;++part) {
            auto command=[commands indirectComputeCommandAtIndex:2*i+part];
            [command setComputePipelineState:part?apply:solve];
            unsigned j=0;
            for (Buffer b : {candidate, positions, velocity, elements_, offsets_, entries_, pads, pairs_, slots_,
                             incidence_, degrees_, colorNodes_, pins_, choice_, colorNodes_})
                [command setKernelBuffer:b offset:0 atIndex:j++];
            [command setKernelBuffer:repairConstants_ offset:0 atIndex:15];
            [command setKernelBuffer:repairConstants_ offset:offset atIndex:16];
            [command setKernelBuffer:motionEpoch_ offset:0 atIndex:21];
            [command setKernelBuffer:stableEpoch_ offset:0 atIndex:22];
            [command setKernelBuffer:repairConstants_ offset:offset+offsetof(Parameters,epoch) atIndex:23];
            [command setKernelBuffer:padMask_ offset:0 atIndex:24];
            [command concurrentDispatchThreadgroups:MTLSizeMake(part?(nodes+63)/64:nodes,1,1)
                              threadsPerThreadgroup:MTLSizeMake(part?64:224,1,1)];
            [command setBarrier];
        }
    }
    gpu_.trackAllocation(commands, repairCommands_);
    repairCommands_=commands; preparedSweeps_=sweeps;repairConfig_=config_;
    repairRanges_=gpu_.allocate(((sweeps+3)/4)*8);
    return true;
}
void ClothSolver::repair(Command cmd, unsigned sweeps, simd_float2 tolerance) {
    unsigned colors = unsigned(colorOffsets_.size() - 1);
    auto parallel = gpu_.pipeline("cloth_vertex_descent_parallel");
    const bool wideEnough = parallel.maxTotalThreadsPerThreadgroup >= 224;
    simd_uint2 settings = {colors, wideEnough ? 1u : 4u};
    gpu_.encode(cmd, "cloth_repair_setup", 1, {status_, repaired_, repairDispatch_, colorIndices_}, &settings, sizeof(settings));
    auto clear = [cmd blitCommandEncoder];
    for (Buffer buffer : {motionEpoch_, stableEpoch_})
        [clear fillBuffer:buffer range:NSMakeRange(0, buffer.length) value:0];
    [clear endEncoding];
    auto solve = wideEnough ? parallel : gpu_.pipeline("cloth_vertex_descent");
    auto apply = gpu_.pipeline("cloth_color_apply");
    auto enc = [cmd computeCommandEncoder];
    enc.label = @"Colored cloth vertex block descent";
    unsigned j = 0;
    for (Buffer b : {candidate, positions, velocity, elements_, offsets_, entries_, pads, pairs_, slots_,
                     incidence_, degrees_, colorNodes_, pins_, choice_, colorNodes_})
        [enc setBuffer:b offset:0 atIndex:j++];
    [enc setBytes:&config_ length:sizeof(config_) atIndex:15];
    [enc setBuffer:repairDispatch_ offset:0 atIndex:17];
    [enc setBuffer:motionEpoch_ offset:0 atIndex:21];
    [enc setBuffer:stableEpoch_ offset:0 atIndex:22];
    [enc setBuffer:padMask_ offset:0 atIndex:24];
    [enc setBuffer:receipt offset:0 atIndex:18];
    [enc setBytes:&tolerance length:sizeof(tolerance) atIndex:19];
    simd_uint2 dim = {colors, n_};
    [enc setBytes:&dim length:8 atIndex:20];
    auto residual = gpu_.pipeline("cloth_vertex_residual"), stop = gpu_.pipeline("cloth_repair_stop");
    bool indirectBlocks = wideEnough && prepareRepairCommands(sweeps);
    if (indirectBlocks) {
        for (Buffer b : {candidate,choice_,motionEpoch_,stableEpoch_})
            [enc useResource:b usage:MTLResourceUsageRead|MTLResourceUsageWrite];
        for (Buffer b : {positions,velocity,elements_,offsets_,entries_,pads,pairs_,slots_,incidence_,degrees_,
                         colorNodes_,pins_,padMask_,repairConstants_}) [enc useResource:b usage:MTLResourceUsageRead];
    }
    for (unsigned s = 0; s < sweeps; ++s) {
        if (indirectBlocks) {
            unsigned block=s/4, span=std::min(4u,sweeps-s);
            simd_uint4 range={block,2*colors*s,2*colors*span,0};
            [enc setComputePipelineState:gpu_.pipeline("cloth_repair_range")];
            [enc setBuffer:repairDispatch_ offset:0 atIndex:0];
            [enc setBuffer:repairRanges_ offset:0 atIndex:1];
            [enc setBytes:&range length:sizeof(range) atIndex:2];
            [enc dispatchThreads:MTLSizeMake(1,1,1) threadsPerThreadgroup:MTLSizeMake(1,1,1)];
            [enc memoryBarrierWithScope:MTLBarrierScopeBuffers];
            [enc executeCommandsInBuffer:repairCommands_ indirectBuffer:repairRanges_ indirectBufferOffset:block*8];
            [enc memoryBarrierWithScope:MTLBarrierScopeBuffers];
            [enc setBuffer:candidate offset:0 atIndex:0];
            [enc setBuffer:positions offset:0 atIndex:1];
            [enc setBuffer:velocity offset:0 atIndex:2];
            s += span-1;
        } else for (unsigned c = 0; c < colors; ++c) {
            simd_uint2 interval = {colorOffsets_[c], colorOffsets_[c + 1] - colorOffsets_[c]};
            [enc setBytes:&interval length:8 atIndex:16];
            unsigned epoch = 1+s*colors+c;
            [enc setBytes:&epoch length:4 atIndex:23];
            [enc setComputePipelineState:solve];
            [enc dispatchThreadgroupsWithIndirectBuffer:repairDispatch_
                                   indirectBufferOffset:c * 24
                                  threadsPerThreadgroup:MTLSizeMake(wideEnough ? 224 : 128, 1, 1)];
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
                &config_, sizeof(config_), n_ <= 256 ? 32 : 128);
}
void ClothSolver::commit(Command cmd) {
    gpu_.encode(cmd, "cloth_commit_step", n_, {candidate, positions, velocity, status_, receipt}, &config_,
                sizeof(config_));
    if (keepProposalHistory_) gpu_.encode(cmd, "cloth_commit_history", n_,
                {nextHist_.gradient, nextHist_.applied, nextHist_.logScale, hist_.gradient, hist_.applied,
                 hist_.logScale, status_});
}
} // namespace nc
