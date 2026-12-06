// Static elastic topology. Sum incident element blocks for each node pair once per
// linearization; each Krylov multiply then reads each neighbour displacement once.
void ClothSolver::allocateTangent() {
    if (tangent_) return;
    auto elements = static_cast<const nccloth::Element *>(elements_.contents);
    std::vector<std::map<unsigned,std::vector<unsigned>>> rows(n_);
    for (unsigned e=0;e<config_.counts.w;++e) {
        auto ids=elements[e].nodes;
        unsigned count=e<config_.counts.y?3:4;
        for (unsigned i=0;i<count;++i)
            for (unsigned j=0;j<count;++j)
                rows[ids[i]][ids[j]].push_back(e*16+i*4+j);
    }
    std::vector<unsigned> offsets{0}, nodes, pieces, starts{0};
    for (const auto &row:rows) {
        for (const auto &[node,blocks]:row) {
            nodes.push_back(node);
            pieces.insert(pieces.end(),blocks.begin(),blocks.end());
            starts.push_back(unsigned(pieces.size()));
        }
        offsets.push_back(unsigned(nodes.size()));
    }
    rowStarts_=upload(gpu_,offsets); rowNodes_=upload(gpu_,nodes);
    blockStarts_=upload(gpu_,starts); blockPieces_=upload(gpu_,pieces);
    rowMatrix_=gpu_.allocate(nodes.size()*48);
    tangent_=gpu_.allocate(size_t(config_.counts.w)*48*16);
}
void ClothSolver::newton(Command cmd, simd_float2 tolerance) {
    gpu_.encode(cmd, "cloth_newton_begin", 1, {status_, newtonArgs_, newtonState_, repaired_}, &n_, 4);
    if (assembled) allocateTangent();
    auto enc = [cmd computeCommandEncoder];
    enc.label = @"Damped numerical cloth correction";
    auto bind = [&](const char *name, std::initializer_list<Buffer> buffers) {
        [enc setComputePipelineState:gpu_.pipeline(name)];
        unsigned i = 0;
        for (Buffer b : buffers)
            [enc setBuffer:b offset:0 atIndex:i++];
    };
    auto barrier = [&]() { [enc memoryBarrierWithScope:MTLBarrierScopeBuffers]; };
    auto group = [&]() {
        [enc dispatchThreads:MTLSizeMake(32, 1, 1) threadsPerThreadgroup:MTLSizeMake(32, 1, 1)];
        barrier();
    };
    auto area = [&](bool wave) {
        [enc dispatchThreadgroupsWithIndirectBuffer:newtonArgs_
                               indirectBufferOffset:wave ? 0 : 12
                              threadsPerThreadgroup:MTLSizeMake(wave ? 128 : 64, 1, 1)];
        barrier();
    };
    auto field = [&](Buffer x, Buffer g, unsigned phase) {
        bind("cloth_newton_field", {x, positions, velocity, elements_, offsets_, entries_, pads, pairs_, slots_,
                                    incidence_, degrees_, net_.pins, g});
        [enc setBytes:&config_ length:sizeof(config_) atIndex:13];
        [enc setBuffer:newtonState_ offset:0 atIndex:14];
        [enc setBytes:&phase length:4 atIndex:15];
        area(true);
    };
    // A shorter final linear correction avoids oversolving the last local model.
    constexpr unsigned cachedIterations[] = {11, 10, 10, 6};
    const unsigned passes = assembled ? 4 : 3;
    for (unsigned outer = 0; outer < passes; ++outer) {
        field(candidate, gradient_, 0);
        if (assembled) {
            bind("cloth_tangent_build", {candidate, positions, elements_, pads, tangent_, newtonState_});
            [enc setBytes:&config_ length:sizeof(config_) atIndex:6];
            [enc dispatchThreads:MTLSizeMake(config_.counts.w*12,1,1) threadsPerThreadgroup:MTLSizeMake(64,1,1)];
            barrier();
            bind("cloth_tangent_rows", {tangent_, blockStarts_, blockPieces_, rowMatrix_, newtonState_});
            [enc dispatchThreads:MTLSizeMake(rowMatrix_.length/16,1,1) threadsPerThreadgroup:MTLSizeMake(64,1,1)];
            barrier();
        }
        if (assembled) {
            bind("cloth_tangent_contacts", {candidate, positions, pairs_, slots_, total_, pairResult_, newtonState_});
            [enc setBytes:&config_ length:sizeof(config_) atIndex:7];
            [enc dispatchThreadgroupsWithIndirectBuffer:total_ indirectBufferOffset:4 threadsPerThreadgroup:MTLSizeMake(64,1,1)];
            barrier();
        }
        bind("cloth_cg_init", {gradient_, diagonal_, krylov_});
        [enc setBytes:&n_ length:4 atIndex:3];
        area(false);
        if (assembled) {
            bind("cloth_cg_start", {krylov_, newtonState_, gradient_});
            [enc setBytes:&n_ length:4 atIndex:3];
            group();
        }
        const unsigned iterations = assembled ? cachedIterations[outer] : 10;
        for (unsigned j = 0; j < iterations; ++j) {
            if (assembled) {
                bind("cloth_tangent_apply", {candidate, positions, rowNodes_, rowStarts_, pairResult_, pairs_, slots_,
                        incidence_, degrees_, net_.pins, krylov_, rowMatrix_, newtonState_, newtonGradient_, gradient_});
                [enc setBytes:&config_ length:sizeof(config_) atIndex:15];
                area(true);
            } else {
                simd_uint2 spec = {n_, j};
                bind("cloth_cg_probe", {krylov_, newtonState_, gradient_, candidate, newtonTrial_});
                [enc setBytes:&spec length:8 atIndex:5];
                group();
                field(newtonTrial_, newtonGradient_, 1);
            }
            bind("cloth_cg_update", {gradient_, newtonGradient_, krylov_, newtonState_, positions, diagonal_});
            [enc setBytes:&config_ length:sizeof(config_) atIndex:6];
            unsigned cached=assembled;
            [enc setBytes:&cached length:4 atIndex:7];
            group();
        }
        for (float scale : {1.f, .5f, .25f, .125f}) {
            bind("cloth_newton_trial", {candidate, positions, krylov_, newtonTrial_});
            [enc setBytes:&config_ length:sizeof(config_) atIndex:4];
            [enc setBytes:&scale length:4 atIndex:5];
            [enc setBuffer:newtonState_ offset:0 atIndex:6];
            area(false);
            field(newtonTrial_, newtonGradient_, 2);
            bind("cloth_newton_line", {newtonTrial_, newtonGradient_, candidate, newtonState_, net_.pins});
            [enc setBytes:&n_ length:4 atIndex:5];
            group();
        }
        bind("cloth_newton_done", {newtonState_, newtonArgs_, status_, receipt});
        [enc setBytes:&tolerance length:8 atIndex:4];
        [enc dispatchThreads:MTLSizeMake(1, 1, 1) threadsPerThreadgroup:MTLSizeMake(1, 1, 1)];
        barrier();
    }
    [enc endEncoding];
}
