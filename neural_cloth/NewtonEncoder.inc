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
    if (assembled) allocateTangent();
    unsigned rowsPerGroup = n_ <= 256 ? 1 : 4;
    simd_uint4 sizes = {n_, config_.counts.w * 12u, unsigned(rowMatrix_.length/16), rowsPerGroup};
    gpu_.encode(cmd, "cloth_newton_begin", 1, {status_, newtonArgs_, newtonState_, repaired_}, &sizes, sizeof(sizes));
    unsigned matrixWords = sizes.z;
    // Newton uses tracked buffers. Serial dispatch preserves each dependent field and linear solve.
    auto enc = [cmd computeCommandEncoderWithDispatchType:MTLDispatchTypeSerial];
    enc.label = @"Damped numerical cloth correction";
    auto bind = [&](const char *name, std::initializer_list<Buffer> buffers) {
        [enc setComputePipelineState:gpu_.pipeline(name)];
        unsigned i = 0;
        for (Buffer b : buffers)
            [enc setBuffer:b offset:0 atIndex:i++];
    };
    auto dispatch = [&](unsigned slot, unsigned width) {
        [enc dispatchThreadgroupsWithIndirectBuffer:newtonArgs_ indirectBufferOffset:slot*12
                              threadsPerThreadgroup:MTLSizeMake(width,1,1)];
    };
    auto group = [&]() { dispatch(2,32); };
    auto area = [&](bool wave, bool line = false) {
        dispatch((line ? 5u : 0u) + (wave ? 0u : 1u), wave ? 32u * rowsPerGroup : 64u);
    };
    auto field = [&](Buffer x, Buffer g, unsigned phase) {
        if (phase!=3) {
            bind("cloth_field_elements", {x,positions,elements_,pads,padMask_,parts_,padParts_,newtonState_});
            [enc setBytes:&config_ length:sizeof(config_) atIndex:8];
            [enc setBytes:&phase length:sizeof(phase) atIndex:9];
            [enc dispatchThreads:MTLSizeMake(config_.counts.w,1,1) threadsPerThreadgroup:MTLSizeMake(32,1,1)];
        }
        bind("cloth_newton_field", {x, positions, velocity, elements_, offsets_, entries_, pads, pairs_, slots_,
                                    incidence_, degrees_, pins_, g});
        [enc setBytes:&config_ length:sizeof(config_) atIndex:13];
        [enc setBuffer:newtonState_ offset:0 atIndex:14];
        [enc setBytes:&phase length:4 atIndex:15];
        [enc setBuffer:padMask_ offset:0 atIndex:16];
        [enc setBuffer:parts_ offset:0 atIndex:17];
        [enc setBuffer:padParts_ offset:0 atIndex:18];
        area(true, phase == 2);
    };
    // A shorter final linear correction avoids oversolving the last local model.
    constexpr unsigned cachedIterations[] = {11, 10, 10, 6};
    // Each SIMD group evaluates independent sparse rows. The reduction for each row keeps its original order.
    const NSUInteger groupCapacity = assembled && n_ <= 128
        ? gpu_.pipeline("cloth_krylov_group").maxTotalThreadsPerThreadgroup : 0;
    const unsigned krylovWidth = unsigned(std::min<NSUInteger>(1024, groupCapacity) / 32) * 32;
    const unsigned passes = assembled ? 4 : 3;
    for (unsigned outer = 0; outer < passes; ++outer) {
        // An accepted line trial already owns this exact field. A rejected one leaves the previous field intact.
        if (outer==0) field(candidate, gradient_, !keepProposalHistory_ ? 3u : 0u);
        if (assembled) {
            bind("cloth_tangent_build", {candidate, positions, elements_, pads, tangent_, newtonState_});
            [enc setBytes:&config_ length:sizeof(config_) atIndex:6];
            [enc setBuffer:padMask_ offset:0 atIndex:7];
            Buffer reference = outer ? lastTangentPosition_ : (initialLinearization_ ?: positions);
            [enc setBuffer:reference offset:0 atIndex:8];
            unsigned mode = outer ? 3 : (initialLinearization_ ? 2 : 0);
            [enc setBytes:&mode length:4 atIndex:9];
            dispatch(3,64);
            bind("cloth_tangent_rows", {tangent_, blockStarts_, blockPieces_, rowMatrix_, newtonState_});
            [enc setBytes:&matrixWords length:sizeof(unsigned) atIndex:5];
            dispatch(4,64);
        }
        if (assembled) {
            bind("cloth_tangent_contacts", {candidate, positions, pairs_, slots_, total_, pairResult_, newtonState_});
            [enc setBytes:&config_ length:sizeof(config_) atIndex:7];
            [enc dispatchThreadgroupsWithIndirectBuffer:total_ indirectBufferOffset:4 threadsPerThreadgroup:MTLSizeMake(64,1,1)];
        }
        Buffer linearDegrees=degrees_;
        if (assembled && !keepProposalHistory_ && n_>=256) {
            // The vertex-repair trial buffer is scratch until the Newton pass finishes.
            linearDegrees=choice_;
            bind("cloth_active_tangent_degrees",{pairResult_,incidence_,degrees_,linearDegrees});
            [enc setBytes:&n_ length:sizeof(n_) atIndex:4];
            area(true);
        }
        if (krylovWidth < 512) {
            bind("cloth_cg_init", {gradient_, diagonal_, krylov_});
            [enc setBytes:&n_ length:4 atIndex:3];
            [enc setBuffer:candidate offset:0 atIndex:4];
            [enc setBuffer:lastTangentPosition_ offset:0 atIndex:5];
            area(false);
            if (assembled) {
                bind("cloth_cg_start", {krylov_, newtonState_, gradient_});
                [enc setBytes:&n_ length:4 atIndex:3];
                group();
            }
        }
        const unsigned iterations = assembled ? cachedIterations[outer] : 10;
        if (krylovWidth >= 512) {
            bind("cloth_krylov_group", {candidate,positions,rowNodes_,rowStarts_,pairResult_,pairs_,slots_,incidence_,
                    degrees_,pins_,krylov_,rowMatrix_,newtonState_,lastTangentPosition_,gradient_});
            [enc setBytes:&config_ length:sizeof(config_) atIndex:15];
            [enc setBuffer:diagonal_ offset:0 atIndex:16];
            [enc setBytes:&iterations length:4 atIndex:17];
            [enc setBuffer:newtonTrial_ offset:0 atIndex:18];
            dispatch(2,krylovWidth);
        } else for (unsigned j = 0; j < iterations; ++j) {
            if (assembled) {
                bind("cloth_tangent_apply", {candidate, positions, rowNodes_, rowStarts_, pairResult_, pairs_, slots_,
                        incidence_, linearDegrees, pins_, krylov_, rowMatrix_, newtonState_, newtonGradient_, gradient_});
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
            if (scale!=1.f || krylovWidth<512) {
                bind("cloth_newton_trial", {candidate, positions, krylov_, newtonTrial_});
                [enc setBytes:&config_ length:sizeof(config_) atIndex:4];
                [enc setBytes:&scale length:4 atIndex:5];
                [enc setBuffer:newtonState_ offset:0 atIndex:6];
                area(false, true);
            }
            field(newtonTrial_, newtonGradient_, 2);
            bind("cloth_newton_line", {newtonTrial_, newtonGradient_, candidate, newtonState_, pins_});
            [enc setBytes:&n_ length:4 atIndex:5];
            [enc setBuffer:newtonArgs_ offset:0 atIndex:6];
            [enc setBuffer:gradient_ offset:0 atIndex:7];
            dispatch(7,32);
        }
        bind("cloth_newton_done", {newtonState_, newtonArgs_, status_, receipt});
        [enc setBytes:&tolerance length:8 atIndex:4];
        [enc dispatchThreads:MTLSizeMake(1, 1, 1) threadsPerThreadgroup:MTLSizeMake(1, 1, 1)];
    }
    [enc endEncoding];
    initialLinearization_ = nil;
}
