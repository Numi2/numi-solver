void ClothSolver::newton(Command cmd, simd_float2 tolerance) {
    gpu_.encode(cmd, "cloth_newton_begin", 1, {status_, newtonArgs_, newtonState_, repaired_}, &n_, 4);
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
    auto field = [&](Buffer x, Buffer g) {
        bind("cloth_newton_field", {x, positions, velocity, elements_, offsets_, entries_, pads, pairs_, slots_,
                                    incidence_, degrees_, net_.pins, g});
        [enc setBytes:&config_ length:sizeof(config_) atIndex:13];
        area(true);
    };
    for (unsigned outer = 0; outer < 3; ++outer) {
        field(candidate, gradient_);
        bind("cloth_cg_init", {gradient_, diagonal_, krylov_});
        [enc setBytes:&n_ length:4 atIndex:3];
        area(false);
        for (unsigned j = 0; j < 10; ++j) {
            simd_uint2 spec = {n_, j};
            bind("cloth_cg_scale", {krylov_, newtonState_, gradient_});
            [enc setBytes:&spec length:8 atIndex:3];
            group();
            bind("cloth_cg_probe", {candidate, krylov_, newtonState_, newtonTrial_});
            [enc setBytes:&n_ length:4 atIndex:4];
            area(false);
            field(newtonTrial_, newtonGradient_);
            bind("cloth_cg_curvature", {gradient_, newtonGradient_, krylov_, newtonState_, positions});
            [enc setBytes:&config_ length:sizeof(config_) atIndex:5];
            group();
            bind("cloth_cg_update", {krylov_, diagonal_, newtonState_});
            [enc setBytes:&n_ length:4 atIndex:3];
            group();
        }
        for (float scale : {1.f, .5f, .25f, .125f}) {
            bind("cloth_newton_trial", {candidate, positions, krylov_, newtonTrial_});
            [enc setBytes:&config_ length:sizeof(config_) atIndex:4];
            [enc setBytes:&scale length:4 atIndex:5];
            [enc setBuffer:newtonState_ offset:0 atIndex:6];
            area(false);
            field(newtonTrial_, newtonGradient_);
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
