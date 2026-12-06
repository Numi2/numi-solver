#pragma once
#include "ClothMesh.hpp"

namespace nc {
struct Receipt {
    float initialRms, rms, energy, minimumHeight;
    uint32_t status, steps, acceptedUpdates, fallbackUpdates;
    float maxMotion, maxForce;
    uint32_t worstNode;
    float pad;
};
class ClothSolver {
    Device &gpu_;
    Optimizer net_;
    nccloth::Config config_;
    unsigned n_, rows_, capacity_;
    Buffer elements_, edges_, parts_, offsets_, entries_, diagonal_, pairs_, counts_, slots_, incidence_, degrees_;
    Buffer total_, pairResult_, status_, iter_, gradient_, trialGradient_, jacobi_, choice_, delta_, fraction_,
        before_, oldScale_;
    std::vector<uint32_t> colorOffsets_;
    Buffer colorNodes_, colorIndices_, repairDispatch_, repaired_;
    Buffer newtonArgs_, newtonState_, newtonTrial_, newtonGradient_, krylov_;
    void newton(Command cmd, simd_float2 tolerance);
    void repair(Command cmd, unsigned sweeps, simd_float2 tolerance);
    Buffer lbS_, lbY_, lbCount_, lbPrev_;
    Buffer padParts_, padWrenches_;
    std::vector<Buffer> checkpoint_, initial_;
    std::array<Buffer, 6> acceptedState() const;
    History hist_, nextHist_;
    void force(Command cmd, Buffer x, Buffer destination);
    void indirect(Command cmd, const char *name, std::initializer_list<Buffer> buffers);

  public:
    Buffer positions, velocity, candidate, receipt, pads, reactions;
    // Set actual pad poses and validate the common swept cloth and rigid candidate before commit.
    void beginTick(Command cmd, Buffer resetMask, unsigned maskIndex);
    void restoreTickOnFailure(Command cmd);
    void validatePads(Command cmd, Buffer actualPads);
    ClothSolver(Device &gpu, const Mesh &m, const std::string &weights, unsigned iterations, float dt,
                unsigned pairsPerQuery = 96);
    // Candidate and its history are private until the world's acceptance decision.
    void prepare(Command cmd, bool numerical, float absRms = 1.e-3f, float relRms = .03f);
    void commit(Command cmd);
    unsigned repairSweeps = 12, learnedIterations = 1;
    bool newtonEnabled = true, vertexOnly = false;
    void budget(unsigned iterations) {
        if (!iterations || iterations > 128)
            throw std::runtime_error("Invalid iteration budget");
        config_.limits.z = iterations;
    }
    Buffer lastFraction() const { return fraction_; }
    Buffer repairFlag() const { return repaired_; }
    Buffer residual() const { return trialGradient_; }
    Buffer status() const { return status_; }
    const nccloth::Config &config() const { return config_; }
};
} // namespace nc
