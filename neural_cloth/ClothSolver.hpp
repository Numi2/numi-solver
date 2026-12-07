#pragma once
#include "ClothMesh.hpp"
#include <optional>

namespace nc {
struct Receipt {
    float initialRms, rms, energy, minimumHeight;
    uint32_t status, steps, acceptedUpdates, fallbackUpdates;
    float maxMotion, maxForce;
    uint32_t worstNode;
    float pad;
};
enum class ProposalMode { configurable, fixedTangent };
enum class FrictionLaw { fixedDistance, fixedSpeed };
struct IncidenceBuffers {
    Buffer pairs, counts, slots, incidence, degrees, total, status, cursors, layout;
};
void encodeContactIncidence(Device &gpu, Command cmd, const nccloth::Config &config,
                            const IncidenceBuffers &buffers, unsigned columns);

class ClothSolver {
    bool keepProposalHistory_ = true;
    Device &gpu_;
    std::optional<Optimizer> net_;
    Buffer pins_;
    nccloth::Config config_;
    unsigned n_, rows_, capacity_, incidenceColumns_;
    Buffer elements_, edges_, parts_, offsets_, entries_, diagonal_, pairs_, counts_, slots_, incidence_, degrees_;
    Buffer pairLayout_, cornerCursors_, packetBounds_, total_, pairResult_, status_, iter_, gradient_, trialGradient_, jacobi_, choice_, delta_, fraction_,
        before_, oldScale_;
    std::vector<uint32_t> colorOffsets_;
    Buffer motionEpoch_, stableEpoch_;
    Buffer colorNodes_, colorIndices_, repairDispatch_, repaired_;
    Buffer initialLinearization_;
    void encodePredictor(Command cmd);
    void precondition(Command cmd, unsigned mode);
    void elasticTerms(Command cmd, Buffer x, unsigned mode);
    Buffer initialElementStatus_;
    void allocateTangent();
    Buffer lastTangentPosition_, rowStarts_, rowNodes_, blockStarts_, blockPieces_, rowMatrix_, tangent_, newtonArgs_, newtonState_, newtonTrial_, newtonGradient_, krylov_;
    void newton(Command cmd, simd_float2 tolerance);
    id<MTLIndirectCommandBuffer> repairCommands_ = nil;
    Buffer repairConstants_, repairRanges_;
    nccloth::Config repairConfig_{};
    unsigned preparedSweeps_ = 0;
    bool prepareRepairCommands(unsigned sweeps);
    void repair(Command cmd, unsigned sweeps, simd_float2 tolerance);
    Buffer lbS_, lbY_, lbCount_, lbPrev_;
    Buffer padMask_, padParts_, padWrenches_;
    std::vector<Buffer> checkpoint_, initial_;
    std::array<Buffer, 6> acceptedState() const;
    History hist_{}, nextHist_{};
    void buildPairs(Command cmd);
    std::vector<simd_float4> flightElastic_;
    bool flightChecked_ = false;
    bool translateFreeSheet(float absolute, float relative);
    void force(Command cmd, Buffer x, Buffer destination);
    void indirect(Command cmd, const char *name, std::initializer_list<Buffer> buffers);

  public:
    Buffer positions, velocity, candidate, receipt, pads, reactions;
    // Set actual pad poses and validate the common swept cloth and rigid candidate before commit.
    void beginTick(Command cmd, Buffer resetMask, unsigned maskIndex);
    void restoreTickOnFailure(Command cmd);
    void validatePads(Command cmd, Buffer actualPads);
    ClothSolver(Device &gpu, const Mesh &m, const std::string &weights, unsigned iterations, float dt,
                unsigned pairsPerQuery = 96, ProposalMode mode = ProposalMode::configurable,
                FrictionLaw frictionLaw = FrictionLaw::fixedDistance);
    // Candidate and its history are private until the world's acceptance decision.
    // Build the collision graph for the current positions without stepping. Its status
    // must be consumed by the next prepare on the same geometry after this command completes.
    Buffer prepareContacts(Command cmd);
    // Retain the total row budget but allow dense query rows to share its capacity.
    void usePooledPairBudget() { config_.limits.w |= 2u; }
    void prepare(Command cmd, bool numerical, float absRms = 1.e-3f, float relRms = .03f,
                 Buffer preparedContactStatus = nil);
    void commit(Command cmd);
    // Synchronous standalone step on an idle queue. Coupled worlds use prepare/commit.
    bool advance(id<MTLCommandQueue> queue, bool numerical, float absolute, float relative);
    // A fixed tangent run never consumes neural or L-BFGS proposal history.
    void useFixedTangentMode() {
        newtonFirst = assembled = true;
        keepProposalHistory_ = false;
    }
    unsigned repairSweeps = 12, learnedIterations = 1;
    bool newtonEnabled = true, vertexOnly = false, newtonFirst = false, assembled = false;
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
