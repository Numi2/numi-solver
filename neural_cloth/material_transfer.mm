#include "NeuralOptimizer.hpp"
#include "numi/deformable_tet.h"
#include <cmath>
#include <cstring>
#include <functional>
#include <iostream>

// Small force-controlled coupons with a double-precision oracle. The learned
// proposal, applied history and fallback counts stay observable in every case.
using namespace nc;
struct Term {
    double energy, gradient;
};
using Law = std::function<Term(double)>;
struct Counts {
    unsigned learned = 0, numerical = 0, steps = 0;
};

static void finish(Command command) {
    [command commit];
    [command waitUntilCompleted];
    if (command.error)
        throw std::runtime_error(command.error.localizedDescription.UTF8String);
}
static Graph couponGraph(unsigned n, bool joined) {
    Graph graph;
    for (unsigned i = 0; i < n; ++i) {
        graph.rows.push_back(unsigned(graph.neighbors.size()));
        for (unsigned j = 0; j < n; ++j)
            if (joined || i == j)
                graph.neighbors.push_back(j);
        graph.pins.push_back(i + 1 != n);
    }
    graph.rows.push_back(unsigned(graph.neighbors.size()));
    return graph;
}

class Coupon {
    id<MTLCommandQueue> queue;
    unsigned count;
    Optimizer net;
    History history;
    Buffer gradient, applied;

  public:
    Counts stats;
    Coupon(Device &gpu, const std::string &model, unsigned nodes, bool joined)
        : queue([gpu.device newCommandQueue]), count(nodes), net(gpu, couponGraph(nodes, joined), model),
          history(net.newHistory()), gradient(gpu.allocate(nodes * 16)), applied(gpu.allocate(nodes * 16)) {}
    double equilibrium(double x, const Law &law, double tangent, double tolerance) {
        for (unsigned i = 0; i < 32; ++i) {
            Term current = law(x);
            if (std::abs(current.gradient) <= tolerance) {
                ++stats.steps;
                return x;
            }
            static_cast<simd_float4 *>(gradient.contents)[count - 1] = {0, 0, float(current.gradient), 0};
            auto scale = *static_cast<simd_float4 *>(history.logScale.contents);
            auto command = [queue commandBuffer];
            net.propose(command, gradient, history);
            finish(command);
            double proposal = static_cast<simd_float4 *>(net.proposal.contents)[count - 1].z;
            // A stiffness-preconditioned descent step supplies a comparison and
            // a fallback when the released direction is too small or uphill.
            auto improves = [&](double step) {
                return current.gradient * step < 0 &&
                       std::abs(law(x + step).gradient) < std::abs(current.gradient);
            };
            bool learned = std::isfinite(proposal) && std::abs(proposal) < .01 && improves(proposal);
            double delta = learned ? proposal : -current.gradient / tangent;
            if (!learned || i >= 8) {
                learned = false;
                delta = -current.gradient / tangent;
                *static_cast<simd_float4 *>(history.logScale.contents) = scale;
                for (unsigned k = 0; k < 16 && !improves(delta); ++k)
                    delta *= .5;
                if (!improves(delta))
                    throw std::runtime_error("Coupon line search failed");
            }
            x += delta;
            static_cast<simd_float4 *>(applied.contents)[count - 1] = {0, 0, float(delta), 0};
            command = [queue commandBuffer];
            net.accept(command, gradient, applied, history);
            finish(command);
            if (learned)
                ++stats.learned;
            else
                ++stats.numerical;
        }
        throw std::runtime_error("Coupon residual exceeded its iteration budget");
    }
};

int main(int argc, char **argv) {
    @autoreleasepool {
        try {
            if (argc != 4)
                throw std::runtime_error("usage: numi-material-transfer neural.metallib model.bin tet.metallib");
            Device gpu(MTLCreateSystemDefaultDevice(), @(argv[1])), tet(gpu.device, @(argv[3]));
            auto queue = [gpu.device newCommandQueue];
            Coupon solid(gpu, argv[2], 4, true);
            double h = .05, mu = 1500, lambda = 900, area = h * h / 6.;
            NumiDeformableTetInput model{};
            model.control.x = NUMI_DEFORMABLE_TET_ABI_VERSION;
            model.material = {float(mu), float(lambda), 0, 0};
            model.positions[1].x = h;
            model.positions[2].y = h;
            model.inverseRestRows[0] = {float(1 / h), 0, 0, float(h * h * h / 6)};
            model.inverseRestRows[1].y = 1 / h;
            model.inverseRestRows[2].z = 1 / h;
            Buffer input = tet.allocate(sizeof(model)), output = tet.allocate(sizeof(NumiDeformableTetOutput));
            auto internal = [&](double z) {
                model.positions[3].z = z;
                std::memcpy(input.contents, &model, sizeof(model));
                Command c = [queue commandBuffer];
                unsigned one = 1;
                tet.encode(c, "numi_deformable_tet_evaluate", 1, {input, output}, &one, 4);
                finish(c);
                auto result = *static_cast<const NumiDeformableTetOutput *>(output.contents);
                if (result.control.x)
                    throw std::runtime_error("Invalid tetrahedral state");
                return Term{result.energyAndVolumeRatio.x, -result.forces[3].z};
            };
            double height = h, worstHeight = 0, worstForce = 0;
            for (double stretch : {.98, .93, .88, 1.0}) {
                double load = area * (mu * stretch + (lambda * std::log(stretch) - mu) / stretch);
                double tangent = area / h * (mu + (mu + lambda * (1 - std::log(stretch))) / (stretch * stretch));
                auto law = [&](double z) {
                    auto v = internal(z);
                    return Term{v.energy - z * load, v.gradient - load};
                };
                height = solid.equilibrium(height, law, tangent, 1.e-5);
                worstHeight = std::max(worstHeight, std::abs(height - h * stretch));
                worstForce = std::max(worstForce, std::abs(internal(height).gradient - load));
            }
            Coupon seam(gpu, argv[2], 2, true);
            constexpr double stitch = 100, support = 50, yield = .3;
            auto pull = [&](Coupon &c, double x, double anchor, double rest, double k) {
                auto law = [&](double z) {
                    double a = z - rest, b = z - anchor;
                    return Term{.5 * k * a * a + .5 * support * b * b, k * a + support * b};
                };
                return c.equilibrium(x, law, support + k, 1.e-7);
            };
            double x = pull(seam, 0, .006, 0, stitch), seamLoad = x * stitch;
            // Perfectly plastic stitch under displacement control. The post-yield
            // equilibrium has force=yield in the seam and support springs.
            x = pull(seam, x, .018, 0, stitch);
            double rest = 0;
            if (stitch * x > yield) {
                rest = .018 - yield / support - yield / stitch;
                x = pull(seam, x, .018, rest, stitch);
            }
            double plasticLoad = stitch * (x - rest);
            x = pull(seam, x, rest, rest, stitch);
            double permanent = x;
            // Brittle separation has a discrete traction threshold. Crossing it removes
            // the seam graph edge and its recurrent state before recomputing equilibrium.
            x = pull(seam, x, .030, rest, stitch);
            double before = stitch * (x - rest);
            if (before <= .6)
                throw std::runtime_error("Seam should rupture");
            Coupon split(gpu, argv[2], 2, false);
            double released = pull(split, x, .030, 0, 0);
            double after = support * (.030 - released);
            std::cout << "{\"solidMaxHeightErrorM\":" << worstHeight << ",\"solidMaxForceErrorN\":" << worstForce
                      << ",\"solidLearnedUpdates\":" << solid.stats.learned
                      << ",\"solidNumericalUpdates\":" << solid.stats.numerical << ",\"seamLoadN\":" << seamLoad
                      << ",\"yieldLoadN\":" << plasticLoad << ",\"permanentSetM\":" << permanent
                      << ",\"preRuptureN\":" << before << ",\"postRuptureN\":" << after
                      << ",\"seamLearnedUpdates\":" << seam.stats.learned
                      << ",\"seamNumericalUpdates\":" << seam.stats.numerical
                      << ",\"newGraphLearnedUpdates\":" << split.stats.learned
                      << ",\"newGraphNumericalUpdates\":" << split.stats.numerical << "}\n";
            return worstHeight < 1.e-6 && worstForce < 1.1e-5 && std::abs(seamLoad - .2) < 1.e-6 &&
                           std::abs(plasticLoad - yield) < 1.e-6 && std::abs(permanent - .009) < 1.e-7 &&
                           std::abs(after) < 1.e-6 && solid.stats.learned && seam.stats.learned
                       ? 0
                       : 1;
        } catch (const std::exception &e) {
            std::cerr << e.what() << '\n';
            return 2;
        }
    }
}
