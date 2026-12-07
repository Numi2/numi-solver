#pragma once
#include "ClothSolver.hpp"
#include <iomanip>
#include <fstream>
#include <charconv>
#include <limits>
namespace nc {
// JSON can be opened independently of Metal and inspected after a failed run.
class Capture {
    std::ofstream out_;
    bool first_ = true;
    std::string positionText_;

    void writePositions(const simd_float4 *positions, unsigned count) {
        // Emit the same nine significant digits as the rest of the recording.
        positionText_.clear();
        positionText_.reserve(size_t(count) * 48);
        for (unsigned i = 0; i < count; ++i) {
            if (i) positionText_.push_back(',');
            positionText_.push_back('[');
            for (unsigned axis = 0; axis < 3; ++axis) {
                if (axis) positionText_.push_back(',');
                char digits[32];
                const auto number = std::to_chars(digits, digits + sizeof(digits), positions[i][axis],
                    std::chars_format::general, std::numeric_limits<float>::max_digits10);
                if (number.ec != std::errc{}) throw std::runtime_error("Failed to serialize cloth position");
                positionText_.append(digits, number.ptr);
            }
            positionText_.push_back(']');
        }
        out_.write(positionText_.data(), positionText_.size());
    }

  public:
    Capture(const std::string &path, const Mesh &mesh, const std::string &scene, float dt, const Material &mat,
            const std::string &method, float friction, unsigned iters, unsigned substeps = 1,
            unsigned repairSweeps = 12, const std::string &worldHash = "", const std::string &shaderHash = "",
            bool newton = true, unsigned learned = 1, const std::string &rigHash = "",
            FrictionLaw frictionLaw = FrictionLaw::fixedDistance) {
        if (path.empty())
            return;
        out_.open(path);
        if (!out_)
            throw std::runtime_error("Could not create cloth recording");
        const bool speedBased = frictionLaw == FrictionLaw::fixedSpeed;
        out_ << std::setprecision(9) << "{\"format\":\"" << (speedBased ? "numi.cloth.v2" : "numi.cloth.v1");
        if (speedBased) out_ << "\",\"frictionLaw\":\"fixed-speed";
        out_ << "\",\"scene\":\"" << scene
             << "\",\"solverCodeSHA256\":\"" << NUMI_CLOTH_CODE_ID << "\",\"rigAssetsSHA256\":\"" << rigHash
             << "\",\"schemaRevision\":" << (speedBased ? 4 : 3) << ",\"controlSubsteps\":" << substeps << ",\"repairSweeps\":" << repairSweeps
             << ",\"newton\":" << (newton ? "true" : "false") << ",\"learnedIterations\":" << learned
             << ",\"shaderSHA256\":\"" << shaderHash << "\",\"worldSHA256\":\"" << worldHash
             << "\",\"optimizerWeightsSHA256\":"
                "\"80f49305b15da996d877e91044f1c01e92ffbd6b28ee97b0fa3d757a4d63e582\",\"solver\":\""
             << method << "\",\"dt\":" << dt << ",\"iterations\":" << iters << ",\"friction\":" << friction
             << ",\"density\":" << mat.density << ",\"shear\":" << mat.shear << ",\"bulk\":" << mat.bulk
             << ",\"bend\":" << mat.bending
             << ",\"checkpointSHA256\":\"2be06733c735120e89ad008b1a79e216290a3026db9b83d5cb6389e06b3c498f\","
                "\"triangles\":[";
        for (unsigned j = 0; j < mesh.triangles; ++j) {
            auto v = mesh.elements[j].nodes;
            out_ << (j ? "," : "") << "[" << v.x << "," << v.y << "," << v.z << "]";
        }
        out_ << "],\"pins\":[";
        for (unsigned i = 0; i < mesh.graph.pins.size(); ++i)
            out_ << (i ? "," : "") << mesh.graph.pins[i];
        out_ << "],\"frames\":[";
    }
    void frame(const ClothSolver &c, const float *q = nullptr, unsigned nq = 0, const float *action = nullptr,
               unsigned na = 0, Buffer actual = nil, Buffer positions = nil, Buffer receipt = nil,
               Buffer gradient = nil, Buffer reactions = nil, const simd_float4 *arm = nullptr,
               unsigned armCount = 0) {
        if (!out_.is_open())
            return;
        const auto r = *(const Receipt *)(receipt ?: c.receipt).contents;
        const auto *x = (const simd_float4 *)(positions ?: c.positions).contents;
        unsigned n = c.config().counts.x;
        unsigned worst = 0;
        float worstN = 0;
        if (r.steps) {
            const auto *g = (const simd_float4 *)(gradient ?: c.residual()).contents;
            for (unsigned j = 0; j < n; ++j) {
                float f = simd_length(g[j].xyz);
                if (f > worstN) {
                    worstN = f;
                    worst = j;
                }
            }
        }
        out_ << (first_ ? "" : ",") << "{\"steps\":" << r.steps << ",\"status\":" << r.status
             << ",\"rms\":" << r.rms << ",\"worstNode\":" << worst << ",\"worstForceResidualN\":" << worstN
             << ",\"positions\":[";
        first_ = false;
        writePositions(x, n);
        out_ << "],\"pads\":[";
        const auto *pads = (const nccloth::PadMotion *)(actual ?: c.pads).contents;
        const auto *w = (const nccloth::PadResult *)(reactions ?: c.reactions).contents;
        bool any = false;
        for (unsigned i = 0; i < 2; ++i)
            if (pads[i].properties.z) {
                auto p = pads[i];
                auto f = w[i].force;
                out_ << (any ? "," : "") << "[" << p.end.x << "," << p.end.y << "," << p.end.z << "," << p.end.w
                     << "," << f.x << "," << f.y << "," << f.z << "]";
                any = true;
            }
        out_ << "],\"padStart\":[";
        any = false;
        for (unsigned i = 0; i < 2; ++i)
            if (pads[i].properties.z) {
                auto p = pads[i].start;
                out_ << (any ? "," : "") << "[" << p.x << "," << p.y << "," << p.z << "," << p.w << "]";
                any = true;
            }
        out_ << "],\"arm\":[";
        for (unsigned i = 0; i < armCount; ++i) {
            auto p = arm[2 * i];
            out_ << (i ? "," : "") << "[" << p.x << "," << p.y << "," << p.z << "]";
        }
        out_ << "],\"armQuaternions\":[";
        for (unsigned i = 0; i < armCount; ++i) {
            auto rot = arm[2 * i + 1];
            out_ << (i ? "," : "") << "[" << rot.x << "," << rot.y << "," << rot.z << "," << rot.w << "]";
        }
        out_ << "],\"q\":[";
        for (unsigned i = 0; i < nq; ++i)
            out_ << (i ? "," : "") << q[i];
        out_ << "],\"action\":[";
        for (unsigned i = 0; i < na; ++i)
            out_ << (i ? "," : "") << action[i];
        out_ << "]}";
        if (!out_)
            throw std::runtime_error("Could not write cloth recording. Check available storage.");
    }
    void finish() {
        if (!out_.is_open())
            return;
        out_ << "]}\n";
        out_.close();
        if (!out_)
            throw std::runtime_error("Could not finish cloth recording. Check available storage.");
    }
    ~Capture() {
        if (out_.is_open())
            out_ << "]}\n";
    }
};
} // namespace nc
