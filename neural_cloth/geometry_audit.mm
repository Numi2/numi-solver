#import <Foundation/Foundation.h>
#include <simd/simd.h>
#include <array>
#include <algorithm>
#include <cmath>
#include <iostream>
#include <set>
#include <vector>
using D = simd_double3;
using Tri = std::array<unsigned, 3>;
using Edge = std::array<unsigned, 2>;
static double norm(D a) { return simd_length(a); }
static double dot(D a, D b) { return simd_dot(a, b); }
static double pointSegment(D p, D a, D b) {
    D e = b - a;
    return norm(p - a - std::clamp(dot(p - a, e) / std::max(1.e-30, dot(e, e)), 0., 1.) * e);
}
static double faceDistance(D p, D a, D b, D c) {
    D u = b - a, v = c - a, n = simd_cross(u, v);
    double nn = dot(n, n);
    if (nn > 1.e-30) {
        D q = p - (dot(n, p - a) / nn) * n;
        if (dot(n, simd_cross(b - a, q - a)) >= 0 && dot(n, simd_cross(c - b, q - b)) >= 0 &&
            dot(n, simd_cross(a - c, q - c)) >= 0)
            return std::abs(dot(n, p - a)) / std::sqrt(nn);
    }
    return std::min({pointSegment(p, a, b), pointSegment(p, b, c), pointSegment(p, c, a)});
}
static double edgeDistance(D a, D b, D c, D d) {
    D u = b - a, v = d - c, n = simd_cross(u, v);
    double nn = dot(n, n);
    if (nn > 1.e-30) {
        double s = dot(simd_cross(c - a, v), n) / nn, t = dot(simd_cross(c - a, u), n) / nn;
        if (s >= 0 && s <= 1 && t >= 0 && t <= 1)
            return norm(a + s * u - c - t * v);
    }
    return std::min({pointSegment(a, c, d), pointSegment(b, c, d), pointSegment(c, a, b), pointSegment(d, a, b)});
}
static bool clearSegment(auto distance, double speed, double a = 0, double b = 1, int depth = 0) {
    double m = (a + b) * .5, gap = distance(m);
    if (!std::isfinite(gap) || gap <= 1.e-8)
        return false;
    if (gap > 1.e-8 + (b - a) * .5 * speed)
        return true;
    if (depth == 22)
        return false;
    return clearSegment(distance, speed, a, m, depth + 1) && clearSegment(distance, speed, m, b, depth + 1);
}
static bool pierces(D a, D b, D c, D d, D e) {
    D n = simd_cross(d - c, e - c);
    double u = dot(n, a - c), v = dot(n, b - c);
    if (u * v > 0 || std::abs(u - v) < 1.e-24)
        return false;
    D hit = a + u / (u - v) * (b - a);
    return faceDistance(hit, c, d, e) < 1.e-9;
}
struct Box {
    D lo, hi;
    void include(D p) {
        lo = simd_min(lo, p);
        hi = simd_max(hi, p);
    }
};
static bool near(Box a, Box b) { return simd_all(a.lo <= b.hi + 1.e-8) && simd_all(b.lo <= a.hi + 1.e-8); }
static D vector(NSArray *a) { return D{[a[0] doubleValue], [a[1] doubleValue], [a[2] doubleValue]}; }
int main(int argc, char **argv) {
    @autoreleasepool {
        try {
            if (argc != 2)
                throw std::runtime_error("usage: numi-cloth-audit recording.json");
            NSData *data = [NSData dataWithContentsOfFile:@(argv[1])];
            NSError *err = nil;
            NSDictionary *doc = data ? [NSJSONSerialization JSONObjectWithData:data options:0 error:&err] : nil;
            if (![doc[@"format"] isEqual:@"numi.cloth.v1"])
                throw std::runtime_error("Invalid recording");
            std::vector<Tri> tri;
            std::set<Edge> edges;
            for (NSArray *f in doc[@"triangles"]) {
                Tri v;
                for (int k = 0; k < 3; ++k)
                    v[k] = [f[k] unsignedIntValue];
                tri.push_back(v);
                for (int k = 0; k < 3; ++k) {
                    auto [a, b] = std::minmax(v[k], v[(k + 1) % 3]);
                    edges.insert({a, b});
                }
            }
            std::vector<Edge> edge(edges.begin(), edges.end());
            std::vector<D> old, previousPads;
            unsigned intervals = 0, unclear = 0, initialPiercings = 0;
            double minHeight = 1.e30;
            for (NSDictionary *frame in doc[@"frames"]) {
                std::vector<D> x;
                for (NSArray *p in frame[@"positions"]) {
                    D v = vector(p);
                    x.push_back(v);
                    minHeight = std::min(minHeight, v.z);
                }
                if (x.empty() || (!old.empty() && x.size() != old.size()))
                    throw std::runtime_error("Invalid vertex count");
                for (auto f : tri)
                    if (*std::max_element(f.begin(), f.end()) >= x.size())
                        throw std::runtime_error("Invalid face");
                bool first = old.empty();
                if (first)
                    old = x;
                else
                    ++intervals;
                std::vector<D> delta;
                std::vector<Box> points, faces, lines;
                for (unsigned i = 0; i < x.size(); ++i) {
                    delta.push_back(x[i] - old[i]);
                    points.push_back({simd_min(x[i], old[i]), simd_max(x[i], old[i])});
                }
                auto box = [&](auto nodes) {
                    Box b = points[nodes[0]];
                    for (auto v : nodes) {
                        b.include(x[v]);
                        b.include(old[v]);
                    }
                    return b;
                };
                auto at = [&](unsigned i, double t) { return old[i] + t * delta[i]; };
                for (auto f : tri)
                    faces.push_back(box(f));
                for (auto e : edge)
                    lines.push_back(box(e));
                if (first)
                    for (unsigned a = 0; a < edge.size(); ++a)
                        for (unsigned b = 0; b < tri.size(); ++b) {
                            auto e = edge[a];
                            auto f = tri[b];
                            if (!near(lines[a], faces[b]) || std::find(f.begin(), f.end(), e[0]) != f.end() ||
                                std::find(f.begin(), f.end(), e[1]) != f.end())
                                continue;
                            initialPiercings += pierces(x[e[0]], x[e[1]], x[f[0]], x[f[1]], x[f[2]]);
                        }
                for (unsigned i = 0; i < x.size(); ++i)
                    for (unsigned j = 0; j < tri.size(); ++j) {
                        auto f = tri[j];
                        if (!near(points[i], faces[j]) || std::find(f.begin(), f.end(), i) != f.end())
                            continue;
                        double speed = 0;
                        for (auto k : f)
                            speed = std::max(speed, norm(delta[k] - delta[i]));
                        unclear += !clearSegment(
                            [&](double t) {
                                return faceDistance(at(i, t), at(f[0], t), at(f[1], t), at(f[2], t));
                            },
                            speed);
                    }
                for (unsigned i = 0; i < edge.size(); ++i)
                    for (unsigned j = i + 1; j < edge.size(); ++j) {
                        auto a = edge[i], b = edge[j];
                        if (!near(lines[i], lines[j]) || a[0] == b[0] || a[1] == b[0] || a[0] == b[1] ||
                            a[1] == b[1])
                            continue;
                        double speed = 0;
                        for (auto u : a)
                            for (auto v : b)
                                speed = std::max(speed, norm(delta[u] - delta[v]));
                        unclear += !clearSegment(
                            [&](double t) {
                                return edgeDistance(at(a[0], t), at(a[1], t), at(b[0], t), at(b[1], t));
                            },
                            speed);
                    }
                std::vector<D> pads;
                for (NSArray *pad in frame[@"pads"]) {
                    unsigned i = (unsigned)pads.size();
                    D end = vector(pad);
                    NSArray *starts = frame[@"padStart"];
                    D start =
                        i < starts.count ? vector(starts[i]) : (i < previousPads.size() ? previousPads[i] : end);
                    if (i < previousPads.size() && norm(start - previousPads[i]) > 2.e-5)
                        ++unclear;
                    D dp = end - start;
                    double radius = [pad[3] doubleValue];
                    Box swept{simd_min(start, end) - radius, simd_max(start, end) + radius};
                    for (unsigned j = 0; j < tri.size(); ++j) {
                        if (!near(swept, faces[j]))
                            continue;
                        auto f = tri[j];
                        double speed = 0;
                        for (auto k : f)
                            speed = std::max(speed, norm(dp - delta[k]));
                        unclear += !clearSegment(
                            [&](double t) {
                                return faceDistance(start + t * dp, at(f[0], t), at(f[1], t), at(f[2], t)) -
                                       radius;
                            },
                            speed);
                    }
                    pads.push_back(end);
                }
                old = std::move(x);
                previousPads = std::move(pads);
            }
            std::cout << "{\"recordedIntervals\":" << intervals
                      << ",\"initialEdgeFacePiercings\":" << initialPiercings
                      << ",\"uncertifiedSweeps\":" << unclear << ",\"minHeightM\":" << minHeight << "}\n";
            return intervals && minHeight >= 0 && unclear == 0 && initialPiercings == 0 ? 0 : 1;
        } catch (const std::exception &e) {
            std::cerr << e.what() << "\n";
            return 2;
        }
    }
}
