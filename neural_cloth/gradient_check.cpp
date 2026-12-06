#include "Closest.h"
#include <algorithm>
#include <array>
#include <iomanip>
#include <iostream>
using namespace nccloth;
using D = simd_double3;
using Points = std::array<D, 4>;
using Grad = std::array<V, 4>;
static D dbl(V a) { return D{a.x, a.y, a.z}; }
static V flt(D a) { return V{float(a.x), float(a.y), float(a.z)}; }
static double norm(D a) { return simd_length(a); }
static double inner(D a, D b) { return simd_dot(a, b); }
static double checked(const Points &p, const Grad &analytic, auto objective) {
    double err = 0;
    for (int j = 0; j < 4; ++j)
        for (int k = 0; k < 3; ++k) {
            auto plus = p, minus = p;
            double h = 2.e-6;
            plus[j][k] += h;
            minus[j][k] -= h;
            double numeric = (objective(plus) - objective(minus)) / (2 * h);
            err = std::max(err, std::abs(numeric - analytic[j][k]) / (1 + std::abs(numeric)));
        }
    return err;
}
int main() {
    Points p = {D{.13, .1, .24}, D{.18, -.15, .06}, D{-.12, .01, .09}, D{.3, .02, -.04}};
    std::array<V, 4> x;
    for (int j = 0; j < 4; ++j)
        x[j] = flt(p[j]);
    Element e = {{0, 1, 2, 3}, {3, 1, -1, 4}, {.05f, 35, 80, 0}};
    auto m = membrane(e, x[0], x[1], x[2]);
    Grad mg = {m.g[0], m.g[1], m.g[2], {}};
    double membraneError = checked(p, mg, [&](const Points &t) {
        D a = t[1] - t[0], b = t[2] - t[0], u = 3 * a + b, v = 4 * b - a;
        double J = norm(simd_cross(u, v));
        return .05 * (17.5 * (inner(u, u) + inner(v, v) - 2 * J) + 40 * (J - 1) * (J - 1));
    });
    e.material = {.7f, .17f, 0, 0};
    auto bend = bending(e, x[0], x[1], x[2], x[3]);
    double bendError = checked(p, {bend.g[0], bend.g[1], bend.g[2], bend.g[3]}, [](const Points &t) {
        D u = simd_normalize(simd_cross(t[2] - t[0], t[3] - t[0]));
        D v = simd_normalize(simd_cross(t[3] - t[1], t[2] - t[1]));
        double theta = atan2(inner(simd_normalize(t[3] - t[2]), simd_cross(u, v)), inner(u, v)) - .17;
        return .35 * theta * theta;
    });
    D origin = {.101, .096, .241};
    double radius = .25, stiffness = 180, mu = .5, load = 1.7, eps = .002;
    auto plane = contact(x[0], flt(origin), V{0, 0, 1}, x[0].z, radius, stiffness, mu, load, eps, {});
    double planeError = checked(p, {plane.grad, {}, {}, {}}, [&](const Points &t) {
        D d = t[0] - origin;
        double z = std::max(0., radius - t[0].z);
        return .5 * stiffness * z * z + mu * load * (std::sqrt(d.x * d.x + d.y * d.y + eps * eps) - eps);
    });
    double dt = .005, mass = .003;
    D pred = {.14, .11, .23};
    double inertiaError = checked(p, {flt((mass / (dt * dt)) * (p[0] - pred)), {}, {}, {}}, [&](const Points &t) {
        return mass / (2 * dt * dt) * inner(t[0] - pred, t[0] - pred);
    });
    double pairError = 0;
    for (bool vt : {true, false}) {
        Points t = vt ? Points{D{.21, .27, .035}, D{0, 0, 0}, D{1, 0, 0}, D{0, 1, 0}}
                      : Points{D{-1, 0, .035}, D{1, 0, .035}, D{0, -1, 0}, D{0, 1, 0}};
        auto st = vt ? vertexTriangle(flt(t[0]), flt(t[1]), flt(t[2]), flt(t[3]))
                     : edgeEdge(flt(t[0]), flt(t[1]), flt(t[2]), flt(t[3]));
        Grad g;
        for (int i = 0; i < 4; ++i)
            g[i] = float(-180 * (.04 - norm(dbl(st.difference)))) * st.weights[i] * simd_normalize(st.difference);
        pairError = std::max(pairError, checked(t, g, [&](const Points &q) {
                                 // Both fixtures stay in their interior closest-feature regions.
                                 D a = vt ? q[2] - q[1] : q[1] - q[0], b = vt ? q[3] - q[1] : q[3] - q[2];
                                 double gap = std::abs(
                                     inner(simd_normalize(simd_cross(a, b)), vt ? q[0] - q[1] : q[0] - q[2]));
                                 return 90 * (.04 - gap) * (.04 - gap);
                             }));
    }
    std::cout << std::setprecision(9) << "{\"membrane\":" << membraneError << ",\"bending\":" << bendError
              << ",\"inertia\":" << inertiaError << ",\"planeAndSlip\":" << planeError
              << ",\"selfContact\":" << pairError << "}\n";
    return std::max({membraneError, bendError, inertiaError, planeError, pairError}) < 2.e-5 ? 0 : 1;
}
