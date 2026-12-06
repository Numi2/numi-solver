#pragma once
// Shared element energy and its analytic first variation. Host finite differences
// and the Metal solver evaluate exactly the same SI-unit incremental potential.
#ifdef __METAL_VERSION__
#include <metal_stdlib>
namespace nccloth {
using namespace metal;
using V = float3;
using Q = float4;
using U = uint4;
#else
#include <simd/simd.h>
#include <cmath>
namespace nccloth {
using V = simd_float3;
using Q = simd_float4;
using U = simd_uint4;
inline float dot(V a, V b) { return simd_dot(a, b); }
inline V cross(V a, V b) { return simd_cross(a, b); }
inline float length(V a) { return simd_length(a); }
using std::atan2;
using std::sqrt;
#endif

struct Element {
    U nodes;
    Q inverseRest;
    Q material;
}; // w == UINT32_MAX for a triangle
struct Variation {
    V g[4];
    float energy;
    bool valid;
};
inline Variation membrane(Element elem, V p0, V p1, V p2) {
    V e1 = p1 - p0, e2 = p2 - p0;
    Q m = elem.inverseRest;
    V u = m.x * e1 + m.y * e2, v = m.z * e1 + m.w * e2;
    V cr = cross(u, v);
    float J = length(cr);
    Variation out = {};
    out.valid = (J > 1.e-8f);
    if (!out.valid)
        return out;
    // Isotropic membrane, shear modulus and area modulus in N/m.
    float area = elem.material.x, mu = elem.material.y, bulk = elem.material.z;
    float a2 = dot(u, u), b2 = dot(v, v), ab = dot(u, v);
    float distortion = ((a2 - b2) * (a2 - b2) + 4 * ab * ab) / (a2 + b2 + 2 * J);
    out.energy = area * (.5f * mu * distortion + .5f * bulk * (J - 1) * (J - 1));
    float d = (bulk * (J - 1) - mu) / J;
    V a = area * (mu * u + d * cross(v, cr)), b = area * (mu * v + d * cross(cr, u));
    out.g[1] = m.x * a + m.z * b;
    out.g[2] = m.y * a + m.w * b;
    out.g[0] = -out.g[1] - out.g[2];
    return out;
}
inline V normalDerivative(V n, float len, V grad) { return (grad - n * dot(n, grad)) / len; }
inline Variation bending(Element elem, V x0, V x1, V x2, V x3) {
    V a = x2 - x0, b = x3 - x0, c = x3 - x1, d = x2 - x1;
    V first = cross(a, b), second = cross(c, d), edge = x3 - x2;
    float al = length(first), bl = length(second), el = length(edge);
    Variation out = {};
    out.valid = al > 1.e-12f && bl > 1.e-12f && el > 1.e-8f;
    if (!out.valid)
        return out;
    V n1 = first / al, n2 = second / bl, t = edge / el, k = cross(n1, n2);
    float cs = dot(n1, n2), sn = dot(t, k), angle = atan2(sn, cs) - elem.material.y;
    float w = elem.material.x, fac = w * angle / (cs * cs + sn * sn);
    out.energy = .5f * w * angle * angle;
    float dc = -sn * fac, ds = cs * fac;
    V u = normalDerivative(n1, al, dc * n2 + ds * cross(n2, t));
    V v = normalDerivative(n2, bl, dc * n1 + ds * cross(t, n1));
    V ge = normalDerivative(t, el, ds * k);
    V ga = cross(b, u), gb = cross(u, a), gc = cross(d, v), gd = cross(v, c);
    out.g[0] = -ga - gb;
    out.g[1] = -gc - gd;
    out.g[2] = ga + gd - ge;
    out.g[3] = gb + gc + ge;
    return out;
}
struct PlaneTerm {
    V grad;
    float energy;
};
inline PlaneTerm contact(V x, V old, V normal, float gap, float radius, float stiffness, float mu, float oldLoad,
                         float epsilon, V bodyDelta) {
    float penetration = gap < radius ? radius - gap : 0.f;
    V relative = x - old - bodyDelta;
    V tangent = relative - normal * dot(relative, normal);
    float smoothing = sqrt(dot(tangent, tangent) + epsilon * epsilon);
    return {-stiffness * penetration * normal + (mu * oldLoad / smoothing) * tangent,
            .5f * stiffness * penetration * penetration + mu * oldLoad * (smoothing - epsilon)};
}
}
