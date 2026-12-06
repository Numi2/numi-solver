#pragma once
#include "ClothEnergy.h"
namespace nccloth {
inline float unitInterval(float x) { return x < 0 ? 0 : (x > 1 ? 1 : x); }
struct Stencil {
    V difference;
    Q weights;
};
// Closest point on the triangle, including edges and vertices.
inline Stencil vertexTriangle(V p, V a, V b, V c) {
    V ab = b - a, ac = c - a, ap = p - a;
    float d1 = dot(ab, ap), d2 = dot(ac, ap);
    float u = 0, v = 0;
    if (d1 <= 0 && d2 <= 0) {
    } else {
        V bp = p - b;
        float d3 = dot(ab, bp), d4 = dot(ac, bp);
        if (d3 >= 0 && d4 <= d3)
            u = 1;
        else {
            float vc = d1 * d4 - d3 * d2;
            if (vc <= 0 && d1 >= 0 && d3 <= 0)
                u = d1 / (d1 - d3);
            else {
                V cp = p - c;
                float d5 = dot(ab, cp), d6 = dot(ac, cp);
                float vb = d5 * d2 - d1 * d6, va = d3 * d6 - d5 * d4;
                if (d6 >= 0 && d5 <= d6)
                    v = 1;
                else if (vb <= 0 && d2 >= 0 && d6 <= 0)
                    v = d2 / (d2 - d6);
                else if (va <= 0 && d4 - d3 >= 0 && d5 - d6 >= 0) {
                    v = (d4 - d3) / ((d4 - d3) + (d5 - d6));
                    u = 1 - v;
                } else {
                    float inv = 1 / (va + vb + vc);
                    u = vb * inv;
                    v = vc * inv;
                }
            }
        }
    }
    return {ap - u * ab - v * ac, Q{1, -(1 - u - v), -u, -v}};
}
inline Stencil edgeEdge(V a, V b, V c, V d) {
    V e = b - a, f = d - c, r = a - c;
    float A = dot(e, e), B = dot(e, f), C = dot(f, f), D = dot(e, r), E = dot(f, r);
    float det = A * C - B * B;
    float s = det > 1.e-8f * A * C ? unitInterval((B * E - C * D) / det) : 0;
    float t = C > 1.e-20f ? (B * s + E) / C : 0;
    if (t < 0) {
        t = 0;
        s = A > 1.e-20f ? unitInterval(-D / A) : 0;
    } else if (t > 1) {
        t = 1;
        s = A > 1.e-20f ? unitInterval((B - D) / A) : 0;
    }
    return {r + s * e - t * f, Q{1 - s, s, t - 1, -t}};
}
} // namespace nccloth
