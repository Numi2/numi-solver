#pragma once
#include "ClothTypes.h"
#include "NeuralOptimizer.hpp"
#include <set>
#include <cmath>

namespace nc {
struct Material {
    float density = .32f, shear = 35, bulk = 80, bending = 8.e-5f;
};
struct Mesh {
    Graph graph;
    std::vector<simd_float4> rest;
    std::vector<nccloth::Element> elements;
    std::vector<simd_uint2> edges;
    std::vector<uint32_t> offsets, entries, colors;
    unsigned colorCount = 0;
    uint32_t triangles = 0;
};
inline Mesh square(unsigned side, float length, const Material &material, bool pinEdge = false) {
    if (side < 3 || side > 128 || !(length > 0) || !(material.density > 0))
        throw std::runtime_error("Invalid towel mesh");
    Mesh m;
    unsigned n = side * side;
    float h = length / (side - 1);
    m.graph.pins.resize(n);
    m.rest.resize(n);
    std::vector<std::set<unsigned>> adj(n);
    std::vector<std::vector<unsigned>> incidence(n);
    std::map<std::pair<unsigned, unsigned>, std::vector<unsigned>> across;
    for (unsigned j = 0; j < side; ++j)
        for (unsigned i = 0; i < side; ++i) {
            unsigned k = j * side + i;
            m.rest[k] = {i * h - length / 2, j * h - length / 2, .15f, 0};
            adj[k].insert(k);
            m.graph.pins[k] = pinEdge && j == 0;
        }
    auto addElement = [&](nccloth::Element e, unsigned count) {
        auto index = unsigned(m.elements.size());
        m.elements.push_back(e);
        for (unsigned j = 0; j < count; ++j)
            incidence[e.nodes[j]].push_back(4 * index + j);
    };
    auto triangle = [&](unsigned a, unsigned b, unsigned c) {
        auto u = m.rest[b] - m.rest[a], v = m.rest[c] - m.rest[a];
        float det = u.x * v.y - u.y * v.x;
        float area = .5f * det;
        nccloth::Element e{{a, b, c, UINT32_MAX},
                           {v.y / det, -u.y / det, -v.x / det, u.x / det},
                           {area, material.shear, material.bulk, 0}};
        // Columns of F are D_s * inverse(D_m) with rest edge vectors in columns.
        addElement(e, 3);
        for (unsigned j = 0; j < 3; ++j) {
            unsigned i = e.nodes[j], k = e.nodes[(j + 1) % 3], o = e.nodes[(j + 2) % 3];
            m.rest[i].w += area * material.density / 3;
            adj[i].insert(k);
            adj[k].insert(i);
            across[std::minmax(i, k)].push_back(o);
        }
    };
    for (unsigned j = 0; j < side - 1; ++j)
        for (unsigned i = 0; i < side - 1; ++i) {
            unsigned a = j * side + i, b = a + 1, c = a + side, d = c + 1;
            triangle(a, b, d);
            triangle(a, d, c);
        }
    m.triangles = (uint32_t)m.elements.size();
    for (const auto &[edge, op] : across) {
        auto [a, b] = edge;
        m.edges.push_back(simd_uint2{a, b});
        if (op.size() == 2) {
            float len = simd_length(m.rest[a].xyz - m.rest[b].xyz);
            float weight = 3.f * material.bending * len * len / (h * h);
            addElement({{op[0], op[1], a, b}, {}, {weight, 0, 0, 0}}, 4);
        }
    }
    m.graph.rows.push_back(0);
    m.offsets.push_back(0);
    for (unsigned i = 0; i < n; ++i) {
        m.graph.neighbors.insert(m.graph.neighbors.end(), adj[i].begin(), adj[i].end());
        m.graph.rows.push_back((uint32_t)m.graph.neighbors.size());
        m.entries.insert(m.entries.end(), incidence[i].begin(), incidence[i].end());
        m.offsets.push_back((uint32_t)m.entries.size());
    }
    m.colors.assign(n, UINT32_MAX);
    for (unsigned i = 0; i < n; ++i) {
        std::set<unsigned> used;
        for (unsigned key : incidence[i]) {
            auto nodes = m.elements[key / 4].nodes;
            for (unsigned k = 0; k < 4; ++k)
                if (nodes[k] != UINT32_MAX)
                    used.insert(m.colors[nodes[k]]);
        }
        unsigned color = 0;
        while (used.count(color))
            ++color;
        m.colors[i] = color;
        m.colorCount = std::max(m.colorCount, color + 1);
    }
    return m;
}
// Join disjoint square sheets while retaining triangle-first ordering for contact.
inline Mesh stackedSheets(unsigned side, float length, const Material &material) {
    Mesh sheet = square(side, length, material, true), m;
    const unsigned n = unsigned(sheet.rest.size()), t = sheet.triangles, b = unsigned(sheet.elements.size()) - t;
    m.triangles = 2 * t;
    m.colorCount = sheet.colorCount;
    std::vector<std::vector<unsigned>> incidence(2 * n);
    for (unsigned layer = 0; layer < 2; ++layer) {
        unsigned base = layer * n;
        for (unsigned i = 0; i < n; ++i) {
            auto p = sheet.rest[i];
            p.z = .065f + .008f * layer;
            p.x += .006f * layer;
            p.y += .003f * layer;
            m.rest.push_back(p);
            m.colors.push_back(sheet.colors[i]);
            m.graph.pins.push_back(layer ? 0 : sheet.graph.pins[i]);
            m.graph.rows.push_back(unsigned(m.graph.neighbors.size()));
            for (unsigned k = sheet.graph.rows[i]; k < sheet.graph.rows[i + 1]; ++k)
                m.graph.neighbors.push_back(base + sheet.graph.neighbors[k]);
        }
        for (auto edge : sheet.edges)
            m.edges.push_back(edge + base);
    }
    for (unsigned kind = 0; kind < 2; ++kind)
        for (unsigned layer = 0; layer < 2; ++layer) {
            for (unsigned k = kind ? t : 0; k < (kind ? t + b : t); ++k) {
                auto element = sheet.elements[k];
                unsigned idx = unsigned(m.elements.size());
                for (unsigned j = 0; j < (kind ? 4u : 3u); ++j) {
                    element.nodes[j] += layer * n;
                    incidence[element.nodes[j]].push_back(4 * idx + j);
                }
                m.elements.push_back(element);
            }
        }
    m.graph.rows.push_back(unsigned(m.graph.neighbors.size()));
    for (const auto &row : incidence) {
        m.offsets.push_back(unsigned(m.entries.size()));
        m.entries.insert(m.entries.end(), row.begin(), row.end());
    }
    m.offsets.push_back(unsigned(m.entries.size()));
    return m;
}
} // namespace nc
