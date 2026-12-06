#pragma once
#include "Closest.h"
namespace nccloth {
struct Config {
    U counts;   // vertices, triangles, edges, all elastic elements
    U limits;   // pairs per query, incidence per vertex, iterations, reserved
    Q material; // time step, cloth skin, contact stiffness N/m, friction
    Q world;    // plane height, gravity z, trust radius per step, friction smoothing m
};
// World-space sphere center and hard radius at both ends of the rigid substep.
struct PadMotion {
    Q start, end, bodyOrigin, properties;
}; // properties = friction, stiffness N/m, enabled, reserved
struct PadResult {
    Q force, torque;
}; // wrench on the rigid body at its origin
struct Pair {
    U nodes;
}; // query row determines VT or EE
struct PairResult {
    Q grad;
    Q weights;
    Q slip;
    Q slipWeights;
};
} // namespace nccloth
