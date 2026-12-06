# Neural cloth on Apple GPUs

This module runs the released NeDO optimizer on native Metal. Numi computes the physical potential, its gradient, and contacts. The network proposes displacements. A step advances the cloth only after its residual and swept geometry pass. The production Panda adapter and viewer live in Numi Lab.

## Physics and replay

The triangular mesh uses lumped mass, implicit Euler inertia, membrane stretch and shear, dihedral bending, gravity, unilateral contact, and regularized lagged friction. Broad-phase bounds include the allowed nodal displacement. Fixed-capacity contact lists fail closed on overflow. The table is horizontal. Each robot contact surface is a hard spherical pad inside a compliant shell. These fixtures use authored synthetic material parameters.

The solver combines learned proposals, L-BFGS, damped Newton-CG, and colored vertex block descent. Learned history follows the displacement actually applied. The coupled world may reject a whole tick after resolving the real finger pose. A fixed FP32 multiply-accumulate order makes the inference path reproducible across the two qualified GPUs. The mixed-precision path is available in the parity harness.

The auditor independently evaluates linearly swept vertex–triangle, edge–edge and pad–triangle clearance in double precision. An unresolved interval fails the audit. Material changes, timestep changes, and coarser capture intervals require new evidence.

## Reproduce

On macOS with Xcode Metal tools and CMake, run from the solver repository root.

```sh
cmake -S . -B build -DBUILD_TESTING=ON -DCMAKE_BUILD_TYPE=Release
cmake --build build --target numi-cloth numi-cloth-audit numi-cloth-gradients numi-nedo-parity numi-material-transfer
ctest --test-dir build -R neural_cloth --output-on-failure
```

The standalone runner accepts a Metal library, weight file, scene, optimizer, square grid side, step count, iteration budget and optional capture path. Scenes include a pinned drape, a two-sheet drape, fingertip pressure, and rollback tests. The numerical alternatives are L-BFGS and vertex block descent. The test command above exercises both the runner and independent audit.

```sh
build/neural_cloth/numi-cloth build/neural_cloth/NumiNeuralCloth.metallib \
  neural_cloth/resources/nedo-fp32.bin layers neural 11 150 12 layers.json
build/neural_cloth/numi-cloth-audit layers.json
```

## Transfer tests

The material-transfer executable exercises the same frozen weights on four force-controlled tetrahedron states using the existing Metal neo-Hookean kernel. It checks height and force against the analytical uniaxial solution. A separate two-node stitch fixture checks elastic tension, a perfectly plastic return map, permanent set after unloading, and a brittle traction threshold. Removing the stitch builds a disconnected graph and resets its history before the next solve. The harness counts accepted learned and numerical updates. These checks qualify individual material laws and a changed graph. Full garments with tearing and solid contact need scene-level validation.

## Checkpoint and license

The exporter transposes the upstream linear weights into a packed FP32 file and generates recurrent test vectors with the original PyTorch implementation. The package contains 113,574 parameters. Upstream revision `d8584335350e9171096d852378e55f47f60b82b8`, checkpoint SHA-256 `2be06733c735120e89ad008b1a79e216290a3026db9b83d5cb6389e06b3c498f`, packed weights SHA-256 `80f49305b15da996d877e91044f1c01e92ffbd6b28ee97b0fa3d757a4d63e582`. The loader verifies the packed file before creating any layer. The upstream Apache License 2.0 accompanies the weights. [NeDO release](https://github.com/zhojyu/nedo/tree/d8584335350e9171096d852378e55f47f60b82b8) · [Paper](https://zhoujingyu.com/nedo.pdf)

```sh
python neural_cloth/export_checkpoint.py /path/to/pinned/nedo /tmp/nedo-reference
cmp neural_cloth/resources/nedo-fp32.bin /tmp/nedo-reference/nedo-fp32.bin
cmp neural_cloth/resources/parity.bin /tmp/nedo-reference/parity.bin
```

## Cached tangents, free translation and measured forces

The coupled Panda solver can build elastic tangent blocks once per Newton iterate, assemble shared blocks by vertex pair, and cache the current self-contact tangents for all Krylov products. Exact energy and residual evaluations, swept geometry checks and the transaction still decide acceptance. The flat eight-feature packet scan retains exhaustive feature order. The collision benchmark runs both scans on identical meshes and checks every ordered pair and rejection bit.

The synchronous runner recognizes horizontal stress-free sheets in vertical translation. It certifies separation, tests for pins and pads, and checks the actual implicit residual and floor clearance on each step. Disturbed sheets resume the general solver. Run `free_flight.py` on a 30-step drop recording to compare against a MuJoCo shell with stretch and bending enabled. Its optional `--inertial-control` reproduces the earlier strain-free comparison.

The flat-platen experiment evaluates measured through-thickness compression in Metal. The five calibration knots for unsheared Dundee Mills 6883 are disjoint from the five validation readings. The one-inch platen loads a four-inch-square specimen. Thickness was measured after five seconds and averaged over three readings. The model interpolates pressure in inverse-cubic thickness within the measured range. Open **Measured forces** in the Mac towel window to run it. The spherical Panda finger model and the planar material measurement have different contact geometry. [Georgia Tech report, Table B13](https://repository.gatech.edu/server/api/core/bitstreams/26c3d6cf-6b3d-4cef-bc6b-7387854b8bc6/content)
