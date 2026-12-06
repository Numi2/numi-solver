"""Matched force-free strain case for a flexible 40 cm square under gravity."""

import json
import sys
import time
from pathlib import Path

import mujoco
import numpy as np


def main():
    if len(sys.argv) not in (2, 3) or (
        len(sys.argv) == 3 and sys.argv[2] != "--inertial-control"
    ):
        raise SystemExit("usage: free_flight.py capture.json [--inertial-control]")
    inertial_control = len(sys.argv) == 3
    integrator = "implicit" if inertial_control else "discrete"
    elasticity = "none" if inertial_control else "both"
    path = Path(sys.argv[1])
    capture = json.loads(path.read_text())
    pre = np.array(capture["frames"][0]["positions"])
    faces = np.array(capture["triangles"], dtype=int)
    dt = float(capture["dt"])
    body_names = ["v" + str(i) for i in range(len(pre))]
    mass = np.zeros(len(pre))
    area = (
        np.linalg.norm(
            np.cross(
                pre[faces[:, 1]] - pre[faces[:, 0]], pre[faces[:, 2]] - pre[faces[:, 0]]
            ),
            axis=1,
        )
        / 2
    )
    for j in range(3):
        np.add.at(mass, faces[:, j], area * capture["density"] / 3)
    bodies = []
    for i, p in enumerate(pre):
        axes = "".join(
            f'<joint type="slide" axis="{axis}"/>'
            for axis in ("1 0 0", "0 1 0", "0 0 1")
        )
        bodies.append(
            f'<body name="v{i}" pos="{p[0]} {p[1]} {p[2]}"><inertial pos="0 0 0" mass="{mass[i]}" diaginertia="1e-7 1e-7 1e-7"/>{axes}</body>'
        )
    # Plane-stress small-strain moduli of Numi's areal membrane; use the
    # bending stiffness to choose the equivalent continuum shell thickness.
    shear, bulk = capture["shear"], capture["bulk"]
    poisson = (bulk - shear) / (bulk + shear)
    young_areal = 2 * shear * (1 + poisson)
    thickness = (12 * capture["bend"] * (1 - poisson**2) / young_areal) ** 0.5
    young = young_areal / thickness
    model = mujoco.MjModel.from_xml_string(f'''<mujoco><option timestep="{dt}" gravity="0 0 -9.81" integrator="{integrator}"/>
    <worldbody><geom type="plane" size="1 1 .01"/>{"".join(bodies)}</worldbody>
    <deformable><flex name="sheet" dim="2" radius=".0015" body="{" ".join(body_names)}" element="{" ".join(map(str, faces.ravel()))}">
    <elasticity young="{young}" poisson="{poisson}" thickness="{thickness}" elastic2d="{elasticity}"/></flex></deformable></mujoco>''')
    # A separate deformed state must develop an elastic restoring force.
    control = mujoco.MjData(model)
    control.qpos[3 * (len(pre) // 2) + 2] = 0.003
    mujoco.mj_forward(model, control)
    restoring = float(np.linalg.norm(control.qfrc_passive))
    if not inertial_control and not restoring > 1e-6:
        raise RuntimeError("Passive shell elasticity is inactive")
    timing = mujoco.MjData(model)
    durations = []
    for _ in capture["frames"][1:]:
        start = time.perf_counter_ns()
        mujoco.mj_step(model, timing)
        durations.append((time.perf_counter_ns() - start) / 1e6)
    data = mujoco.MjData(model)
    errors, contacts = [], []
    for frame in capture["frames"][1:]:
        mujoco.mj_step(model, data)
        mujoco.mj_forward(model, data)
        expected = np.asarray(frame["positions"])
        errors.append(
            float(np.max(np.linalg.norm(data.flexvert_xpos - expected, axis=1)))
        )
        contacts.append(int(data.ncon))
    print(
        json.dumps(
            {
                "version": mujoco.__version__,
                "integrator": integrator,
                "elastic2d": elasticity,
                "steps": len(errors),
                "vertices": len(pre),
                "triangles": len(faces),
                "elasticityControlN": restoring,
                "shellThicknessM": thickness,
                "massKg": float(mass.sum()),
                "contactCount": max(contacts),
                "maxVertexDifferenceM": max(errors),
                "mujocoColdMs": durations[0],
                "mujocoTotalMs": sum(durations),
                "mujocoP95SubstepMs": float(
                    np.quantile(durations[1:], 0.95, method="inverted_cdf")
                ),
            }
        )
    )
    return int(max(contacts) > 0 or max(errors) > 1.0e-6)


if __name__ == "__main__":
    sys.exit(main())
