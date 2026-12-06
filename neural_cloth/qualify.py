"""Measure positions, rigid-finger impulse and projected overlap in native captures."""

import argparse
import json
import math
from pathlib import Path

import numpy as np
from shapely.geometry import Polygon
from shapely.ops import unary_union


def measure(path):
    data = json.loads(path.read_text())
    frames = data["frames"]
    points = np.asarray([f["positions"] for f in frames], dtype=float)
    if not np.isfinite(points).all():
        raise ValueError("Nonfinite recording")
    n = points.shape[1]
    side = math.isqrt(n)
    if side * side != n or side % 2 != 1:
        raise ValueError("Expected odd square qualification mesh")
    if not len(frames) > 1:
        raise ValueError("No accepted intervals")
    tri = np.array(data["triangles"], dtype=int)
    pos = points[-1]
    groups = (tri // side).min(axis=1) >= (side - 1) // 2

    def area_group(mask):
        return unary_union([Polygon(pos[t, :2]) for t in tri[mask]])

    halves = [area_group(mask) for mask in (groups, ~groups)]
    overlap = halves[0].intersection(halves[1]).area / 0.08
    corners = np.linalg.norm(pos[[0, side - 1]] - pos[[-side, -1]], axis=1)
    times = np.array([f["steps"] for f in frames]) * data["dt"]
    # Only substep captures resolve an integrated force impulse. Full control
    # frames can still be used for the independent geometry and position metrics.
    pads = [f["pads"] for f in frames[1:]]
    impulse = None
    if all(len(p) == 2 for p in pads) and all(
        np.diff([f["steps"] for f in frames]) == 1
    ):
        impulse = (
            np.sum(np.linalg.norm(np.array(pads)[:, :, 4:7], axis=2), axis=0)
            * data["dt"]
        )
    # Track the material point initially flanked by the two pads, at peak arm lift
    # before release. Pickup failure remains measurable even when the towel stays flat.
    slip = None
    if impulse is not None:
        centers = np.asarray(pads)[:, :, :3].mean(axis=1)
        grasp = min(len(centers), int(3.0 / data["dt"]))
        apex = int(np.argmax(centers[:grasp, 2]))
        marker = int(np.argmin(np.linalg.norm(points[1] - centers[0], axis=1)))
        slip = float(
            np.linalg.norm(
                (points[apex + 1, marker] - centers[apex])
                - (points[1, marker] - centers[0])
            )
        )
    return dict(
        graspMarkerSlipM=slip,
        acceptedTimeS=float(times[-1]),
        overlapFraction=float(overlap),
        cornerErrorM=corners.tolist(),
        peakEdgeLiftM=float(np.max(points[:, :side, 2] - points[0, :side, 2])),
        peakEdgeCenterLiftM=float(
            np.max(points[:, side // 2, 2] - points[0, side // 2, 2])
        ),
        substepFingerImpulseNs=None if impulse is None else impulse.tolist(),
    ), points


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("capture", type=Path)
    p.add_argument("--peer", type=Path)
    args = p.parse_args()
    result, points = measure(args.capture)
    if args.peer:
        peer, other = measure(args.peer)
        result["sameFrameCount"] = points.shape == other.shape
        if points.shape == other.shape:
            d = np.linalg.norm(points - other, axis=2)
            result["positionRmsM"] = float(np.sqrt(np.mean(d * d)))
            result["worstFrameRmsM"] = float(np.sqrt(np.max(np.mean(d * d, axis=1))))
            if result["substepFingerImpulseNs"] and peer["substepFingerImpulseNs"]:
                a = np.asarray(result["substepFingerImpulseNs"])
                b = np.asarray(peer["substepFingerImpulseNs"])
                result["impulseRelativeDifference"] = np.divide(
                    np.abs(a - b),
                    np.maximum(a, b),
                    out=np.zeros_like(a),
                    where=np.maximum(a, b) > 1.0e-8,
                ).tolist()
    print(json.dumps(result, sort_keys=True))


if __name__ == "__main__":
    main()
