"""Exercise an interior crossing and a separated tangential pass in the independent auditor."""

import json
import subprocess
import sys
import tempfile
from pathlib import Path


def main():
    inside = [[0, 0, 0.1], [0.1, 0, 0.1], [0, 0.1, 0.1]]
    with tempfile.TemporaryDirectory() as tmp:
        for name, end_z, expected in [("grazing", 0.10003, 0), ("crossing", 0.08, 1)]:
            frames = []
            for shift, z in [(-0.01, 0.12), (0.01, end_z)]:
                moving = [
                    [x + shift, y, z]
                    for x, y in ((0.02, 0.02), (0.055, 0.02), (0.02, 0.055))
                ]
                frames.append({"positions": inside + moving, "pads": []})
            doc = {
                "format": "numi.cloth.v1",
                "triangles": [[0, 1, 2], [3, 4, 5]],
                "frames": frames,
            }
            path = Path(tmp) / (name + ".json")
            path.write_text(json.dumps(doc))
            run = subprocess.run([sys.argv[1], path], capture_output=True, text=True)
            report = json.loads(run.stdout)
            if run.returncode != expected or (report["uncertifiedSweeps"] > 0) != bool(
                expected
            ):
                raise RuntimeError(f"{name}: {run.returncode} {report}")


if __name__ == "__main__":
    main()
