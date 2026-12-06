"""Held-out load inversion for Olson (1984), Georgia Tech, table B13, sample 6883 unsheared."""

import json
import math
import subprocess
import sys
from pathlib import Path

# A balance-calibrated one-inch-diameter foot. The paper reports pressure-controlled
# loading and the average of three thickness readings after five seconds.
INCH = 0.0254
PSI = 6894.757293168


def main():
    runner, library, calibration = sys.argv[1:]
    table = Path(calibration).with_name("terry-6883-check.tsv").read_text().splitlines()
    rows = [
        tuple(map(float, row.split()))
        for row in table
        if row and not row.startswith("#")
    ]
    thickness_in, pressure_psi = zip(*rows)
    command = [runner, "--platen", library, calibration, str(INCH)]
    arguments = [str(h * INCH) for h in thickness_in]
    result = json.loads(subprocess.check_output(command + arguments, text=True))
    area = math.pi * (INCH / 2) ** 2
    assert len(result["loadsN"]) == len(thickness_in)
    rows = []
    for thickness, psi, predicted in zip(thickness_in, pressure_psi, result["loadsN"]):
        observed = psi * PSI * area
        rows.append(
            dict(
                gapMM=thickness * 25.4,
                appliedN=observed,
                predictedN=predicted,
                relativeError=abs(predicted / observed - 1),
            )
        )
    worst = max(row["relativeError"] for row in rows)
    rms = math.sqrt(
        sum((r["predictedN"] - r["appliedN"]) ** 2 for r in rows) / len(rows)
    )
    # Diameter scaling also exercises units and prevents a hard-coded force table.
    small = json.loads(
        subprocess.check_output(command[:-1] + [str(INCH / 2)] + arguments, text=True)
    )
    for a, b in zip(result["loadsN"], small["loadsN"]):
        assert math.isclose(a, 4 * b, rel_tol=1.0e-5)
    assert subprocess.run(command + ["0.0005"], capture_output=True).returncode != 0
    print(
        json.dumps(
            dict(
                material="Dundee Mills 6883 unsheared",
                method="five-second platen loading",
                maxRelativeError=worst,
                rmseN=rms,
                rows=rows,
            )
        )
    )
    return int(
        worst >= 0.10 or not math.isclose(result["areaM2"], area, rel_tol=1.0e-6)
    )


if __name__ == "__main__":
    sys.exit(main())
