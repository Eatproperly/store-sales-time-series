"""Run at the repository root. A normal run never trains models or overwrites published CSVs."""

import argparse
import os
import subprocess
import sys
from pathlib import Path


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--train",
        action="store_true",
        help="Retrain V3 and rebuild the new V2 history. Use a clean checkout.",
    )
    parser.add_argument(
        "--report",
        action="store_true",
        help="Execute the report notebook and refresh its HTML.",
    )
    args = parser.parse_args()
    if not Path("round2/results/submission_v2.csv").exists():
        raise SystemExit(
            "Run from the repository root with the archived round2 artifacts."
        )
    env = os.environ.copy()
    dirs = [
        str(Path(folder).resolve()) for folder in ("round3", "round2", "zero", "src")
    ]
    env.update(
        PYTHONPATH=os.pathsep.join([*dirs, env.get("PYTHONPATH", "")]),
        OMP_NUM_THREADS="1",
        OPENBLAS_NUM_THREADS="1",
        MKL_NUM_THREADS="1",
        OMP_WAIT_POLICY="PASSIVE",
    )

    def run(script, *argv):
        print(script, *argv, flush=True)
        subprocess.run([sys.executable, "-u", script, *argv], env=env, check=True)

    if args.train:
        run("zero/data_check.py")
        run("zero/features.py")
        run("round2/panel.py")
        run("round3/reference_v2.py")
        run("round3/sequence.py")
        run("round3/memory_net.py")
        run("round3/analogs.py", "generate", "fit")
        run("round3/peers.py")
        run("round3/calibration.py")
        run("round3/selection.py")
        run("round3/evaluation.py")
        run("round3/reproduce.py", "--export")
    run("round3/reproduce.py")
    run("round3/verify.py", *(["--training"] if args.train else []))
    if args.train or args.report:
        run("round3/publish.py")


if __name__ == "__main__":
    main()
