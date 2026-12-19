"""Entry point for V4 inference, checking saved forecasts and training."""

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
        help="Rebuild V4 on top of the archived V3 forecasts.",
    )
    parser.add_argument(
        "--refresh-v3",
        action="store_true",
        help="Also retrain V3 controls for the extra records when training V4.",
    )
    parser.add_argument(
        "--report",
        action="store_true",
        help="Run the Markdown and notebook report generator.",
    )
    args = parser.parse_args()
    if args.refresh_v3 and not args.train:
        parser.error("--refresh-v3 requires --train")
    if not Path("round3/results/submission_v3.csv").exists():
        raise SystemExit("Run from the repository root.")
    env = os.environ.copy()
    paths = [
        str(Path(x).resolve()) for x in ("round4", "round3", "round2", "zero", "src")
    ]
    env.update(
        PYTHONPATH=os.pathsep.join([*paths, env.get("PYTHONPATH", "")]),
        OMP_WAIT_POLICY="PASSIVE",
        OMP_NUM_THREADS="1",
        MKL_NUM_THREADS="1",
        OPENBLAS_NUM_THREADS="1",
    )

    def run(*cmd):
        print(*cmd, flush=True)
        subprocess.run([sys.executable, "-u", *cmd], env=env, check=True)

    if args.train:
        run("zero/data_check.py")
        run("-c", "import features as f;f.load()")
        run("round2/panel.py")
        run("round3/analogs.py", "generate")
        run("round4/prepare.py")
        if args.refresh_v3:
            run("zero/features.py")
            run("round3/sequence.py")
            run("round4/replay_v3.py")
        run("round4/demand.py")
        run("round4/occasion.py")
        run("round4/hurdle.py")
        run("round4/patterns.py")
        run("round4/choose.py")
        run("round4/backtest.py")
        run("round4/diagnose.py")
    run("round4/submit.py", *(["--export"] if args.train else []))
    run("round4/audit.py", *(["--full"] if args.train else []))
    if args.train or args.report:
        run("round4/report.py")


if __name__ == "__main__":
    main()
