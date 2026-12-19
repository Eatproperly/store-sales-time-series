"""Repository-root entry point. Default operation runs inference without retraining."""

import os
import sys
import subprocess
from pathlib import Path


def run(name, *args):
    print(name, *args, flush=True)
    subprocess.run([sys.executable, "-u", name, *args], env=env, check=True)


if __name__ == "__main__":
    assert Path("zero/results/submission_zero.csv").is_file(), (
        "Start from the repository root"
    )
    env = os.environ.copy()
    env["PYTHONPATH"] = os.pathsep.join(
        [
            str(Path("zero").resolve()),
            str(Path("src").resolve()),
            env.get("PYTHONPATH", ""),
        ]
    )
    env.update(
        OMP_NUM_THREADS="1",
        OPENBLAS_NUM_THREADS="1",
        MKL_NUM_THREADS="1",
        OMP_WAIT_POLICY="PASSIVE",
    )
    if "--train" in sys.argv:
        import shutil

        if Path("round2/cache/index.npz").exists() and "--resume" not in sys.argv:
            raise SystemExit(
                "Use a clean checkout or --resume to retain completed fits."
            )
        run("zero/data_check.py")
        run("zero/features.py")
        run("round2/previous.py", "full")
        run("round2/previous.py")
        run("round2/panel.py")
        shutil.copyfile("round2/cache/cols.txt", "round2/results/features.txt")
        run("round2/analytical.py")
        run("round2/learn.py")
        run("round2/boost.py")
        run("round2/replay.py")
        run("round2/ensemble.py", "select", "score", "submissions")
        run("round2/stress.py")
    run("round2/infer.py")
    if "--train" in sys.argv:
        run("round2/audit.py")
    if "--train" in sys.argv or "--report" in sys.argv:
        run("round2/publish.py")
