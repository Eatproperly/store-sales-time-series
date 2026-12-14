"""Run from repository root. Each training stage has its own process to release memory."""

from pathlib import Path
import os
import subprocess
import sys

if __name__ == "__main__":
    env = os.environ.copy()
    env["PYTHONPATH"] = os.pathsep.join(
        [str(Path("src").resolve()), env.get("PYTHONPATH", "")]
    )
    env.update(OMP_NUM_THREADS="2", OPENBLAS_NUM_THREADS="1", MKL_NUM_THREADS="1")
    assert Path("Store_Sales.ipynb").exists(), "Run from repository root"
    if Path("zero/cache/train.npy").exists() and "--resume" not in sys.argv:
        raise SystemExit(
            "Use --resume to reuse trained trees or move zero/cache aside to retrain."
        )

    def stage(module, *args):
        print("Run", module, *args, flush=True)
        subprocess.run(
            [sys.executable, "-u", "zero/" + module + ".py", *args], env=env, check=True
        )

    stage("data_check")
    stage("features")
    stage("reference")
    stage("probe", "prepare")
    stage("control")
    stage("trees", "tree", "no_graph")
    stage("net")
    stage("select_model")
    stage("report")
    stage("verify")
    sys.path.insert(0, str(Path("src").resolve()))
    from probe import PROBES

    stage("control", *PROBES)
    stage("net", *PROBES)
    stage("probe")
    stage("publish")
