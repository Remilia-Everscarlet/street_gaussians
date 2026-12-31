"""Build and install the local Waymo reader and ROCm extensions without in-tree artifacts."""

import os
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile

import torch
from torch.utils.cpp_extension import IS_HIP_EXTENSION, ROCM_HOME


def main():
    if not torch.version.hip or not IS_HIP_EXTENSION:
        sys.exit("Install ROCm PyTorch and set ROCM_HOME to the ROCm development kit.")
    if not (Path(ROCM_HOME) / "bin/hipcc").is_file():
        sys.exit(f"Missing hipcc under {ROCM_HOME}/bin")
    os.environ.setdefault("PYTORCH_ROCM_ARCH", "gfx1100")
    os.environ.setdefault("MAX_JOBS", "3")
    os.environ.setdefault("CXXFLAGS", "-O2 -g0")
    print(f"Building with {ROCM_HOME} for {os.environ['PYTORCH_ROCM_ARCH']}", flush=True)
    modules = Path(__file__).resolve().parents[1] / "submodules"
    packages = ["diff-gaussian-rasterization", "simple-knn", "simple-waymo-open-dataset-reader"]
    pip = [sys.executable, "-m", "pip", "--disable-pip-version-check"]
    # A clean copy also avoids reusing stale CUDA objects or updating tracked egg-info.
    with tempfile.TemporaryDirectory() as tmp:
        work = Path(tmp)
        ignore = shutil.ignore_patterns(".git", "build", "dist", "*.egg-info", "*.so", "__pycache__")
        sources = [shutil.copytree(modules / name, work / name, ignore=ignore) for name in packages]
        subprocess.run(pip + ["wheel", "--no-index", "--no-deps", "--no-build-isolation",
                              "--wheel-dir", work, *sources], check=True)
        subprocess.run(pip + ["install", "--no-index", "--no-deps", "--force-reinstall",
                              *sorted(work.glob("*.whl"))], check=True)


if __name__ == "__main__":
    main()
