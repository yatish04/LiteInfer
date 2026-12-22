"""Build and test LiteInfer on a cloud GPU with one command, via Modal.

    modal run scripts/modal_ci.py                  # tests + demos on a T4
    modal run scripts/modal_ci.py --gpu L4         # pick another GPU
    modal run scripts/modal_ci.py --bazel "test //tests:rl_test"

It uploads your working copy as it is (no commit or push needed), runs
scripts/gpu_setup.sh on the GPU machine, runs the Bazel commands, streams
the output here, and exits non-zero if anything fails.

Bazel's download and build caches live in a Modal Volume, so only the
first run pays for fetching dependencies. To start clean:
    modal volume delete liteinfer-bazel-cache

One-time setup:  pip install modal && modal setup
"""

import shlex
import sys
from pathlib import Path

import modal

REPO_ROOT = Path(__file__).resolve().parent.parent
DEFAULT_GPU = "T4"
CACHE_DIR = "/cache"

# What a plain `modal run scripts/modal_ci.py` does, in order. It stops at the
# first failure.
DEFAULT_COMMANDS = [
    ["test", "//tests/..."],
    ["run", "//refs:rl_demo"],
    ["run", "//src:liteinfer"],
]

# Readable streamed output: colors on, no redrawing progress bar.
BAZEL_FLAGS = ["--color=yes", "--curses=no"]

# Local files not worth uploading (Bazel's output symlinks can point at GBs).
UPLOAD_IGNORE = [
    ".git",
    "bazel-*",
    "MODULE.bazel.lock",
    "user.bazelrc*",
    ".vscode",
    "**/__pycache__",
    "**/.ipynb_checkpoints",
]

image = (
    modal.Image.from_registry(
        "nvidia/cuda:12.4.1-devel-ubuntu22.04", add_python="3.12"
    )
    .apt_install("g++", "git", "curl")
    # Install Bazel at image-build time with the same pinned, checksum-checked
    # bazelisk the Colab notebook uses.
    .add_local_file(
        REPO_ROOT / "scripts" / "gpu_setup.sh",
        "/opt/liteinfer/gpu_setup.sh",
        copy=True,
    )
    .run_commands("bash /opt/liteinfer/gpu_setup.sh --bazel-only")
    .env({"CUDA_PATH": "/usr/local/cuda"})
    # Added last and not copied into the image, so editing code does not
    # rebuild the image.
    .add_local_dir(REPO_ROOT, "/src", ignore=UPLOAD_IGNORE)
)

cache = modal.Volume.from_name("liteinfer-bazel-cache", create_if_missing=True)
app = modal.App("liteinfer-ci")


@app.function(
    image=image, gpu=DEFAULT_GPU, volumes={CACHE_DIR: cache}, timeout=30 * 60
)
def ci(commands: list[list[str]]) -> int:
    import os
    import shutil
    import subprocess

    # /src is read-only; Bazel writes into the workspace (symlinks, lockfile).
    work = "/work"
    shutil.rmtree(work, ignore_errors=True)
    shutil.copytree("/src", work, symlinks=True)

    os.environ["BAZELISK_HOME"] = f"{CACHE_DIR}/bazelisk"
    if subprocess.run(["bash", "scripts/gpu_setup.sh"], cwd=work).returncode:
        return 1

    with open(f"{work}/user.bazelrc", "a") as rc:
        rc.write(
            "# Added by scripts/modal_ci.py\n"
            f"common --repository_cache={CACHE_DIR}/repo\n"
            f"build --disk_cache={CACHE_DIR}/disk\n"
            # Modal runs containers under gVisor, where Bazel's namespace-based
            # linux-sandbox may be unavailable; this sandbox needs nothing.
            "build --spawn_strategy=processwrapper-sandbox\n"
        )

    try:
        for cmd in commands:
            print(f"\n==> bazel {shlex.join(cmd)}", flush=True)
            code = subprocess.run(
                ["bazel", cmd[0], *BAZEL_FLAGS, *cmd[1:]], cwd=work
            ).returncode
            if code:
                return code
        return 0
    finally:
        cache.commit()


@app.local_entrypoint()
def main(gpu: str = DEFAULT_GPU, bazel: str = ""):
    commands = [shlex.split(bazel)] if bazel else DEFAULT_COMMANDS
    fn = ci if gpu == DEFAULT_GPU else ci.with_options(gpu=gpu)
    code = fn.remote(commands)
    print(f"\nLiteInfer CI on {gpu}: " + ("PASSED" if code == 0 else f"FAILED (exit {code})"))
    if code:
        sys.exit(code)
