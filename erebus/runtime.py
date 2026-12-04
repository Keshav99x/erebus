"""Paths, provenance and explicit device selection; no inference on import."""
from datetime import datetime, timezone
from pathlib import Path
from importlib import metadata
import hashlib
import json
import os
import platform
import shutil
import subprocess
import sys

ROOT = Path(os.environ.get("EREBUS_ROOT", Path(__file__).resolve().parents[1])).resolve()


def path(value):
    p = Path(value).expanduser()
    return p.resolve() if p.is_absolute() else (ROOT / p).resolve()


def sha256(filename):
    h = hashlib.sha256()
    with Path(filename).open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()


def write_json(filename, value):
    p = Path(filename)
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(json.dumps(value, indent=2, sort_keys=True, default=str) + "\n")


def setup_runtime():
    cache = path("artifacts/runtime")
    cache.mkdir(parents=True, exist_ok=True)
    os.environ.setdefault("YOLO_CONFIG_DIR", str(cache))
    os.environ.setdefault("MPLCONFIGDIR", str(cache / "matplotlib"))
    os.environ.setdefault("WANDB_MODE", "disabled")
    os.environ.setdefault("YOLO_OFFLINE", "1")
    os.environ.setdefault("YOLO_AUTOINSTALL", "false")
    os.environ.setdefault("PYTHONDONTWRITEBYTECODE", "1")
    # Ultralytics' font checker can fetch fonts even in offline mode. Supply
    # bundled Matplotlib glyphs for fresh caches; preserve any existing fonts.
    font_cache = Path(os.environ["YOLO_CONFIG_DIR"])
    font_cache.mkdir(parents=True, exist_ok=True)
    try:
        from matplotlib import get_data_path
        bundled = Path(get_data_path()) / "fonts/ttf/DejaVuSans.ttf"
    except ImportError:
        bundled = None
    if bundled is not None and bundled.is_file():
        for name in ("Arial.ttf", "Arial.Unicode.ttf"):
            target = font_cache / name
            if not target.exists():
                shutil.copyfile(bundled, target)


def device(requested):
    import torch
    if requested == "auto":
        return "0" if torch.cuda.is_available() else "cpu"
    if requested == "cpu":
        return "cpu"
    if requested in {"cuda", "cuda:0"}:
        requested = "0"
    if not requested.isdigit():
        raise ValueError("Device must be auto, cpu, or a single CUDA device index (e.g. 0).")
    if not torch.cuda.is_available() or int(requested) >= torch.cuda.device_count():
        raise RuntimeError("CUDA device is unavailable in this process. Check nvidia-smi/device access or use --device cpu.")
    return requested


def environment(check_cuda=False):
    import torch
    names = ("ultralytics", "torch", "torchvision", "numpy", "opencv-python", "PyYAML", "scipy", "pytest", "colcon-core", "setuptools")
    versions = {}
    for name in names:
        try:
            versions[name] = metadata.version(name)
        except metadata.PackageNotFoundError:
            versions[name] = None
    report = {"time_utc": datetime.now(timezone.utc).isoformat(), "python": sys.version,
              "python_executable": sys.executable, "platform": platform.platform(),
              "versions": versions, "torch_runtime_version": torch.__version__, "cuda_build": torch.version.cuda,
              "cuda_available": torch.cuda.is_available(), "cuda_device_count": torch.cuda.device_count(),
              "cuda_compute_verified": False,
              "source_sha256": {p.name: sha256(p) for p in Path(__file__).parent.glob("*.py")}}
    try:
        smi = subprocess.run(["nvidia-smi", "--query-gpu=name,driver_version,memory.total", "--format=csv,noheader"], capture_output=True, text=True, timeout=15)
        report["nvidia_smi"] = {"returncode": smi.returncode, "stdout": smi.stdout.strip(), "stderr": smi.stderr.strip()}
    except (OSError, subprocess.TimeoutExpired) as exc:
        report["nvidia_smi"] = {"error": str(exc)}
    if check_cuda and report["cuda_available"]:
        try:
            a = torch.arange(16, dtype=torch.float32, device="cuda").reshape(4, 4)
            b = a @ a.T
            torch.cuda.synchronize()
            report["gpu"] = torch.cuda.get_device_name(0)
            report["cuda_compute_verified"] = bool(torch.allclose(b[0], torch.tensor([14, 38, 62, 86], device="cuda", dtype=torch.float32)))
        except Exception as exc:
            report["cuda_compute_error"] = str(exc)
    return report


def new_run(output):
    p = path(output)
    p.mkdir(parents=True, exist_ok=False)
    setup_runtime()
    return p
