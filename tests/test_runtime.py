import pytest
from erebus.runtime import device


def test_fresh_runtime_uses_bundled_fonts(monkeypatch, tmp_path):
    from erebus import runtime
    from matplotlib import get_data_path
    from pathlib import Path
    monkeypatch.setattr(runtime, "ROOT", tmp_path)
    for name in ("YOLO_CONFIG_DIR", "MPLCONFIGDIR", "WANDB_MODE", "YOLO_OFFLINE", "YOLO_AUTOINSTALL"):
        monkeypatch.delenv(name, raising=False)
    runtime.setup_runtime()
    bundled = Path(get_data_path()) / "fonts/ttf/DejaVuSans.ttf"
    assert runtime.sha256(tmp_path / "artifacts/runtime/Arial.ttf") == runtime.sha256(bundled)
    assert runtime.sha256(tmp_path / "artifacts/runtime/Arial.Unicode.ttf") == runtime.sha256(bundled)


def test_explicit_cuda_never_silently_falls_back(monkeypatch):
    import torch
    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)
    assert device("auto") == "cpu"
    with pytest.raises(RuntimeError, match="unavailable"):
        device("0")
    with pytest.raises(ValueError):
        device("0,1")
