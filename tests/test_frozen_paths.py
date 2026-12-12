import os
import sys

import pytest

from core.config import AppConfig
from core.paths import resource_path, runtime_path, runtime_root, single_instance


def test_frozen_resources_and_portable_paths_ignore_current_directory(tmp_path, monkeypatch):
    install = tmp_path / "install"
    bundle = install / "_internal"
    bundle.mkdir(parents=True)
    monkeypatch.setattr(sys, "frozen", True, raising=False)
    monkeypatch.setattr(sys, "_MEIPASS", str(bundle), raising=False)
    monkeypatch.setattr(sys, "executable", str(install / "FileAssistant.exe"))
    monkeypatch.chdir(tmp_path)

    cfg = AppConfig(llama_server_bin="bin/llama-server.exe", llm_model_path="models/model.gguf")
    assert runtime_root() == install
    assert resource_path("ui", "index.html") == bundle / "ui" / "index.html"
    assert cfg.resolved_data_dir == str(install / "data")
    assert cfg.resolved_models_dir == str(install / "models")
    assert cfg.model_path("llama_server_bin") == str(install / "bin" / "llama-server.exe")
    assert cfg.model_path("llm_model_path") == str(install / "models" / "model.gguf")
    with pytest.raises(ValueError):
        runtime_path("data", bundle / "config.json")
    with pytest.raises(ValueError):
        runtime_path("models", tmp_path / "weights.onnx")


@pytest.mark.skipif(os.name != "nt", reason="Windows mutex")
def test_single_instance_releases_windows_mutex_after_exit():
    with single_instance() as acquired:
        assert acquired
        with single_instance() as duplicate:
            assert not duplicate
    with single_instance() as acquired_after_exit:
        assert acquired_after_exit
