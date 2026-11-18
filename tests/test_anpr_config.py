"""Settings loading (src/gate_anpr/config.py)."""

import sys
import types

import pytest

from gate_anpr import config as C


def write(tmp_path, text):
    p = tmp_path / "anpr.yaml"
    p.write_text(text, encoding="utf-8")
    return str(p)


def test_defaults_with_an_empty_file(tmp_path):
    cfg = C.load_config(write(tmp_path, ""))
    assert cfg["quality"]["min_width"] == C.DEFAULTS["quality"]["min_width"]
    assert cfg["cameras"] == []
    assert cfg["vote"]["min_support"] >= 2


def test_file_overrides_defaults_and_keeps_the_rest(tmp_path):
    cfg = C.load_config(write(tmp_path, "quality:\n  min_width: 80\n"))
    assert cfg["quality"]["min_width"] == 80
    assert cfg["quality"]["max_angle"] == C.DEFAULTS["quality"]["max_angle"]


def test_unknown_key_is_an_error(tmp_path):
    with pytest.raises(C.ConfigError):
        C.load_config(write(tmp_path, "quality:\n  min_widht: 80\n"))


def test_missing_explicit_file_is_an_error(tmp_path):
    with pytest.raises(C.ConfigError):
        C.load_config(str(tmp_path / "nope.yaml"))


def test_set_override():
    cfg = C.load_config(None, ["quality.min_width=90", "stream.transport=udp", "half=false"])
    assert cfg["quality"]["min_width"] == 90
    assert cfg["stream"]["transport"] == "udp"
    assert cfg["half"] is False


def test_cameras_get_defaults_and_unique_names(tmp_path):
    cfg = C.load_config(write(tmp_path, """
cameras:
  - name: a
    source: rtsp://x/1
  - source: rtsp://x/2
"""))
    a, b = cfg["cameras"]
    assert a["transport"] is None and a["direction"] == "auto"
    assert b["name"] == "cam2"
    with pytest.raises(C.ConfigError):
        C.load_config(write(tmp_path, "cameras:\n  - {name: a}\n  - {name: a}\n"))


def test_camera_overrides_apply_to_that_camera_only(tmp_path):
    cfg = C.load_config(write(tmp_path, """
cameras:
  - name: a
    source: x
    overrides: {quality: {min_width: 70}}
  - name: b
    source: y
"""))
    ca = C.camera_config(cfg, cfg["cameras"][0])
    cb = C.camera_config(cfg, cfg["cameras"][1])
    assert ca["quality"]["min_width"] == 70
    assert cb["quality"]["min_width"] == 100
    assert ca["camera"]["name"] == "a"


def test_shipped_config_is_valid():
    cfg = C.load_config(C.DEFAULT_CONFIG)
    assert {c["name"] for c in cfg["cameras"]} >= {"gate_in", "gate_out"}


def test_cpu_fallback_when_no_cuda(monkeypatch):
    fake = types.SimpleNamespace(cuda=types.SimpleNamespace(is_available=lambda: False))
    monkeypatch.setitem(sys.modules, "torch", fake)
    assert C.resolve_device("auto") == ("cpu", "cpu")
    assert C.resolve_device("cuda:0") == ("cpu", "cpu")


def test_cuda_index(monkeypatch):
    fake = types.SimpleNamespace(cuda=types.SimpleNamespace(is_available=lambda: True))
    monkeypatch.setitem(sys.modules, "torch", fake)
    assert C.resolve_device("auto") == (0, "cuda")
    assert C.resolve_device("cuda:1") == (1, "cuda")
    assert C.resolve_device("cpu") == ("cpu", "cpu")
