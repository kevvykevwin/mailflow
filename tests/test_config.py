"""Tests for src/mailflow/core/config.py.

All tests use tmp_path so no files are written to the real
~/Library/Application Support/mailflow directory.
"""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from mailflow.core.config import DEFAULTS, Config


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


def make_config(tmp_path: Path, filename: str = "config.json") -> Config:
    """Return a Config instance backed by a file in tmp_path."""
    return Config(path=tmp_path / filename)


# ---------------------------------------------------------------------------
# Defaults
# ---------------------------------------------------------------------------


def test_defaults_before_load(tmp_path: Path):
    """get() should return DEFAULTS values before any disk load."""
    cfg = make_config(tmp_path)
    for key, expected in DEFAULTS.items():
        assert cfg.get(key) == expected


def test_get_unknown_key_returns_none(tmp_path: Path):
    """get() should return None for an unknown key with no default."""
    cfg = make_config(tmp_path)
    assert cfg.get("no_such_key_xyz") is None


def test_get_unknown_key_with_caller_default(tmp_path: Path):
    """get() should return the caller-supplied default for an unknown key."""
    cfg = make_config(tmp_path)
    assert cfg.get("no_such_key_xyz", default="fallback") == "fallback"


# ---------------------------------------------------------------------------
# set and get
# ---------------------------------------------------------------------------


def test_set_and_get(tmp_path: Path):
    """set() should override the in-memory value immediately."""
    cfg = make_config(tmp_path)
    cfg.set("screener_shadow_mode", False)
    assert cfg.get("screener_shadow_mode") is False


def test_set_new_key(tmp_path: Path):
    """set() can store arbitrary new keys not in DEFAULTS."""
    cfg = make_config(tmp_path)
    cfg.set("custom_key", "custom_value")
    assert cfg.get("custom_key") == "custom_value"


def test_set_does_not_auto_save(tmp_path: Path):
    """set() must NOT write to disk — only save() does."""
    config_path = tmp_path / "config.json"
    cfg = Config(path=config_path)
    cfg.set("reminder_window_days", 99)
    assert not config_path.exists()


# ---------------------------------------------------------------------------
# save and load round-trip
# ---------------------------------------------------------------------------


def test_save_creates_file(tmp_path: Path):
    """save() should create the config file on disk."""
    config_path = tmp_path / "sub" / "config.json"
    cfg = Config(path=config_path)
    cfg.save()
    assert config_path.exists()


def test_save_and_load_round_trip(tmp_path: Path):
    """Values set before save() should survive a fresh load()."""
    config_path = tmp_path / "config.json"
    cfg_write = Config(path=config_path)
    cfg_write.set("reminder_window_days", 7)
    cfg_write.set("confidence_threshold", 0.9)
    cfg_write.save()

    cfg_read = Config(path=config_path)
    cfg_read.load()
    assert cfg_read.get("reminder_window_days") == 7
    assert cfg_read.get("confidence_threshold") == 0.9


def test_save_produces_valid_json(tmp_path: Path):
    """The file written by save() must be valid JSON."""
    config_path = tmp_path / "config.json"
    cfg = Config(path=config_path)
    cfg.set("reminder_window_days", 5)
    cfg.save()

    raw = config_path.read_text(encoding="utf-8")
    parsed = json.loads(raw)  # should not raise
    assert parsed["reminder_window_days"] == 5


def test_save_is_atomic(tmp_path: Path):
    """save() should use a temp file (no .json.tmp left behind after save)."""
    config_path = tmp_path / "config.json"
    cfg = Config(path=config_path)
    cfg.save()
    # No stale tmp file should remain
    tmp_file = config_path.with_suffix(".json.tmp")
    assert not tmp_file.exists()


# ---------------------------------------------------------------------------
# load — missing file
# ---------------------------------------------------------------------------


def test_load_missing_file_is_no_op(tmp_path: Path):
    """load() should be a no-op (not raise) when the config file does not exist."""
    cfg = make_config(tmp_path)
    cfg.load()  # should not raise
    # Defaults should still be intact
    assert cfg.get("screener_shadow_mode") == DEFAULTS["screener_shadow_mode"]


# ---------------------------------------------------------------------------
# load — corrupt file
# ---------------------------------------------------------------------------


def test_load_corrupt_file_falls_back_to_defaults(tmp_path: Path):
    """load() should silently fall back to defaults for invalid JSON."""
    config_path = tmp_path / "config.json"
    config_path.write_text("{this is not valid JSON!!!", encoding="utf-8")

    cfg = Config(path=config_path)
    cfg.load()  # should not raise
    # All defaults still intact
    for key, expected in DEFAULTS.items():
        assert cfg.get(key) == expected


def test_load_empty_file_falls_back_to_defaults(tmp_path: Path):
    """load() should fall back gracefully for an empty file."""
    config_path = tmp_path / "config.json"
    config_path.write_text("", encoding="utf-8")

    cfg = Config(path=config_path)
    cfg.load()
    assert cfg.get("screener_shadow_mode") == DEFAULTS["screener_shadow_mode"]


def test_load_non_object_json_falls_back_to_defaults(tmp_path: Path):
    """load() should ignore valid JSON that is not a config object."""
    config_path = tmp_path / "config.json"
    config_path.write_text('["not", "a", "mapping"]', encoding="utf-8")

    cfg = Config(path=config_path)
    cfg.load()
    assert cfg.get("screener_shadow_mode") == DEFAULTS["screener_shadow_mode"]


# ---------------------------------------------------------------------------
# Forward compatibility — new defaults not on disk
# ---------------------------------------------------------------------------


def test_forward_compat_adds_new_defaults(tmp_path: Path):
    """load() should inject DEFAULTS values for keys not present in the file."""
    config_path = tmp_path / "config.json"
    # Write a config that is missing 'confidence_threshold'
    old_config = {"screener_shadow_mode": False}
    config_path.write_text(json.dumps(old_config), encoding="utf-8")

    cfg = Config(path=config_path)
    cfg.load()

    # The value on disk should be respected
    assert cfg.get("screener_shadow_mode") is False
    # The key absent from disk should fall back to DEFAULTS
    assert cfg.get("confidence_threshold") == DEFAULTS["confidence_threshold"]


def test_forward_compat_on_disk_value_wins_over_default(tmp_path: Path):
    """A key present on disk must override DEFAULTS even if the value differs."""
    config_path = tmp_path / "config.json"
    config_path.write_text(
        json.dumps({"reminder_window_days": 14}), encoding="utf-8"
    )
    cfg = Config(path=config_path)
    cfg.load()
    assert cfg.get("reminder_window_days") == 14


# ---------------------------------------------------------------------------
# load_default classmethod
# ---------------------------------------------------------------------------


def test_load_default_returns_config_instance(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    """load_default() should return a Config instance (mocked to tmp_path)."""
    # Monkeypatch the module-level _CONFIG_PATH so it doesn't touch real FS
    import mailflow.core.config as config_module
    monkeypatch.setattr(config_module, "_CONFIG_PATH", tmp_path / "config.json")

    # Re-import so Config() picks up the patched path — use load_default() directly
    cfg = Config.load_default()
    assert isinstance(cfg, Config)


# ---------------------------------------------------------------------------
# Thread safety — basic smoke test (not a race test)
# ---------------------------------------------------------------------------


def test_thread_safety_set_does_not_corrupt(tmp_path: Path):
    """Multiple set() calls from different threads should not corrupt the data."""
    import threading

    cfg = make_config(tmp_path)
    errors: list[Exception] = []

    def worker(value: int) -> None:
        try:
            cfg.set("reminder_window_days", value)
        except Exception as exc:
            errors.append(exc)

    threads = [threading.Thread(target=worker, args=(i,)) for i in range(20)]
    for t in threads:
        t.start()
    for t in threads:
        t.join()

    assert errors == []
    # Value should be one of the 20 integer values — just a non-corrupt int
    assert isinstance(cfg.get("reminder_window_days"), int)
