import json
from unittest.mock import patch

import backend.app.config.config as config_module


def test_check_cfg_file_creates_default_config(tmp_path, monkeypatch):
    monkeypatch.setattr(config_module, "PATH", (str(tmp_path), None))

    config = config_module.check_cfg_file()
    config_path = tmp_path / "Config" / "config.json"

    assert config == config_module.DEFAULT_CONFIG
    assert config_path.is_file()
    assert json.loads(config_path.read_text(encoding="UTF-8")) == (config_module.DEFAULT_CONFIG)


def test_check_cfg_file_recovers_from_invalid_config(tmp_path, monkeypatch):
    config_dir = tmp_path / "Config"
    config_dir.mkdir()
    config_path = config_dir / "config.json"
    config_path.write_text("{invalid", encoding="UTF-8")

    monkeypatch.setattr(config_module, "PATH", (str(tmp_path), None))

    config = config_module.check_cfg_file()

    assert config == config_module.DEFAULT_CONFIG
    assert json.loads(config_path.read_text(encoding="UTF-8")) == (config_module.DEFAULT_CONFIG)
    assert (config_dir / "config.json.invalid").is_file()


def test_check_cfg_file_recovers_from_non_object_config(tmp_path, monkeypatch):
    config_dir = tmp_path / "Config"
    config_dir.mkdir()
    (config_dir / "config.json").write_text("[]", encoding="UTF-8")

    monkeypatch.setattr(config_module, "PATH", (str(tmp_path), None))

    config = config_module.check_cfg_file()

    assert config == config_module.DEFAULT_CONFIG


def test_check_cfg_file_uses_cache_for_unchanged_file(tmp_path, monkeypatch):
    monkeypatch.setattr(config_module, "PATH", (str(tmp_path), None))

    first = config_module.check_cfg_file()

    with patch("builtins.open") as open_mock:
        second = config_module.check_cfg_file()

    open_mock.assert_not_called()
    assert second == first


def test_check_cfg_file_reloads_after_write(tmp_path, monkeypatch):
    monkeypatch.setattr(config_module, "PATH", (str(tmp_path), None))

    config_module.check_cfg_file()

    new_config = {**config_module.DEFAULT_CONFIG, "llm_model": "updated-model"}
    config_module.write_cfg_file(new_config)

    config = config_module.check_cfg_file()

    assert config["llm_model"] == "updated-model"


def test_check_cfg_file_cache_is_path_scoped(tmp_path, monkeypatch):
    first_path = tmp_path / "first"
    second_path = tmp_path / "second"

    monkeypatch.setattr(config_module, "PATH", (str(first_path), None))
    config_module.check_cfg_file()

    monkeypatch.setattr(config_module, "PATH", (str(second_path), None))
    config = config_module.check_cfg_file()

    assert config == config_module.DEFAULT_CONFIG
    assert (second_path / "Config" / "config.json").is_file()
