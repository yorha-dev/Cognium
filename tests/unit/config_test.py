import json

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
