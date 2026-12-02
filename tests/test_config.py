import pytest
from pathlib import Path

from llama_proxy.config import Config, ConfigError


def test_defaults():
    cfg = Config.defaults()
    assert cfg.scheduler.large_threshold_tokens == 4096
    assert cfg.scheduler.large_exclusive is True
    assert cfg.proxy.idle_timeout_s == 1200.0
    assert cfg.scheduler.classification == "delta"


def test_load_toml(tmp_path):
    f = tmp_path / "config.toml"
    f.write_text(
        "[scheduler]\nlarge_threshold_tokens = 123\n"
        "[llm]\nbase_url = \"http://x:9000\"\n"
    )
    cfg = Config.load(f)
    assert cfg.scheduler.large_threshold_tokens == 123
    assert cfg.llm.base_url == "http://x:9000"
    # untouched defaults survive
    assert cfg.proxy.idle_timeout_s == 1200.0


def test_load_toml_pv_arrays(tmp_path):
    f = tmp_path / "config.toml"
    f.write_text(
        "[pv]\nenabled = true\nlatitude = 52.5\nlongitude = 13.4\n"
        "[[pv.arrays]]\nazimuth_deg = 90\ntilt_deg = 22\n"
        "dc_power_w = 10000\ninverter_power_w = 10000\n"
        "[[pv.arrays]]\nazimuth_deg = 270\ntilt_deg = 22\n"
        "dc_power_w = 8000\ninverter_power_w = 8000\n"
        "[[pv.arrays]]\nazimuth_deg = 180\ntilt_deg = 0\n"
        "dc_power_w = 4000\ninverter_power_w = 4000\n"
    )
    cfg = Config.load(f)
    assert len(cfg.pv.arrays) == 3
    assert cfg.pv.arrays[0].azimuth_deg == 90.0
    assert cfg.pv.arrays[2].tilt_deg == 0.0
    assert cfg.pv.arrays[2].dc_power_w == 4000.0


def test_load_toml_pv_legacy_array_keys_rejected(tmp_path):
    # the old single-array format must fail with a migration hint
    f = tmp_path / "config.toml"
    f.write_text("[pv]\nenabled = true\nazimuth_deg = 180\n")
    with pytest.raises(ConfigError, match="pv.arrays"):
        Config.load(f)


def test_load_toml_pv_unknown_array_key(tmp_path):
    f = tmp_path / "config.toml"
    f.write_text("[[pv.arrays]]\norientation = \"south\"\n")
    with pytest.raises(ConfigError, match="unknown key"):
        Config.load(f)


def test_example_config_loads():
    # the shipped example must always be loadable (catches TOML table-order
    # bugs like keys that drift into [[pv.arrays]])
    cfg = Config.load(Path(__file__).parent.parent / "config.example.toml")
    assert cfg.pv.enabled is False
    assert len(cfg.pv.arrays) == 1
    # with the feature on, the example values must pass validation
    cfg.pv.enabled = True
    cfg._validate()


def test_unknown_section(tmp_path):
    f = tmp_path / "config.toml"
    f.write_text("[bogus]\nx = 1\n")
    with pytest.raises(ConfigError, match="unknown config section"):
        Config.load(f)


def test_unknown_key(tmp_path):
    f = tmp_path / "config.toml"
    f.write_text("[scheduler]\nbogus_key = 1\n")
    with pytest.raises(ConfigError, match="unknown key"):
        Config.load(f)


def test_bad_classification(tmp_path):
    f = tmp_path / "config.toml"
    f.write_text('[scheduler]\nclassification = "sometimes"\n')
    with pytest.raises(ConfigError, match="classification"):
        Config.load(f)


def test_missing_file(tmp_path):
    with pytest.raises(ConfigError, match="not found"):
        Config.load(tmp_path / "nope.toml")


def test_power_pairing_validation(tmp_path):
    f = tmp_path / "config.toml"
    f.write_text('[power]\nssh_host = "h"\n')  # missing key path
    with pytest.raises(ConfigError, match="ssh_key_path"):
        Config.load(f)


def test_wol_mac_validation(tmp_path):
    f = tmp_path / "config.toml"
    f.write_text('[power]\nwol_mac = "nope"\n')
    with pytest.raises(ConfigError, match="wol_mac"):
        Config.load(f)
