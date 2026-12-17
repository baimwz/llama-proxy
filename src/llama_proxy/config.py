"""Configuration loading and validation (TOML over dataclass defaults)."""
from __future__ import annotations

import os
import tomllib
from dataclasses import dataclass, field
from pathlib import Path


class ConfigError(ValueError):
    """Raised when the configuration file is invalid."""


@dataclass
class ProxyConfig:
    listen_host: str = "0.0.0.0"
    listen_port: int = 8080
    master_api_key: str = ""
    idle_timeout_s: float = 1200.0
    client_wait_timeout_s: float = 600.0
    sse_heartbeat_s: float = 15.0
    # Web page: requests arriving from this source-IP prefix (no valid key)
    # fall back to the `lan_fallback_user` identity. Empty = no LAN fallback
    # (every web visitor must log in with a key; the public status and load
    # pages keep working).
    # These are machine-specific values: keep the real ones in config.toml,
    # never in code defaults.
    lan_prefix: str = ""
    lan_fallback_user: str = ""
    # Access links ("Zugangslinks", see access_links.py): a user logged in
    # with their own API key can create a link <page>/#a=<token> that logs
    # a browser into the personal web page (web only - not the API, not
    # admin). false = no button, no new links, existing links are rejected.
    access_links: bool = True
    access_link_ttl_days: int = 30  # 1-365


@dataclass
class LlmConfig:
    base_url: str = "http://127.0.0.1:8080"
    api_key: str = ""
    model_name: str = "qwen3-27b"
    boot_timeout_s: float = 300.0
    health_interval_s: float = 2.0
    read_timeout_s: float = 300.0


@dataclass
class PowerConfig:
    ssh_host: str = ""
    ssh_user: str = "proxy"
    ssh_key_path: str = ""
    # Remote command for shutdown. Empty = sensible default:
    # "poweroff" for root, "sudo -n poweroff" otherwise.
    ssh_command: str = ""
    # Optional remote command run BEFORE poweroff, e.g. "pct stop 100"
    # to stop the LLM container gracefully. Failure does not abort the
    # shutdown (a host poweroff stops guests anyway).
    pre_shutdown_command: str = ""
    wol_mac: str = ""
    wol_bcast: str = ""  # empty = 255.255.255.255 (limited broadcast, same L2)
    # Seconds between WoL re-sends while waiting for the host to come up.
    # The host may still be finishing its shutdown when the first packet goes
    # out and only reach S5 later, so a single early packet can be missed.
    # Set to 0 to send exactly once (old behaviour).
    wol_resend_interval_s: float = 15.0
    shutdown_verify_timeout_s: float = 30.0
    # Average power draw of the LLM host in watts, per phase. Used to
    # estimate per-user energy (Wh) in the usage tables until real
    # measurements replace these values (logic stays the same).
    power_idle_w: float = 80.0
    power_prefill_w: float = 270.0
    power_generation_w: float = 320.0


@dataclass
class SchedulerConfig:
    large_threshold_tokens: int = 4096
    small_max_concurrent: int = 2
    large_exclusive: bool = True
    classification: str = "delta"  # "delta" | "total"
    conv_state_ttl_s: float = 1800.0
    conv_state_max: int = 128


@dataclass
class UsageConfig:
    data_dir: str = "./data"
    flush_interval_s: float = 60.0


@dataclass
class LogsConfig:
    """llama.cpp server console log (journald), fetched via SSH.

    The proxy polls the journal of the llama-server container over the
    existing SSH access (``[power] ssh_host/ssh_user/ssh_key_path``) using a
    small sudo-allowed helper script on the Proxmox host (see README
    "llama-server-Log abholen"). Fetched lines are shown in the admin web UI
    and appended to a local file for troubleshooting.
    """

    enabled: bool = False
    fetch_interval_s: float = 20.0
    tail_first_lines: int = 400    # first fetch (no cursor yet): last N lines
    max_lines_memory: int = 2000   # RAM ring buffer for the admin web UI
    max_file_mib: float = 20.0     # rotate the local log file at this size
    file: str = ""                 # empty = <usage.data_dir>/llama-server.log
    # remote command run via SSH; on the host a small wrapper script that
    # execs `pct exec 100 journalctl -u <unit> ...` (see README). Its extra
    # arguments come from the proxy (--after-cursor / -n / --show-cursor).
    remote_command: str = "sudo -n /usr/local/bin/llama-server-journal"
    ssh_timeout_s: float = 30.0


@dataclass
class UsersConfig:
    """Phase 2 defaults for newly created user keys (0 = unlimited)."""

    default_priority: int = 3
    default_max_priority: int = 10
    default_requests_per_hour: int = 0
    default_tokens_per_day: int = 0


@dataclass
class TokenizerConfig:
    url: str = "https://huggingface.co/Qwen/Qwen3-27B/resolve/main/tokenizer.json"


@dataclass
class PvArray:
    """One PV array (a string of panels with its own inverter).

    Azimuth is clockwise from North (0=N, 90=E, 180=S, 270=W);
    tilt is the angle above horizontal (0 = flat, 90 = vertical).
    """

    azimuth_deg: float = 180.0  # 180 = due South
    tilt_deg: float = 35.0
    dc_power_w: float = 800.0  # installed DC power (Wp)
    inverter_power_w: float = 800.0  # AC clipping point of this array's inverter


@dataclass
class PvConfig:
    """Strom & PV: forecast plant, battery, prices, SoC source.

    ``enabled = false`` (default) keeps the feature off — the coordinates
    and battery values below are placeholders that belong in the local
    config.toml (they are machine-specific, like the LAN prefix).

    The plant is a list of arrays (``[[pv.arrays]]``): each array has its
    own orientation, tilt, DC size and inverter rating; their output is
    summed. Shared array properties (efficiency, temperature coefficient,
    shading, albedo) sit on this table.
    """

    enabled: bool = False
    # -- plant / location ----------------------------------------------------
    latitude: float = 52.52
    longitude: float = 13.40
    arrays: list[PvArray] = field(default_factory=lambda: [PvArray()])
    inverter_eff: float = 0.97
    temp_coeff_pct_per_k: float = -0.4  # module temperature coefficient
    shading: float = 1.0  # static shading factor (0..1)
    diffuse_eff: float = 1.0  # diffuse radiation efficiency (0..1)
    albedo: float = 0.2  # ground reflectivity (0..1)
    # -- battery / household ---------------------------------------------------
    battery_kwh: float = 30.0  # usable battery size
    soc_min_pct: float = 10.0  # informational: battery never discharges below
    soc_target_pct: float = 50.0  # charge target by 05:00
    household_kwh_day: float = 12.0  # household baseline per day
    # -- quota ------------------------------------------------------------------
    safety_factor: float = 0.7  # only 70 % of the forecast surplus is granted
    forecast_days: int = 3  # quota horizon (days)
    # -- prices (EUR per kWh) -----------------------------------------------------
    price_pv_eur_kwh: float = 0.07
    price_grid_eur_kwh: float = 0.35
    # -- sources ------------------------------------------------------------------
    refresh_interval_s: float = 1800.0  # Open-Meteo refresh (~30 min)
    soc_interval_s: float = 1800.0  # SoC refresh (~30 min)
    series_days: int = 45  # PV series history to keep
    # Home Assistant SoC (empty url/entity = disabled -> fallback value)
    ha_url: str = ""
    ha_token: str = ""  # SECRET: never in the public repo
    ha_entity: str = ""
    ha_json_path: str = "state"  # dotted path to the SoC value
    soc_fallback_pct: float = 50.0  # used when HA is unreachable


@dataclass
class Config:
    proxy: ProxyConfig
    llm: LlmConfig
    power: PowerConfig
    scheduler: SchedulerConfig
    usage: UsageConfig
    logs: LogsConfig
    users: UsersConfig
    tokenizer: TokenizerConfig
    pv: PvConfig

    @classmethod
    def defaults(cls) -> Config:
        return cls(
            ProxyConfig(),
            LlmConfig(),
            PowerConfig(),
            SchedulerConfig(),
            UsageConfig(),
            LogsConfig(),
            UsersConfig(),
            TokenizerConfig(),
            PvConfig(),
        )

    @classmethod
    def load(cls, path: str | os.PathLike | None = None) -> Config:
        resolved: str | os.PathLike | None = path
        if resolved is None:
            for candidate in (os.environ.get("LLAMA_PROXY_CONFIG"), "./config.toml"):
                if candidate and Path(candidate).is_file():
                    resolved = candidate
                    break
        if resolved is None:
            return cls.defaults()
        p = Path(str(resolved))
        if not p.is_file():
            raise ConfigError(f"config file not found: {p}")
        with p.open("rb") as fh:
            raw = tomllib.load(fh)
        cfg = cls.defaults()
        sections = {
            "proxy": cfg.proxy,
            "llm": cfg.llm,
            "power": cfg.power,
            "scheduler": cfg.scheduler,
            "usage": cfg.usage,
            "logs": cfg.logs,
            "users": cfg.users,
            "tokenizer": cfg.tokenizer,
            "pv": cfg.pv,
        }
        for section, value in raw.items():
            target = sections.get(section)
            if target is None:
                raise ConfigError(f"unknown config section: [{section}]")
            if not isinstance(value, dict):
                raise ConfigError(f"section [{section}] must be a table")
            if section == "pv":
                for legacy in (
                    "azimuth_deg",
                    "tilt_deg",
                    "dc_power_w",
                    "inverter_power_w",
                ):
                    if legacy in value:
                        raise ConfigError(
                            f"pv.{legacy} was moved into [[pv.arrays]] tables — "
                            f"one table per array (orientation, tilt, power)"
                        )
                if "arrays" in value:
                    target.arrays = _pv_arrays_from(value["arrays"])
                    value = {k: v for k, v in value.items() if k != "arrays"}
            for key, val in value.items():
                if not hasattr(target, key):
                    raise ConfigError(f"unknown key [{section}] {key}")
                setattr(target, key, val)
        cfg._validate()
        return cfg

    def _validate(self) -> None:
        if self.scheduler.classification not in ("delta", "total"):
            raise ConfigError("scheduler.classification must be 'delta' or 'total'")
        if self.scheduler.small_max_concurrent < 1:
            raise ConfigError("scheduler.small_max_concurrent must be >= 1")
        if self.scheduler.large_threshold_tokens < 1:
            raise ConfigError("scheduler.large_threshold_tokens must be >= 1")
        if self.scheduler.conv_state_max < 1:
            raise ConfigError("scheduler.conv_state_max must be >= 1")
        if not 1 <= self.proxy.listen_port <= 65535:
            raise ConfigError("proxy.listen_port out of range")
        if not isinstance(self.proxy.access_links, bool):
            raise ConfigError("proxy.access_links must be true or false")
        if not 1 <= self.proxy.access_link_ttl_days <= 365:
            raise ConfigError("proxy.access_link_ttl_days must be 1-365")
        if not 0 <= self.users.default_priority <= 10:
            raise ConfigError("users.default_priority must be 0-10")
        if not 0 <= self.users.default_max_priority <= 10:
            raise ConfigError("users.default_max_priority must be 0-10")
        if self.users.default_requests_per_hour < 0:
            raise ConfigError("users.default_requests_per_hour must be >= 0")
        if self.users.default_tokens_per_day < 0:
            raise ConfigError("users.default_tokens_per_day must be >= 0")
        if self.llm.boot_timeout_s <= 0:
            raise ConfigError("llm.boot_timeout_s must be > 0")
        if self.logs.enabled:
            if self.logs.fetch_interval_s < 5:
                raise ConfigError("logs.fetch_interval_s must be >= 5")
            if self.logs.tail_first_lines < 1:
                raise ConfigError("logs.tail_first_lines must be >= 1")
            if self.logs.max_lines_memory < 10:
                raise ConfigError("logs.max_lines_memory must be >= 10")
            if self.logs.max_file_mib < 1:
                raise ConfigError("logs.max_file_mib must be >= 1")
            if self.logs.ssh_timeout_s < 5:
                raise ConfigError("logs.ssh_timeout_s must be >= 5")
            if self.logs.file and Path(self.logs.file).is_dir():
                raise ConfigError("logs.file must be a file path, not a directory")
        if self.power.wol_mac:
            cleaned = self.power.wol_mac.replace(":", "").replace("-", "")
            if len(cleaned) != 12:
                raise ConfigError("power.wol_mac must be a 6-byte MAC address")
            try:
                bytes.fromhex(cleaned)
            except ValueError:
                raise ConfigError("power.wol_mac is not valid hex") from None
        if self.power.ssh_host and not self.power.ssh_key_path:
            raise ConfigError("power.ssh_key_path is required when power.ssh_host is set")
        if self.power.ssh_key_path and not self.power.ssh_host:
            raise ConfigError("power.ssh_host is required when power.ssh_key_path is set")
        # PV / quota section (only checked when the feature is enabled)
        if self.pv.enabled:
            if not -90 <= self.pv.latitude <= 90:
                raise ConfigError("pv.latitude must be -90..90")
            if not -180 <= self.pv.longitude <= 180:
                raise ConfigError("pv.longitude must be -180..180")
            if not 0 < self.pv.inverter_eff <= 1:
                raise ConfigError("pv.inverter_eff must be 0..1")
            if not 0 <= self.pv.battery_kwh:
                raise ConfigError("pv.battery_kwh must be >= 0")
            if not self.pv.arrays:
                raise ConfigError("pv.arrays must contain at least one array")
            for i, a in enumerate(self.pv.arrays):
                if not 0 <= a.tilt_deg <= 90:
                    raise ConfigError(f"pv.arrays[{i}].tilt_deg must be 0..90")
                if a.dc_power_w <= 0 or a.inverter_power_w <= 0:
                    raise ConfigError(
                        f"pv.arrays[{i}].dc_power_w / inverter_power_w must be > 0"
                    )
            if not 0 <= self.pv.soc_target_pct <= 100:
                raise ConfigError("pv.soc_target_pct must be 0..100")
            if self.pv.household_kwh_day < 0:
                raise ConfigError("pv.household_kwh_day must be >= 0")
            if not 0 < self.pv.safety_factor <= 1:
                raise ConfigError("pv.safety_factor must be 0..1")
            if self.pv.forecast_days < 1:
                raise ConfigError("pv.forecast_days must be >= 1")
            if self.pv.price_pv_eur_kwh < 0 or self.pv.price_grid_eur_kwh < 0:
                raise ConfigError("pv prices must be >= 0")
            if not 0 <= self.pv.soc_fallback_pct <= 100:
                raise ConfigError("pv.soc_fallback_pct must be 0..100")


def _pv_arrays_from(raw_arrays: object) -> list[PvArray]:
    """Build the [[pv.arrays]] list from the TOML table-array."""
    if not isinstance(raw_arrays, list) or not raw_arrays:
        raise ConfigError("pv.arrays must be a non-empty list of tables")
    out: list[PvArray] = []
    for i, entry in enumerate(raw_arrays):
        if not isinstance(entry, dict):
            raise ConfigError(f"pv.arrays[{i}] must be a table")
        kw: dict[str, object] = {}
        for key, val in entry.items():
            if not hasattr(PvArray, key):
                raise ConfigError(f"unknown key [pv.arrays] {key}")
            kw[key] = val
        out.append(PvArray(**kw))
    return out
