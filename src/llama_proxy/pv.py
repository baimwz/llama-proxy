"""PV forecast service: solar position, PV plant model, Open-Meteo weather,
Home Assistant battery SoC.

Model (own, clean MIT implementation — NOT a copy of any GPL code):
  * solar position: standard Grena3-style simplified algorithm (day of year
    + declination + hour angle -> elevation/azimuth)
  * plane-of-array irradiance:
        POA = DNI * cos(incidence) * shading
            + DHI * diffuseEfficiency
            + GHI * (0.5 - 0.5*cos(tilt)) * albedo      (ground reflection)
    as used e.g. in solXpect (woheller69/solxpect) — formula approach only,
    no code shared (that project is GPLv3).
  * module cell temperature: Ross (1976) approximation
        T_cell = T_amb + 0.03 * POA   [°C]
  * DC -> AC: STC scaling by POA/1000, temperature derating, inverter
    efficiency, then hard clipping at the inverter rating.

Weather: Open-Meteo forecast API (free, no key). ``timezone=auto`` returns
LOCAL (Europe/Berlin) wall-clock hours; the value at hour H is the mean of
the PRECEDING hour (H-1..H). We keep the API's hour timestamps (local wall
clock) as series keys, which keeps 5:00-window math in local time.

Battery SoC: Home Assistant REST API (generic: URL + bearer token + entity),
with a configurable fallback value when HA is unreachable.
"""
from __future__ import annotations

import asyncio
import json
import logging
import math
import os
import time
from datetime import UTC, datetime, timedelta
from pathlib import Path

import httpx

from .config import PvConfig
from .timeutil import TZ

log = logging.getLogger("llama_proxy.pv")

OPEN_METEO_URL = "https://api.open-meteo.com/v1/forecast"
HOURLY_FIELDS = (
    "direct_normal_irradiance,diffuse_radiation,"
    "shortwave_radiation,temperature_2m"
)


# ---------------------------------------------------------------------------
# Solar position (Grena3-style simplified algorithm)
# ---------------------------------------------------------------------------


def solar_position(dt_utc: datetime, lat_deg: float, lon_deg: float) -> tuple[float, float]:
    """Sun position for an instant (UTC) and a location.

    Returns ``(azimuth_deg, elevation_deg)`` where azimuth is clockwise
    from North (180 = due South) and elevation is above the horizon
    (<= 0 = below).

    Simplified algorithm (Grena3 lineage): declination from the day of
    the year, hour angle from UTC time + longitude. Accuracy is well
    enough for energy estimates (a few tenths of a degree).
    """
    if dt_utc.tzinfo is None:
        dt_utc = dt_utc.replace(tzinfo=UTC)
    dt_utc = dt_utc.astimezone(UTC)
    d = dt_utc.timetuple().tm_yday
    h_utc = dt_utc.hour + dt_utc.minute / 60.0 + dt_utc.second / 3600.0
    # local solar time = UTC + longitude / 15°/h (no equation of time —
    # the resulting error is far below the hourly averaging below)
    h_local = h_utc + lon_deg / 15.0
    omega = math.radians(15.0 * (h_local - 12.0))
    # declination: 0 at the equinoxes (d ~ 80/278), +23.45° at the summer
    # solstice (d ~ 172), -23.45° at the winter solstice (d ~ 355)
    delta = math.radians(23.45 * math.sin(2.0 * math.pi * (d - 81.0) / 365.0))
    phi = math.radians(lat_deg)
    # sun unit vector in ENU (East, North, Up); omega > 0 = afternoon
    # (hour angle, positive westward), hence the minus sign in East
    s_e = -math.cos(delta) * math.sin(omega)
    s_n = (
        math.sin(delta) * math.cos(phi)
        - math.cos(delta) * math.sin(phi) * math.cos(omega)
    )
    s_u = math.sin(phi) * math.sin(delta) + math.cos(phi) * math.cos(delta) * math.cos(omega)
    el = math.degrees(math.asin(max(-1.0, min(1.0, s_u))))
    az = math.degrees(math.atan2(s_e, s_n)) % 360.0
    return az, el


# ---------------------------------------------------------------------------
# PV plant (POA + Ross cell temperature + inverter clipping)
# ---------------------------------------------------------------------------


class PVArrayModel:
    """One PV array: orientation + tilt + DC size + its inverter.

    All angles in degrees, irradiance in W/m², temperature in °C.
    Shared properties (location, inverter efficiency, temperature
    coefficient, shading, diffuse efficiency, albedo) come from the plant.
    """

    def __init__(
        self,
        latitude: float,
        longitude: float,
        azimuth_deg: float,
        tilt_deg: float,
        dc_power_w: float,
        inverter_power_w: float,
        inverter_eff: float = 0.97,
        temp_coeff_pct_per_k: float = -0.4,
        shading: float = 1.0,
        diffuse_eff: float = 1.0,
        albedo: float = 0.2,
    ) -> None:
        self.latitude = latitude
        self.longitude = longitude
        self.azimuth_deg = azimuth_deg
        self.tilt_deg = tilt_deg
        self.dc_power_w = dc_power_w
        self.inverter_power_w = inverter_power_w
        self.inverter_eff = inverter_eff
        self.temp_coeff_pct_per_k = temp_coeff_pct_per_k
        self.shading = shading
        self.diffuse_eff = diffuse_eff
        self.albedo = albedo

    def poa_w_m2(
        self, dt_utc: datetime, dni: float, dhi: float, ghi: float
    ) -> float:
        """Plane-of-array irradiance (W/m²) for the given sky conditions."""
        az, el = solar_position(dt_utc, self.latitude, self.longitude)
        if el <= 0.0:
            return 0.0
        sin_el = math.sin(math.radians(el))
        cos_el = math.cos(math.radians(el))
        tilt = math.radians(self.tilt_deg)
        # incidence: cos(θ) = sin(el)cos(t) + cos(el)sin(t)cos(az_sun - az_panel)
        cos_inc = sin_el * math.cos(tilt) + cos_el * math.sin(tilt) * math.cos(
            math.radians(az - self.azimuth_deg)
        )
        if cos_inc <= 0.0:
            return 0.0
        poa = (
            dni * cos_inc * self.shading
            + dhi * self.diffuse_eff
            + ghi * (0.5 - 0.5 * math.cos(tilt)) * self.albedo
        )
        return max(0.0, poa)

    def power_w(
        self,
        dt_utc: datetime,
        dni: float,
        dhi: float,
        ghi: float,
        t_amb: float,
    ) -> float:
        """AC output in watts for one instant of sky + ambient temperature."""
        poa = self.poa_w_m2(dt_utc, dni, dhi, ghi)
        if poa <= 0.0:
            return 0.0
        # Ross (1976) cell temperature approximation: ~0.03 °C per W/m²
        t_cell = t_amb + 0.03 * poa
        temp_factor = max(
            0.0, 1.0 + (self.temp_coeff_pct_per_k * (t_cell - 25.0)) / 100.0
        )
        dc_w = self.dc_power_w * (poa / 1000.0) * temp_factor
        return min(dc_w * self.inverter_eff, self.inverter_power_w)


class PVPlant:
    """A PV system: one or more arrays sharing location and weather.

    The system's AC output is the sum over its arrays (each array clips at
    its own inverter rating); ``max_power_w`` is the sum of the ratings.
    """

    def __init__(
        self,
        latitude: float,
        longitude: float,
        arrays: list[PVArrayModel],
        inverter_eff: float = 0.97,
        temp_coeff_pct_per_k: float = -0.4,
        shading: float = 1.0,
        diffuse_eff: float = 1.0,
        albedo: float = 0.2,
    ) -> None:
        if not arrays:
            raise ValueError("PVPlant needs at least one array")
        self.latitude = latitude
        self.longitude = longitude
        self.inverter_eff = inverter_eff
        self.temp_coeff_pct_per_k = temp_coeff_pct_per_k
        self.shading = shading
        self.diffuse_eff = diffuse_eff
        self.albedo = albedo
        self.arrays = [
            PVArrayModel(
                latitude,
                longitude,
                a.azimuth_deg,
                a.tilt_deg,
                a.dc_power_w,
                a.inverter_power_w,
                inverter_eff,
                temp_coeff_pct_per_k,
                shading,
                diffuse_eff,
                albedo,
            )
            for a in arrays
        ]

    @classmethod
    def from_config(cls, cfg: PvConfig) -> PVPlant:
        # PvArray and PVArrayModel share the attribute names
        return cls(
            cfg.latitude,
            cfg.longitude,
            list(cfg.arrays),
            inverter_eff=cfg.inverter_eff,
            temp_coeff_pct_per_k=cfg.temp_coeff_pct_per_k,
            shading=cfg.shading,
            diffuse_eff=cfg.diffuse_eff,
            albedo=cfg.albedo,
        )

    @property
    def max_power_w(self) -> float:
        """Sum of the array inverter ratings (the system's clipping point)."""
        return sum(a.inverter_power_w for a in self.arrays)

    def power_w(
        self,
        dt_utc: datetime,
        dni: float,
        dhi: float,
        ghi: float,
        t_amb: float,
    ) -> float:
        """Total AC output (watts) of all arrays for one instant."""
        return sum(
            a.power_w(dt_utc, dni, dhi, ghi, t_amb) for a in self.arrays
        )


# ---------------------------------------------------------------------------
# Open-Meteo forecast service (hourly Wh series, persistent)
# ---------------------------------------------------------------------------


class PVService:
    """Fetches hourly irradiance from Open-Meteo and keeps an hourly Wh
    series (persisted to ``data/pv_series.json``) plus refresh bookkeeping.

    Series keys are the API's LOCAL wall-clock hour timestamps
    (``YYYY-MM-DDTHH:00``, Europe/Berlin); the value is the energy (Wh)
    produced in the hour ENDING at that timestamp (Open-Meteo's hourly
    value for hour H covers H-1..H).

    Failures are non-fatal: the old series is kept and ``ok``/``last_error``
    reflect the last attempt.
    """

    def __init__(
        self,
        cfg: PvConfig,
        data_dir: str | Path,
        http: httpx.AsyncClient | None = None,
    ) -> None:
        self.cfg = cfg
        self._path = Path(data_dir) / "pv_series.json"
        self._http = http if http is not None else httpx.AsyncClient(timeout=20.0)
        self._owns_http = http is None
        self.plant = PVPlant.from_config(cfg)
        self.series: dict[str, float] = {}
        self.ok = False
        self.last_update: float | None = None
        self.last_error: str | None = None
        self._load()

    # -- persistence ---------------------------------------------------------

    def _load(self) -> None:
        try:
            if self._path.is_file():
                with self._path.open("r", encoding="utf-8") as fh:
                    loaded = json.load(fh)
                if isinstance(loaded, dict):
                    for key, val in loaded.get("series", {}).items():
                        if isinstance(key, str) and isinstance(val, (int, float)):
                            self.series[key] = float(val)
        except (OSError, json.JSONDecodeError) as exc:
            log.warning("could not load PV series: %s", exc)

    def save(self) -> None:
        try:
            self._path.parent.mkdir(parents=True, exist_ok=True)
            tmp = self._path.with_suffix(".json.tmp")
            with tmp.open("w", encoding="utf-8") as fh:
                json.dump({"version": 1, "series": self.series}, fh)
            os.replace(tmp, self._path)
        except OSError as exc:
            log.warning("PV series save failed: %s", exc)

    def _prune(self) -> None:
        """Keep only the last ``series_days`` of history (plus the future)."""
        parsed = {k: _safe_parse(k) for k in self.series}
        valid = [v for v in parsed.values() if v is not None]
        if not valid:
            return
        cutoff = max(valid) - timedelta(days=self.cfg.series_days)
        for k, v in parsed.items():
            if v is not None and v < cutoff:
                del self.series[k]

    # -- data -----------------------------------------------------------------

    def _url(self) -> str:
        c = self.cfg
        return (
            f"{OPEN_METEO_URL}?latitude={c.latitude}&longitude={c.longitude}"
            f"&hourly={HOURLY_FIELDS}&timezone=auto&forecast_days=16"
        )

    async def refresh(self) -> None:
        """Fetch the forecast and update the hourly Wh series."""
        try:
            resp = await self._http.get(self._url())
            resp.raise_for_status()
            data = resp.json()
            hourly = data["hourly"]
            times = hourly["time"]
            dni = hourly.get("direct_normal_irradiance") or []
            dhi = hourly.get("diffuse_radiation") or []
            ghi = hourly.get("shortwave_radiation") or []
            t2m = hourly.get("temperature_2m") or []
            # local wall-clock "now" (same clock as the API's hour keys)
            now_local = datetime.now(UTC).astimezone(TZ).replace(tzinfo=None)
            for i, ts in enumerate(times):
                if i >= len(dni) and i >= len(t2m):
                    break
                if ts is None:
                    continue
                dt_local = _safe_parse(ts)
                if dt_local is None:
                    continue
                # only keep recent past + future (the series file is a
                # rolling window, not an archive)
                if dt_local < now_local - timedelta(days=2):
                    continue
                d = dni[i] if i < len(dni) else None
                h = dhi[i] if i < len(dhi) else None
                g = ghi[i] if i < len(ghi) else None
                t = t2m[i] if i < len(t2m) else 15.0
                if d is None and h is None and g is None:
                    continue
                # local wall clock -> UTC for the solar position math
                # (DST handled by zoneinfo)
                dt_utc = dt_local.replace(tzinfo=TZ).astimezone(UTC)
                wh = self.plant.power_w(
                    dt_utc, float(d or 0.0), float(h or 0.0), float(g or 0.0), float(t)
                )
                self.series[ts] = round(wh, 3)
            self._prune()
            self.last_update = time.time()
            self.last_error = None
            self.ok = True
            self.save()
            log.info("PV forecast refreshed: %d hours in series", len(self.series))
        except Exception as exc:  # noqa: BLE001 - stay up on weather outages
            self.ok = False
            self.last_error = str(exc)
            log.warning("PV forecast refresh failed (keeping old series): %s", exc)

    async def refresh_loop(self) -> None:
        while True:
            await self.refresh()
            await asyncio.sleep(max(60.0, self.cfg.refresh_interval_s))

    # -- queries ---------------------------------------------------------------

    def total_wh(self, start_local: datetime, end_local: datetime) -> float:
        """Sum of Wh for hours ending within ``[start_local, end_local)``.

        The series keys are NAIVE local wall-clock times (Europe/Berlin);
        ``start_local``/``end_local`` are coerced to that same clock, so
        aware datetimes (from ``now_local()``) work as well.
        """
        lo = _naive_local(start_local)
        hi = _naive_local(end_local)
        s = 0.0
        for key, wh in self.series.items():
            dt = _safe_parse(key)
            if dt is None:
                continue
            if lo <= dt < hi:
                s += wh
        return s

    def daily_wh(self, start_local: datetime, days: int) -> list[dict]:
        """Per-day totals (local calendar days) starting at ``start_local``."""
        start_naive = _naive_local(start_local)
        out: list[dict] = []
        for off in range(days):
            day = (start_naive + timedelta(days=off)).date()
            lo = datetime(day.year, day.month, day.day, 0, 0)
            hi = lo + timedelta(days=1)
            out.append({"date": day.isoformat(), "wh": round(self.total_wh(lo, hi), 1)})
        return out

    def next_hours(self, n: int, now_local: datetime) -> list[dict]:
        """The next ``n`` forecast hours (each hour = 1 h block, oldest first)."""
        now_naive = _naive_local(now_local)
        start = now_naive.replace(minute=0, second=0, microsecond=0) + timedelta(hours=1)
        out: list[dict] = []
        for off in range(n):
            end = start + timedelta(hours=off)
            wh = self.series.get(end.strftime("%Y-%m-%dT%H:00"), 0.0)
            out.append({"t": end.isoformat(), "wh": round(wh, 1)})
        return out

    async def aclose(self) -> None:
        # only close clients we created ourselves
        if self._owns_http:
            await self._http.aclose()


def _safe_parse(ts: str) -> datetime | None:
    """Parse a series key to a NAIVE local wall-clock datetime.

    Open-Meteo (``timezone=auto``) returns Europe/Berlin wall clock; the
    keys are stored exactly as returned and compared on the same clock.
    """
    try:
        return datetime.fromisoformat(ts)
    except ValueError:
        return None


def _naive_local(dt: datetime) -> datetime:
    """Coerce any datetime to naive Europe/Berlin wall clock (series clock)."""
    if dt.tzinfo is None:
        return dt
    return dt.astimezone(TZ).replace(tzinfo=None)


# ---------------------------------------------------------------------------
# Battery State-of-Charge source (Home Assistant REST API + fallback)
# ---------------------------------------------------------------------------


class SoCSource:
    """Reads the home battery SoC (%) from Home Assistant's REST API.

    Generic by design: ``GET {url}/api/states/{entity}`` with a bearer
    token; the SoC value is read at ``json_path`` (default ``state``).
    When HA is unreachable (or not configured) the configured fallback
    value is used — the quota logic must keep working either way.
    """

    def __init__(
        self,
        cfg: PvConfig,
        http: httpx.AsyncClient | None = None,
    ) -> None:
        self.cfg = cfg
        self._http = http if http is not None else httpx.AsyncClient(timeout=10.0)
        self._owns_http = http is None
        self.soc_pct: float = cfg.soc_fallback_pct
        self.ok = False
        self.source = "fallback"
        self.last_update: float | None = None
        self.last_error: str | None = None

    def configured(self) -> bool:
        return bool(self.cfg.ha_url and self.cfg.ha_entity)

    async def get(self) -> float:
        """Return the SoC in percent (fresh fetch, or fallback on failure)."""
        if self.configured():
            url = f"{self.cfg.ha_url.rstrip('/')}/api/states/{self.cfg.ha_entity}"
            headers = {}
            if self.cfg.ha_token:
                headers["Authorization"] = f"Bearer {self.cfg.ha_token}"
            try:
                resp = await self._http.get(url, headers=headers)
                resp.raise_for_status()
                data = resp.json()
                val = _json_path(data, self.cfg.ha_json_path)
                pct = float(val)
                if 0.0 <= pct <= 100.0:
                    self.soc_pct = pct
                    self.ok = True
                    self.source = "ha"
                    self.last_update = time.time()
                    self.last_error = None
                    return pct
                self.last_error = f"SoC out of range: {val!r}"
            except Exception as exc:  # noqa: BLE001 - HA may be down
                self.last_error = str(exc)
        self.ok = False
        self.source = "fallback"
        return self.cfg.soc_fallback_pct

    async def refresh_loop(self) -> None:
        while True:
            await self.get()
            await asyncio.sleep(max(60.0, self.cfg.soc_interval_s))

    async def aclose(self) -> None:
        if self._owns_http:
            await self._http.aclose()


def _json_path(data: object, path: str) -> object:
    """Walk a dotted path ('state', 'state.value') into nested dicts."""
    cur = data
    for part in (p for p in path.split(".") if p):
        if not isinstance(cur, dict):
            raise KeyError(f"{path!r} not found in state object")
        cur = cur[part]
    return cur
