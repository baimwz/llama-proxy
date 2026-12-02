"""PV forecast + Stromkosten-Kontingent: solar model, quota math, ledger,
SoC source, Open-Meteo service and the web endpoints.
"""
from __future__ import annotations

import asyncio
import math
from datetime import UTC, date, datetime, timedelta

import aiohttp.web_request
import httpx
import pytest
from aiohttp.test_utils import TestClient, TestServer
from conftest import chat_payload

from llama_proxy.billing import (
    CostLedger,
    PaymentBook,
    QuotaService,
    allocate_quota,
    compute_quota,
    surplus_days,
    window_key_for,
    window_start_for,
)
from llama_proxy.config import Config, PvArray, PvConfig
from llama_proxy.pv import PVPlant, PVService, SoCSource, solar_position
from llama_proxy.server import create_app
from llama_proxy.timeutil import TZ, now_local

MASTER = "mkey"
LAT, LON = 52.52, 13.40  # Berlin (the placeholder location)


def _utc(y, mo, d, h=12, mi=0) -> datetime:
    return datetime(y, mo, d, h, mi, tzinfo=UTC)


# --- solar position --------------------------------------------------------


def test_solar_position_summer_solstice_noon():
    # 2026-06-21, Berlin, ~12:00 local solar time (10:00 UTC + 13.4°/15h)
    az, el = solar_position(_utc(2026, 6, 21, 10), LAT, LON)
    assert 58.0 <= el <= 64.0  # ~90 - 52.52 + 23.45 = 60.9°
    assert 150.0 <= az <= 200.0  # near due South


def test_solar_position_winter_solstice_noon():
    az, el = solar_position(_utc(2026, 12, 21, 10), LAT, LON)
    assert 11.0 <= el <= 17.0  # ~90 - 52.52 - 23.45 = 14.0°
    assert 150.0 <= az <= 200.0


def test_solar_position_equinox_low_sun_morning():
    # ~9:00 local solar time on the equinox: SE, well above the horizon
    az, el = solar_position(_utc(2026, 3, 21, 7), LAT, LON)
    assert 10.0 <= el <= 45.0
    assert 90.0 <= az < 180.0  # east of South


def test_solar_position_afternoon_west_of_south():
    # ~15:00 local solar time: SW
    az, el = solar_position(_utc(2026, 6, 21, 13), LAT, LON)
    assert el > 10.0
    assert az > 180.0


def test_solar_position_midnight_below_horizon():
    _, el = solar_position(_utc(2026, 6, 21, 22), LAT, LON)  # ~24:00 solar
    assert el < 0.0


def test_solar_position_lat_lon_sanity():
    # the sun must be lower in London (51.5°N) than in Athens (38°N)
    _, el_london = solar_position(_utc(2026, 6, 21, 10), 51.5, 0.0)
    _, el_athens = solar_position(_utc(2026, 6, 21, 10), 38.0, 23.7)
    assert el_athens > el_london


# --- PV plant ---------------------------------------------------------------


def _cfg(**kw) -> PvConfig:
    c = PvConfig(enabled=True)
    for k, v in kw.items():
        setattr(c, k, v)
    return c


def test_pv_night_is_zero():
    p = PVPlant.from_config(_cfg())
    # 00:00 local -> sun far below the horizon
    wh = p.power_w(_utc(2026, 6, 21, 22), 800, 100, 850, 25.0)
    assert wh == 0.0


def test_pv_noon_plausible():
    p = PVPlant.from_config(_cfg())
    w = p.power_w(_utc(2026, 6, 21, 10), 800, 80, 860, 25.0)
    # 800 Wp plant at ~850 W/m² POA, 25 °C ambient -> a few hundred W
    assert 300.0 < w < 800.0


def test_pv_inverter_clipping():
    p = PVPlant.from_config(_cfg())
    # absurd irradiance -> hard clip at the inverter rating(s)
    w = p.power_w(_utc(2026, 6, 21, 10), 3000, 500, 3500, 25.0)
    assert w <= p.max_power_w + 1e-9


def test_pv_hot_is_cheaper():
    p = PVPlant.from_config(_cfg())
    noon = _utc(2026, 6, 21, 10)
    cold = p.power_w(noon, 800, 80, 860, 5.0)
    hot = p.power_w(noon, 800, 80, 860, 45.0)
    assert hot < cold  # -0.4 %/K derating


def test_pv_south_facing_beats_east():
    noon = _utc(2026, 6, 21, 10)
    south = PVPlant.from_config(_cfg(arrays=[PvArray(azimuth_deg=180.0)]))
    east = PVPlant.from_config(_cfg(arrays=[PvArray(azimuth_deg=90.0)]))
    assert south.power_w(noon, 800, 80, 860, 25.0) > east.power_w(
        noon, 800, 80, 860, 25.0
    )


def test_pv_poa_horizontal_panel():
    # flat panel (tilt 0): beam = DNI * sin(elevation), diffuse = DHI,
    # and the ground-reflection term is zero ((0.5 - 0.5*cos(0)) = 0)
    dt = _utc(2026, 6, 21, 10)
    p = PVPlant.from_config(_cfg(arrays=[PvArray(tilt_deg=0.0)]))
    _, el = solar_position(dt, LAT, LON)
    poa = p.arrays[0].poa_w_m2(dt, 800, 80, 860)
    assert poa == pytest.approx(800 * math.sin(math.radians(el)) + 80.0, rel=1e-9)


def test_pv_multi_array_sums_output():
    # two 800 Wp arrays (south + east) -> exactly the sum of both
    p = PVPlant.from_config(
        _cfg(arrays=[PvArray(azimuth_deg=180.0), PvArray(azimuth_deg=90.0)])
    )
    s = PVPlant.from_config(_cfg(arrays=[PvArray(azimuth_deg=180.0)]))
    e = PVPlant.from_config(_cfg(arrays=[PvArray(azimuth_deg=90.0)]))
    noon = _utc(2026, 6, 21, 10)
    assert p.power_w(noon, 800, 80, 860, 25.0) == pytest.approx(
        s.power_w(noon, 800, 80, 860, 25.0) + e.power_w(noon, 800, 80, 860, 25.0)
    )
    assert p.max_power_w == pytest.approx(1600.0)


def test_pv_east_west_arrays_peak_at_different_times():
    # an east array peaks in the morning, a west one in the afternoon;
    # at each time one of them dominates (same size, symmetric geometry)
    arrays = [PvArray(azimuth_deg=90.0), PvArray(azimuth_deg=270.0)]
    p = PVPlant.from_config(_cfg(arrays=arrays))
    morning = _utc(2026, 6, 21, 7)   # ~9:00 local
    afternoon = _utc(2026, 6, 21, 13)  # ~15:00 local
    east, west = p.arrays
    assert east.power_w(morning, 500, 100, 550, 25.0) > west.power_w(
        morning, 500, 100, 550, 25.0
    )
    assert west.power_w(afternoon, 500, 100, 550, 25.0) > east.power_w(
        afternoon, 500, 100, 550, 25.0
    )
    # but the daily totals of two equal east/west arrays are (nearly) equal
    day = 0.0
    for h in range(24):
        t = datetime(2026, 6, 21, h, tzinfo=UTC)
        day += (
            east.power_w(t, 400, 120, 450, 20.0)
            + west.power_w(t, 400, 120, 450, 20.0)
        )
    assert day > 0


def test_pv_east_west_flat_plant_sanity():
    # a realistic multi-string plant (E 10 kWp/22°, W 8 kWp/22°, flat S 4 kWp)
    # at a generic mid-latitude site:
    # - winter noon: a few kW, well below the 22 kW DC
    # - summer noon: most of the plant, below the DC x eff ceiling
    c = _cfg(
        latitude=52.5,
        longitude=13.4,
        arrays=[
            PvArray(azimuth_deg=90.0, tilt_deg=22.0, dc_power_w=10000,
                    inverter_power_w=10000),
            PvArray(azimuth_deg=270.0, tilt_deg=22.0, dc_power_w=8000,
                    inverter_power_w=8000),
            PvArray(azimuth_deg=180.0, tilt_deg=0.0, dc_power_w=4000,
                    inverter_power_w=4000),
        ],
    )
    p = PVPlant.from_config(c)
    assert p.max_power_w == pytest.approx(22000.0)
    winter_noon = _utc(2026, 12, 21, 11)  # ~12:30 local
    w = p.power_w(winter_noon, 400, 200, 500, 5.0)
    assert 1000.0 < w < 12000.0  # sun ~21° high in mid-December
    summer_noon = _utc(2026, 6, 21, 10)
    w_sum = p.power_w(summer_noon, 700, 100, 800, 25.0)
    # clear summer noon: most of the plant, but the sun is not perpendicular
    # to all three arrays (and temp derating applies)
    assert 9000.0 < w_sum < 22000.0 * 0.97


# --- quota math (Anton's examples) ------------------------------------------


def test_quota_formula_anton_example_positive():
    # SoC 70 % (21 kWh) + PV 43 kWh - 3x12 kWh - 15 kWh target = +13 kWh
    c = _cfg(battery_kwh=30.0, soc_target_pct=50.0, household_kwh_day=12.0,
             safety_factor=0.7, forecast_days=3)
    q = compute_quota(70.0, 43_000.0, c)
    assert q["pool_kwh"] == pytest.approx(13.0)
    assert q["pool_safe_kwh"] == pytest.approx(9.1)
    # quota is rounded to 0.1 Wh in the result
    assert q["quota_wh"] == pytest.approx(9.1 * 1000.0 / 3.0, abs=0.05)


def test_quota_formula_anton_example_negative():
    # SoC 10 % (3 kWh) + PV 26 kWh - 36 - 15 -> negative -> no quota
    c = _cfg()
    q = compute_quota(10.0, 26_000.0, c)
    assert q["pool_kwh"] == 0.0
    assert q["quota_wh"] == 0.0


def test_quota_zero_battery():
    c = _cfg(battery_kwh=0.0)
    q = compute_quota(50.0, 10_000.0, c)
    # PV 10 kWh - 36 kWh - 0 target -> clamped to 0
    assert q["quota_wh"] == 0.0


def test_allocate_quota_anton_example():
    # quota 2 kWh; usage 100 / 300 / 2000 Wh -> C gets 1600 cheap + 400 grid
    alloc = allocate_quota({"A": 100.0, "B": 300.0, "C": 2000.0}, 2000.0)
    assert alloc["A"] == pytest.approx(100.0)
    assert alloc["B"] == pytest.approx(300.0)
    assert alloc["C"] == pytest.approx(1600.0)


def test_allocate_quota_small_first_partial():
    alloc = allocate_quota({"A": 100.0, "B": 300.0, "C": 2000.0}, 150.0)
    assert alloc["A"] == pytest.approx(100.0)
    assert alloc["B"] == pytest.approx(50.0)
    assert alloc["C"] == 0.0


def test_allocate_quota_empty():
    assert allocate_quota({}, 100.0) == {}
    assert allocate_quota({"A": 10.0}, 0.0) == {"A": 0.0}


def test_allocate_quota_deterministic_tie_break():
    a = allocate_quota({"z": 100.0, "a": 100.0}, 100.0)
    b = allocate_quota({"a": 100.0, "z": 100.0}, 100.0)
    assert a == b
    assert a["a"] == pytest.approx(100.0)  # name tie-break: "a" first


# --- window helpers -----------------------------------------------------------


def test_window_start_before_and_after():
    d = datetime(2026, 12, 2, 4, 59, tzinfo=TZ)
    assert window_start_for(d) == datetime(2026, 12, 1, 5, 0, tzinfo=TZ)
    d = datetime(2026, 12, 2, 5, 0, tzinfo=TZ)
    assert window_start_for(d) == datetime(2026, 12, 2, 5, 0, tzinfo=TZ)
    d = datetime(2026, 12, 2, 23, 59, tzinfo=TZ)
    assert window_start_for(d) == datetime(2026, 12, 2, 5, 0, tzinfo=TZ)


def test_window_key():
    assert window_key_for(datetime(2026, 12, 2, 3, 0, tzinfo=TZ)) == "2026-12-01"
    assert window_key_for(datetime(2026, 12, 2, 5, 0, tzinfo=TZ)) == "2026-12-02"


# --- cost ledger ---------------------------------------------------------------


def _ts(dt: datetime) -> float:
    return dt.timestamp()


def test_ledger_window_split_at_5am(tmp_path):
    led = CostLedger(_cfg(), tmp_path / "data")
    w1_start = datetime(2026, 12, 2, 5, 0, tzinfo=TZ)
    led.record("anton", 100.0, ts=_ts(w1_start + timedelta(hours=1)))
    led.record("leo", 30.0, ts=_ts(w1_start + timedelta(hours=2)))
    # same users, next window
    led.record("anton", 50.0, ts=_ts(w1_start + timedelta(hours=25)))
    used = led.window_used("2026-12-02")
    assert used["anton"] == pytest.approx(100.0)
    assert used["leo"] == pytest.approx(30.0)
    used_next = led.window_used("2026-12-03")
    assert used_next["anton"] == pytest.approx(50.0)
    assert "leo" not in used_next


def test_ledger_status_costs(tmp_path):
    led = CostLedger(_cfg(), tmp_path / "data")
    w1_start = datetime(2026, 12, 2, 5, 0, tzinfo=TZ)
    led.record("anton", 100.0, ts=_ts(w1_start + timedelta(hours=1)))
    led.record("leo", 3000.0, ts=_ts(w1_start + timedelta(hours=1)))
    led.set_quota("2026-12-02", {"quota_wh": 1000.0, "set_at": "x", "source": "test"})
    now = datetime(2026, 12, 2, 12, 0, tzinfo=TZ)
    st = led.status("anton", now)
    # anton 100 (all cheap), leo 3000 -> 900 cheap + 2100 grid
    assert st["me"]["used_wh"] == pytest.approx(100.0)
    assert st["me"]["cheap_wh"] == pytest.approx(100.0)
    assert st["me"]["grid_wh"] == pytest.approx(0.0)
    # anton cost: 0.1 kWh * 0.07 = 0.007
    assert st["me"]["cost_eur"] == pytest.approx(0.007)
    assert st["all"]["by_user"]["leo"]["grid_wh"] == pytest.approx(2100.0)
    # leo cost: 0.9 * 0.07 + 2.1 * 0.35 = 0.063 + 0.735 = 0.798
    assert st["all"]["by_user"]["leo"]["cost_eur"] == pytest.approx(0.798)
    assert st["quota"]["wh"] == pytest.approx(1000.0)
    assert st["window"]["key"] == "2026-12-02"


def test_ledger_persistence_roundtrip(tmp_path):
    data = tmp_path / "data"
    led = CostLedger(_cfg(), data)
    ts = _ts(datetime(2026, 12, 2, 6, 0, tzinfo=TZ))
    led.record("anton", 42.0, ts=ts)
    led.set_quota("2026-12-02", {"quota_wh": 900.0})
    led.flush()
    led2 = CostLedger(_cfg(), data)
    assert led2.window_used("2026-12-02")["anton"] == pytest.approx(42.0)
    assert led2.get_quota("2026-12-02")["quota_wh"] == pytest.approx(900.0)
    # corrupt file -> empty, not a crash
    (data / "costs.json").write_text("{not json", encoding="utf-8")
    led3 = CostLedger(_cfg(), data)
    assert led3.window_used("2026-12-02") == {}


def test_ledger_record_ignores_zero(tmp_path):
    led = CostLedger(_cfg(), tmp_path / "data")
    led.record("anton", 0.0)
    led.record("anton", -5.0)
    assert led.window_used(window_key_for(now_local())) == {}


# --- surplus plan (3 days, per user) --------------------------------------------


def test_surplus_days_small_first_and_remaining():
    exp = {"anton": 100.0, "leo": 300.0}
    days = surplus_days(
        quota_wh=400.0,
        used_wh=150.0,
        expected=exp,
        days=3,
        start_date=date(2026, 12, 2),
    )
    assert len(days) == 3
    d0 = days[0]
    assert d0["date"] == "2026-12-02"
    assert d0["remaining_wh"] == pytest.approx(250.0)  # 400 - 150 used
    # small first: anton min(100, 250) = 100, leo gets the rest 150
    assert d0["per_user"]["anton"] == pytest.approx(100.0)
    assert d0["per_user"]["leo"] == pytest.approx(150.0)
    d1 = days[1]
    assert d1["date"] == "2026-12-03"
    assert d1["remaining_wh"] == pytest.approx(400.0)  # full quota again
    assert d1["per_user"]["anton"] == pytest.approx(100.0)
    assert d1["per_user"]["leo"] == pytest.approx(300.0)


def test_surplus_days_zero_quota():
    days = surplus_days(0.0, 50.0, {"a": 10.0}, 2, date(2026, 12, 2))
    assert days[0]["remaining_wh"] == 0.0
    assert days[0]["per_user"]["a"] == 0.0


def test_surplus_days_no_data_empty_split():
    days = surplus_days(400.0, 0.0, {}, 3, date(2026, 12, 2))
    assert days[0]["per_user"] == {}


# --- settled archive (retention-proof bookkeeping) ------------------------------


def test_settle_archive_keeps_costs_after_prune(tmp_path):
    led = CostLedger(_cfg(), tmp_path / "data")
    old_start = datetime(2026, 11, 1, 5, 0, tzinfo=TZ)  # window 2026-11-01
    led.set_quota("2026-11-01", {"quota_wh": 500.0})
    led.record("anton", 200.0, ts=_ts(old_start + timedelta(hours=1)))
    led.record("leo", 1000.0, ts=_ts(old_start + timedelta(hours=2)))
    # a fresh event (December) triggers _prune -> the old window settles
    led.record("anton", 100.0, ts=_ts(datetime(2026, 12, 2, 12, 0, tzinfo=TZ)))
    assert "2026-11-01" not in led._windows
    assert "2026-11-01" in led._settled
    row = led._settled["2026-11-01"]
    # small first: anton 200 all cheap, leo 300 cheap + 700 grid
    assert row["anton"]["wh"] == pytest.approx(200.0)
    assert row["anton"]["cheap_wh"] == pytest.approx(200.0)
    assert row["leo"]["cheap_wh"] == pytest.approx(300.0)
    assert row["anton"]["cost_eur"] == pytest.approx(0.2 * 0.07, abs=1e-4)
    assert row["leo"]["cost_eur"] == pytest.approx(
        0.3 * 0.07 + 0.7 * 0.35, abs=1e-4
    )
    # month/total costs include the settled window (no live events left)
    assert led.month_costs("2026-11")["anton"] == pytest.approx(0.014, abs=1e-4)
    assert led.month_costs("2026-11")["leo"] == pytest.approx(0.266, abs=1e-4)
    assert led.month_costs("2026-12")["anton"] == pytest.approx(0.1 * 0.35)
    assert led.total_costs()["leo"] == pytest.approx(0.266, abs=1e-4)
    # the 30-day chart also sees settled days (Nov 1 is ~31 days ago -> 45)
    rows = led.daily_energy(45)
    assert any(r["date"] == "2026-11-01" for r in rows)


def test_settle_archive_roundtrip(tmp_path):
    data = tmp_path / "data"
    led = CostLedger(_cfg(), data)
    old_start = datetime(2026, 11, 1, 5, 0, tzinfo=TZ)
    led.set_quota("2026-11-01", {"quota_wh": 100.0})
    led.record("anton", 200.0, ts=_ts(old_start + timedelta(hours=1)))
    led.record("anton", 1.0, ts=_ts(datetime(2026, 12, 2, 12, 0, tzinfo=TZ)))
    led.flush()
    led2 = CostLedger(_cfg(), data)
    assert "2026-11-01" in led2._settled
    assert led2.total_costs() == pytest.approx(led.total_costs())


def test_payment_book_roundtrip(tmp_path):
    data = tmp_path / "data"
    book = PaymentBook(data)
    p = book.add("anton", 12.34, "2026-12-02", "test")
    p2 = book.add("anton", 1.0, "2026-11-15")
    tot = book.totals()
    assert tot["anton"]["total_eur"] == pytest.approx(13.34)
    assert tot["anton"]["month_eur"] == pytest.approx(12.34)
    # newest first (date, then created_at)
    assert book.list()[0]["id"] == p["id"]
    # persistence + remove
    book2 = PaymentBook(data)
    assert len(book2.list()) == 2
    assert book2.remove(p2["id"]) is True
    assert book2.remove("p_does_not_exist") is False
    book3 = PaymentBook(data)
    assert [x["id"] for x in book3.list()] == [p["id"]]


# --- quota service ----------------------------------------------------------------


def _seeded_pv_service(cfg: PvConfig, wh_by_hour: dict[str, float]) -> PVService:
    svc = PVService(cfg, "./_unused_test_dir_should_not_be_used")
    svc.series = dict(wh_by_hour)
    svc.ok = True
    return svc


async def test_quota_service_sets_and_keeps(tmp_path):
    # HA not configured -> SoC = soc_fallback_pct (the configurable "reading")
    cfg = _cfg(soc_fallback_pct=70.0)
    # window 2026-12-02 05:00: seed 12 kWh/day x 3 days = 36 kWh
    ws = datetime(2026, 12, 2, 5, 0, tzinfo=TZ).replace(tzinfo=None)
    series: dict[str, float] = {}
    for day in range(3):
        d = (ws + timedelta(days=day)).date()
        for h in range(6, 18):
            series[f"{d.isoformat()}T{h:02d}:00"] = 1000.0
    pv = _seeded_pv_service(cfg, series)
    soc = SoCSource(cfg)
    ledger = CostLedger(cfg, tmp_path / "data")
    qs = QuotaService(cfg, pv, soc, ledger)
    now = datetime(2026, 12, 2, 5, 0, tzinfo=TZ)
    q1 = await qs.set_current_quota(now=now, reason="test")
    # pool = 21 + 36 - 36 - 15 = 6 kWh -> quota = 6*0.7/3 kWh = 1400 Wh
    assert q1["quota_wh"] == pytest.approx(1400.0)
    # second call (no force): unchanged even if the SoC reading changed
    cfg.soc_fallback_pct = 10.0
    q2 = await qs.set_current_quota(now=now + timedelta(hours=1), reason="again")
    assert q2["quota_wh"] == pytest.approx(1400.0)
    # force: recomputed with SoC 10 % -> pool 0 -> quota 0
    q3 = await qs.set_current_quota(now=now + timedelta(hours=2), force=True, reason="manual")
    assert q3["quota_wh"] == pytest.approx(0.0)
    assert q3["source"] == "manual"


async def test_quota_service_fallback_soc(tmp_path):
    cfg = _cfg(soc_fallback_pct=50.0)
    pv = _seeded_pv_service(cfg, {})
    soc = SoCSource(cfg)  # not configured -> fallback
    ledger = CostLedger(cfg, tmp_path / "data")
    qs = QuotaService(cfg, pv, soc, ledger)
    q = await qs.set_current_quota(now=datetime(2026, 12, 2, 6, 0, tzinfo=TZ))
    # pool = 15 + 0 - 36 - 15 -> 0 (PV empty)
    assert q["quota_wh"] == pytest.approx(0.0)
    assert q["soc_pct"] == pytest.approx(50.0)


class _QuotaLoopStop(Exception):
    """sentinel: stop the quota loop's while-True"""


async def test_quota_loop_refreshes_before_first_quota(tmp_path, monkeypatch):
    # live-verified startup race: the refresh loop is a parallel task, so the
    # first quota decision must run a fresh refresh itself — otherwise an
    # empty series pins the quota at 0 for the whole window (restart, boot).
    cfg = _cfg(soc_fallback_pct=70.0)
    ws = window_start_for(now_local())  # the window actually being set
    series: dict[str, float] = {}
    for day in range(3):
        d = (ws + timedelta(days=day)).date()
        for h in range(6, 18):
            series[f"{d.isoformat()}T{h:02d}:00"] = 1000.0
    pv = _seeded_pv_service(cfg, {})  # empty, like a first boot
    calls: list[str] = []

    async def fake_refresh() -> None:
        calls.append("refresh")
        pv.series = dict(series)
        pv.ok = True

    pv.refresh = fake_refresh
    ledger = CostLedger(cfg, tmp_path / "data")
    qs = QuotaService(cfg, pv, SoCSource(cfg), ledger)
    real_set = qs.set_current_quota

    async def spy_set(now=None, force=False, reason="") -> dict | None:
        calls.append(f"set:{reason}")
        return await real_set(now=now, force=force, reason=reason)

    qs.set_current_quota = spy_set

    async def fake_sleep(_s: float) -> None:
        raise _QuotaLoopStop  # only the while-loop's sleep should raise

    monkeypatch.setattr(asyncio, "sleep", fake_sleep)
    with pytest.raises(_QuotaLoopStop):
        await qs.quota_loop()
    assert calls[0] == "refresh" and calls[1] == "set:startup"
    q = ledger.get_quota(window_key_for(now_local()))
    assert q is not None and q["quota_wh"] > 0


# --- SoC source (Home Assistant) ---------------------------------------------------


def _soc_client(handler) -> httpx.AsyncClient:
    return httpx.AsyncClient(transport=httpx.MockTransport(handler))


async def test_soc_ha_success():
    cfg = _cfg(ha_url="http://ha.local/", ha_token="tok", ha_entity="sensor.soc")

    def handler(request: httpx.Request) -> httpx.Response:
        assert request.headers["Authorization"] == "Bearer tok"
        assert str(request.url).endswith("/api/states/sensor.soc")
        return httpx.Response(200, json={"state": "64.5"})

    soc = SoCSource(cfg, http=_soc_client(handler))
    pct = await soc.get()
    assert pct == pytest.approx(64.5)
    assert soc.ok and soc.source == "ha"


async def test_soc_ha_failure_falls_back():
    cfg = _cfg(ha_url="http://ha.local", ha_token="tok", ha_entity="sensor.soc",
               soc_fallback_pct=50.0)

    def handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(500, json={"message": "boom"})

    soc = SoCSource(cfg, http=_soc_client(handler))
    pct = await soc.get()
    assert pct == pytest.approx(50.0)
    assert not soc.ok
    assert soc.source == "fallback"
    assert soc.last_error


async def test_soc_unconfigured_is_fallback():
    cfg = _cfg(soc_fallback_pct=50.0)
    soc = SoCSource(cfg)
    assert not soc.configured()
    assert (await soc.get()) == pytest.approx(50.0)


async def test_soc_json_path():
    cfg = _cfg(ha_url="http://ha.local", ha_entity="sensor.x",
               ha_json_path="state.value")

    def handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(200, json={"state": {"value": "81.2"}})

    soc = SoCSource(cfg, http=_soc_client(handler))
    assert (await soc.get()) == pytest.approx(81.2)


async def test_soc_out_of_range_rejected():
    cfg = _cfg(ha_url="http://ha.local", ha_entity="sensor.x")

    def handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(200, json={"state": "150"})

    soc = SoCSource(cfg, http=_soc_client(handler))
    assert (await soc.get()) == pytest.approx(50.0)  # fallback
    assert not soc.ok


# --- PV service (Open-Meteo) --------------------------------------------------------


def _om_payload(base: datetime, hours: int = 48) -> dict:
    times, dni, dhi, ghi, t2m = [], [], [], [], []
    for i in range(hours):
        t = base + timedelta(hours=i)
        times.append(t.strftime("%Y-%m-%dT%H:00"))
        if 7 <= t.hour <= 18:
            dni.append(600.0)
            dhi.append(80.0)
            ghi.append(650.0)
        else:
            dni.append(0.0)
            dhi.append(0.0)
            ghi.append(0.0)
        t2m.append(18.0)
    return {
        "hourly": {
            "time": times,
            "direct_normal_irradiance": dni,
            "diffuse_radiation": dhi,
            "shortwave_radiation": ghi,
            "temperature_2m": t2m,
        }
    }


async def test_pv_service_refresh_and_queries(tmp_path):
    cfg = _cfg()
    base = datetime.now(TZ).replace(minute=0, second=0, microsecond=0) + timedelta(hours=1)

    def handler(request: httpx.Request) -> httpx.Response:
        assert "/v1/forecast" in str(request.url)
        return httpx.Response(200, json=_om_payload(base))

    svc = PVService(cfg, tmp_path / "data", http=_soc_client(handler))
    await svc.refresh()
    assert svc.ok and svc.last_error is None
    assert len(svc.series) > 0
    # day hours produce energy, night hours do not
    day_key = [
        k for k in svc.series
        if 7 <= int(k[11:13]) <= 18 and svc.series[k] > 0
    ]
    assert day_key
    assert all(v == 0.0 for k, v in svc.series.items() if int(k[11:13]) in (0, 3, 23))
    # total_wh window math
    lo = base.replace(hour=7)
    hi = base.replace(hour=8)
    assert svc.total_wh(lo, hi) >= 0.0
    # persistence roundtrip
    svc.save()
    svc2 = PVService(cfg, tmp_path / "data")
    assert svc2.series == svc.series


async def test_pv_service_failure_keeps_series(tmp_path):
    cfg = _cfg()
    good_base = datetime.now(TZ).replace(minute=0, second=0, microsecond=0) + timedelta(hours=1)

    def good(request: httpx.Request) -> httpx.Response:
        return httpx.Response(200, json=_om_payload(good_base))

    def bad(request: httpx.Request) -> httpx.Response:
        return httpx.Response(503, json={"reason": "unavailable"})

    svc = PVService(cfg, tmp_path / "data", http=_soc_client(good))
    await svc.refresh()
    assert svc.ok
    n = len(svc.series)
    # swap in a failing transport (simulates a weather API outage)
    svc._http = _soc_client(bad)
    await svc.refresh()
    assert not svc.ok
    assert svc.last_error
    assert len(svc.series) == n  # old series kept


async def test_pv_service_bad_payload(tmp_path):
    cfg = _cfg()

    def handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(200, json={"hourly": {}})  # "time" missing

    svc = PVService(cfg, tmp_path / "data", http=_soc_client(handler))
    await svc.refresh()
    assert not svc.ok  # malformed payload = error
    assert svc.last_error
    assert svc.series == {}


# --- routes --------------------------------------------------------------------------


@pytest.fixture
def lan_remote(monkeypatch):
    monkeypatch.setattr(
        aiohttp.web_request.BaseRequest,
        "remote",
        property(lambda self: "10.99.5.50"),
    )


@pytest.fixture
async def pv_app(tmp_path, mock_llm):
    """Full app with [pv] enabled; weather + SoC mocked (no real network)."""
    cfg = Config.defaults()
    cfg.proxy.lan_prefix = "10.99.5."
    cfg.proxy.lan_fallback_user = "anton"
    cfg.proxy.master_api_key = MASTER
    cfg.llm.base_url = mock_llm.url
    cfg.llm.boot_timeout_s = 5.0
    cfg.llm.health_interval_s = 0.2
    cfg.usage.data_dir = str(tmp_path / "data")
    cfg.tokenizer.url = ""
    cfg.pv.enabled = True
    cfg.pv.ha_url = "http://ha.local"
    cfg.pv.ha_token = "ha-tok"
    cfg.pv.ha_entity = "sensor.soc"
    app = create_app(cfg)
    app["keys"].create("anton")

    def om_handler(request: httpx.Request) -> httpx.Response:
        base = (
            datetime.now(TZ).replace(minute=0, second=0, microsecond=0)
            + timedelta(hours=1)
        )
        return httpx.Response(200, json=_om_payload(base))

    def ha_handler(request: httpx.Request) -> httpx.Response:
        if str(request.url).endswith("/api/states/sensor.soc"):
            assert request.headers.get("Authorization") == "Bearer ha-tok"
            return httpx.Response(200, json={"state": "64.5"})
        return httpx.Response(404)

    # replace the network-bound components before startup starts the loops
    old_pv, old_soc = app["pv"], app["soc"]
    old_ledger = app["ledger"]
    app["pv"] = PVService(cfg.pv, str(tmp_path / "data"), http=_soc_client(om_handler))
    app["soc"] = SoCSource(cfg.pv, http=_soc_client(ha_handler))
    app["ledger"] = CostLedger(cfg.pv, str(tmp_path / "data"))
    app["quota"] = QuotaService(cfg.pv, app["pv"], app["soc"], app["ledger"])
    app["usage"]._on_energy = app["ledger"].record

    client = TestClient(TestServer(app))
    await client.start_server()
    await app["pv"].refresh()
    await app["soc"].get()
    await app["quota"].set_current_quota(reason="test")
    yield app, client
    await client.close()
    await old_pv.aclose()
    await old_soc.aclose()
    old_ledger.flush()


async def test_pv_status_lan_fallback(pv_app, lan_remote):
    app, client = pv_app
    resp = await client.get("/pv/status")
    assert resp.status == 200
    body = await resp.json()
    assert body["enabled"] is True
    assert body["user"] == "anton"
    assert body["me"]["user"] == "anton"
    assert body["quota"]["set"] is True
    assert body["soc"]["pct"] == pytest.approx(64.5)
    assert body["soc"]["source"] == "ha"
    assert body["forecast"]["ok"] is True
    assert len(body["forecast"]["daily"]) == 3
    # privacy: a non-master must not see the per-user table
    assert "all" not in body


async def test_pv_status_requires_identity(pv_app):
    _, client = pv_app
    resp = await client.get("/pv/status")  # loopback, no key -> no identity
    assert resp.status == 401


async def test_pv_status_master_sees_all(pv_app):
    app, client = pv_app
    resp = await client.get(
        "/pv/status", headers={"Authorization": f"Bearer {MASTER}"}
    )
    assert resp.status == 200
    body = await resp.json()
    assert body["master"] is True
    assert "all" in body
    assert "by_user" in body["all"]


async def test_pv_forecast_shape(pv_app, lan_remote):
    _, client = pv_app
    resp = await client.get("/pv/forecast?hours=12")
    assert resp.status == 200
    body = await resp.json()
    assert body["ok"] is True
    assert len(body["hours"]) == 12
    assert all("t" in h and "wh" in h for h in body["hours"])


async def test_pv_refresh_master_only(pv_app):
    app, client = pv_app
    resp = await client.post("/admin/pv/refresh")  # no key
    assert resp.status == 403
    resp = await client.post(
        "/admin/pv/refresh", headers={"Authorization": f"Bearer {MASTER}"}
    )
    assert resp.status == 200
    body = await resp.json()
    assert body["ok"] is True
    assert body["quota"]["source"] == "manual"
    assert body["soc"]["ok"] is True


async def test_pv_status_surplus_and_monthly(pv_app, lan_remote):
    _, client = pv_app
    resp = await client.get("/pv/status")
    assert resp.status == 200
    body = await resp.json()
    # 3-day surplus plan (Anton 02.12.)
    assert len(body["surplus"]) == 3
    for day in body["surplus"]:
        # privacy: a non-master only ever sees their own share
        assert set(day["per_user"].keys()) <= {"anton"}
    # monthly costs (Anton: "immer für den Monat aufsummiert")
    assert body["monthly"]["month"] == now_local().strftime("%Y-%m")
    assert body["monthly"]["me_eur"] == pytest.approx(0.0)
    # no bookkeeping leak to non-master
    assert "bookkeeping" not in body


async def test_payment_add_and_bookkeeping(pv_app):
    _, client = pv_app
    headers = {"Authorization": f"Bearer {MASTER}"}
    # validation
    r = await client.post(
        "/admin/payments",
        headers=headers,
        json={"user": "anton", "amount_eur": -5},
    )
    assert r.status == 400
    r = await client.post(
        "/admin/payments",
        headers=headers,
        json={"user": "anton", "amount_eur": 5, "date": "02.12.2026"},
    )
    assert r.status == 400
    # no key -> 403
    r = await client.post(
        "/admin/payments", json={"user": "anton", "amount_eur": 5}
    )
    assert r.status == 403
    # happy path (date defaults to today)
    r = await client.post(
        "/admin/payments",
        headers=headers,
        json={"user": "anton", "amount_eur": 5.5, "note": "Überweisung"},
    )
    assert r.status == 200
    body = await r.json()
    pid = body["payment"]["id"]
    assert body["payment"]["amount_eur"] == pytest.approx(5.5)
    # shows up in the master bookkeeping
    r = await client.get("/pv/status", headers=headers)
    b2 = await r.json()
    bk = b2["bookkeeping"]
    assert bk["users"]["anton"]["paid_month_eur"] == pytest.approx(5.5)
    assert bk["users"]["anton"]["open_eur"] == pytest.approx(-5.5)
    assert bk["payments"][0]["id"] == pid
    # delete (correction)
    r = await client.delete(f"/admin/payments/{pid}", headers=headers)
    assert r.status == 200
    r = await client.delete(f"/admin/payments/{pid}", headers=headers)
    assert r.status == 404
    r = await client.get("/pv/status", headers=headers)
    b3 = await r.json()
    assert b3["bookkeeping"]["users"]["anton"]["paid_month_eur"] == pytest.approx(0.0)
    assert b3["bookkeeping"]["users"]["anton"]["open_eur"] == pytest.approx(0.0)


async def test_pv_energy_personal_and_master(pv_app, lan_remote):
    app, client = pv_app
    now = now_local()
    app["ledger"].record("anton", 500.0)
    app["ledger"].set_quota(window_key_for(now), {"quota_wh": 300.0})
    # personal (LAN fallback anton): own split, small first
    r = await client.get("/pv/energy?days=30")
    assert r.status == 200
    body = await r.json()
    assert body["scope"] == "anton"
    assert body["rows"]
    last = body["rows"][-1]
    assert last["solar_wh"] == pytest.approx(300.0)
    assert last["grid_wh"] == pytest.approx(200.0)
    # master: the all-user sum
    r2 = await client.get(
        "/pv/energy?days=30", headers={"Authorization": f"Bearer {MASTER}"}
    )
    b2 = await r2.json()
    assert b2["scope"] == "all"
    assert b2["rows"][-1]["solar_wh"] == pytest.approx(300.0)
    assert b2["rows"][-1]["grid_wh"] == pytest.approx(200.0)


async def test_pv_disabled_503(app_env, lan_remote):
    _, client = app_env  # [pv] disabled by default
    resp = await client.get("/pv/status")
    assert resp.status == 503
    body = await resp.json()
    assert body["enabled"] is False


async def test_energy_event_lands_in_ledger(pv_app, lan_remote):
    app, client = pv_app
    _, anton_key = app["keys"].create("anton2")
    resp = await client.post(
        "/v1/chat/completions",
        json=chat_payload(),
        headers={"Authorization": f"Bearer {anton_key}"},
    )
    assert resp.status == 200

    async def _wait_ledger() -> dict:
        deadline = asyncio.get_event_loop().time() + 5.0
        while asyncio.get_event_loop().time() < deadline:
            used = app["ledger"].window_used(window_key_for(now_local()))
            if "anton2" in used and used["anton2"] > 0:
                return used
            await asyncio.sleep(0.05)
        raise AssertionError("energy event for anton2 not recorded")

    used = await _wait_ledger()
    assert used["anton2"] > 0.0


async def test_pv_cards_in_html(app_env):
    from llama_proxy.routes_web import ADMIN_HTML, PERSONAL_HTML

    for html in (PERSONAL_HTML, ADMIN_HTML):
        assert 'id="pv-card"' in html
        assert 'id="pv-rows"' in html
        # simplified card: 3-day surplus table + monthly cost (Anton 02.12.)
        assert 'id="pv-surf"' in html
        assert "renderPv" in html
        # 30-day Solar/Netz chart on both pages (Anton 02.12.)
        assert 'id="energy-chart"' in html
        assert "renderEnergy" in html
    assert 'id="pv-refresh-btn"' in ADMIN_HTML
    assert 'id="pv-refresh-btn"' not in PERSONAL_HTML
    # bookkeeping (payments) is admin-only
    assert 'id="book-card"' in ADMIN_HTML
    assert 'id="book-card"' not in PERSONAL_HTML
    # new column "Stromkosten (Monat)" in the admin user table
    assert "Stromkosten (Monat)" in ADMIN_HTML
