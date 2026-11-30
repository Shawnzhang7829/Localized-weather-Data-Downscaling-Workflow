"""EPW 读写工具。

UT&C 需要的 forcing 字段（见 UEHMForcingData_ZH.m）：
    LWR_in [W/m²]                 — 大气长波下行
    SAB1_in, SAB2_in [W/m²]       — 直接短波，分波段（PAR + NIR）
    SAD1_in, SAD2_in [W/m²]       — 漫射短波，分波段
    T_atm [K]                     — 干球温度
    windspeed_u [m/s]
    pressure_atm [Pa]
    rain [mm/h]
    rel_humidity [-]              — 0~1 分数
    Date                          — datetime 序列

EPW 缺失的字段处理：
- HorizontalIR (col 12): 若为 9999 → Berdahl–Martin 晴空近似 + 云量校正
- Precipitation: EPW 自带 col 33 可能不可用；规范知会限制 #2，置 0
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Dict

import numpy as np
import pandas as pd

EPW_COLS = [
    "year", "month", "day", "hour", "minute",
    "data_source_flags",
    "dry_bulb_C", "dew_point_C", "rh_percent",
    "pressure_Pa",
    "extra_hor_rad", "extra_dir_rad",
    "horizontal_ir_W_m2",
    "ghi_W_m2", "dni_W_m2", "dhi_W_m2",
    "ghi_lux", "dni_lux", "dhi_lux", "zenith_lux",
    "wind_dir_deg", "wind_speed_m_s",
    "total_sky_cover", "opaque_sky_cover",
    "visibility_km", "ceiling_height_m",
    "present_weather_observation", "present_weather_codes",
    "precipitable_water_mm", "aerosol_optical_depth",
    "snow_depth_cm", "days_since_snow",
    "albedo",
    "liquid_precip_mm", "liquid_precip_hours",
]


@dataclass
class EPWHeader:
    location_name: str
    country: str
    source: str
    wmo: str
    latitude: float
    longitude: float
    timezone_h: float
    elevation_m: float


def read_epw(path: Path) -> tuple[EPWHeader, pd.DataFrame]:
    """读取 EPW 文件，返回 (header, df)。

    df 索引为 DatetimeIndex（按头部的 timezone 标记，但 EPW 的 hour 1~24 → 0~23 处理）。
    """
    path = Path(path)
    with open(path, "r", errors="replace") as f:
        lines = f.readlines()

    # Header: 第 1 行 LOCATION
    loc_parts = [p.strip() for p in lines[0].split(",")]
    header = EPWHeader(
        location_name=loc_parts[1],
        country=loc_parts[3],
        source=loc_parts[4],
        wmo=loc_parts[5],
        latitude=float(loc_parts[6]),
        longitude=float(loc_parts[7]),
        timezone_h=float(loc_parts[8]),
        elevation_m=float(loc_parts[9]),
    )

    data_lines = lines[8:]
    rows = []
    for L in data_lines:
        if not L.strip():
            continue
        parts = L.rstrip().split(",")
        if len(parts) < 35:
            parts = parts + [""] * (35 - len(parts))
        rec = {}
        for k, v in zip(EPW_COLS, parts[:35]):
            if k == "data_source_flags" or k == "present_weather_codes":
                rec[k] = v
            else:
                try:
                    rec[k] = float(v) if v != "" else np.nan
                except ValueError:
                    rec[k] = np.nan
        rows.append(rec)
    df = pd.DataFrame(rows)

    # EPW: hour 1..24 表示 0..23 时段结束（即 hour=1 = [0:00, 1:00) 时段平均）
    # 这里转成 0..23 时刻
    df["hour_0_23"] = (df["hour"].astype(int) - 1).clip(0, 23)
    # 用 EPW header 里的年份兜底（不强求 EPW 年份连续）
    # 直接按行号 8760 / 8784 生成时间序列（更稳健）
    n = len(df)
    base_year = int(df["year"].iloc[0])
    idx = pd.date_range(start=f"{base_year}-01-01 00:00", periods=n, freq="h")
    df.index = idx

    return header, df


def estimate_longwave_brunt(T_C: np.ndarray, Tdp_C: np.ndarray,
                            sky_cover_tenths: np.ndarray) -> np.ndarray:
    """缺 HorizontalIR 时用 Berdahl-Martin 晴空近似 + 云校正估算。

    晴空 emissivity（Berdahl & Martin 1984）：
        ε_clear = 0.711 + 0.56*(Tdp/100) + 0.73*(Tdp/100)^2
    云量修正（简单线性）：
        ε_sky = ε_clear + (1 - ε_clear) * (cloud_fraction)^2.5
    LWR_in = ε_sky * σ * T^4
    """
    sigma = 5.670374419e-8
    T_K = T_C + 273.15
    tdp_norm = Tdp_C / 100.0
    eps_clear = 0.711 + 0.56 * tdp_norm + 0.73 * tdp_norm ** 2
    eps_clear = np.clip(eps_clear, 0.5, 0.99)
    cloud = np.clip(sky_cover_tenths / 10.0, 0.0, 1.0)
    eps_sky = eps_clear + (1.0 - eps_clear) * cloud ** 2.5
    return eps_sky * sigma * T_K ** 4


def epw_to_utc_forcing(df: pd.DataFrame, header: EPWHeader,
                       par_fraction: float = 0.45,
                       precip_mode: str = "epw") -> Dict[str, np.ndarray]:
    """把 EPW 转成 UT&C MeteoDataRaw 所需的字段。

    返回 dict（字段名与 UEHMForcingData_ZH 一致）：
        LWR_in, SAB1_in, SAB2_in, SAD1_in, SAD2_in,
        T_atm, windspeed_u, pressure_atm, rain, rel_humidity,
        Date_year, Date_month, Date_day, Date_hour, Date_minute
    """
    n = len(df)

    # 温度 / 湿度 / 压力
    T_atm_K = (df["dry_bulb_C"].to_numpy() + 273.15).astype("float64")
    rh = (df["rh_percent"].to_numpy() / 100.0).astype("float64")
    rh = np.clip(rh, 0.0, 1.0)
    p_Pa = df["pressure_Pa"].to_numpy().astype("float64")
    # EPW pressure missing = 999999 → 用 101325 兜底
    p_Pa = np.where(p_Pa > 130000, 101325.0, p_Pa)

    # 风速
    ws = df["wind_speed_m_s"].to_numpy().astype("float64")
    ws = np.where(np.isnan(ws), 0.5, ws)
    ws = np.where(ws < 0.01, 0.01, ws)  # UT&C 不允许 0 风速

    # 短波：用 EPW 的 GHI/DNI/DHI；UT&C 需要直接 + 漫射，分波段
    # 注：UT&C 把 SAB1/SAB2 视作 PAR/NIR direct on horizontal，
    # 即 DNI * cos(theta) 已经投影到水平面，相当于 GHI - DHI = direct_horizontal
    dni = np.nan_to_num(df["dni_W_m2"].to_numpy(), nan=0.0)
    dhi = np.nan_to_num(df["dhi_W_m2"].to_numpy(), nan=0.0)
    ghi = np.nan_to_num(df["ghi_W_m2"].to_numpy(), nan=0.0)
    # 用 EPW 缺失码 9999 过滤
    dni = np.where(dni > 1500, 0, dni)
    dhi = np.where(dhi > 1500, 0, dhi)
    ghi = np.where(ghi > 1500, 0, ghi)
    # 计算太阳天顶角 → 把 DNI 投影到水平面
    zen = _solar_zenith(df.index, header.latitude, header.longitude, header.timezone_h)
    cos_zen = np.cos(np.deg2rad(zen))
    cos_zen = np.where(cos_zen < 0.001, 0.0, cos_zen)
    dir_h = dni * cos_zen  # direct on horizontal
    # 若 GHI - DHI 与 dir_h 不一致，优先用 EPW 给定 GHI 一致性：dir_h = max(GHI-DHI, 0)
    dir_h = np.maximum(ghi - dhi, 0.0)

    par = par_fraction
    nir = 1.0 - par_fraction
    SAB1 = dir_h * par   # PAR direct
    SAB2 = dir_h * nir   # NIR direct
    SAD1 = dhi * par
    SAD2 = dhi * nir

    # 长波：col 12 缺失 (9999) → Brunt 估算
    lwr = df["horizontal_ir_W_m2"].to_numpy().astype("float64")
    lwr = np.where(lwr > 1000, np.nan, lwr)
    lwr = np.where(lwr < 50, np.nan, lwr)
    mask_miss = ~np.isfinite(lwr)
    if mask_miss.any():
        T_C = df["dry_bulb_C"].to_numpy()
        Tdp_C = df["dew_point_C"].to_numpy()
        # opaque sky cover 0~10
        sky = df["opaque_sky_cover"].to_numpy()
        sky = np.where(sky > 10, 5, sky)  # 99=missing → 中等云量兜底
        sky = np.nan_to_num(sky, nan=5.0)
        lwr_est = estimate_longwave_brunt(T_C, Tdp_C, sky)
        lwr = np.where(mask_miss, lwr_est, lwr)

    # 降水模式：
    #   "epw" (默认 2026-05): 用 EPW liquid_precip_mm 列 (Forcing_epw 合并版
    #                         已经把 NEA 月气候雨水直接写进 EPW，无需再合成)
    #   "sg_climatology"    : 旧逻辑——在内存里合成 SG 月气候降水 (~2380 mm/y)
    #                         (向后兼容；用于历史无雨 EPW 备份 Forcing_epw【无降水】.7z)
    #   "zero"              : 强制全年无降水（仅 backwards compat / sensitivity）
    if precip_mode == "sg_climatology":
        from pipeline.precip_climatology import synthesize_sg_climatology_rain
        rain = synthesize_sg_climatology_rain(df.index).astype("float64")
    elif precip_mode == "zero":
        rain = np.zeros(n, dtype="float64")
    elif precip_mode == "epw":
        rain = df["liquid_precip_mm"].to_numpy().astype("float64")
        rain = np.where(rain > 1000, 0.0, rain)
        rain = np.nan_to_num(rain, nan=0.0)
    else:
        raise ValueError(f"precip_mode must be one of "
                         f"'sg_climatology' / 'epw' / 'zero', got '{precip_mode}'")

    # Date 分量（方便 MATLAB 端 datetime(...) 重建）
    idx = df.index
    return {
        "LWR_in": lwr,
        "SAB1_in": SAB1,
        "SAB2_in": SAB2,
        "SAD1_in": SAD1,
        "SAD2_in": SAD2,
        "T_atm": T_atm_K,
        "windspeed_u": ws,
        "pressure_atm": p_Pa,
        "rain": rain,
        "rel_humidity": rh,
        "Date_year": idx.year.to_numpy().astype("int32"),
        "Date_month": idx.month.to_numpy().astype("int32"),
        "Date_day": idx.day.to_numpy().astype("int32"),
        "Date_hour": idx.hour.to_numpy().astype("int32"),
        "Date_minute": np.zeros(n, dtype="int32"),
    }


def _solar_zenith(idx: pd.DatetimeIndex, lat: float, lon: float, tz_h: float) -> np.ndarray:
    """简易太阳天顶角（度）。NOAA 算法的精简版本，足够 forcing 用。"""
    # 转 UTC
    n = len(idx)
    # day of year
    doy = idx.dayofyear.to_numpy()
    hr = idx.hour.to_numpy() + idx.minute.to_numpy() / 60.0
    # 太阳赤纬
    gamma = 2 * np.pi / 365 * (doy - 1 + (hr - 12) / 24)
    decl = (0.006918
            - 0.399912 * np.cos(gamma)
            + 0.070257 * np.sin(gamma)
            - 0.006758 * np.cos(2 * gamma)
            + 0.000907 * np.sin(2 * gamma)
            - 0.002697 * np.cos(3 * gamma)
            + 0.00148 * np.sin(3 * gamma))
    # equation of time (min)
    eqt = 229.18 * (0.000075
                    + 0.001868 * np.cos(gamma)
                    - 0.032077 * np.sin(gamma)
                    - 0.014615 * np.cos(2 * gamma)
                    - 0.040849 * np.sin(2 * gamma))
    # 真太阳时（min）
    time_offset_min = eqt + 4 * lon - 60 * tz_h
    tst = hr * 60 + time_offset_min
    ha = (tst / 4.0 - 180.0)  # hour angle, degrees
    ha_rad = np.deg2rad(ha)
    lat_rad = np.deg2rad(lat)
    cos_zen = (np.sin(lat_rad) * np.sin(decl)
               + np.cos(lat_rad) * np.cos(decl) * np.cos(ha_rad))
    cos_zen = np.clip(cos_zen, -1.0, 1.0)
    zen_deg = np.rad2deg(np.arccos(cos_zen))
    return zen_deg
