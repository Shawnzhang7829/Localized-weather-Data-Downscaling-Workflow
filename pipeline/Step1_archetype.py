"""Step 1 — IDF schedule 提取 + subzone 主导 Archetype + AH 时序基础。

输出：
- outputs/schedules/<archetype>_building_occupancy_hourly.csv  (8760h fractional schedule)
- outputs/schedules/archetype_power_densities.csv              (人/设备/照明功率密度)
- outputs/dominant_archetype/<subzone>_breakdown.csv           (subzone 内 Archetype 占比)
- outputs/dominant_archetype/dominant_per_subzone.csv          (每 subzone 的主导 Archetype)
- outputs/ah_timeseries/<subzone>_AH_W_per_m2_floor.csv        (主导 Archetype 的 AH 时序，W/m² 楼面)
- outputs/figures/step1_*.png
"""

from __future__ import annotations

import re
from datetime import datetime, timedelta
from pathlib import Path
from typing import Dict, Optional, Tuple

import geopandas as gpd
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from eppy.modeleditor import IDF

from . import config as cfg

# ---------------------------------------------------------------------------
# IDF schedule 展开
# ---------------------------------------------------------------------------

DAY_NAMES = ["Sunday", "Monday", "Tuesday", "Wednesday", "Thursday", "Friday", "Saturday"]
# Python weekday(): Monday=0..Sunday=6  → 映射到 IDF 的 day index
PY_WEEKDAY_TO_IDF = {0: "Monday", 1: "Tuesday", 2: "Wednesday",
                     3: "Thursday", 4: "Friday", 5: "Saturday", 6: "Sunday"}


def _idf_loaded(idf_path: Path) -> IDF:
    if IDF.iddname is None:
        IDF.setiddname(cfg.EPPY_IDD)
    return IDF(str(idf_path))


def _parse_idf_time(s: str) -> int:
    """'24:00' / '07:30' → minutes since midnight."""
    h, m = s.strip().split(":")
    return int(h) * 60 + int(m)


def _day_schedule_to_24h(day_obj) -> np.ndarray:
    """把 Schedule:Day:Interval 展开成 24h 平均值数组（每小时一格）。

    Schedule:Day:Interval 的字段是 (Time_N, Value_Until_Time_N) 对，
    Time_N 形如 '07:30' 或 'Until: 07:30'。
    """
    fields = day_obj.fieldnames
    # 找所有 Time_N / Value_Until_Time_N 对
    time_fields = [f for f in fields if f.startswith("Time_")]
    minutes_values: list[Tuple[int, float]] = []
    for tf in time_fields:
        n = tf.split("_")[1]
        vf = f"Value_Until_Time_{n}"
        t_raw = getattr(day_obj, tf, "")
        v_raw = getattr(day_obj, vf, "")
        if t_raw == "" or v_raw == "":
            continue
        # 兼容 'Until: HH:MM' 或 'HH:MM'
        t_clean = re.sub(r"(?i)until:\s*", "", str(t_raw)).strip()
        try:
            minutes_values.append((_parse_idf_time(t_clean), float(v_raw)))
        except ValueError:
            continue

    if not minutes_values:
        return np.zeros(24)

    minutes_values.sort(key=lambda x: x[0])

    # 构建每分钟值，然后聚合到小时平均
    minute_arr = np.zeros(24 * 60)
    prev_end = 0
    for end_min, val in minutes_values:
        end_min = min(end_min, 24 * 60)
        if end_min <= prev_end:
            continue
        minute_arr[prev_end:end_min] = val
        prev_end = end_min
    if prev_end < 24 * 60:
        # 用最后一个值填到末尾
        minute_arr[prev_end:] = minutes_values[-1][1]

    hourly = minute_arr.reshape(24, 60).mean(axis=1)
    return hourly


def _week_schedule_to_day_map(week_obj) -> Dict[str, str]:
    """Schedule:Week:Daily → {day_type: day_schedule_name}。"""
    mapping = {}
    for f in week_obj.fieldnames:
        if f.endswith("ScheduleDay_Name"):
            day_type = f.replace("_ScheduleDay_Name", "").replace("_", " ").strip()
            v = getattr(week_obj, f)
            if v:
                mapping[day_type] = v
    return mapping


def expand_year_schedule_to_hourly(idf: IDF, schedule_name: str, year: int = cfg.DEFAULT_YEAR) -> np.ndarray:
    """把 Schedule:Year 展开成 8760h（闰年 8784）数组。

    流程：Schedule:Year → 多段 (Schedule:Week:Daily, start, end) →
    每段日期范围 × Schedule:Week:Daily → 每天的 Schedule:Day:Interval → 24h 值。
    """
    # 查找 Schedule:Year
    year_objs = [o for o in idf.idfobjects["Schedule:Year"] if o.Name == schedule_name]
    if not year_objs:
        # 退而求其次：Schedule:Compact / Schedule:Constant
        compact = [o for o in idf.idfobjects["Schedule:Compact"] if o.Name == schedule_name]
        if compact:
            return _expand_compact_schedule(compact[0], year)
        const = [o for o in idf.idfobjects.get("Schedule:Constant", []) if o.Name == schedule_name]
        if const:
            v = float(const[0].Hourly_Value or 0.0)
            n_hours = 8784 if _is_leap(year) else 8760
            return np.full(n_hours, v)
        raise KeyError(f"Schedule '{schedule_name}' 未在 Schedule:Year / Compact / Constant 中找到")

    yr_obj = year_objs[0]

    n_hours = 8784 if _is_leap(year) else 8760
    hourly = np.zeros(n_hours)

    # Schedule:Year 字段：ScheduleWeek_Name_N, Start_Month_N, Start_Day_N, End_Month_N, End_Day_N
    # 注意 Eppy 的字段名是 ScheduleWeek_Name_N（无中间下划线），不是 Schedule_Week_Name_N
    fields = yr_obj.fieldnames
    n_periods = sum(1 for f in fields if f.startswith("ScheduleWeek_Name_"))

    for i in range(1, n_periods + 1):
        wk_name = getattr(yr_obj, f"ScheduleWeek_Name_{i}", "")
        sm = getattr(yr_obj, f"Start_Month_{i}", None)
        sd = getattr(yr_obj, f"Start_Day_{i}", None)
        em = getattr(yr_obj, f"End_Month_{i}", None)
        ed = getattr(yr_obj, f"End_Day_{i}", None)
        if not wk_name or sm is None:
            continue
        start = datetime(year, int(sm), int(sd))
        end = datetime(year, int(em), int(ed))

        week_objs = [o for o in idf.idfobjects["Schedule:Week:Daily"] if o.Name == wk_name]
        if not week_objs:
            continue
        day_map = _week_schedule_to_day_map(week_objs[0])

        cur = start
        while cur <= end:
            day_sched_name = _select_day_schedule(day_map, cur)
            if day_sched_name is None:
                cur += timedelta(days=1)
                continue
            day_objs = [o for o in idf.idfobjects["Schedule:Day:Interval"] if o.Name == day_sched_name]
            if not day_objs:
                cur += timedelta(days=1)
                continue
            day_vals = _day_schedule_to_24h(day_objs[0])
            doy = (cur - datetime(year, 1, 1)).days
            hourly[doy * 24:(doy + 1) * 24] = day_vals
            cur += timedelta(days=1)

    return hourly


def _select_day_schedule(day_map: Dict[str, str], date: datetime) -> Optional[str]:
    """按日期挑出对应 day schedule。

    优先级：AllDays > Weekdays/Weekends/Saturday/Sunday > 具体星期 > Holiday/SummerDesignDay 等。
    """
    weekday = date.weekday()  # 0=Mon..6=Sun
    is_weekend = weekday >= 5
    sg_day = PY_WEEKDAY_TO_IDF[weekday]

    # AllDays/AllOtherDays 优先
    for key in ["AllDays", "All Days", "Alldays"]:
        if key in day_map:
            return day_map[key]

    # 具体匹配
    if is_weekend:
        for key in ["Weekends", "WeekEnds", "Weekend"]:
            if key in day_map:
                return day_map[key]
    else:
        for key in ["Weekdays", "WeekDays", "Weekday"]:
            if key in day_map:
                return day_map[key]

    if sg_day in day_map:
        return day_map[sg_day]

    # AllOtherDays 兜底
    for key in ["AllOtherDays", "All Other Days"]:
        if key in day_map:
            return day_map[key]

    # 兜底：任意一个
    return next(iter(day_map.values())) if day_map else None


def _expand_compact_schedule(obj, year: int) -> np.ndarray:
    """简易 Schedule:Compact 展开（仅支持 Through:/For:/Until: 的常见结构）。"""
    n_hours = 8784 if _is_leap(year) else 8760
    hourly = np.zeros(n_hours)
    # 遍历所有 Field_N，解析 Through / For / Until 段
    fields = sorted([f for f in obj.fieldnames if f.startswith("Field_")],
                    key=lambda s: int(s.split("_")[1]))
    raw = [str(getattr(obj, f, "") or "").strip() for f in fields]
    raw = [r for r in raw if r]

    current_through_end = datetime(year, 12, 31)
    current_through_start = datetime(year, 1, 1)
    day_filter = None  # tuple of weekday-types
    day_vals: list[Tuple[int, float]] = []

    def flush_to_period():
        if not day_vals:
            return
        # 把 day_vals 展成 24h
        minute_arr = np.zeros(24 * 60)
        prev_end = 0
        for end_min, val in day_vals:
            end_min = min(end_min, 24 * 60)
            minute_arr[prev_end:end_min] = val
            prev_end = end_min
        if prev_end < 24 * 60:
            minute_arr[prev_end:] = day_vals[-1][1]
        d24 = minute_arr.reshape(24, 60).mean(axis=1)

        cur = current_through_start
        while cur <= current_through_end:
            if _day_matches(cur, day_filter):
                doy = (cur - datetime(year, 1, 1)).days
                hourly[doy * 24:(doy + 1) * 24] = d24
            cur += timedelta(days=1)

    for tok in raw:
        low = tok.lower()
        if low.startswith("through"):
            flush_to_period()
            day_vals = []
            # Through: <date>
            datestr = tok.split(":", 1)[1].strip()
            current_through_start = current_through_end + timedelta(days=1) \
                if current_through_end < datetime(year, 12, 31) else datetime(year, 1, 1)
            current_through_end = _parse_compact_date(datestr, year)
        elif low.startswith("for"):
            flush_to_period()
            day_vals = []
            day_filter = tuple(p.strip() for p in tok.split(":", 1)[1].split())
        elif low.startswith("until"):
            timestr = tok.split(":", 1)[1].strip()
            # 形如 'Until: 07:00' 也可能后跟值在下一字段
            try:
                day_vals.append((_parse_idf_time(timestr), float("nan")))
            except ValueError:
                pass
        else:
            # 数值，跟在 Until: 后
            try:
                v = float(tok)
                if day_vals and np.isnan(day_vals[-1][1]):
                    t, _ = day_vals[-1]
                    day_vals[-1] = (t, v)
            except ValueError:
                pass

    flush_to_period()
    return hourly


def _parse_compact_date(s: str, year: int) -> datetime:
    s = s.strip()
    # 形如 '12/31' / '31 Dec' / 'Dec 31'
    parts = re.split(r"[\s/\-]+", s)
    months = {m.lower(): i + 1 for i, m in enumerate(
        ["Jan", "Feb", "Mar", "Apr", "May", "Jun", "Jul", "Aug", "Sep", "Oct", "Nov", "Dec"])}
    try:
        a, b = parts[0], parts[1]
        if a.isdigit() and b.isdigit():
            return datetime(year, int(a), int(b))
        if a.lower() in months:
            return datetime(year, months[a.lower()], int(b))
        if b.lower() in months:
            return datetime(year, months[b.lower()], int(a))
    except (ValueError, IndexError):
        pass
    return datetime(year, 12, 31)


def _day_matches(date: datetime, day_filter) -> bool:
    if day_filter is None:
        return True
    weekday = date.weekday()
    is_weekend = weekday >= 5
    sg_day = PY_WEEKDAY_TO_IDF[weekday]
    for f in day_filter:
        fl = f.lower()
        if fl in ("alldays", "allotherdays"):
            return True
        if fl in ("weekdays",) and not is_weekend:
            return True
        if fl in ("weekends",) and is_weekend:
            return True
        if fl == sg_day.lower():
            return True
    return False


def _is_leap(year: int) -> bool:
    return year % 4 == 0 and (year % 100 != 0 or year % 400 == 0)


# ---------------------------------------------------------------------------
# Archetype 信息提取
# ---------------------------------------------------------------------------

def extract_archetype_info(idf_path: Path, year: int = cfg.DEFAULT_YEAR) -> Dict:
    """从一个 Archetype IDF 提取关键 schedule 和功率密度。"""
    idf = _idf_loaded(idf_path)

    # 拿第一个 IdealLoads 的 cooling availability schedule 名字
    ideal_loads = idf.idfobjects.get("ZoneHVAC:IdealLoadsAirSystem", [])
    cool_avail_name = None
    for obj in ideal_loads:
        v = getattr(obj, "Cooling_Availability_Schedule_Name", None)
        if v:
            cool_avail_name = v
            break

    # 人员密度 + Activity Level（W/person）
    people_objs = idf.idfobjects.get("People", [])
    people_density = None
    people_schedule_name = None
    activity_schedule_name = None
    if people_objs:
        po = people_objs[0]
        # People/Area 或 People（绝对数）/Floor Area
        method = (getattr(po, "Number_of_People_Calculation_Method", "") or "").lower()
        if method == "people/area" and getattr(po, "People_per_Floor_Area", None):
            people_density = float(po.People_per_Floor_Area)
        elif method == "people":
            # 没有面积无法直接转，标记为 None
            people_density = None
        people_schedule_name = getattr(po, "Number_of_People_Schedule_Name", None) or None
        activity_schedule_name = getattr(po, "Activity_Level_Schedule_Name", None) or None

    # 设备功率密度（取首个 ElectricEquipment 的 Watts/Area）
    equip_objs = idf.idfobjects.get("ElectricEquipment", [])
    equip_w_per_m2 = None
    if equip_objs:
        eo = equip_objs[0]
        method = (getattr(eo, "Design_Level_Calculation_Method", "") or "").lower()
        if method == "watts/area" and getattr(eo, "Watts_per_Zone_Floor_Area", None):
            equip_w_per_m2 = float(eo.Watts_per_Zone_Floor_Area)
        elif getattr(eo, "Watts_per_Floor_Area", None):  # 兼容别名
            equip_w_per_m2 = float(eo.Watts_per_Floor_Area)

    # 照明功率密度
    light_objs = idf.idfobjects.get("Lights", [])
    light_w_per_m2 = None
    if light_objs:
        lo = light_objs[0]
        method = (getattr(lo, "Design_Level_Calculation_Method", "") or "").lower()
        if "watts/area" in method and getattr(lo, "Watts_per_Zone_Floor_Area", None):
            light_w_per_m2 = float(lo.Watts_per_Zone_Floor_Area)
        elif getattr(lo, "Watts_per_Floor_Area", None):
            light_w_per_m2 = float(lo.Watts_per_Floor_Area)

    # 展开 cooling availability / occupancy / activity 三个 schedule
    cool_avail_8760 = expand_year_schedule_to_hourly(idf, cool_avail_name, year) if cool_avail_name else None
    occupancy_8760 = expand_year_schedule_to_hourly(idf, people_schedule_name, year) if people_schedule_name else None
    activity_8760 = expand_year_schedule_to_hourly(idf, activity_schedule_name, year) if activity_schedule_name else None

    activity_mean = float(np.nanmean(activity_8760)) if activity_8760 is not None else 120.0  # 默认 120 W/person

    return {
        "idf_name": idf_path.stem,
        "cooling_availability_schedule_name": cool_avail_name,
        "people_schedule_name": people_schedule_name,
        "activity_schedule_name": activity_schedule_name,
        "people_density_per_m2": people_density,
        "equipment_w_per_m2": equip_w_per_m2,
        "lighting_w_per_m2": light_w_per_m2,
        "activity_w_per_person_mean": activity_mean,
        "cooling_availability_8760": cool_avail_8760,
        "occupancy_8760": occupancy_8760,
        "activity_8760": activity_8760,
    }


def compute_ah_timeseries(info: Dict,
                          cop: Optional[float] = None,
                          ac_usage: Optional[float] = None,
                          eplus_cooling_W_per_m2: Optional[np.ndarray] = None) -> np.ndarray:
    """根据 Archetype info 计算 8760h AH 时序（W/m² 楼面面积，不含 baseline）。

    两种模式：

    (1) Internal-only mode (eplus_cooling_W_per_m2 is None)：
        AH = people_sensible + equipment + lighting
            - 仅考虑内部产热，缺太阳得热 + 围护结构传导
            - cop / ac_usage 给则乘 (1 + AC_on/COP) factor

    (2) **E+ cooling-load mode** (eplus_cooling_W_per_m2 提供，推荐)：
        AH = Q_cooling_load(t) × ac_usage × (1 + 1/COP)
            - Q_cooling_load 来自 EnergyPlus 完整模拟
            - 含：内部产热 + 太阳得热 + 围护结构传导 + 新风 + 蓄热
            - ac_usage 反映"AC 可开时实际开比例"（HDB 0.4, Office 1.0 等）
            - (1+1/COP) 是 AC 把冷负荷搬出+压缩机做功的总排热因子

    baseline 不在这里加（留给 caller，方便切换 5W/0W）。
    """
    # ===== Mode (2): E+ cooling-load mode (preferred) =====
    if eplus_cooling_W_per_m2 is not None:
        Q_cool = np.asarray(eplus_cooling_W_per_m2, dtype=float)
        # ac_usage scales E+ load (HDB 0.4: only 40% of occupants actually run AC)
        u = float(ac_usage) if ac_usage is not None else 1.0
        cop_v = float(cop) if (cop is not None and cop > 0) else None
        if cop_v is None:
            return Q_cool * u   # no COP penalty if not given
        # AC heat rejection at condenser = cool_load × (1 + 1/COP)
        return Q_cool * u * (1.0 + 1.0 / cop_v)

    # ===== Mode (1): legacy internal-only (fallback) =====
    schedule = info["occupancy_8760"]
    if schedule is None:
        schedule = info["cooling_availability_8760"]
    if schedule is None:
        raise ValueError(f"{info['idf_name']} 无可用 schedule")

    ah = np.zeros_like(schedule)
    pd_val = info["people_density_per_m2"] or 0.0
    act = info["activity_w_per_person_mean"] or 120.0
    eq = info["equipment_w_per_m2"] or 0.0
    li = info["lighting_w_per_m2"] or 0.0
    sensible_frac = 0.7

    if info["activity_8760"] is not None and pd_val > 0:
        ah += pd_val * info["activity_8760"] * schedule * sensible_frac
    else:
        ah += pd_val * act * schedule * sensible_frac
    ah += eq * schedule
    ah += li * schedule

    # AC COP correction (legacy formula on internal heat only)
    if cop is not None and ac_usage is not None and cop > 0:
        cool_avail = info.get("cooling_availability_8760")
        if cool_avail is None:
            cool_avail = (schedule > 0).astype(float)
        ac_on = cool_avail * float(ac_usage)
        ah = ah * (1.0 + ac_on / float(cop))
    return ah


def _load_eplus_cooling_load(idf_stem: str,
                              n_hours: int = 8760,
                              scenario: Optional[str] = None) -> Optional[np.ndarray]:
    """读 E+ 算出来的冷负荷 (W/m² floor)；缺则返回 None。

    scenario:
        None → fall back to top-level <archetype>_cooling_W_per_m2.csv (hist legacy)
        "hist_1995_2014" / "mid_..." / "end_..." → look in subfolder
        Per-scenario subfolder takes precedence; fall back to top-level if missing.

    E+ outputs are always 8760h (non-leap). Pad to `n_hours` for leap years
    (8784) by inserting a synthetic Feb-29 day = average of Feb-28 and Mar-1.
    """
    base = cfg.BASE / "outputs" / "eplus_cooling_loads"
    p = None
    if scenario:
        cand = base / scenario / f"{idf_stem}_cooling_W_per_m2.csv"
        if cand.exists():
            p = cand
    if p is None:
        cand = base / f"{idf_stem}_cooling_W_per_m2.csv"
        if cand.exists():
            p = cand
    if p is None:
        return None
    df = pd.read_csv(p)
    arr = df["cooling_W_per_m2"].to_numpy(dtype=float)
    if n_hours == len(arr):
        return arr
    if n_hours == len(arr) + 24:    # leap year padding
        # Feb 28 = day 59 (1-based 59 = Feb 28 of non-leap)
        # In 0-indexed hours: Feb 28 is hours 1392-1416; Mar 1 starts at 1416
        feb28_start = (31 + 28 - 1) * 24    # hour 1392
        feb28 = arr[feb28_start : feb28_start + 24]
        mar1  = arr[feb28_start + 24 : feb28_start + 48]
        feb29 = 0.5 * (feb28 + mar1)
        out = np.concatenate([
            arr[:feb28_start + 24],   # Jan 1 → Feb 28 inclusive
            feb29,                     # synthetic Feb 29
            arr[feb28_start + 24:],    # Mar 1 → Dec 31
        ])
        assert len(out) == n_hours
        return out
    # Fallback: pad / truncate with zeros
    out = np.zeros(n_hours)
    out[:min(len(arr), n_hours)] = arr[:n_hours]
    return out


def compute_weighted_ah_timeseries(breakdown: pd.DataFrame,
                                   archetype_infos: Dict[str, Dict],
                                   cooling_params: Optional[pd.DataFrame] = None,
                                   scenario: Optional[str] = None,
                                   use_eplus: bool = False
                                   ) -> Tuple[np.ndarray, np.ndarray, np.ndarray, pd.DataFrame]:
    """按 GFA 加权计算 subzone 的 AH 时序（含 canyon / roof 分项）。

    AH_total(t)  = Σ_a [ w_a^GFA × Q_internal_with_COP(a, t) ]
    AH_canyon(t) = Σ_a [ w_a^GFA × Q_internal_with_COP(a, t) × f_canyon,a ]
    AH_roof(t)   = Σ_a [ w_a^GFA × Q_internal_with_COP(a, t) × f_roof,a ]
    AH_canyon + AH_roof = AH_total (since f_canyon + f_roof = 1)

    Q_internal_with_COP(a, t) 包含 COP correction（若 cooling_params 提供）。
    baseline 不在这里加 — 由 caller 调度（仅 canyon 端加 baseline 等策略）。

    cooling_params: 含 archetype_idf / COP / AC_usage_fraction / f_canyon / f_roof
        若不提供 cooling_params 或 archetype 不在表里 → 沿用历史行为：
        无 COP correction，f_canyon=1.0（全部进 canyon），f_roof=0.0。

    返回 (ah_total_8760, ah_canyon_8760, ah_roof_8760, contributions_df)。
    """
    if breakdown.empty:
        return np.zeros(8760), np.zeros(8760), np.zeros(8760), pd.DataFrame()

    # cooling_params lookup
    cp_lookup: Dict[str, Tuple[float, float, float, float]] = {}
    if cooling_params is not None:
        for _, cp in cooling_params.iterrows():
            cp_lookup[str(cp["archetype_idf"])] = (
                float(cp["COP"]), float(cp["AC_usage_fraction"]),
                float(cp.get("f_canyon", 1.0)), float(cp.get("f_roof", 0.0)))

    rows = []
    total = canyon = roof = None
    for _, r in breakdown.iterrows():
        arche = r["building_archetype"]
        gfa_share = float(r["gfa_share"])
        if gfa_share <= 0:
            continue
        idf_stem = cfg.ARCHETYPE_TO_IDF.get(arche)
        if idf_stem is None or idf_stem not in archetype_infos:
            rows.append({"archetype": arche, "gfa_share": gfa_share,
                         "ah_mean_per_m2_floor": np.nan,
                         "contribution_W_per_m2_floor": np.nan,
                         "note": "no IDF mapping" if idf_stem is None
                                 else f"IDF {idf_stem} not parsed"})
            continue
        info = archetype_infos[idf_stem]
        cop_val, ac_usage, f_can, f_rf = cp_lookup.get(
            idf_stem, (None, None, 1.0, 0.0))
        # V1-default mode (internal heat + COP); E+ mode opt-in via use_eplus=True
        eplus_q_cool = None
        if use_eplus:
            target_n = len(info.get("occupancy_8760") if info.get("occupancy_8760") is not None
                            else info.get("cooling_availability_8760", np.zeros(8760)))
            if target_n not in (8760, 8784):
                target_n = 8760
            eplus_q_cool = _load_eplus_cooling_load(idf_stem, n_hours=target_n,
                                                      scenario=scenario)
        ah_a = compute_ah_timeseries(
            info, cop=cop_val, ac_usage=ac_usage,
            eplus_cooling_W_per_m2=eplus_q_cool)
        contrib = gfa_share * ah_a
        if total is None:
            total = np.zeros_like(ah_a)
            canyon = np.zeros_like(ah_a)
            roof = np.zeros_like(ah_a)
        total  += contrib
        canyon += contrib * f_can
        roof   += contrib * f_rf
        rows.append({
            "archetype": arche,
            "idf_stem": idf_stem,
            "gfa_share": gfa_share,
            "COP": cop_val,
            "AC_usage": ac_usage,
            "f_canyon": f_can,
            "f_roof":   f_rf,
            "ah_mean_per_m2_floor": float(ah_a.mean()),
            "contribution_W_per_m2_floor": float(contrib.mean()),
        })
    if total is None:
        total = np.zeros(8760)
        canyon = np.zeros(8760)
        roof = np.zeros(8760)
    contributions = pd.DataFrame(rows).sort_values("gfa_share", ascending=False)
    return total, canyon, roof, contributions


# ---------------------------------------------------------------------------
# Subzone 主导 Archetype
# ---------------------------------------------------------------------------

def find_dominant_archetype_per_subzone(
    buildings_gdf: gpd.GeoDataFrame,
    subzone_gdf: gpd.GeoDataFrame,
    target_subzones: Optional[list[str]] = None,
) -> Tuple[pd.DataFrame, Dict[str, pd.DataFrame]]:
    """对每个 subzone 找出主导 building_archetype。

    权重 = 各 archetype 在 subzone 内的总 building_footprint。
    可选地也输出 GFA 加权版本。

    返回：
    - dominant_df：每行一个 subzone，列含 subzone_name、dominant、share
    - breakdown_per_subzone：dict[subzone_name] = 完整 archetype × footprint 分布表
    """
    # 统一 CRS
    if buildings_gdf.crs is None:
        buildings_gdf = buildings_gdf.set_crs(cfg.CRS_WGS84)
    if buildings_gdf.crs.to_string() != cfg.CRS_SVY21:
        buildings_gdf = buildings_gdf.to_crs(cfg.CRS_SVY21)
    if subzone_gdf.crs.to_string() != cfg.CRS_SVY21:
        subzone_gdf = subzone_gdf.to_crs(cfg.CRS_SVY21)

    # 筛选目标 subzones
    sub = subzone_gdf.copy()
    if target_subzones:
        sub = sub[sub["SUBZONE_N"].isin(target_subzones)].copy()
    if sub.empty:
        raise ValueError("没有匹配到目标 subzone")

    rows = []
    breakdowns: Dict[str, pd.DataFrame] = {}

    # 必要列存在性检查
    needed = {"building_archetype", "building_footprint", "gross_floor_area"}
    missing = needed - set(buildings_gdf.columns)
    if missing:
        raise KeyError(f"buildings_gdf 缺少列: {missing}")

    # 用 within（建筑质心是否在 subzone 内）以避免重复计数
    buildings_gdf = buildings_gdf.copy()
    buildings_gdf["_centroid"] = buildings_gdf.geometry.centroid

    for _, srow in sub.iterrows():
        name = srow["SUBZONE_N"]
        zone_geom = srow.geometry
        mask = buildings_gdf["_centroid"].within(zone_geom)
        inside = buildings_gdf[mask]
        if inside.empty:
            rows.append({"subzone_name": name, "n_buildings": 0,
                         "dominant_archetype": None, "share_by_footprint": np.nan})
            breakdowns[name] = pd.DataFrame()
            continue

        grp = inside.groupby("building_archetype").agg(
            n_buildings=("building_archetype", "count"),
            footprint_m2=("building_footprint", "sum"),
            gfa_m2=("gross_floor_area", "sum"),
        ).reset_index()
        grp["footprint_share"] = grp["footprint_m2"] / grp["footprint_m2"].sum()
        grp["gfa_share"] = grp["gfa_m2"] / grp["gfa_m2"].sum() if grp["gfa_m2"].sum() > 0 else 0
        # 主导判据：GFA（楼面面积加权，更能代表 AH 总热释放体量）
        grp = grp.sort_values("gfa_m2", ascending=False).reset_index(drop=True)

        breakdowns[name] = grp
        dom = grp.iloc[0]
        rows.append({
            "subzone_name": name,
            "n_buildings": int(inside.shape[0]),
            "dominant_archetype": dom["building_archetype"],
            "dominant_metric": "gfa",
            "share_by_gfa": float(dom["gfa_share"]),
            "share_by_footprint": float(dom["footprint_share"]),
        })

    return pd.DataFrame(rows), breakdowns


# ---------------------------------------------------------------------------
# 主流程
# ---------------------------------------------------------------------------

def hourly_index(year: int = cfg.DEFAULT_YEAR) -> pd.DatetimeIndex:
    n = 8784 if _is_leap(year) else 8760
    return pd.date_range(start=f"{year}-01-01 00:00", periods=n, freq="h", tz=cfg.TIMEZONE)


def run(target_subzones: Optional[list[str]] = None, year: int = cfg.DEFAULT_YEAR,
        skip_plots: bool = False,
        scenario: Optional[str] = None,
        use_eplus: bool = False,
        cop_correction: bool = False) -> None:
    """端到端跑 Step 1。

    默认配置（cop_correction=False, use_eplus=False）= 已发布降尺度 EPW 所用的人为热:
        AH(t) = Σ_a w_a^GFA · Q_int,a(t) + Q_base
        Q_int,a = 人员显热 + 设备 + 照明（各乘 archetype schedule）
        Q_base  = 5 W/m² 楼面（24/7 基线）
        全部计入 canyon；与气候情景无关，7 个情景共用同一条时序。

    可选扩展（未用于已发布文件）:
      cop_correction=True：读 outputs/schedules/archetype_cooling_params.csv，
        AH_canyon/roof(t) = Σ_a w_a^GFA · {[Q_int,a(t)·(1+C(t)·u_a/COP_a)
                                            + Q_base] · f_c/r,a}
      use_eplus=True：用 E+ 算出的完整冷负荷代替 Q_int,a，
        AH = Q_cooling_load(E+) × u_a × (1+1/COP) + Q_base

    scenario:
        None → write to <tag>_AH_W_per_m2_floor.csv (legacy / hist default)
        Else → write to <tag>_<scenario>_AH_W_per_m2_floor.csv (per-scenario)

    skip_plots=True 时跳过 _plot_subzone_step1（跑全 332 subzone 时强烈建议开启，
    否则每 subzone 一张 matplotlib figure 会拖慢整个流程数十倍）。
    """
    cfg.ensure_output_dirs()
    target_subzones = target_subzones or cfg.TARGET_SUBZONES

    # 1) 提取所有 Archetype 的 schedule + 功率密度
    print("[step1] 提取 20 个 Archetype IDF 的 schedule …")
    archetype_infos: Dict[str, Dict] = {}
    power_rows = []
    idx = hourly_index(year)

    for arche_key, idf_stem in cfg.ARCHETYPE_TO_IDF.items():
        # 避免 fallback 映射重复处理同一 IDF
        if idf_stem in {info["idf_name"] for info in archetype_infos.values()}:
            continue
        idf_path = cfg.IDF_DIR / f"{idf_stem}.idf"
        if not idf_path.exists():
            print(f"  跳过 {idf_stem}（文件不存在）")
            continue
        try:
            info = extract_archetype_info(idf_path, year)
        except Exception as e:
            print(f"  ✗ {idf_stem}: {e}")
            continue
        archetype_infos[idf_stem] = info

        # 保存 cooling availability + occupancy schedule
        ca = info["cooling_availability_8760"]
        oc = info["occupancy_8760"]
        df = pd.DataFrame(index=idx)
        if ca is not None:
            df["cooling_availability"] = ca
        if oc is not None:
            df["occupancy"] = oc
        df.to_csv(cfg.SCHEDULES_DIR / f"{idf_stem}_schedules_hourly.csv")

        power_rows.append({
            "archetype_idf": idf_stem,
            "people_density_per_m2": info["people_density_per_m2"],
            "equipment_w_per_m2": info["equipment_w_per_m2"],
            "lighting_w_per_m2": info["lighting_w_per_m2"],
            "activity_w_per_person_mean": info["activity_w_per_person_mean"],
            "cooling_availability_schedule": info["cooling_availability_schedule_name"],
        })
        print(f"  ✓ {idf_stem}: people={info['people_density_per_m2']}, "
              f"equip={info['equipment_w_per_m2']}, light={info['lighting_w_per_m2']}")

    pd.DataFrame(power_rows).to_csv(cfg.SCHEDULES_DIR / "archetype_power_densities.csv", index=False)

    # 1b) 加载 cooling params (COP + AC_usage + canyon/roof split per archetype)
    #     只在显式要求时启用；默认不读，保证默认输出 = 已发布 EPW 所用的人为热
    cooling_csv = cfg.SCHEDULES_DIR / "archetype_cooling_params.csv"
    if (cop_correction or use_eplus) and cooling_csv.exists():
        cooling_params = pd.read_csv(cooling_csv)
        print(f"\n[step1] loaded cooling_params.csv  "
              f"({len(cooling_params)} archetypes, COP correction ENABLED)")
    elif cop_correction:
        raise FileNotFoundError(
            f"cop_correction=True requires {cooling_csv}")
    else:
        cooling_params = None
        print(f"\n[step1] COP correction DISABLED (published configuration)")

    # 2) 加载建筑 geojson + subzone shp
    print(f"\n[step1] 读取 buildings geojson（{cfg.BUILDINGS_GEOJSON.stat().st_size / 1024 / 1024:.0f} MB）…")
    buildings = gpd.read_file(cfg.BUILDINGS_GEOJSON)
    print(f"  {len(buildings)} 栋建筑；archetype 唯一值: "
          f"{sorted(buildings['building_archetype'].dropna().unique().tolist())}")

    subzones = gpd.read_file(cfg.SUBZONE_SHP)

    # 3) 计算每 subzone 主导 archetype
    print(f"\n[step1] 计算 {target_subzones} 主导 Archetype …")
    dominant_df, breakdowns = find_dominant_archetype_per_subzone(
        buildings, subzones, target_subzones=target_subzones)
    dominant_df.to_csv(cfg.DOMINANT_ARCHETYPE_DIR / "dominant_per_subzone.csv", index=False)
    print(dominant_df.to_string(index=False))

    for name, bd in breakdowns.items():
        tag = cfg.subzone_tag(name)
        bd.to_csv(cfg.DOMINANT_ARCHETYPE_DIR / f"{tag}_breakdown.csv", index=False)

    # 4) 计算每 subzone 的 AH 时序（GFA 加权 + 单 dominant 对照）
    print("\n[step1] 计算每 subzone 的 AH 时序（GFA 加权）…")
    plot_payload = []   # 收集所有 subzone 数据，统一 y 轴后一起出图
    for _, row in dominant_df.iterrows():
        zone_name = row["subzone_name"]
        dom = row["dominant_archetype"]
        if dom is None or pd.isna(dom):
            print(f"  {zone_name}: 无建筑，跳过")
            continue

        # GFA-加权 AH（所有 archetype 的混合）
        # 含 COP correction (若 cooling_params 提供) + canyon/roof 分项
        # use_eplus=True 时用 E+ cooling load 替代 Q_internal
        ah_total, ah_canyon, ah_roof, contributions = compute_weighted_ah_timeseries(
            breakdowns[zone_name], archetype_infos,
            cooling_params=cooling_params, scenario=scenario,
            use_eplus=use_eplus)

        # 单 dominant AH（保留作对照，使用同样的 COP correction）
        idf_stem_dom = cfg.ARCHETYPE_TO_IDF.get(dom)
        info_dom = archetype_infos.get(idf_stem_dom) if idf_stem_dom else None
        if info_dom is not None and cooling_params is not None:
            cp_dom = cooling_params[cooling_params["archetype_idf"] == idf_stem_dom]
            if not cp_dom.empty:
                ah_dominant = compute_ah_timeseries(
                    info_dom,
                    cop=float(cp_dom["COP"].iloc[0]),
                    ac_usage=float(cp_dom["AC_usage_fraction"].iloc[0]))
            else:
                ah_dominant = compute_ah_timeseries(info_dom)
        elif info_dom is not None:
            ah_dominant = compute_ah_timeseries(info_dom)
        else:
            ah_dominant = np.zeros_like(ah_total)

        # 24/7 baseline AH (策略 A: baseline 不乘 COP，直接加在总量上)
        # 物理含义：街灯、应急照明、数据中心 idle 等 bypass AC 的 24/7 排热,
        # 补偿 E+ archetype schedule 未涵盖的 24/7 常在线负荷
        # (数据中心走廊照明、应急 lighting、街灯渗入、安保设备等)。
        # 量级参考：
        #   - Quah & Roth (2012) Atm Env 46:92-103 在 Singapore (Telok Blangah)
        #     测得夜间 AH 约 5-9 W/m²；
        #   - Sailor (2011) Int. J. Climatol. 综述指出热带城市夜间 AH
        #     典型范围 5-10 W/m²。
        # E+ archetype schedule 跑出的夜间 AH 约 3 W/m²，差值 ~5 W/m²
        # 作为 24/7 baseline 经验补偿（非直接实测）。
        BASELINE_AH_W_per_m2_floor = 5.0
        ah_total   = ah_total + BASELINE_AH_W_per_m2_floor
        ah_canyon  = ah_canyon + BASELINE_AH_W_per_m2_floor   # baseline 全部进 canyon
        # ah_roof  不加 baseline (策略 A: baseline 是 street-level stuff)
        ah_dominant = ah_dominant + BASELINE_AH_W_per_m2_floor

        # 兼容历史 step3：保留 AH_W_per_m2_floor 列 (=ah_total，含 baseline)
        # 新增 AH_canyon / AH_roof 列供未来 UT&C Qf_roof fix 后使用
        ah_df = pd.DataFrame({
            "AH_W_per_m2_floor":         ah_total,    # 总量 (=canyon+roof)，step3 用这一列
            "AH_canyon_W_per_m2_floor":  ah_canyon,   # 含 baseline + f_canyon 加权
            "AH_roof_W_per_m2_floor":    ah_roof,     # 不含 baseline + f_roof 加权
            "AH_dominant_only_W_per_m2_floor": ah_dominant,
        }, index=idx)
        # 后向兼容: 旧代码可能引用 ah_weighted
        ah_weighted = ah_total
        tag = cfg.subzone_tag(zone_name)
        scen_suffix = f"_{scenario}" if scenario else ""
        ah_df.to_csv(cfg.AH_TIMESERIES_DIR /
                     f"{tag}{scen_suffix}_AH_W_per_m2_floor.csv")

        # 写每 archetype 贡献明细
        if not contributions.empty:
            contributions.to_csv(
                cfg.AH_TIMESERIES_DIR / f"{tag}_AH_per_archetype_contributions.csv",
                index=False)

        print(f"  ✓ {zone_name}: weighted AH mean={ah_weighted.mean():.2f}, "
              f"max={ah_weighted.max():.2f} W/m²  "
              f"(dominant-only mean={ah_dominant.mean():.2f}, "
              f"diff={ah_weighted.mean()-ah_dominant.mean():+.2f})")

        # Per-subzone building polygons (for the spatial archetype map)
        sub_sel = subzones[subzones["SUBZONE_N"] == zone_name]
        if not sub_sel.empty:
            # Align CRS (subzone shp may be EPSG:4326 / WGS84 vs buildings 3414)
            if buildings.crs is not None and sub_sel.crs is not None \
               and sub_sel.crs != buildings.crs:
                sub_sel = sub_sel.to_crs(buildings.crs)
            sub_union = sub_sel.geometry.unary_union
            # Use centroid-within so each building is counted in exactly one subzone
            centroids = buildings.geometry.centroid
            in_zone = centroids.within(sub_union)
            zone_buildings = buildings[in_zone].copy()
            print(f"  [step1-map] {zone_name}: {len(zone_buildings)} buildings in zone")
        else:
            sub_union = None
            zone_buildings = buildings.iloc[0:0].copy()

        plot_payload.append({
            "zone_name": zone_name,
            "ah_weighted": ah_weighted,
            "ah_dominant": ah_dominant,
            "contributions": contributions,
            "breakdown": breakdowns[zone_name],
            "buildings_in_zone": zone_buildings,
            "subzone_polygon":   sub_union,
        })

    # 5) 统一 y 轴后出图：所有 subzone 共享 AH ymax 和 contribution xmax
    if skip_plots:
        print(f"\n[step1] skip_plots=True — 跳过 {len(plot_payload)} 张 step1_<tag>.png")
        return
    if plot_payload:
        global_ah_max = max(
            max(p["ah_weighted"].max(), p["ah_dominant"].max())
            for p in plot_payload
        ) * 1.05
        global_contrib_max = max(
            (p["contributions"]["contribution_W_per_m2_floor"].max()
             if p["contributions"] is not None and not p["contributions"].empty else 0)
            for p in plot_payload
        ) * 1.05
        print(f"  [unified axes] AH ymax={global_ah_max:.2f}, "
              f"contribution xmax={global_contrib_max:.2f}")
        for p in plot_payload:
            _plot_subzone_step1(p["zone_name"], p["ah_weighted"], idx,
                                p["breakdown"],
                                ah_dominant=p["ah_dominant"],
                                contributions=p["contributions"],
                                ah_ymax=global_ah_max,
                                contrib_xmax=global_contrib_max,
                                zone_buildings=p["buildings_in_zone"],
                                zone_polygon=p["subzone_polygon"])


def _plot_subzone_step1(zone_name: str, ah: np.ndarray, idx: pd.DatetimeIndex,
                        breakdown: pd.DataFrame,
                        ah_dominant: Optional[np.ndarray] = None,
                        contributions: Optional[pd.DataFrame] = None,
                        ah_ymax: Optional[float] = None,
                        contrib_xmax: Optional[float] = None,
                        zone_buildings: Optional[gpd.GeoDataFrame] = None,
                        zone_polygon=None) -> None:
    tag = cfg.subzone_tag(zone_name)
    fig = plt.figure(figsize=(20, 9))
    gs = fig.add_gridspec(2, 3, width_ratios=[1.4, 1.0, 1.0],
                          hspace=0.32, wspace=0.20,
                          left=0.04, right=0.99, top=0.94, bottom=0.07)
    # Row 1: week-AH | function map | pie
    # Row 2: diurnal | per-archetype contribution (spans cols 1-2)
    axes = {
        "week":    fig.add_subplot(gs[0, 0]),
        "map":     fig.add_subplot(gs[0, 1]),
        "pie":     fig.add_subplot(gs[0, 2]),
        "diur":    fig.add_subplot(gs[1, 0]),
        "contrib": fig.add_subplot(gs[1, 1:]),  # span cols 1-2
    }

    week_start = pd.Timestamp(f"{idx[0].year}-01-08", tz=idx.tz)
    week_end = week_start + pd.Timedelta(days=7)
    mask = (idx >= week_start) & (idx < week_end)

    # 左上：典型周 AH 时序（weighted vs dominant）
    ax = axes["week"]
    if ah_dominant is not None:
        ax.plot(idx[mask], ah_dominant[mask], lw=1.0, ls="--", color="#7f8c8d",
                label=f"Dominant-only (mean {ah_dominant.mean():.2f} W/m²)")
    ax.plot(idx[mask], ah[mask], lw=1.4, color="#c0392b",
            label=f"GFA-weighted (mean {ah.mean():.2f} W/m²)")
    ax.set_title("AH typical week (Jan 8-14)")
    ax.set_ylabel("AH [W/m² floor]")
    ax.legend(fontsize=8)
    ax.grid(alpha=0.3)
    ax.tick_params(axis="x", rotation=30)
    if ah_ymax is not None:
        ax.set_ylim(0, ah_ymax)

    # ===== Row 1, middle: building function distribution map =====
    ax = axes["map"]
    if zone_buildings is not None and not zone_buildings.empty and not breakdown.empty:
        # Sort archetypes the SAME way as the pie chart (largest first), so
        # colours match between map and pie
        top = breakdown.head(8).copy()
        ordered_arch = top["building_archetype"].tolist()
        cmap = plt.get_cmap("Set3")
        color_map = {a: cmap(i % 12) for i, a in enumerate(ordered_arch)}
        other_color = (0.78, 0.78, 0.78, 1.0)  # grey for archetypes outside top-8

        # Light-grey backdrop = subzone polygon
        if zone_polygon is not None:
            try:
                gpd.GeoSeries([zone_polygon], crs=zone_buildings.crs).plot(
                    ax=ax, facecolor="#f0f0f0", edgecolor="black",
                    linewidth=1.0, alpha=0.5)
            except Exception:
                pass
        # Each building filled by archetype colour
        for arch, sub in zone_buildings.groupby("building_archetype"):
            col = color_map.get(arch, other_color)
            sub.plot(ax=ax, color=col, edgecolor="#555", linewidth=0.25, alpha=0.95)
        ax.set_aspect("equal")
        ax.set_xticks([]); ax.set_yticks([])
        ax.set_title(f"Building function distribution  (n={len(zone_buildings)})",
                     pad=6)
        # Legend BELOW the map (outside the axes) to avoid covering buildings
        from matplotlib.patches import Patch
        handles = [Patch(facecolor=color_map[a], edgecolor="#555", label=a)
                   for a in ordered_arch]
        if len(breakdown) > 8:
            handles.append(Patch(facecolor=other_color, edgecolor="#555", label="other"))
        n_items = len(handles)
        # 3 columns gives compact 3-row legend even for 9 archetype slots
        ax.legend(handles=handles,
                  loc="upper center", bbox_to_anchor=(0.5, -0.02),
                  fontsize=8, ncol=min(3, n_items),
                  frameon=True, framealpha=0.92,
                  borderaxespad=0.4, columnspacing=1.0)
    else:
        ax.text(0.5, 0.5, "no building data", ha="center", va="center",
                transform=ax.transAxes, fontsize=11, color="grey")
        ax.set_xticks([]); ax.set_yticks([])

    # 右上：archetype GFA 占比饼图 — pleasing palette + skip tiny-slice labels
    ax = axes["pie"]
    if not breakdown.empty:
        top = breakdown.head(8).copy()
        other = breakdown.iloc[8:]["gfa_m2"].sum() if len(breakdown) > 8 else 0
        labels_full = top["building_archetype"].tolist()
        sizes = top["gfa_m2"].tolist()
        if other > 0:
            labels_full.append("other"); sizes.append(other)
        total = float(sum(sizes))
        # Soft pastel palette (Set3) — pleasant and readable
        cmap = plt.get_cmap("Set3")
        colors = [cmap(i % 12) for i in range(len(sizes))]
        # Two thresholds for cleaner annotation:
        #   * pct (inside wedge):   shown when wedge ≥ 5%  (bold percentage)
        #   * name (outside wedge): shown when wedge ≥ 4%  (archetype label)
        # The side legend (right of pie) lists every archetype regardless of size.
        pct_threshold  = 0.05
        name_threshold = 0.04
        labels_disp = [
            lbl if (s / total) >= name_threshold else ""
            for lbl, s in zip(labels_full, sizes)
        ]
        def _pct_fn(p):
            return f"{p:.0f}%" if p >= pct_threshold * 100 else ""
        wedges, texts, autotexts = ax.pie(
            sizes, labels=labels_disp, autopct=_pct_fn, startangle=90,
            colors=colors, pctdistance=0.70, labeldistance=1.18,
            textprops={"fontsize": 9},
            wedgeprops={"edgecolor": "white", "linewidth": 1.4})
        # Bold the inner % numbers for readability
        for at in autotexts:
            at.set_fontweight("bold")
        ax.set_title("Archetype share (by GFA)", pad=8)

    # 左下：平均日变化对比
    ax = axes["diur"]
    df_d = pd.DataFrame({"weighted": ah, "dominant": ah_dominant
                          if ah_dominant is not None else ah}, index=idx)
    diurnal = df_d.groupby(idx.hour).mean()
    if ah_dominant is not None:
        ax.plot(diurnal.index, diurnal["dominant"], lw=1.0, ls="--", color="#7f8c8d",
                marker="o", markersize=4, label="Dominant-only")
    ax.plot(diurnal.index, diurnal["weighted"], lw=1.5, color="#c0392b",
            marker="s", markersize=4, label="GFA-weighted")
    ax.set_title("Annual-mean diurnal cycle")
    ax.set_xlabel("Hour of day"); ax.set_ylabel("AH [W/m² floor]")
    ax.set_xticks(range(0, 24, 3))
    ax.grid(alpha=0.3); ax.legend(fontsize=8)
    if ah_ymax is not None:
        ax.set_ylim(0, ah_ymax)

    # 右下：每 archetype 贡献条形图
    ax = axes["contrib"]
    if contributions is not None and not contributions.empty:
        c = contributions.dropna(subset=["contribution_W_per_m2_floor"]).copy()
        c = c.sort_values("contribution_W_per_m2_floor", ascending=True)
        y = np.arange(len(c))
        ax.barh(y, c["contribution_W_per_m2_floor"], color="#c0392b", alpha=0.7)
        ax.set_yticks(y)
        ax.set_yticklabels([f"{a} ({s*100:.1f}%)" for a, s in
                            zip(c["archetype"], c["gfa_share"])], fontsize=8)
        ax.set_xlabel("Mean contribution [W/m² floor]")
        ax.set_title("Per-archetype AH contribution (GFA-weighted)")
        ax.grid(axis="x", alpha=0.3)
        if contrib_xmax is not None:
            ax.set_xlim(0, contrib_xmax)

    fig.suptitle(f"{zone_name} — Anthropogenic Heat schedule (Step 1)", y=1.0)
    plt.tight_layout()
    fig.align_ylabels([axes["week"], axes["diur"]])
    fig.savefig(cfg.FIGURES_DIR / f"step1_{tag}.png", dpi=140, bbox_inches="tight")
    plt.close(fig)


if __name__ == "__main__":
    run()
