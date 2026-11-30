"""Step 3 — UT&C 降尺度。

Python 侧任务（不需要 MATLAB）：
1) 读 Forcing_epw 下的 epw → 转 UT&C MeteoDataRaw 字段
2) 读 Step 1 的 AH（W/m² 楼面）+ Step 2 的 site_params → 转换成 W/m² ground
3) 把 forcing 数据 + AH_canyon 向量写入 forcing_<subzone>_<scenario>.mat
4) 生成本地化 MATLAB 文件：
   - matlab_bridge/Data_UEHM_site_SG.m
   - matlab_bridge/UEHMForcingData_SG.m       (与 ZH 几乎一致，但 Qf_canyon 用 MeteoDataRaw.AH_canyon(itt) 注入)
   - matlab_bridge/Run_<subzone>_<scenario>.m  (类似 ComputationZurich.m 的入口驱动)

MATLAB 侧任务（需要 MATLAB 装好后）：
5) 在 MATLAB 里 cd 到 UTC_Model 目录，运行 Run_<subzone>_<scenario>
6) UT&C 输出 TempVec / Humidity 等 → 我们再用 utc_output_to_epw() 重新打包成 epw

AH 转换说明：
    AH(W/m² floor) × n_floors × footprint_share = AH(W/m² ground)
其中：
    n_floors ≈ mean_building_height_m / 3.0   (按 3m 层高估算)
    footprint_share = site_params['shares']['building']
得到的是"街道+建筑覆盖区"平均地表 AH 通量。
"""

from __future__ import annotations

import json
import os
import shutil
import tempfile
import time
from pathlib import Path
from typing import Dict, Optional

import numpy as np
import pandas as pd
import scipy.io as sio

from . import config as cfg
from .epw_io import read_epw, epw_to_utc_forcing

# ---------------------------------------------------------------------------
# AH 单位转换：W/m² floor → W/m² ground
# ---------------------------------------------------------------------------

def ah_floor_to_ground(ah_floor: np.ndarray, site_params: Dict,
                       floor_height_m: float = 3.0) -> np.ndarray:
    """把 W/m² 楼面的 AH 时序转成 W/m² 地表（subzone 平均）。"""
    mean_h = site_params["building_height"]["mean"]
    fp_share = site_params["shares"]["building"]
    n_floors = max(mean_h / floor_height_m, 1.0)
    return ah_floor * n_floors * fp_share


# ---------------------------------------------------------------------------
# Forcing .mat 写出
# ---------------------------------------------------------------------------

def build_forcing_dict(epw_path: Path, ah_csv_path: Optional[Path], site_params: Dict,
                       floor_height_m: float = 3.0) -> Dict[str, np.ndarray]:
    """读 EPW + AH csv → 完整 forcing dict（含 AH_canyon 向量）。

    ah_csv_path = None 时（synthetic_no_building zone），AH_canyon 全 0。
    """
    header, df = read_epw(epw_path)
    forcing = epw_to_utc_forcing(df, header)

    # ----- Sanity check: rain ingested must trace back to the source EPW -----
    # 2026-05 incident: a stale `precip_mode="sg_climatology"` default produced
    # ~2244 mm/yr (synthetic NEA climatology) instead of scenario-specific EPW
    # rain (2493-2955 mm/yr).  Catch any future regression early.
    epw_rain_yr = float(df["liquid_precip_mm"].to_numpy().sum())
    forc_rain_yr = float(forcing["rain"].sum())
    if epw_rain_yr > 100.0:   # EPW has real rain → forcing must match
        rel = abs(forc_rain_yr - epw_rain_yr) / max(epw_rain_yr, 1.0)
        if rel > 0.05:
            print(f"   ⚠ rain mismatch — EPW={epw_rain_yr:.0f} mm/yr, "
                  f"forcing={forc_rain_yr:.0f} mm/yr  (rel diff {rel*100:.1f}%) "
                  f"— check precip_mode in epw_to_utc_forcing")

    # AH（W/m² floor）→ W/m² ground；synthetic_no_building zone 时 AH = 0
    n_hours = len(forcing["T_atm"])
    if ah_csv_path is None:
        ah_floor = np.zeros(n_hours, dtype="float64")
        ah_ground = ah_floor.copy()
    else:
        ah_df = pd.read_csv(ah_csv_path, index_col=0)
        ah_floor = ah_df["AH_W_per_m2_floor"].to_numpy()
        if len(ah_floor) != n_hours:
            # 8760 vs 8784 闰年偏差处理：截断或循环
            if len(ah_floor) > n_hours:
                ah_floor = ah_floor[:n_hours]
            else:
                reps = int(np.ceil(n_hours / len(ah_floor)))
                ah_floor = np.tile(ah_floor, reps)[:n_hours]
        ah_ground = ah_floor_to_ground(ah_floor, site_params, floor_height_m)
    forcing["AH_canyon"] = ah_ground.astype("float64")
    forcing["AH_canyon_floor_basis"] = ah_floor.astype("float64")  # 留作备份
    forcing["__meta_location"] = {
        "latitude": header.latitude,
        "longitude": header.longitude,
        "timezone_h": header.timezone_h,
        "elevation_m": header.elevation_m,
        "location_name": header.location_name,
    }
    return forcing


def write_forcing_mat(forcing: Dict, out_path: Path) -> None:
    """把 forcing dict 写为 .mat（plain arrays，scipy.io 兼容 v7）。

    2026-08-06 事故：跑 canopy-cover 敏感性时误用 `run_parallel --start-step 3`，
    它会静默地用当前 AH csv 重写 258 个 hist forcing，把已有产品库的 AH 从
    V0 换成 V1（+9%），破坏了控制变量。这里加一道显式告警：覆盖已有 forcing
    且 AH 均值变化超过 0.5% 时打印出来，让调用方能及时发现。
    """
    out_path.parent.mkdir(parents=True, exist_ok=True)
    if out_path.exists() and "AH_canyon" in forcing:
        try:
            old = sio.loadmat(str(out_path), squeeze_me=True,
                              simplify_cells=True).get("AH_canyon")
            if old is not None:
                o = float(np.nanmean(np.asarray(old, dtype=float)))
                n = float(np.nanmean(np.asarray(forcing["AH_canyon"],
                                                dtype=float)))
                if abs(o) > 1e-9 and abs(n - o) / abs(o) > 0.005:
                    print(f"   ⚠ OVERWRITING forcing with a DIFFERENT AH: "
                          f"{out_path.name}  {o:.3f} → {n:.3f} W/m² "
                          f"({100*(n-o)/o:+.1f}%) — this breaks comparability "
                          f"with runs already based on the old value")
        except Exception:
            pass
    to_save = {k: v for k, v in forcing.items() if not k.startswith("__")}
    sio.savemat(str(out_path), to_save, do_compression=True)


# ---------------------------------------------------------------------------
# MATLAB 文件生成
# ---------------------------------------------------------------------------

UEHM_FORCING_SG_TEMPLATE = r"""function[SunPosition,MeteoData,HumidityAtm,Anthropogenic,location,ParCalculation]...
    =UEHMForcingData_{SAFE_TAG}(MeteoDataRaw,itt,varargin)
%% Auto-generated by SG_UBEM pipeline (step3_utc_downscale.py)
%% Subzone-specific: {SAFE_TAG}
%% Localized for Singapore + injects time-varying AH from MeteoDataRaw.AH_canyon

LWR_in        = MeteoDataRaw.LWR_in;
SAB1_in       = MeteoDataRaw.SAB1_in;
SAB2_in       = MeteoDataRaw.SAB2_in;
SAD1_in       = MeteoDataRaw.SAD1_in;
SAD2_in       = MeteoDataRaw.SAD2_in;
T_atm         = MeteoDataRaw.T_atm;
windspeed_u   = MeteoDataRaw.windspeed_u;
pressure_atm  = MeteoDataRaw.pressure_atm;
rain          = MeteoDataRaw.rain;
rel_humidity  = MeteoDataRaw.rel_humidity;
date_time     = MeteoDataRaw.Date;
AH_canyon_ts  = MeteoDataRaw.AH_canyon;  %% 8760h vector [W/m^2 ground]

%% Singapore localization
phi          = {LAT:.4f};       % latitude positive north (deg)
lambda       = {LON:.4f};       % longitude positive east (deg)
theta_canyon = deg2rad({CANYON_ORIENT_DEG:.1f});  % canyon orientation (rad)
DeltaGMT     = 8;               % Singapore UTC+8

location = struct('phi',phi,'lambda',lambda,'theta_canyon',theta_canyon,...
                  'DeltaGMT',DeltaGMT);

%% Solar geometry
Datam = datevec(date_time);
Datam = Datam(itt,:);
t_bef = 0.5; t_aft = 0.5;
[h_S,~,zeta_S,T_sunrise,T_sunset,~,~] = data_functions.SetSunVariables(Datam, DeltaGMT, lambda, phi, t_bef,t_aft);
theta_Z = pi/2-h_S;
if theta_Z<= -pi/2 || theta_Z>= pi/2
    theta_Z = pi/2;
end
theta_n = zeta_S-theta_canyon;
TimeOfMaxSolAlt = (T_sunrise+T_sunset)./2;
SunPosition = struct('Datam',Datam,'t_bef',t_bef,'t_aft',t_aft,...
    'theta_Z',theta_Z,'theta_n',theta_n,'zeta_S',zeta_S,'TimeOfMaxSolAlt',TimeOfMaxSolAlt);

%% Radiation
SW_dir  = SAB1_in(itt,1) + SAB2_in(itt,1);
SW_diff = SAD1_in(itt,1) + SAD2_in(itt,1);
LWR     = LWR_in(itt,1);
if abs(cos(theta_Z)) < 0.1
    SW_diff = SW_diff + SW_dir;
    SW_dir  = 0;
end

%% Meteorological data
%% Zatm 是大气强迫参考高度；UT&C GeometryCheck 要求 Zatm > Height_canyon。
%% 默认 60m 覆盖 ~95% subzone；CBD 高塔区（PHILLIP 73m, RAFFLES 80m,
%% CENTRAL_SUBZONE 91m）需要更高。Python 端按 max(60, H_can*1.5) 注入。
Zatm = {ZATM:.1f};
Tatm = T_atm(itt,1);
Uatm = windspeed_u(itt,1);
Uatm(Uatm==0) = 0.01;
esat_Tatm = 611*exp(17.27*(Tatm-273.16)/(237.3+(Tatm-273.16)));
rel_hum = rel_humidity(itt,1);
ea  = esat_Tatm*rel_hum;
Pre = pressure_atm(itt,1);
q_atm = 0.622*ea/(Pre-0.378*ea);
qSat_atm = 0.622*esat_Tatm/(Pre-0.378*esat_Tatm);
Catm_CO2 = 415;    %% updated for 2020s
Catm_O2  = 210000;
Rain = rain(itt,1);
Time = date_time(itt,1);
SunDSM_MRT = NaN;

MeteoData = struct('SW_dir',SW_dir,'SW_diff',SW_diff,'LWR',LWR,'Zatm',Zatm,...
    'Tatm',Tatm,'Uatm',Uatm,'esat_Tatm',esat_Tatm,'rel_hum',rel_hum,...
    'ea',ea,'Pre',Pre,'q_atm',q_atm,'Catm_CO2',Catm_CO2,'Catm_O2',Catm_O2,...
    'Rain',Rain,'Time',Time,'SunDSM_MRT',SunDSM_MRT);

HumidityAtm = struct('AtmRelative',rel_hum,'AtmSpecific',q_atm,'AtmVapourPre',ea,...
    'AtmRelativeSat',1,'AtmSpecificSat',qSat_atm,'AtmVapourPreSat',esat_Tatm);

%% Anthropogenic factors — TIME-VARYING AH FROM SG_UBEM PIPELINE
Tbmin = 18; Tbmax = {TBMAX};    %% SG tropical: cooler AC setpoint (default 26)
if (Tatm-273.15)<Tbmin
    Tb = Tbmin+273.15;
elseif (Tatm-273.15)>Tbmax
    Tb = Tbmax+273.15;
else
    Tb = Tatm;
end

%% >>> Time-varying AH injection (replaces UT&C's hardcoded Qf_canyon=10) <<<
Qf_canyon = AH_canyon_ts(itt,1);  %% W/m^2 ground (subzone-averaged AH)
Qf_roof   = 0;                    %% UT&C original behavior: not modeled

Waterf_canyonVeg  = 0;
Waterf_canyonBare = 0;
Waterf_roof       = 0;

Anthropogenic = struct('Tb',Tb,'Qf_canyon',Qf_canyon,'Qf_roof',Qf_roof,...
    'Waterf_canyonVeg',Waterf_canyonVeg,'Waterf_canyonBare',Waterf_canyonBare,'Waterf_roof',Waterf_roof);

%% General calculation
dth = hours(date_time(2)-date_time(1));
dts = 3600.*hours(date_time(2)-date_time(1));
row = 1000;
cp_atm = 1005+(((Tatm-273.15)+23.15)^2)/3364;
rho_atm = (Pre/(287.04*Tatm))*(1-(ea/Pre)*(1-0.622));

ParCalculation = struct('dts',dts,'dth',dth,'row',row,'cp_atm',cp_atm,'rho_atm',rho_atm);
return
"""


RUN_DRIVER_TEMPLATE = r"""%% Auto-generated by SG_UBEM pipeline -- run UT&C downscaling
%% Prereq: MATLAB current folder = UTC_ModelCode-main/UTC_Model
%%         Files staged by pipeline.step3_utc_downscale.deploy_to_utc_model():
%%           +data_functions/Data_UEHM_site_SG.m
%%           +data_functions/UEHMForcingData_SG.m
%%           +data_functions/{FORCING_MAT_NAME}
%%           ComputationSG.m

clear; clc; close all;

%% 1) Load forcing data prepared by Python pipeline
fc = load(fullfile('+data_functions','{FORCING_MAT_NAME}'));

%% Optional truncation for smoke testing (set N_HOURS_LIMIT > 0)
N_HOURS_LIMIT = {N_HOURS_LIMIT};
if N_HOURS_LIMIT > 0
    nfull = length(fc.T_atm);
    nuse  = min(N_HOURS_LIMIT, nfull);
    fn = fieldnames(fc);
    for ii = 1:length(fn)
        v = fc.(fn{{ii}});
        if isnumeric(v) && length(v) == nfull
            fc.(fn{{ii}}) = v(1:nuse);
        end
    end
    disp(['[Run_SG] TRUNCATED forcing to first ' num2str(nuse) ' hours for smoke test']);
end

n           = length(fc.T_atm);
m           = 1;
Name_Site   = '{SAFE_TAG}';   %% e.g. 'SG_MARINA_CENTRE' → Data_UEHM_site_SG_MARINA_CENTRE.m
Name_SiteFD = '{SAFE_TAG}';   %% e.g. 'SG_MARINA_CENTRE' → UEHMForcingData_SG_MARINA_CENTRE.m
% OPTION_RAY: 1 = load cached ViewFactor_<Name_Site>.mat; 0 = compute (~100s).
% 动态检测 cache 是否存在；不存在则计算并保存（VFUrbanCanyon.m save 自动写）
vf_cache_path = fullfile('+data_functions', strcat('ViewFactor_', Name_Site, '.mat'));
if exist(vf_cache_path, 'file') == 2
    OPTION_RAY = 1;
else
    OPTION_RAY = 0;
end
clear vf_cache_path
NameOutput  = '{OUTPUT_TAG}';

%% Build MATLAB datetime from year/month/day/hour vectors (force column shape)
Dates = datetime(double(fc.Date_year(:)), double(fc.Date_month(:)), double(fc.Date_day(:)), ...
                 double(fc.Date_hour(:)), double(fc.Date_minute(:)), zeros(n,1));

%% Build MeteoDataRaw struct expected by UEHMForcingData_SG
MeteoDataRaw = struct( ...
    'LWR_in',       fc.LWR_in(:), ...
    'SAB1_in',      fc.SAB1_in(:), ...
    'SAB2_in',      fc.SAB2_in(:), ...
    'SAD1_in',      fc.SAD1_in(:), ...
    'SAD2_in',      fc.SAD2_in(:), ...
    'T_atm',        fc.T_atm(:), ...
    'windspeed_u',  max(fc.windspeed_u(:), 0.01), ...
    'pressure_atm', fc.pressure_atm(:), ...
    'rain',         fc.rain(:), ...
    'rel_humidity', fc.rel_humidity(:), ...
    'Date',         Dates, ...
    'AH_canyon',    fc.AH_canyon(:));

%% No varying LAI for now (LAI_SG_Area not provided)
LAI_TimeSeries = data_functions.VaryingLAIInput(0, 'LAI_SG_Area');

disp(['[Run_' Name_Site '] forcing loaded: n=' num2str(n) ', AH mean=' num2str(mean(fc.AH_canyon)) ' W/m^2 ground']);

%% 2) Hand off to ComputationSG.m (which is ComputationZurich.m lines 30+ with ZH->SG)
ComputationSG
"""


def generate_uehm_forcing_sg(out_path: Path, lat: float, lon: float,
                              canyon_orient_deg: float = 0.0,
                              safe_tag: str = "SG",
                              tbmax: float = 28.0,
                              zatm: float = 60.0) -> None:
    """tbmax: building interior AC setpoint °C (default 28, SG tropical —
       validated via Tbmax smoke test 2026-05: 28°C gives lowest RMSE vs
       29 SG stations for both rooftop and ground groups).

       Higher → indoor warmer → walls store more heat → canyon warmer + flatter.
       Lower → indoor cooler → walls cooler → canyon cooler + sharper amp.

       zatm: atmospheric forcing reference height (m). UT&C GeometryCheck.m:55
       requires zatm > H_canyon. Caller computes max(60, H_can*1.5) so CBD
       towers (RAFFLES_PLACE H=80m, CENTRAL_SUBZONE H=91m) pass the check."""
    text = UEHM_FORCING_SG_TEMPLATE.format(
        LAT=lat, LON=lon, CANYON_ORIENT_DEG=canyon_orient_deg,
        SAFE_TAG=safe_tag, TBMAX=f"{tbmax:.1f}", ZATM=zatm,
    )
    out_path.write_text(text, encoding="utf-8")


def generate_run_driver(out_path: Path, subzone: str, scenario: str,
                        forcing_mat_name: str, n_hours_limit: int = 0) -> None:
    safe = cfg.safe_name(subzone)
    text = RUN_DRIVER_TEMPLATE.format(
        SUBZONE=safe,
        SCENARIO=scenario,
        FORCING_MAT_NAME=forcing_mat_name,
        OUTPUT_TAG=f"SG_{safe}_{scenario}",
        N_HOURS_LIMIT=int(n_hours_limit),
        SAFE_TAG=f"SG_{safe}",
    )
    out_path.write_text(text, encoding="utf-8")


def generate_computation_sg(out_path: Path) -> None:
    """从 ComputationZurich.m 切出 line 30+（主循环 + 输出），生成 ComputationSG.m。

    替换：'ZH' → 'SG'（包括 'LAI_Zurich_Area' → 'LAI_SG_Area'）。
    line 1-29（forcing 加载段）丢弃 —— Run_<subzone>.m 已经准备好 MeteoDataRaw。
    """
    zh_path = cfg.UTC_MODEL_DIR / "ComputationZurich.m"
    if not zh_path.exists():
        raise FileNotFoundError(zh_path)
    lines = zh_path.read_text(encoding="utf-8", errors="replace").splitlines(keepends=True)
    # 切掉 line 1-29（forcing 加载段）；从 line 30（'%% Calculation starts here'）开始
    body = "".join(lines[29:])
    # ZH → SG 替换（小心：'_ZH' 之类的 — 改名 site/output 后即对）
    body = (body
            .replace("LAI_Zurich_Area", "LAI_SG_Area")
            .replace("Name_Site\t=\t'ZH'", "Name_Site\t=\t'SG'")
            .replace("Name_SiteFD\t=\t'ZH'", "Name_SiteFD\t=\t'SG'")
            .replace("NameOutput\t=\t'ZH_2010'", "NameOutput\t=\t'SG'"))
    # MATLAB R2026a 弃用了 nan* 系列（需 Stats Toolbox），统一替换为 mean(..., 'omitnan') 等
    import re as _re
    body = _re.sub(r"\bnanmean\(([^)]*)\)", r"mean(\1,'omitnan')", body)
    body = _re.sub(r"\bnansum\(([^)]*)\)", r"sum(\1,'omitnan')", body)
    body = _re.sub(r"\bnanmax\(([^)]*)\)", r"max(\1,[],'omitnan')", body)
    body = _re.sub(r"\bnanmin\(([^)]*)\)", r"min(\1,[],'omitnan')", body)
    body = _re.sub(r"\bnanmedian\(([^)]*)\)", r"median(\1,'omitnan')", body)
    body = _re.sub(r"\bnanstd\(([^)]*)\)", r"std(\1,'omitnan')", body)

    header = (
        "%% Auto-generated by SG_UBEM pipeline (step3_utc_downscale.py)\n"
        "%% Source: ComputationZurich.m lines 30 onward (main integration loop).\n"
        "%% Prereq: MeteoDataRaw, n, m, Name_Site='SG', Name_SiteFD='SG', OPTION_RAY,\n"
        "%%         NameOutput, LAI_TimeSeries already set by caller (Run_<subzone>.m).\n\n"
    )
    out_path.write_text(header + body, encoding="utf-8")


def unit_sum_fractions(*fr: float) -> list:
    """Fractions as written to the site .m (4 decimals): the last one takes up the
    rounding, so that their sum is exactly 1 in IEEE double, the way UT&C
    InputParameterCheck tests it ((a + b + c) ~= 1, left to right, then msgbox +
    error). Rounding each of three fractions on its own can give 0.9999 / 1.0001
    (2026-11-03: 118 of 470 global LCZ runs). Fractions that already summed to 1
    come out unchanged."""
    import math
    head = [round(float(x), 4) for x in fr[:-1]]
    last = round(1.0 - sum(head), 4)
    if sum(head) + last == 1.0:
        return [f"{x:.4f}" for x in head + [last]]
    last = 1.0 - sum(head)                      # decimal sum is 1, binary is not: exact double
    while sum(head) + last != 1.0:
        last = math.nextafter(last, 2.0 if sum(head) + last < 1.0 else -1.0)
    return [f"{x:.4f}" for x in head] + [repr(last)]


def copy_or_template_site_m(site_params: Dict, out_path: Path,
                            width_canyon_m: float = 30.0,
                            radius_tree_m: float = 3.0,
                            wall_albedo: float = 0.65,         # BCA SS530 cool wall paint
                            roof_albedo_imp: float = 0.45,     # BCA Green Mark cool roof
                            ground_albedo_imp: float = 0.20,   # 沥青/普通铺面 SG 实测均值
                            # 钢筋混凝土 / 致密铺面（SG 主流建造）：高 cv + 中等 λ → 削峰
                            wall_cv: float = 1.8e6,         # J/m³K
                            wall_lan_dry: float = 1.5,      # W/mK
                            roof_cv: float = 1.8e6,
                            roof_lan_dry: float = 1.5,
                            # ---- Night-warming sensitivity knobs ----
                            wall_emissivity: float = 0.95,
                            roof_emissivity_imp: float = 0.95,
                            ground_emissivity_imp: float = 0.95,
                            tree_emissivity: float | None = None,   # default: dynamic 1-exp(-(LAI_T+SAI_T))
                            wall_dz1: float | None = None,          # default: 0.10 m
                            wall_dz2: float | None = None,          # default: 0.10 m
                            lai_canyon_override: float | None = None,
                            lai_tree_override: float | None = None,
                            soil_clay: float | None = None,
                            soil_sand: float | None = None,
                            soil_org: float | None = None) -> None:
    """生成 Data_UEHM_site_SG.m，把 ZH 模板里 SG 相关的关键参数替换成实测值。

    替换的字段：
        Geometry: Height_canyon, Width_canyon, Width_roof, Height_tree, Radius_tree,
                  Distance_tree, Hcan_max, Hcan_std
        Roof fractions: fveg_R, fimp_R
        Ground fractions: fveg_G, fbare_G, fimp_G
        LAI: LAI_RC, LAI_GC (LAI_TC 保留默认 5，因为我们的 LAI 栅格未区分树木 vs 草地)
        Wall albedo, Roof impervious albedo
        Soil: Pcla_R/G, Psan_R/G, Porg_R/G (SG 热带土壤偏黏 + 高有机)

    其他（光合、土壤水力、热物性等）保留 ZH 默认值，作为第一版。
    """
    zh_path = cfg.UTC_MODEL_DIR / "+data_functions" / "Data_UEHM_site_ZH.m"
    if not zh_path.exists():
        raise FileNotFoundError(zh_path)
    txt = zh_path.read_text(encoding="utf-8", errors="replace")

    # ---- 从 site_params 计算派生量 ----
    bld_share = site_params["shares"]["building"]
    canyon_share = site_params["shares"]["canyon"]
    paved_share = site_params["shares"]["paved"]
    grass_share = site_params["shares"]["grass"]
    tree_share = site_params["shares"]["tree_in_canyon"]
    H_can = site_params["building_height"]["mean"]
    H_std = site_params["building_height"].get("std", 0.0)
    H_max = site_params["building_height"]["max"]
    H_tree = site_params["tree_height"]["mean_post_clip"]
    if H_tree <= 0 or H_tree >= H_can:
        H_tree = min(max(H_tree, 1.0), max(H_can - 0.5, 1.0))

    # ---- Taihan 2026 (Build.Env. Eqs. 1–8): data-driven canyon geometry ----
    # 优先用 step2 算出的 morphology_taihan；缺失则回退硬编码 width_canyon_m
    morph = site_params.get("morphology_taihan", {}) or {}
    if morph.get("valid"):
        width_canyon_m = float(morph["W_canyon_m"])
        W_roof  = float(morph["W_roof_m"])
        R_tree  = float(morph["r_tree_m"])
        D_tree  = float(morph["d_tree_m"])
        H_tree  = float(morph.get("h_tree_to_crown_center_m", H_tree))
        if H_tree <= 0 or H_tree >= H_can:
            H_tree = min(max(H_tree, 1.0), max(H_can - 0.5, 1.0))
        print(f"  [Taihan morph] λ_wall={morph['lambda_wall']:.3f}, "
              f"H/W={morph['H_over_W']:.3f}, W_canyon={width_canyon_m:.1f}, "
              f"W_roof={W_roof:.1f}, r_tree={R_tree:.2f}, h_tree_center={H_tree:.1f}, "
              f"orient={morph['dominant_orient_deg']:.1f}°")
    else:
        # Fallback (legacy): hardcoded W_canyon, plan-area derived W_roof
        W_roof = max(width_canyon_m * bld_share / max(canyon_share, 1e-3), 1.0)
        R_tree = max(min(radius_tree_m, width_canyon_m / 4 - 0.1), 0.1)
        D_tree = 0.5 + R_tree  # UT&C 约定
        print(f"  [legacy morph] W_canyon={width_canyon_m} (hardcoded), "
              f"W_roof={W_roof:.1f}, r_tree={R_tree:.2f}")

    # 地表分数（相对 LAND canyon，水体从分母里剔除）：
    #   land_canyon = grass + paved + bare         (UT&C 能处理的三种瓦片)
    #   fveg_G  = grass / land_canyon
    #   fimp_G  = paved / land_canyon
    #   fbare_G = bare  / land_canyon
    #   → fveg_G + fimp_G + fbare_G = 1
    # 水体（LC=water）不进 ground tile（UT&C 没有 water 瓦片），等价于
    # 把 subzone 内的水域当作 "不存在的陆地"。
    # CDSM 树冠层独立通过 LAI_canyon + r_tree + h_tree + d_tree 表达。
    bare_share  = site_params["shares"].get("bare", 0.0)
    land_canyon = grass_share + paved_share + bare_share
    if land_canyon < 1e-9:
        # extremely rare safety fallback
        fveg_G, fimp_G, fbare_G = 0.5, 0.5, 0.0
    else:
        fveg_G  = grass_share / land_canyon
        fimp_G  = paved_share / land_canyon
        fbare_G = bare_share  / land_canyon
    fveg_G  = float(np.clip(fveg_G,  0.0, 1.0))
    fimp_G  = float(np.clip(fimp_G,  0.0, 1.0))
    fbare_G = float(np.clip(fbare_G, 0.0, 1.0))

    # 屋顶分数（相对建筑屋顶面积）
    rg_share = site_params["roof_greening_share_of_roof"]
    fveg_R = max(min(rg_share, 1.0), 0.0)
    fimp_R = 1.0 - fveg_R

    LAI_R = max(site_params["LAI"]["roof"], 0.5) if fveg_R > 0 else 2.5
    LAI_G = max(site_params["LAI"]["canyon"], 1.0)  # 下限 1.0 保险（防止低 LAI + 高 fveg 组合的 fzero 数值问题）
    if lai_canyon_override is not None:
        LAI_G = float(lai_canyon_override)
        print(f"  [SENSITIVITY] LAI_canyon override: {site_params['LAI']['canyon']:.2f}"
              f" -> {LAI_G:.2f}")

    # Tree LAI (LAI_TC) — default is ZH template's value (5.0 = mature
    # tropical forest).  For urban subzones with pruned street trees +
    # restricted root zone, real LAI is typically 3.0–3.5.  Without
    # this correction UT&C overestimates urban LE by 30–90 % (see
    # tools/plot_marina_smoke_climrain.py output; Bowen ratios H/LE
    # collapse to <0.3 vs literature 0.5-10 for urban tropical).
    LAI_T = float(lai_tree_override) if lai_tree_override is not None else 5.0
    if lai_tree_override is not None:
        print(f"  [LAI_TC] urban tree LAI override: 5.00 -> {LAI_T:.2f}")

    # ---- 用 regex 替换关键变量 ----
    import re as _re
    def patch(pattern, replacement, src):
        new_src, n = _re.subn(pattern, replacement, src, count=1)
        if n == 0:
            print(f"  WARN: site_SG patch did not match: {pattern[:60]}")
        return new_src

    # 启用 Height_canyon + Width_canyon + Width_roof
    txt = patch(r"Height_canyon\s*=\s*[\d.]+\s*;",
                f"Height_canyon = {H_can:.2f};", txt)
    txt = patch(r"Width_canyon\s*=\s*[\d.]+\s*;",
                f"Width_canyon = {width_canyon_m:.2f};", txt)
    txt = patch(r"Width_roof\s*=\s*[\d.]+\s*;",
                f"Width_roof = {W_roof:.2f};", txt)
    # 树参数 — 启用（已确认非 root cause）
    txt = patch(r"Radius_tree\s*=\s*[\d.]+\s*;",
                f"Radius_tree = {R_tree:.3f};", txt)
    txt = patch(r"Height_tree\s*=\s*[\d.\-+\s]*Radius_tree\s*;",
                f"Height_tree = {H_tree:.2f};", txt)
    txt = patch(r"Distance_tree\s*=\s*[\d.\-+\s]*Radius_tree\s*;",
                f"Distance_tree = {D_tree:.3f};", txt)
    # Hcan_max / Hcan_std 必须保持 NaN：设非 NaN 会触发 UT&C "varying-height" 代码路径，
    # 在 Canopy_Resistence 的 fzero 求初值时发散（"Initial function value must be finite and real"）
    # 大概率需要配套别的输入（变高度专用 view factor 等），不在我们当前能力范围内
    # txt = patch(r"Hcan_max\s*=\s*NaN\s*;",
    #             f"Hcan_max = {H_max:.2f};", txt)
    # txt = patch(r"Hcan_std\s*=\s*NaN\s*;",
    #             f"Hcan_std = {H_std:.2f};", txt)

    # ROOF fractions (sum exactly 1, see unit_sum_fractions)
    s_veg_R, s_imp_R = unit_sum_fractions(fveg_R, fimp_R)
    txt = patch(r"fveg_R\s*=\s*[\d.]+\s*;",
                f"fveg_R = {s_veg_R};", txt)
    txt = patch(r"fimp_R\s*=\s*[\d.]+\s*;",
                f"fimp_R = {s_imp_R};", txt)

    # GROUND fractions (UT&C sums them as fveg + fbare + fimp)
    s_veg_G, s_bare_G, s_imp_G = unit_sum_fractions(fveg_G, fbare_G, fimp_G)
    txt = patch(r"fveg_G\s*=\s*[\d.]+\s*;",
                f"fveg_G = {s_veg_G};", txt)
    txt = patch(r"fbare_G\s*=\s*[\d.]+\s*;",
                f"fbare_G = {s_bare_G};", txt)
    txt = patch(r"fimp_G\s*=\s*[\d.]+\s*;",
                f"fimp_G = {s_imp_G};", txt)

    # LAI
    txt = patch(r"LAI_RC\s*=\s*[\d.]+\s*;",
                f"LAI_RC = {LAI_R:.3f};", txt)
    txt = patch(r"LAI_GC\s*=\s*[\d.]+\s*;",
                f"LAI_GC = {LAI_G:.3f};", txt)
    txt = patch(r"LAI_TC\s*=\s*[\d.]+\s*;",
                f"LAI_TC = {LAI_T:.3f};", txt)

    # Albedo
    txt = patch(r"aimp_R\s*=\s*[\d.]+\s*;",
                f"aimp_R = {roof_albedo_imp:.3f};", txt)
    txt = patch(r"albedo_W\s*=\s*[\d.]+\s*;",
                f"albedo_W = {wall_albedo:.3f};", txt)
    # Ground impervious (road/pavement) albedo — 提高以降低 canyon 日间峰值温度
    txt = patch(r"aimp_G\s*=\s*[\d.]+\s*;",
                f"aimp_G = {ground_albedo_imp:.3f};", txt)

    # Thermal mass：默认 1.0e6/0.67 偏轻 → 改成钢筋混凝土量级（cv 1.8e6, λ 1.5）
    # dampen diurnal swing：peak ↓, min ↑
    txt = patch(r"lan_dry_imp_R\s*=\s*[\d.eE+\-]+\s*;",
                f"lan_dry_imp_R = {roof_lan_dry};", txt)
    txt = patch(r"cv_s_imp_R\s*=\s*[\d.eE+\-\*\^]+\s*;",
                f"cv_s_imp_R = {roof_cv:.3e};", txt)
    txt = patch(r"lan_dry_W\s*=\s*[\d.eE+\-]+\s*;",
                f"lan_dry_W = {wall_lan_dry};", txt)
    txt = patch(r"cv_s_W\s*=\s*[\d.eE+\-\*\^]+\s*;",
                f"cv_s_W = {wall_cv:.3e};", txt)

    # Emissivity (night-warming knob): lower eps → less LWR loss to sky → warmer night
    txt = patch(r"eimp_R\s*=\s*[\d.]+\s*;",
                f"eimp_R = {roof_emissivity_imp:.3f};", txt)
    txt = patch(r"eimp_G\s*=\s*[\d.]+\s*;",
                f"eimp_G = {ground_emissivity_imp:.3f};", txt)
    txt = patch(r"emissivity_W\s*=\s*[\d.]+\s*;",
                f"emissivity_W = {wall_emissivity:.3f};", txt)

    # ---- NUHI tweak A: override dynamic tree emissivity formula ----
    # Default: emissivity_T = 1 - exp(-(LAI_T + SAI_T))  (≈0.99 for LAI=5)
    # User-requested override to a static value (e.g. 0.98)
    if tree_emissivity is not None:
        txt = patch(r"emissivity_T\s*=\s*1\s*-\s*exp\(-\(LAI_T\+SAI_T\)\)\s*;",
                    f"emissivity_T = {tree_emissivity:.3f};", txt)

    # ---- NUHI tweak B: thicker outer wall layer (deeper heat storage) ----
    # Default ZH:  dz1_W = 0.1, dz2_W = 0.1   (total wall = 20 cm)
    # Thicker outer layer → longer thermal time constant → more night release
    if wall_dz1 is not None:
        txt = patch(r"dz1_W\s*=\s*[\d.]+\s*;",
                    f"dz1_W = {wall_dz1:.3f};", txt)
    if wall_dz2 is not None:
        txt = patch(r"dz2_W\s*=\s*[\d.]+\s*;",
                    f"dz2_W = {wall_dz2:.3f};", txt)

    # Soil composition：默认保留 ZH (Sandy Loam) 以保证 photosynthesis fzero 收敛
    # 之前试过 clay=0.30/org=0.05（SG 热带土壤）会导致 Canopy_Resistence 初值发散
    if soil_clay is not None:
        txt = patch(r"Pcla_R\s*=\s*[\d.]+\s*;", f"Pcla_R = {soil_clay:.3f};", txt)
        txt = patch(r"Pcla_G\s*=\s*[\d.]+\s*;", f"Pcla_G = {soil_clay:.3f};", txt)
    if soil_sand is not None:
        txt = patch(r"Psan_R\s*=\s*[\d.]+\s*;", f"Psan_R = {soil_sand:.3f};", txt)
        txt = patch(r"Psan_G\s*=\s*[\d.]+\s*;", f"Psan_G = {soil_sand:.3f};", txt)
    if soil_org is not None:
        txt = patch(r"Porg_R\s*=\s*[\d.]+\s*;", f"Porg_R = {soil_org:.3f};", txt)
        txt = patch(r"Porg_G\s*=\s*[\d.]+\s*;", f"Porg_G = {soil_org:.3f};", txt)

    # 函数名重命名（MATLAB 不要求 .m 文件名 = function 名，但保留可读性）
    txt = txt.replace("UEHM_site_ZH", "UEHM_site_SG")

    header = (
        "%% Auto-generated by SG_UBEM pipeline (step3_utc_downscale.copy_or_template_site_m)\n"
        f"%% Subzone params (from site_params.json):\n"
        f"%%   subzone_area_m2          = {site_params['subzone_area_m2']}\n"
        f"%%   building_share           = {bld_share:.4f}\n"
        f"%%   canyon_share             = {canyon_share:.4f}\n"
        f"%%   paved/grass/tree shares  = {paved_share:.4f} / {grass_share:.4f} / {tree_share:.4f}\n"
        f"%%   mean / max bldg H (m)    = {H_can:.2f} / {H_max:.2f}\n"
        f"%%   tree H post-clip (m)     = {H_tree:.2f}\n"
        f"%%   LAI roof / canyon        = {site_params['LAI']['roof']:.2f} / {site_params['LAI']['canyon']:.2f}\n"
        f"%%   roof greening share/roof = {rg_share:.4f}\n"
        f"%% Pipeline-tunable inputs (Python defaults):\n"
        f"%%   Width_canyon = {width_canyon_m} m, Width_roof (derived) = {W_roof:.2f} m\n"
        f"%%   Radius_tree = {R_tree:.2f} m, Distance_tree = {D_tree:.2f} m\n"
        f"%%   Wall albedo = {wall_albedo}, Roof imp albedo = {roof_albedo_imp}, "
        f"Ground imp albedo = {ground_albedo_imp}\n"
        f"%%   Soil composition: ZH defaults (clay 0.20 / sand 0.40 / org 0.025) "
        f"unless override provided\n"
        f"%% Derived ground fractions: fveg/fimp/fbare = {fveg_G:.3f}/{fimp_G:.3f}/{fbare_G:.3f}\n"
        f"%% Derived roof fractions: fveg/fimp = {fveg_R:.3f}/{fimp_R:.3f}\n"
        "%% Other parameters (soil hydraulic, plant physiology, wall thermal layers, ...)\n"
        "%% still inherit from ZH defaults — tune separately if calibration requires.\n\n"
    )
    out_path.write_text(header + txt, encoding="utf-8")


# ---------------------------------------------------------------------------
# MATLAB 调用 stub
# ---------------------------------------------------------------------------

def check_zatm_rule(safe: str) -> None:
    """Zatm = max(60, 1.5 × Height_canyon)（2026-05-29 起的规则；2026-10-07 用户确认所有
    subzone 一律按此计算）。matlab_bridge 里暂存的 forcing .m 若早于规则或与之不符，直接拒绝
    部署，必须先用 step3 重新暂存。审计 / 重建 EPW 见 tools/zatm_rule_check.py。"""
    import re as _re

    def _val(path: Path, var: str):
        if not path.exists():
            return None
        m = _re.search(rf"^\s*{var}\s*=\s*([-\d.eE+]+)\s*;",
                       path.read_text(encoding="utf-8", errors="replace"), _re.M)
        return float(m.group(1)) if m else None

    h = _val(cfg.MATLAB_BRIDGE_DIR / f"Data_UEHM_site_SG_{safe}.m", "Height_canyon")
    z = _val(cfg.MATLAB_BRIDGE_DIR / f"UEHMForcingData_SG_{safe}.m", "Zatm")
    # Zatm 写 1 位小数、Height_canyon 写 2 位 → 容差 0.06 m
    if h is not None and z is not None and abs(z - max(60.0, 1.5 * h)) > 0.06:
        raise ValueError(
            f"UEHMForcingData_SG_{safe}.m: Zatm={z:.1f} m breaks the rule "
            f"max(60, 1.5 x H_canyon {h:.2f}) = {max(60.0, 1.5 * h):.1f} m - re-stage with step3")


def deploy_to_utc_model(subzone: str, scenario: str) -> Dict[str, Path]:
    """把 matlab_bridge/ 下的文件拷贝到 UTC_Model 包结构里对应的位置。

    site / forcing .m 文件用 subzone 后缀（如 Data_UEHM_site_SG_MARINA_CENTRE.m），
    避免多个 subzone 共享文件造成 BG 运行污染。

    返回字典 {label: deployed_path}。
    """
    safe = cfg.safe_name(subzone)
    check_zatm_rule(safe)
    utc_root = cfg.UTC_MODEL_DIR
    pkg_data = utc_root / "+data_functions"

    plans = {
        "site_m":      (cfg.MATLAB_BRIDGE_DIR / f"Data_UEHM_site_SG_{safe}.m",
                        pkg_data / f"Data_UEHM_site_SG_{safe}.m"),
        "forcing_m":   (cfg.MATLAB_BRIDGE_DIR / f"UEHMForcingData_SG_{safe}.m",
                        pkg_data / f"UEHMForcingData_SG_{safe}.m"),
        "forcing_mat": (cfg.MATLAB_BRIDGE_DIR / f"forcing_SG_{safe}_{scenario}.mat",
                        pkg_data / f"forcing_SG_{safe}_{scenario}.mat"),
        "comp_sg":     (cfg.MATLAB_BRIDGE_DIR / "ComputationSG.m", utc_root / "ComputationSG.m"),
        "run_m":       (cfg.MATLAB_BRIDGE_DIR / f"Run_{safe}_{scenario}.m",
                        utc_root / f"Run_{safe}_{scenario}.m"),
    }
    deployed = {}
    for label, (src, dst) in plans.items():
        if not src.exists():
            print(f"  WARN: source missing for {label}: {src}")
            continue
        dst.parent.mkdir(parents=True, exist_ok=True)
        # ComputationSG.m 是跨 subzone 共享文件，并行 deploy 会 race。
        # 跳过同内容（基于 size + mtime 简易比较）。带重试 fallback。
        if label == "comp_sg" and dst.exists() and dst.stat().st_size == src.stat().st_size:
            deployed[label] = dst
            continue
        for attempt in range(5):
            try:
                shutil.copy2(src, dst)
                deployed[label] = dst
                break
            except (OSError, PermissionError) as e:
                if attempt == 4:
                    # 最后一次失败：如果 dst 已存在且大小相符，认为可用
                    if dst.exists() and dst.stat().st_size == src.stat().st_size:
                        deployed[label] = dst
                        break
                    raise
                import time as _t
                _t.sleep(0.3 * (attempt + 1))
    return deployed


def utc_output_to_epw(utc_mat_path: Path, source_epw_path: Path,
                      out_epw_path: Path, use_t2m: bool = False) -> Path:
    """把 UT&C 输出（CalculationSG_*.mat）+ 原始 EPW 重新打包成降尺度 EPW。

    替换的字段（其他字段保持源 EPW 原值）：
      col 6 (dry_bulb_C)   ← UT&C TCanyon (或 T2m，如果 use_t2m=True)
      col 7 (dew_point_C)  ← 由新 T_air + Canyon RH 计算
      col 8 (rh_percent)   ← UT&C Humidity.CanyonRelative × 100
      col 21 (wind_speed)  ← UT&C Wind.u_Hcan (canyon 高度风速)
    其他（辐射、压力、降水等）保留原 EPW 值。

    若 UT&C 实际跑了少于 8760 hours（smoke test），剩余小时段保留原 EPW 值并写入 header 注释。
    """
    m = sio.loadmat(str(utc_mat_path), squeeze_me=True, simplify_cells=True)
    tcanyon_K = m['TempVec']['TCanyon']
    t2m_K     = m['Results2m']['T2m']
    rh_can    = m['Humidity']['CanyonRelative']
    u_Hcan    = m['Wind']['u_Hcan']
    n_utc = len(tcanyon_K)

    new_T_C = (t2m_K if use_t2m else tcanyon_K) - 273.15

    # 读源 EPW，行替换
    with open(source_epw_path, "r", encoding="utf-8", errors="replace") as f:
        lines = f.readlines()
    header_lines = lines[:8]
    data_lines = lines[8:]
    n_epw = len(data_lines)

    # 在 COMMENTS 2 后加注释（不破坏 EPW 解析）
    comments2_idx = next((i for i, L in enumerate(header_lines)
                          if L.startswith("COMMENTS 2")), 6)
    note = (f"COMMENTS 2, -- UT&C downscaled by SG_UBEM pipeline; "
            f"n_replaced={n_utc}/{n_epw}; T_var={'T2m' if use_t2m else 'TCanyon'}; "
            f"AH integrated as time-varying Qf_canyon\n")
    header_lines[comments2_idx] = note

    out_data = []
    n_replace = min(n_utc, n_epw)
    for i, L in enumerate(data_lines):
        parts = L.rstrip("\n").split(",")
        if len(parts) < 35:
            parts += [""] * (35 - len(parts))
        if i < n_replace:
            T_C = float(new_T_C[i])
            rh_pct = float(np.clip(rh_can[i] * 100.0, 0.1, 100.0))
            # 露点：Magnus 反算
            a, b = 17.27, 237.3
            gamma = (a * T_C) / (b + T_C) + np.log(max(rh_pct / 100.0, 1e-3))
            Tdp = (b * gamma) / (a - gamma)
            ws = float(np.clip(u_Hcan[i], 0.01, 50.0))
            parts[6] = f"{T_C:.2f}"
            parts[7] = f"{Tdp:.2f}"
            parts[8] = f"{rh_pct:.0f}"
            parts[21] = f"{ws:.1f}"
        out_data.append(",".join(parts) + "\n")

    out_epw_path.parent.mkdir(parents=True, exist_ok=True)
    with open(out_epw_path, "w", encoding="utf-8") as f:
        f.writelines(header_lines + out_data)
    print(f"  ✓ downscaled EPW: {out_epw_path.name} "
          f"(replaced {n_replace}/{n_epw} hours; T_var={'T2m' if use_t2m else 'TCanyon'})")
    return out_epw_path


MATLAB_TMP_ROOT = cfg.OUTPUT_DIR / "_mltmp"   # MATLAB 从不删除它为画图在 %TEMP% 建的 ~30 MB MATLABWindow 配置目录


def start_matlab_engine():
    """启动 MATLAB Engine，其 TMP/TEMP 指向 MATLAB_TMP_ROOT 下的新目录；返回 (eng, tmpdir)。"""
    import matlab.engine

    MATLAB_TMP_ROOT.mkdir(parents=True, exist_ok=True)
    for d in MATLAB_TMP_ROOT.iterdir():                 # 被强杀的进程没来得及清理的
        try:
            if time.time() - d.stat().st_mtime > 6 * 3600:
                shutil.rmtree(d, ignore_errors=True)
        except OSError:
            pass
    tmpdir = tempfile.mkdtemp(prefix="m", dir=MATLAB_TMP_ROOT)
    saved = {k: os.environ.get(k) for k in ("TMP", "TEMP")}
    os.environ["TMP"] = os.environ["TEMP"] = tmpdir
    try:
        eng = matlab.engine.start_matlab()
    except BaseException:
        shutil.rmtree(tmpdir, ignore_errors=True)
        raise
    finally:
        for k, v in saved.items():
            if v is None:
                os.environ.pop(k, None)
            else:
                os.environ[k] = v
    return eng, tmpdir


def remove_matlab_tmp(tmpdir: str) -> None:
    """MATLABWindow 可能比引擎晚几秒退出、仍占着配置目录，删不掉就重试。"""
    for _ in range(12):
        shutil.rmtree(tmpdir, ignore_errors=True)
        if not os.path.exists(tmpdir):
            return
        time.sleep(5)


def run_utc_via_matlab_engine(subzone: str, scenario: str,
                              startup_timeout_s: float = 120.0,
                              save_workspace: bool = False) -> Dict:
    """启动 MATLAB Engine，cd 到 UTC_Model，跑 Run_<subzone>_<scenario>.m。

    返回 dict 含输出文件路径和 stdout/stderr。
    """
    safe = cfg.safe_name(subzone)
    deployed = deploy_to_utc_model(subzone, scenario)
    print(f"[matlab] deployed {len(deployed)} files to {cfg.UTC_MODEL_DIR}")

    import io

    print("[matlab] starting MATLAB engine (may take ~30s on first call)...")
    eng, mltmp = start_matlab_engine()
    out_buf = io.StringIO()
    err_buf = io.StringIO()
    try:
        eng.cd(str(cfg.UTC_MODEL_DIR), nargout=0)
        script_stem = f"Run_{safe}_{scenario}"
        print(f"[matlab] running {script_stem}.m ...")
        eng.eval(f"{script_stem};", nargout=0, stdout=out_buf, stderr=err_buf)
        print("[matlab] script finished.")
    finally:
        out = out_buf.getvalue()
        err = err_buf.getvalue()
        try:
            eng.quit()
        finally:
            remove_matlab_tmp(mltmp)

    # UT&C 主循环里 save(['Calculation', NameOutput], ...) 保存
    expected_output = cfg.UTC_MODEL_DIR / f"CalculationSG.mat"
    return {
        "stdout": out,
        "stderr": err,
        "expected_output": expected_output,
        "deployed": deployed,
    }


# ---------------------------------------------------------------------------
# 主流程
# ---------------------------------------------------------------------------

# =========================================================================
# Urban tree LAI (LAI_TC)
# =========================================================================
# Source of truth: `site_params["LAI"]["tree_canopy"]`, computed by
# pipeline.step2_ucm_input.compute_site_params as the area-weighted mean of
# the LAI raster over CDSM tree pixels (≥ 2 m).
#
# UT&C ZH template default LAI_TC = 5.0 reflects mature European forest and
# overestimates LE by 30-90 % for urban Singapore subzones.  The per-subzone
# raster-derived mean is data-driven and respects per-pixel canopy density.
# Floor of 1.0 protects UT&C's fzero numerics against very low LAI.
LAI_TC_FLOOR = 1.0


def urban_tree_lai_for(subzone: str | None = None,
                       site_params: dict | None = None) -> float | None:
    """Return per-subzone LAI_TC from site_params (or None if unavailable).

    Caller order of preference:
      1. Pass `site_params` directly (typical for run()).
      2. Pass `subzone` → look up the cached site_params.json on disk.
    """
    if site_params is None:
        if subzone is None:
            return None
        try:
            import json as _json
            tag = cfg.subzone_tag(subzone)
            sp_path = cfg.UCM_INPUT_SUBZONE_DIR / tag / "site_params.json"
            site_params = _json.load(open(sp_path))
        except Exception:
            return None
    lai = site_params.get("LAI", {}).get("tree_canopy")
    if lai is None or not np.isfinite(lai):
        return None
    return max(float(lai), LAI_TC_FLOOR)


def run(subzone: str | None = None,
        epw_filename: str | None = None,
        scenario: str = "hist_1995_2014",
        n_hours_limit: int = 0,
        ah_scale: float = 1.0,
        h_can_override: float | None = None,
        # ---- Night-warming sensitivity knobs (passed to copy_or_template_site_m) ----
        wall_cv: float = 1.8e6,
        roof_cv: float = 1.8e6,
        wall_lan_dry: float = 1.5,
        roof_lan_dry: float = 1.5,
        wall_emissivity: float = 0.95,
        roof_emissivity_imp: float = 0.95,
        ground_emissivity_imp: float = 0.95,
        tree_emissivity: float | None = None,
        wall_dz1: float | None = None,
        wall_dz2: float | None = None,
        lai_canyon_override: float | None = None,
        lai_tree_override: float | None = None,
        tbmax_override: float | None = None,
        # ---- Albedo overrides (cool-surface sensitivity) ----
        # Defaults: BCA SS530 cool wall (0.65), BCA Green Mark cool roof (0.45),
        # SG-typical paved (0.20). Override to test ultra-cool (e.g. 0.80/0.70).
        wall_albedo: float | None = None,
        roof_albedo_imp: float | None = None,
        ground_albedo_imp: float | None = None) -> None:
    """端到端跑 Step 3 的 Python 部分（不调 MATLAB）。

    Args:
        ah_scale: AH_canyon 倍数（0.0 = 关闭 AH；用于敏感性测试）
        h_can_override: 强制覆盖 site_params['building_height']['mean']（米）
                        若与原值不同，调用方需自行删 ViewFactor_SG_<safe>.mat
    """
    cfg.ensure_output_dirs()
    if subzone is None:
        subzone = cfg.TARGET_SUBZONES[0]
    safe = cfg.safe_name(subzone)       # MATLAB-side identifier
    tag = cfg.subzone_tag(subzone)      # outputs/ 路径用，带编号前缀

    # 1) 读 site_params 和 AH csv（都在 outputs/，用 tag 路径）
    site_params_path = cfg.UCM_INPUT_SUBZONE_DIR / tag / "site_params.json"
    if not site_params_path.exists():
        raise FileNotFoundError(f"先跑 step2 生成 {site_params_path}")
    with open(site_params_path, "r", encoding="utf-8") as f:
        site_params = json.load(f)

    # ---- Synthetic no_building synthesis (UBEM 2026-05-31) ----
    # If site_params has bh = 0 (no LC=2 pixels) but th > 0 (forested zone),
    # synthesize a minimal canyon:
    #   building_height = tree_h_raw + 0.3 m
    #   W_canyon = 100 m (default open-area canyon)
    #   W_roof per side = max(W_canyon/40, 1 m) = max(2.5, 1) = 2.5 m
    #   f_built = 2·W_roof / (W_canyon + 2·W_roof) = 5/105 ≈ 0.0476
    #   AH = 0 (no anthropogenic heat from synthetic phantom buildings)
    bh_raster = float(site_params.get("building_height", {}).get("mean") or 0.0)
    th_raster = float(site_params.get("tree_height", {}).get("mean_raw") or 0.0)
    synthetic_no_building = (bh_raster == 0 and th_raster > 0)
    if synthetic_no_building:
        SYNTH_W_CANYON = 100.0
        SYNTH_W_ROOF = max(SYNTH_W_CANYON / 40.0, 1.0)
        SYNTH_GAP = 0.3
        synth_bh = th_raster + SYNTH_GAP
        synth_f_built = 2.0 * SYNTH_W_ROOF / (SYNTH_W_CANYON + 2.0 * SYNTH_W_ROOF)
        synth_HoverW = synth_bh / SYNTH_W_CANYON
        synth_lambda_wall = 2.0 * synth_HoverW * (1.0 - synth_f_built)
        # tree morphology: r_tree from raster canopy_cover but use synth W_canyon
        f_tree_sub = float(site_params.get("shares", {}).get("tree_in_canyon") or 0.0)
        f_canyon_share = 1.0 - synth_f_built
        canopy_cover = min(f_tree_sub / f_canyon_share, 0.95) if f_canyon_share > 0 else 0.0
        r_tree = 0.25 * canopy_cover * SYNTH_W_CANYON
        # geometric clamps: fits canyon width, tree below building - 0.3
        max_r_for_canyon = SYNTH_W_CANYON / 4.0 - 0.2
        max_r_for_height = (synth_bh - SYNTH_GAP - 0.3) / 2.0  # crown_top ≤ bh-0.3, crown_bot ≥ 0.3
        r_tree = max(min(r_tree, max_r_for_canyon, max_r_for_height), 0.3)
        h_tree_center = max(th_raster - r_tree, 0.3 + r_tree)
        site_params["building_height"] = {
            "mean": synth_bh, "median": synth_bh, "std": 0.0,
            "max": synth_bh,
            "p99_clip_for_tree": synth_bh,
            "source": "SYNTHETIC for no-building zone (bh = th_raw + 0.3 m)",
        }
        shares = site_params.setdefault("shares", {})
        shares["building"] = synth_f_built
        shares["canyon"] = 1.0 - synth_f_built
        site_params["morphology_taihan"] = {
            "valid": True,
            "synthetic_no_building": True,
            "n_wall_pixels": 0,
            "A_grid_m2": float(site_params.get("subzone_area_m2", 0)),
            "lambda_wall": synth_lambda_wall,
            "dominant_orient_deg": 0.0,
            "H_over_W": synth_HoverW,
            "W_canyon_m": SYNTH_W_CANYON,
            "W_roof_m": SYNTH_W_ROOF,
            "r_tree_m": r_tree,
            "h_tree_to_crown_center_m": h_tree_center,
            "d_tree_m": SYNTH_W_CANYON / 4.0,
            "source": "synthesized: bh=th+0.3, W_canyon=100, "
                      "W_roof=max(W_can/40, 1), AH=0",
        }
        print(f"  [synth no_building] bh=0 raster → synth bh={synth_bh:.2f}m "
              f"(th={th_raster:.2f}+0.3); W_can={SYNTH_W_CANYON:.0f} W_roof={SYNTH_W_ROOF:.2f} "
              f"f_built={synth_f_built:.3f} λ_wall={synth_lambda_wall:.3f}; "
              f"r_tree={r_tree:.2f} h_center={h_tree_center:.2f}; AH will be zeroed")

    ah_csv_path = cfg.AH_TIMESERIES_DIR / f"{tag}_AH_W_per_m2_floor.csv"
    if not ah_csv_path.exists():
        if synthetic_no_building:
            ah_csv_path = None     # 不读 AH csv，下面 build_forcing_dict 跳过
        else:
            raise FileNotFoundError(f"先跑 step1 生成 {ah_csv_path}")

    # EPW 路径：优先用 subzone+scenario 自动解析；epw_filename 仅作 override
    if epw_filename is None:
        epw_path = cfg.resolve_epw_path(subzone, scenario)
    else:
        epw_candidates = [
            cfg.FORCING_EPW_DIR / epw_filename,
            *cfg.FORCING_EPW_DIR.glob(f"*/{epw_filename}"),
        ]
        epw_path = next((p for p in epw_candidates if p.exists()), None)
    if epw_path is None or not epw_path.exists():
        raise FileNotFoundError(f"未找到 EPW: {epw_path or epw_filename}")

    # synthetic_no_building 不做 TH shp override（合成几何就是最终结果）
    if synthetic_no_building:
        # synthetic zones 可能 LAI_grass=NaN（无 grass 像素），UT&C InputParameterCheck
        # 要求 ParVegGround.LAI > 0。用 LAI_tree 兜底；都没有则用 1.0
        lai = site_params.setdefault("LAI", {})
        import math as _math
        def _finite_or(v, default):
            try:
                fv = float(v)
                if _math.isnan(fv) or fv <= 0:
                    return default
                return fv
            except Exception:
                return default
        lai_tree = _finite_or(lai.get("tree_canopy"), 1.0)
        lai["canyon"]        = _finite_or(lai.get("canyon"), lai_tree)
        lai["canyon_legacy"] = _finite_or(lai.get("canyon_legacy"), lai_tree)
        lai["tree_canopy"]   = lai_tree
        lai["roof"]          = _finite_or(lai.get("roof"), lai_tree)
        print(f"  [synth no_building] LAI floor: canyon={lai['canyon']:.2f} "
              f"tree_canopy={lai['tree_canopy']:.2f} roof={lai['roof']:.2f}")

    # 用 TH shp 覆盖 site_params 里的 building height 统计（更准、更细分）
    # AH 仍用 geojson；这里只换 UT&C 用的 canyon geometry 高度
    # synthetic_no_building 跳过（合成几何就是 ground truth）
    try:
        if synthetic_no_building:
            raise RuntimeError("synthetic_no_building — skip TH shp override")
        import geopandas as _gpd
        sub_shp = _gpd.read_file(cfg.SUBZONE_SHP).to_crs(cfg.CRS_SVY21)
        sel = sub_shp[sub_shp["SUBZONE_N"] == subzone]
        if sel.empty:
            raise ValueError(f"subzone {subzone} not in shp")
        geom_sub = sel.geometry.iloc[0]
        th_all = _gpd.read_file(cfg.SG_BUILDING_SHP_TH)
        if th_all.crs is None or th_all.crs.to_epsg() != 3414:
            th_all = th_all.to_crs(cfg.CRS_SVY21)
        th_in = th_all[th_all.geometry.intersects(geom_sub)].copy()
        if len(th_in) > 0:
            # footprint-area-weighted height stats（更代表 canyon 实际几何）
            import numpy as _np
            h = th_in["height"].fillna(0).astype(float).to_numpy()
            a = th_in.geometry.area.to_numpy()
            valid = (h > 1.0) & (a > 0)
            if valid.sum() > 0:
                h = h[valid]; a = a[valid]
                h_mean = float((h * a).sum() / a.sum())
                h_median = float(_np.median(h))
                h_std = float(_np.sqrt(((h - h_mean) ** 2 * a).sum() / a.sum()))
                h_max = float(h.max())
                site_params["building_height"] = {
                    "mean":   h_mean,
                    "median": h_median,
                    "std":    h_std,
                    "max":    h_max,
                    "p99_clip_for_tree": float(_np.percentile(h, 99)),
                    "source": "SG_Building_SVY21_TH.shp",
                }
                print(f"  [OK] building height stats from TH shp: "
                      f"mean={h_mean:.1f}m, median={h_median:.1f}m, max={h_max:.1f}m "
                      f"(n={int(valid.sum())} bldgs)")
                # 同步 clamp 树冠 — 当 TH shp bh < step2-side bh 时，step2 算出的
                # crown_top 可能高于新 hcanyon，会让 GeometryCheck.m:73 fail
                # (BIDADARI/mid_ssp126 bug, 2026-05-30)。强制 crown_top ≤ hcanyon - 0.3 m
                # (与 step2 的 tree-below-building floor 对齐)。
                # 策略：最小改动 —— 保 r_tree 不变（canopy_cover 信息），只压 h_center；
                # 仅当 r 本身大到放不下时才缩 r。
                morph = site_params.get("morphology_taihan", {}) or {}
                if morph.get("valid"):
                    TREE_BELOW_BLDG_MIN_M = 0.3
                    CROWN_BOTTOM_MIN = 0.3
                    R_TREE_FLOOR = 0.3
                    r = float(morph.get("r_tree_m", 0.0))
                    hc = float(morph.get("h_tree_to_crown_center_m", 0.0))
                    crown_top = hc + r
                    max_crown_top = h_mean - TREE_BELOW_BLDG_MIN_M
                    if crown_top > max_crown_top and r > 0:
                        # 最大允许 hc（保 r 不变）= max_crown_top - r
                        hc_max = max_crown_top - r
                        hc_min = CROWN_BOTTOM_MIN + r
                        if hc_max >= hc_min:
                            # r 能放下：只压低 hc，不动 r
                            new_r = r
                            new_hc = hc_max
                            log_suffix = f"shifted h_center {hc:.2f}→{new_hc:.2f} (r kept)"
                        else:
                            # r 太大放不下 → 重算 r + hc 居中
                            new_r = max((max_crown_top - CROWN_BOTTOM_MIN) / 2.0,
                                        R_TREE_FLOOR)
                            new_hc = (max_crown_top + CROWN_BOTTOM_MIN) / 2.0
                            log_suffix = (f"shrank r_tree {r:.2f}→{new_r:.2f}, "
                                          f"h_center {hc:.2f}→{new_hc:.2f}")
                        morph["r_tree_m"] = new_r
                        morph["h_tree_to_crown_center_m"] = new_hc
                        morph["r_tree_shrunk_for_th_shp_override"] = (new_r < r - 1e-6)
                        morph["h_tree_shifted_for_th_shp_override"] = True
                        print(f"  [tree clamp] TH shp bh ({h_mean:.2f}m) "
                              f"< step2 crown_top ({crown_top:.2f}m); {log_suffix}")
                        site_params["morphology_taihan"] = morph
    except Exception as _e:
        if synthetic_no_building:
            print(f"  [TH-shp] skipped for synthetic_no_building zone")
        else:
            print(f"  [WARN] TH-shp height override failed, fallback to raster: {_e}")

    # ---- sensitivity overrides ----
    if h_can_override is not None:
        old_h = site_params["building_height"]["mean"]
        site_params["building_height"]["mean"] = float(h_can_override)
        print(f"  [SENSITIVITY] H_can override: {old_h:.2f} -> {h_can_override:.2f} m")

    print(f"[step3] subzone={subzone}, scenario={scenario}, epw={epw_path.name}")
    print(f"        building share={site_params['shares']['building']:.2%}, "
          f"mean H={site_params['building_height']['mean']:.1f} m")

    # 2) 构建 forcing dict + 写 .mat
    forcing = build_forcing_dict(epw_path, ah_csv_path, site_params)
    if ah_scale != 1.0:
        old_mean = float(forcing["AH_canyon"].mean())
        forcing["AH_canyon"] = (forcing["AH_canyon"] * float(ah_scale)).astype("float64")
        print(f"  [SENSITIVITY] AH scaled ×{ah_scale}: "
              f"mean {old_mean:.2f} → {forcing['AH_canyon'].mean():.2f} W/m² ground")
    forcing_mat_name = f"forcing_SG_{safe}_{scenario}.mat"
    forcing_mat_path = cfg.MATLAB_BRIDGE_DIR / forcing_mat_name
    write_forcing_mat(forcing, forcing_mat_path)
    print(f"  ✓ wrote {forcing_mat_path.name}  "
          f"({forcing_mat_path.stat().st_size/1024:.1f} KB)")
    print(f"    AH_canyon (ground): mean={forcing['AH_canyon'].mean():.2f}, "
          f"max={forcing['AH_canyon'].max():.2f}, "
          f"min={forcing['AH_canyon'].min():.2f} W/m² ground")

    # 3) 生成本地化 .m 文件（subzone-suffixed 避免并行运行冲突）
    cfg.MATLAB_BRIDGE_DIR.mkdir(parents=True, exist_ok=True)
    site_m = cfg.MATLAB_BRIDGE_DIR / f"Data_UEHM_site_SG_{safe}.m"
    forcing_m = cfg.MATLAB_BRIDGE_DIR / f"UEHMForcingData_SG_{safe}.m"
    comp_m = cfg.MATLAB_BRIDGE_DIR / "ComputationSG.m"
    run_m = cfg.MATLAB_BRIDGE_DIR / f"Run_{safe}_{scenario}.m"

    # Auto-pick tree LAI from site_params["LAI"]["tree_canopy"] unless
    # caller overrides.  Falls back to None (→ ZH default 5.0) if the
    # raster-derived value is missing.
    if lai_tree_override is None:
        lai_tree_override = urban_tree_lai_for(site_params=site_params)
        if lai_tree_override is not None:
            print(f"  [LAI_TC] from site_params['LAI']['tree_canopy'] "
                  f"= {lai_tree_override:.3f}  (floor {LAI_TC_FLOOR})")

    copy_or_template_site_m(
        site_params, site_m,
        wall_cv=wall_cv, roof_cv=roof_cv,
        wall_lan_dry=wall_lan_dry, roof_lan_dry=roof_lan_dry,
        wall_emissivity=wall_emissivity,
        roof_emissivity_imp=roof_emissivity_imp,
        ground_emissivity_imp=ground_emissivity_imp,
        tree_emissivity=tree_emissivity,
        wall_dz1=wall_dz1, wall_dz2=wall_dz2,
        lai_canyon_override=lai_canyon_override,
        lai_tree_override=lai_tree_override,
        # Albedo overrides (default None → keep copy_or_template_site_m's
        # BCA cool surface defaults of 0.65 wall / 0.45 roof).
        **({} if wall_albedo is None else {"wall_albedo": wall_albedo}),
        **({} if roof_albedo_imp is None else {"roof_albedo_imp": roof_albedo_imp}),
        **({} if ground_albedo_imp is None else {"ground_albedo_imp": ground_albedo_imp}),
    )
    # 几何变了时调用方负责删 ViewFactor_SG_<safe>.mat（并行下避免在 worker 内删）。
    # 见 run_parallel.run_parallel 的 invalidate_vf_cache 参数。
    # Zatm 必须 > H_canyon（GeometryCheck.m:55）
    H_can_for_zatm = float(site_params.get("building_height", {}).get("mean", 0.0))
    if h_can_override is not None:
        H_can_for_zatm = float(h_can_override)
    Zatm_m = max(60.0, H_can_for_zatm * 1.5)
    generate_uehm_forcing_sg(
        forcing_m,
        lat=forcing["__meta_location"]["latitude"],
        lon=forcing["__meta_location"]["longitude"],
        canyon_orient_deg=0.0,  # TODO: 从 WA 栅格估算主导朝向
        safe_tag=f"SG_{safe}",
        tbmax=(tbmax_override if tbmax_override is not None else 28.0),
        zatm=Zatm_m,
    )
    if Zatm_m > 60.0:
        print(f"  [Zatm] {Zatm_m:.1f} m (H_can={H_can_for_zatm:.1f} × 1.5)")
    if tbmax_override is not None:
        print(f"  [Tbmax override] {tbmax_override:.1f} °C "
              f"(default 26.0)")
    generate_computation_sg(comp_m)
    generate_run_driver(run_m, subzone, scenario, forcing_mat_name, n_hours_limit=n_hours_limit)

    print(f"  [OK] Data_UEHM_site_SG_{safe}.m  ({site_m.stat().st_size/1024:.1f} KB)")
    print(f"  [OK] UEHMForcingData_SG_{safe}.m ({forcing_m.stat().st_size/1024:.1f} KB)")
    print(f"  [OK] ComputationSG.m      ({comp_m.stat().st_size/1024:.1f} KB)")
    print(f"  [OK] Run_{safe}_{scenario}.m")

    print(f"\n-> Files staged in: {cfg.MATLAB_BRIDGE_DIR}")
    print(f"  Next: call `pipeline.step3_utc_downscale.run_utc_via_matlab_engine("
          f"'{subzone}', '{scenario}')` to execute UT&C.")


if __name__ == "__main__":
    run()
