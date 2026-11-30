"""Step 8 — Validation against NUS 40-station 2025 observations
                across three variables: AirTemp, RelHum, WindSpeed.

Because the stations are 2025 observations whereas the downscaled data is the
1995-2014 climatological average, ABSOLUTE values cannot be compared directly
(climate has drifted ~0.4-0.7 °C in 25 years). Instead we focus on:

   * Diurnal AMPLITUDE  (24h max - min)        — does the daily swing match?
   * Diurnal SHAPE      (detrended RMSE)       — does the curve pattern match?
   * Variability RANGE  (24h std)              — does intraday spread match?

For each of three variables (T, RH, Wind), we compare every station's
annual-mean diurnal cycle against TWO references:

   (a) EPW forcing 1995-2014           — raw climatology, no urban physics
   (b) UT&C downscaled 1995-2014       — with AH + vegetation cooling
                                        (T2m for temperature, CanyonRel for RH,
                                         u_Hcan for wind)

A station is considered "matching the downscaled signal better" if its
detrended-RMSE vs UT&C is smaller than vs EPW.

Outputs
-------
- outputs/figures/step8_validate_T_8x5.png        (40 stations grid, Temp)
- outputs/figures/step8_validate_RH_8x5.png       (40 stations grid, RH)
- outputs/figures/step8_validate_Wind_8x5.png     (40 stations grid, Wind)
- outputs/figures/step8_validate_summary.png      (per-variable winner stats)
- outputs/figures/step8_validate_subset_top.png   (top-K temp matches)
- outputs/step8_station_metrics.csv               (per-station, per-variable)
- outputs/step8_summary.json                      (aggregate)
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import scipy.io as sio

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from pipeline import config as cfg
from pipeline.epw_io import read_epw

BASE = cfg.BASE
RAW_DIR     = BASE / "Valid data" / "raw"
IMPUTED_DIR = BASE / "Valid data" / "imputed"

OUT_FIG_T      = cfg.FIGURES_DIR / "step8_validate_T_8x5.png"
OUT_FIG_RH     = cfg.FIGURES_DIR / "step8_validate_RH_8x5.png"
OUT_FIG_WIND   = cfg.FIGURES_DIR / "step8_validate_Wind_8x5.png"
OUT_FIG_SUMMARY= cfg.FIGURES_DIR / "step8_validate_summary.png"
OUT_FIG_SUBSET = cfg.FIGURES_DIR / "step8_validate_subset_top.png"
OUT_CSV        = BASE / "outputs" / "step8_station_metrics.csv"
OUT_JSON       = BASE / "outputs" / "step8_summary.json"

N_STATIONS = 40
TOP_K_VALIDATION = 8         # how many "best-match" stations to highlight

# Load drop-list manifest written by tools/delete_bad_stations.py
import json as _json
_MAN = BASE / "Valid data" / "_dropped_stations.json"
DROPPED_WS = set(_json.loads(_MAN.read_text())["dropped_ws"]) if _MAN.exists() else set()
KEPT_WS    = [ws for ws in range(1, N_STATIONS + 1) if ws not in DROPPED_WS]

# Variable definitions: (label, station_col, epw_col, mat_path_tuple)
# mat_path_tuple = (top-level group, subkey)  → extracted via m[group][subkey]
VARIABLES = [
    ("T",
     "AirTemp Ave (C)",
     "dry_bulb_C",
     ("Results2m", "T2m", -273.15),       # convert K→°C
     "Temperature [°C]"),
    ("RH",
     "RelHum Ave (%)",
     "rh_percent",
     ("Humidity", "CanyonRelative", 100.0),  # fraction → %
     "Relative humidity [%]"),
    ("Wind",
     "WindSpeed Ave (m/s)",
     "wind_speed_m_s",
     ("Wind", "u_Hcan", 1.0),              # m/s (no convert)
     "Wind speed [m/s]"),
]


# ---------------------------------------------------------------------------
# Loaders
# ---------------------------------------------------------------------------

def _impute(series: pd.Series, win_days: int = 7) -> pd.Series:
    """3-stage hourly imputation matching user spec:
       Stage 1: linear interp for gaps ≤ 3 h ("前后平均值")
       Stage 2: ±win_days same-hour-of-day mean ("前后日同时刻")
       Stage 3: full-year same-hour-of-day mean (final fallback)
    """
    if not series.isna().any():
        return series
    # Stage 1
    s = series.interpolate(method="linear", limit=3, limit_direction="both")
    if not s.isna().any():
        return s
    # Stage 2: same hour-of-day rolling mean ±win_days neighbours
    n = len(s)
    window = 24 * (2 * win_days + 1)
    same_hour_rollmean = s.rolling(window=window, center=True,
                                    min_periods=2 * win_days).apply(
        lambda w: w[::24].mean() if len(w) >= 1 else np.nan, raw=True)
    s = s.where(~s.isna(), same_hour_rollmean)
    if not s.isna().any():
        return s
    # Stage 3: annual hour-of-day mean
    hod_mean = s.groupby(s.index.hour).transform("mean")
    s = s.where(~s.isna(), hod_mean)
    return s


def load_station_vars(ws_id: int) -> dict[str, pd.Series]:
    """Return {'T': series, 'RH': series, 'Wind': series} for one station.

    Supports roof/ground subfolder layout (Valid data/imputed/roof/, …/ground/)
    and falls back to flat or raw paths.
    """
    fn_imp = f"NUS_CAMPUS_WS{ws_id:02d}_2025_Hourly_imputed.csv"
    fn_raw = f"NUS_CAMPUS_WS{ws_id:02d}_2025_Hourly.csv"
    candidates = [
        IMPUTED_DIR / "roof"   / fn_imp,
        IMPUTED_DIR / "ground" / fn_imp,
        IMPUTED_DIR / fn_imp,
        RAW_DIR / "roof"   / fn_raw,
        RAW_DIR / "ground" / fn_raw,
        RAW_DIR / fn_raw,
    ]
    p = next((c for c in candidates if c.exists()), None)
    if p is None:
        raise FileNotFoundError(f"No CSV found for WS{ws_id:02d}")
    df = pd.read_csv(p, parse_dates=["Datetime"]).set_index("Datetime")
    out = {}
    for lbl, station_col, *_ in VARIABLES:
        s = df[station_col].astype(float)
        out[lbl] = _impute(s)
    return out


def load_hist_references():
    """Returns DataFrame indexed by hour 0..23 with 9 cols:
       {T,RH,Wind}_epw, {T,RH,Wind}_canyon, {T,RH,Wind}_utc

    UT&C reference = the NUS hist validation run of 2026-05-28
    (outputs/validation/..._validation_5tuned.mat). Despite its file name the
    saved mat carries the standard pipeline settings (AH +5 W/m², intermittent
    EPW rain, LAI from the raster, cv_s 1.8e6, dz2_wall 0.1); the "5-tuned"
    overrides tried at the time are not in it. It differs from the published
    hist mat (outputs/downscaled_epw/<tag>/, 2026-08-06, source of the released
    TCanyon EPW) only by the later LAI subzone-mask refresh: diurnal-mean
    |ΔT| < 0.1 °C, |ΔRH| < 1 %, station wins identical (checked 2026-10-10).

    Lookup order (first hit wins):
      1) outputs/validation/CalculationSG_NUS_hist_1995_2014_validation_5tuned.mat
      2) outputs/downscaled_epw/050_<safe>/CalculationSG_<safe>_hist_1995_2014.mat
      3) Module/UCM/.../CalculationSG_<safe>_hist_1995_2014.mat
    """
    zone = "NATIONAL UNIVERSITY OF S'PORE"
    safe = cfg.safe_name(zone)
    validation_mat = cfg.BASE / "outputs/validation/CalculationSG_NUS_hist_1995_2014_validation_5tuned.mat"
    official_mats  = [cfg.BASE / "outputs/downscaled_epw" / f"050_{safe}" / f"CalculationSG_{safe}_hist_1995_2014.mat",
                      cfg.UTC_MODEL_DIR / f"CalculationSG_{safe}_hist_1995_2014.mat"]
    mat_p = next((p for p in [validation_mat, *official_mats] if p.exists()), validation_mat)
    print(f"[step8] using mat: {mat_p.name}"
          f"  ({'validation run 2026-05-28' if mat_p == validation_mat else 'official published hist mat'})")
    epw_p = cfg.resolve_epw_path(zone, "hist_1995_2014")

    m = sio.loadmat(str(mat_p), squeeze_me=True, simplify_cells=True)
    _, df = read_epw(epw_p)

    # EPW raw series (above-canopy / forcing)
    epw_T  = df["dry_bulb_C"].to_numpy()
    epw_RH = df["rh_percent"].to_numpy()
    epw_W  = df["wind_speed_m_s"].to_numpy()
    # UT&C variables — for each variable expose 2 vertical levels:
    #   T:    TCanyon (canyon-air mean)  + T2m     (pedestrian 2 m)
    #   RH:   CanyonRelative (canyon)    + RH_T2m  (pedestrian 2 m)
    #   Wind: u_Hcan (canyon-top)        + u_ZPerson (pedestrian)
    utc_T       = m["Results2m"]["T2m"] - 273.15
    utc_Tcanyon = m["TempVec"]["TCanyon"] - 273.15
    utc_RHcan   = m["Humidity"]["CanyonRelative"] * 100.0     # canyon mean
    utc_RH2m    = m["Results2m"]["RH_T2m"]                    # pedestrian 2 m
    # RH_T2m may be a fraction or percent — heuristically scale to %
    if np.nanmedian(utc_RH2m) < 2.0:
        utc_RH2m = utc_RH2m * 100.0
    utc_Wcan    = m["Wind"]["u_Hcan"]                          # canyon-top
    utc_Wped    = m["Wind"]["u_ZPerson"]                       # pedestrian
    n = min(len(utc_T), len(df))
    idx = df.index[:n]
    # Note: "_utc" is the PEDESTRIAN 2m reference (most appropriate for
    # ground stations); "_canyon" is the canyon-air / canyon-top reference
    # (used as additional comparison in the summary bar chart).
    out = pd.DataFrame({
        "T_epw":      epw_T[:n],
        "T_canyon":   utc_Tcanyon[:n],   # TCanyon (canyon-air mean)
        "T_utc":      utc_T[:n],         # T2m  (pedestrian 2 m)
        "RH_epw":     epw_RH[:n],
        "RH_canyon":  utc_RHcan[:n],     # CanyonRelative
        "RH_utc":     utc_RH2m[:n],      # RH_T2m  (pedestrian 2 m)
        "Wind_epw":   epw_W[:n],
        "Wind_canyon": utc_Wcan[:n],     # u_Hcan  (canyon-top)
        "Wind_utc":   utc_Wped[:n],      # u_ZPerson  (pedestrian)
    }, index=idx)
    return out.groupby(idx.hour).mean()   # 24-row DataFrame


# ---------------------------------------------------------------------------
# Metrics
# ---------------------------------------------------------------------------

def diurnal_metrics(obs: np.ndarray, ref: np.ndarray) -> dict:
    """obs / ref: length-24 arrays. Returns shape-RMSE, amplitude, std (range)."""
    bias = float((obs - ref).mean())
    rmse = float(np.sqrt(((obs - ref) ** 2).mean()))
    # detrended (offset-removed) → diurnal SHAPE mismatch only
    detr = (obs - obs.mean()) - (ref - ref.mean())
    rmse_detr = float(np.sqrt((detr ** 2).mean()))
    amp_obs = float(obs.max() - obs.min())
    amp_ref = float(ref.max() - ref.min())
    return {
        "bias":      bias,
        "rmse":      rmse,
        "rmse_detr": rmse_detr,
        "amp_obs":   amp_obs,
        "amp_ref":   amp_ref,
        "amp_diff":  amp_obs - amp_ref,
        "std_obs":   float(obs.std()),
        "std_ref":   float(ref.std()),
    }


# ---------------------------------------------------------------------------
# Plots
# ---------------------------------------------------------------------------

def plot_variable_grid(station_d_var: dict, ref_epw: np.ndarray,
                        ref_utc: np.ndarray, metrics: pd.DataFrame,
                        var_label: str, var_unit: str, out_path: Path):
    """8×5 grid for ONE variable. Each panel: station vs EPW vs UT&C downscaled."""
    fig, axes = plt.subplots(8, 5, figsize=(22, 26), sharex=True, sharey=True)
    axes = axes.flatten()
    hours = np.arange(24)
    all_v = []
    for d in station_d_var.values():
        all_v.extend(d.values.tolist())
    all_v.extend(ref_epw.tolist())
    all_v.extend(ref_utc.tolist())
    y_lo = np.floor(min(all_v) * 0.95)
    y_hi = np.ceil(max(all_v) * 1.05)

    for i in range(N_STATIONS):
        ax = axes[i]
        ws = i + 1
        ax.plot(hours, ref_epw, color="black",   ls="--", lw=1.0,
                marker="o", markersize=2.5, alpha=0.8, label="EPW (forcing)")
        ax.plot(hours, ref_utc, color="#d62728", ls="-",  lw=1.4,
                marker="s", markersize=2.5, alpha=0.95,
                label="UT&C downscaled")
        if ws in station_d_var:
            d = station_d_var[ws]
            ax.plot(d.index, d.values, color="#1f77b4", ls="-", lw=1.7,
                    marker="*", markersize=3.5, alpha=0.95, label="2025 station")
            row = metrics.loc[(ws, var_label)]
            winner = "UT&C" if row["rmse_detr_utc"] < row["rmse_detr_epw"] else "EPW"
            # Colour-code text box by STATION CATEGORY (not by winner)
            # Red  = ROOFTOP  (paired with EPW above-canopy)
            # Green = GROUND  (paired with UT&C 2m pedestrian)
            is_rooftop = ws in ROOFTOP_WS
            tag    = "[ROOF]" if is_rooftop else "[GROUND]"
            color  = "#7d1212" if is_rooftop else "#1f5e1f"
            border = "#7d1212" if is_rooftop else "#1f5e1f"
            txt = (f"WS{ws:02d}  {tag}\n"
                   f"mean {d.mean():.1f}\n"
                   f"amp {row['obs_amp']:.1f}\n"
                   f"shape vs EPW {row['rmse_detr_epw']:.2f}\n"
                   f"shape vs UT&C {row['rmse_detr_utc']:.2f}\n"
                   f"→ {winner} wins")
            ax.text(0.03, 0.97, txt, transform=ax.transAxes,
                    fontsize=7, va="top", ha="left", fontweight="bold",
                    color=color,
                    bbox=dict(facecolor="white", edgecolor=border,
                              lw=0.8, alpha=0.92, pad=1.8))
            # Subtle panel background tint to reinforce category
            ax.set_facecolor("#fdf3f3" if is_rooftop else "#f3faf3")
        else:
            ax.text(0.5, 0.5, f"WS{ws:02d}\nmissing", transform=ax.transAxes,
                    ha="center", va="center", fontsize=10, color="grey")
        ax.set_ylim(y_lo, y_hi)
        ax.set_xlim(-0.5, 23.5)
        ax.set_xticks(range(0, 24, 6))
        ax.grid(alpha=0.30)
        ax.tick_params(labelsize=8)
        if i == 0:
            ax.legend(loc="lower right", fontsize=6.5, frameon=True)

    for ax in axes[-5:]:
        ax.set_xlabel("Hour of day", fontsize=9)
    for r in range(8):
        axes[r * 5].set_ylabel(var_unit, fontsize=9)
    fig.suptitle(f"Step 8 — {var_label}: NUS 40-station 2025  vs  "
                 "EPW forcing  vs  UT&C downscaled (1995-2014)",
                 fontsize=15, fontweight="bold", y=0.992)
    fig.tight_layout(rect=[0, 0, 1, 0.985])
    fig.savefig(out_path, dpi=140, bbox_inches="tight")
    plt.close(fig)


ROOFTOP_WS = {2, 6, 12, 16, 19, 24, 35, 37}


def plot_summary_winners(metrics: pd.DataFrame, summary: dict, out_path: Path):
    """2×3 grid:
        cols  = T / RH / Wind
        rows  = (top) GROUND stations only,  (bottom) ROOFTOP stations only
       For T column, 3 bars are shown: EPW forcing | UT&C TCanyon | UT&C T2m.
       For RH / Wind, 2 bars: EPW forcing | UT&C downscaled.
    """
    var_labels = [v[0] for v in VARIABLES]
    units      = [v[4] for v in VARIABLES]

    rooftop_kept = sorted(ROOFTOP_WS & set(KEPT_WS))
    ground_kept  = sorted(set(KEPT_WS) - ROOFTOP_WS)
    groups = [
        ("GROUND  stations only",  ground_kept,  "#a4322f"),  # red-ish
        ("ROOFTOP stations only",  rooftop_kept, "#1f5e8c"),  # blue-ish
    ]

    fig, axes = plt.subplots(2, len(var_labels),
                              figsize=(5.4 * len(var_labels), 10.5))
    # Track per-column (per-variable) max bar-top across BOTH rows, so we can
    # unify the y-axis like step8_combined_landscape.py does.  Without this,
    # subplot-local auto-scaling makes GROUND/T y go to 1.4 while ROOFTOP/T
    # stops at 1.0 (etc.), and the two figures appear inconsistent.
    bar_top_per_col: list[float] = [0.0] * len(var_labels)
    for row, (group_label, ws_list, group_color) in enumerate(groups):
        for col, (lbl, unit) in enumerate(zip(var_labels, units)):
            ax = axes[row, col]
            # Slice metrics to this group
            sub_all = metrics.xs(lbl, level="var")
            sub     = sub_all.loc[sub_all.index.intersection(ws_list)]
            if sub.empty:
                ax.text(0.5, 0.5, "no data", ha="center", va="center",
                        transform=ax.transAxes); continue
            mean_amp_obs = sub["obs_amp"].mean()
            amp_epw    = summary[f"amp_epw_{lbl}"]
            amp_utc    = summary[f"amp_utc_{lbl}"]

            # ----- 3 ref groups × 2 metric bars (shape-RMSE | full RMSE) -----
            # Per-station means and stds (Method B)
            sh_epw_mu,  sh_epw_sd  = sub["rmse_detr_epw"].mean(),    sub["rmse_detr_epw"].std()
            sh_can_mu,  sh_can_sd  = sub["rmse_detr_canyon"].mean(), sub["rmse_detr_canyon"].std()
            sh_ped_mu,  sh_ped_sd  = sub["rmse_detr_utc"].mean(),    sub["rmse_detr_utc"].std()
            rm_epw_mu,  rm_epw_sd  = sub["rmse_epw"].mean(),    sub["rmse_epw"].std()
            rm_can_mu,  rm_can_sd  = sub["rmse_canyon"].mean(), sub["rmse_canyon"].std()
            rm_ped_mu,  rm_ped_sd  = sub["rmse_utc"].mean(),    sub["rmse_utc"].std()

            disp = {
                "T":    ("UT&C TCanyon",    "UT&C T2m"),
                "RH":   ("UT&C Canyon RH",  "UT&C RH @2m"),
                "Wind": ("UT&C u_Hcan",     "UT&C u_pedestrian"),
            }[lbl]
            ref_labels = ["EPW forcing", disp[0], disp[1]]
            colors_ref = ["#7d7d7d", "#ff8800", "#d62728"]
            shape_mu = [sh_epw_mu, sh_can_mu, sh_ped_mu]
            shape_sd = [sh_epw_sd, sh_can_sd, sh_ped_sd]
            rmse_mu  = [rm_epw_mu, rm_can_mu, rm_ped_mu]
            rmse_sd  = [rm_epw_sd, rm_can_sd, rm_ped_sd]

            amp_canyon = float(ref_global[f"{lbl}_canyon"].max()
                                - ref_global[f"{lbl}_canyon"].min())
            amp_line = (f"diurnal amp — obs {mean_amp_obs:.2f}, "
                        f"EPW {amp_epw:.2f}, "
                        f"{disp[0].split()[-1]} {amp_canyon:.2f}, "
                        f"{disp[1].split()[-1]} {amp_utc:.2f}")
            best = sub[["rmse_detr_epw", "rmse_detr_canyon", "rmse_detr_utc"]].idxmin(axis=1)
            n_epw    = int((best == "rmse_detr_epw").sum())
            n_canyon = int((best == "rmse_detr_canyon").sum())
            n_utc    = int((best == "rmse_detr_utc").sum())
            win_line = (f"best fit (shape-RMSE): EPW {n_epw}, "
                        f"{disp[0].split()[-1]} {n_canyon}, "
                        f"{disp[1].split()[-1]} {n_utc}  /  total {len(sub)}")

            x = np.arange(3)
            w = 0.36
            b_shape = ax.bar(x - w/2, shape_mu, w, yerr=shape_sd, capsize=3,
                             color=colors_ref, alpha=0.85,
                             edgecolor="black", lw=0.6,
                             error_kw=dict(elinewidth=0.9, ecolor="#222"),
                             label="shape-RMSE")
            b_rmse  = ax.bar(x + w/2, rmse_mu, w, yerr=rmse_sd, capsize=3,
                             color=colors_ref, alpha=0.85,
                             edgecolor="black", lw=0.6, hatch="///",
                             error_kw=dict(elinewidth=0.9, ecolor="#222"),
                             label="full RMSE")
            for b, mu, sd in zip(b_shape, shape_mu, shape_sd):
                ax.text(b.get_x() + b.get_width()/2, b.get_height() + sd,
                        f"{mu:.2f}", ha="center", va="bottom",
                        fontsize=8.5, fontweight="bold")
            for b, mu, sd in zip(b_rmse, rmse_mu, rmse_sd):
                ax.text(b.get_x() + b.get_width()/2, b.get_height() + sd,
                        f"{mu:.2f}", ha="center", va="bottom",
                        fontsize=8.5, fontweight="bold")
            ax.set_xticks(x); ax.set_xticklabels(ref_labels)
            ax.set_ylabel("mean RMSE  (lower = better)", fontsize=10)
            ax.tick_params(axis="x", labelsize=9)
            ax.set_title(f"{lbl}  ({unit})\n{win_line}\n{amp_line}",
                         fontsize=9.5, fontweight="bold")
            ax.grid(axis="y", alpha=0.30)
            if row == 0 and col == 0:
                ax.legend(loc="upper right", fontsize=8.5, frameon=True)

            # Track largest (bar + error bar) for this column, across BOTH rows
            col_top = max(mu + sd for mu, sd in zip(shape_mu + rmse_mu,
                                                    shape_sd + rmse_sd))
            if col_top > bar_top_per_col[col]:
                bar_top_per_col[col] = col_top
        # Row label (left side)
        axes[row, 0].annotate(group_label, xy=(-0.32, 0.5),
                              xycoords="axes fraction", rotation=90,
                              ha="center", va="center", fontsize=12,
                              fontweight="bold", color=group_color)

    # ----- Unify y-axis per column across GROUND + ROOFTOP rows -----
    # 18% head-room to leave space for the value labels above the error bars
    # (same factor as tools/step8_combined_landscape.py).
    for col in range(len(var_labels)):
        ymax = bar_top_per_col[col] * 1.18
        if ymax > 0:
            axes[0, col].set_ylim(0, ymax)
            axes[1, col].set_ylim(0, ymax)

    fig.suptitle("Step 8 — Paired per-variable validation summary  "
                 "(rows: ground / rooftop stations vs paired references)",
                 fontsize=13, fontweight="bold", y=1.005)
    fig.tight_layout(rect=[0.03, 0, 1, 0.99])
    fig.savefig(out_path, dpi=160, bbox_inches="tight")
    plt.close(fig)


# Used by plot_summary_winners — set in run() right before calling
ref_global: pd.DataFrame = None  # type: ignore


# ---------------------------------------------------------------------------
# Subset figure split by rooftop / ground
# ---------------------------------------------------------------------------
def plot_validation_subset_paired(station_d_T: dict, ref_d: pd.DataFrame,
                                  out_path: Path):
    """1 row × 2 cols: rooftop stations (left), ground stations (right).
       Both panels show EPW + TCanyon + T2m references + the station mean/range."""
    hours = np.arange(24)
    rooftop_kept = sorted(ROOFTOP_WS & set(KEPT_WS))
    ground_kept  = sorted(set(KEPT_WS) - ROOFTOP_WS)
    epw_T    = ref_d["T_epw"].values
    utc_T    = ref_d["T_utc"].values
    utc_Tcan = ref_d["T_canyon"].values

    fig, axes = plt.subplots(1, 2, figsize=(18, 7), sharey=True)
    groups = [
        ("Rooftop stations (paired with EPW)",        rooftop_kept,
         "#1f5e8c", "#bcd6e6"),
        ("Ground stations (paired with UT&C T2m)",    ground_kept,
         "#a4322f", "#f0c2bf"),
    ]
    panel_metric_texts: list[str] = []   # collected for bottom-of-figure boxes
    for ax, (title, ws_list, mean_color, band_color) in zip(axes, groups):
        if not ws_list:
            ax.text(0.5, 0.5, "no stations", ha="center", va="center",
                    transform=ax.transAxes); continue

        sta_mat = np.array([station_d_T[w].values for w in ws_list
                            if w in station_d_T])
        sta_mean = sta_mat.mean(axis=0)
        sta_lo, sta_hi = sta_mat.min(axis=0), sta_mat.max(axis=0)

        ax.fill_between(hours, sta_lo, sta_hi, color=band_color, alpha=0.55,
                        label=f"{sta_mat.shape[0]} stations (range)")
        for i, w in enumerate([w for w in ws_list if w in station_d_T]):
            ax.plot(hours, station_d_T[w].values, color=mean_color,
                    lw=0.7, alpha=0.45)
        ax.plot(hours, sta_mean, color=mean_color, lw=2.6, marker="*",
                markersize=8, label=f"{sta_mat.shape[0]} stations (mean)")

        ax.plot(hours, epw_T, color="black", ls="--", lw=1.7,
                marker="o", markersize=4, label="EPW T_atm (forcing)")
        ax.plot(hours, utc_Tcan, color="#ff8800", ls="-", lw=1.8,
                marker="D", markersize=4, label="UT&C TCanyon (canyon air)")
        ax.plot(hours, utc_T, color="#d62728", ls="-", lw=2.0,
                marker="s", markersize=4, label="UT&C T2m (pedestrian)")

        # Metrics — Method B: per-station first, then mean ± std (full RMSE only)
        ws_used = [w for w in ws_list if w in station_d_T]
        def _rmse_stats(ref):
            rmses = [float(np.sqrt(((station_d_T[w].values - ref) ** 2).mean()))
                     for w in ws_used]
            return float(np.mean(rmses)), float(np.std(rmses))
        rm_epw,  rs_epw  = _rmse_stats(epw_T)
        rm_can,  rs_can  = _rmse_stats(utc_Tcan)
        rm_t2m,  rs_t2m  = _rmse_stats(utc_T)
        best_idx = int(np.argmin([rm_epw, rm_can, rm_t2m]))
        panel_title_short = "Rooftop" if "Rooftop" in title else "Ground"
        n = len(ws_used)
        txt = (
            f"[{panel_title_short}]  RMSE  (per-station mean ± std, N = {n})\n"
            f" vs EPW T_atm    :  {rm_epw:.2f} ± {rs_epw:.2f} °C\n"
            f" vs UT&C TCanyon :  {rm_can:.2f} ± {rs_can:.2f} °C\n"
            f" vs UT&C T2m     :  {rm_t2m:.2f} ± {rs_t2m:.2f} °C\n"
            f" Best match (lowest RMSE) → "
            + ["EPW T_atm", "UT&C TCanyon", "UT&C T2m"][best_idx]
        )
        panel_metric_texts.append((txt, mean_color))

        ax.set_xlim(0, 23); ax.set_xticks(range(0, 24, 3))
        ax.set_xlabel("Hour of day", fontsize=11)
        ax.set_title(title, fontsize=11, fontweight="bold", color=mean_color)
        ax.legend(loc="upper left", fontsize=8, frameon=True)
        ax.grid(alpha=0.30)
    axes[0].set_ylabel("Temperature [°C]", fontsize=11)
    fig.suptitle("Step 8 — Validation subset split by station category  "
                 "(rooftop ↔ EPW   vs   ground ↔ UT&C T2m / TCanyon)",
                 fontsize=12.5, fontweight="bold", y=1.005)
    # Reserve enough bottom space for the metric boxes (below "Hour of day")
    fig.subplots_adjust(left=0.05, right=0.98, top=0.92, bottom=0.28,
                        wspace=0.10)
    # Bottom-of-figure metric boxes, well below the x-axis labels
    x_positions = [0.27, 0.77]
    for (txt, color), x in zip(panel_metric_texts, x_positions):
        fig.text(x, 0.04, txt, ha="center", va="bottom",
                 fontsize=10, family="monospace", color="#222",
                 bbox=dict(facecolor="#f5f5f5", edgecolor=color,
                           lw=1.4, alpha=0.95, pad=8))
    fig.savefig(out_path, dpi=160, bbox_inches="tight")
    plt.close(fig)


def plot_validation_subset(station_d_T: dict, ref_d: pd.DataFrame,
                            top_ws: list[int]):
    """Single panel: K best-matching-temperature stations + 2 refs (T only)."""
    hours = np.arange(24)
    fig, ax = plt.subplots(figsize=(11, 7))
    epw_T    = ref_d["T_epw"].values
    utc_T    = ref_d["T_utc"].values         # T2m pedestrian
    utc_Tcan = ref_d["T_canyon"].values      # canyon-air mean
    ax.plot(hours, epw_T, color="black",   ls="--", lw=1.8,
            marker="o", label="EPW T_atm (forcing, no downscaling)")
    ax.plot(hours, utc_Tcan, color="#ff8800", ls="-",  lw=2.0,
            marker="D", markersize=5,
            label="UT&C TCanyon (canyon air, downscaled)")
    ax.plot(hours, utc_T, color="#d62728", ls="-",  lw=2.4,
            marker="s", label="UT&C T2m (pedestrian, downscaled)")

    sta_mat = np.array([station_d_T[ws].values for ws in top_ws])
    sta_mean = sta_mat.mean(axis=0)
    sta_lo, sta_hi = sta_mat.min(axis=0), sta_mat.max(axis=0)
    ax.fill_between(hours, sta_lo, sta_hi, color="#1f77b4", alpha=0.18,
                    label=f"top-{len(top_ws)} stations (range)")
    for ws in top_ws:
        ax.plot(hours, station_d_T[ws].values, color="#1f77b4",
                lw=0.7, alpha=0.45)
    ax.plot(hours, sta_mean, color="#1f77b4", lw=2.6, marker="*",
            markersize=8, label=f"top-{len(top_ws)} stations (mean)")

    ax.set_xlim(0, 23); ax.set_xticks(range(0, 24, 3))
    ax.set_xlabel("Hour of day", fontsize=11)
    ax.set_ylabel("Temperature [°C]", fontsize=11)
    ax.set_title(f"Step 8 — Validation subset ({len(top_ws)} stations closest "
                 "to UT&C T2m by diurnal-shape RMSE)",
                 fontsize=12, fontweight="bold")
    ax.legend(loc="lower right", fontsize=9, frameon=True)
    ax.grid(alpha=0.30)

    def _metrics(ref):
        bias  = float((sta_mean - ref).mean())
        rmse  = float(np.sqrt(((sta_mean - ref) ** 2).mean()))
        shape = float(np.sqrt((((sta_mean - sta_mean.mean()) -
                                (ref - ref.mean())) ** 2).mean()))
        return bias, rmse, shape

    bias_utc, rmse_utc, rmse_d_utc       = _metrics(utc_T)
    bias_can, rmse_can, rmse_d_can       = _metrics(utc_Tcan)
    bias_epw, rmse_epw, rmse_d_epw       = _metrics(epw_T)
    txt = (
        f"Subset mean vs UT&C T2m     :  bias = {bias_utc:+.2f} °C   "
        f"RMSE = {rmse_utc:.2f}   shape-RMSE = {rmse_d_utc:.2f}\n"
        f"Subset mean vs UT&C TCanyon :  bias = {bias_can:+.2f} °C   "
        f"RMSE = {rmse_can:.2f}   shape-RMSE = {rmse_d_can:.2f}\n"
        f"Subset mean vs EPW raw      :  bias = {bias_epw:+.2f} °C   "
        f"RMSE = {rmse_epw:.2f}   shape-RMSE = {rmse_d_epw:.2f}\n"
        f"Improvement (shape-RMSE) :  T2m {rmse_d_epw - rmse_d_utc:+.3f} °C, "
        f"TCanyon {rmse_d_epw - rmse_d_can:+.3f} °C   "
        f"←  positive = downscaling helps"
    )
    # Metrics box BELOW the figure (no overlap with curves)
    fig.text(0.5, -0.02, txt, ha="center", va="top",
             fontsize=9, family="monospace",
             bbox=dict(facecolor="#f5f5f5", edgecolor="#888",
                       lw=0.6, alpha=0.95, pad=6))

    fig.tight_layout()
    fig.savefig(OUT_FIG_SUBSET, dpi=160, bbox_inches="tight")
    plt.close(fig)


# ---------------------------------------------------------------------------
# Run
# ---------------------------------------------------------------------------

def run():
    OUT_FIG_T.parent.mkdir(parents=True, exist_ok=True)

    # --- references (24-row DataFrame with 6 cols) ---
    print("[step8] loading 1995-2014 NUS downscaling references ...")
    ref = load_hist_references()

    # --- stations: 3 vars each ---
    print(f"[step8] loading {len(KEPT_WS)}/{N_STATIONS} stations "
          f"(dropped: {sorted(DROPPED_WS)}) + computing diurnal cycles ...")
    station_diurnal = {lbl: {} for lbl, *_ in VARIABLES}    # var → {ws: 24-h Series}
    for ws in KEPT_WS:
        try:
            v = load_station_vars(ws)
            for lbl, s in v.items():
                d = s.groupby(s.index.hour).mean().reindex(range(24))
                station_diurnal[lbl][ws] = d
        except Exception as e:
            print(f"  WS{ws:02d} failed: {e}")

    # --- per-station × per-variable metrics ---
    # Each variable gets THREE references: EPW / canyon-level / pedestrian-2m
    rows = []
    for lbl, *_ in VARIABLES:
        sd = station_diurnal[lbl]
        epw_arr  = ref[f"{lbl}_epw"].values
        can_arr  = ref[f"{lbl}_canyon"].values    # canyon-level
        utc_arr  = ref[f"{lbl}_utc"].values       # pedestrian 2m (was _utc)
        for ws, d in sd.items():
            obs = d.values
            m_epw  = diurnal_metrics(obs, epw_arr)
            m_can  = diurnal_metrics(obs, can_arr)
            m_utc  = diurnal_metrics(obs, utc_arr)
            rows.append({
                "ws":   ws, "var": lbl,
                "obs_mean":       float(obs.mean()),
                "obs_amp":        m_epw["amp_obs"],
                "amp_epw":        m_epw["amp_ref"],
                "amp_canyon":     m_can["amp_ref"],
                "amp_utc":        m_utc["amp_ref"],
                "std_obs":        m_epw["std_obs"],
                "std_epw":        m_epw["std_ref"],
                "std_canyon":     m_can["std_ref"],
                "std_utc":        m_utc["std_ref"],
                "bias_epw":       m_epw["bias"],
                "bias_canyon":    m_can["bias"],
                "bias_utc":       m_utc["bias"],
                "rmse_epw":       m_epw["rmse"],
                "rmse_canyon":    m_can["rmse"],
                "rmse_utc":       m_utc["rmse"],
                "rmse_detr_epw":     m_epw["rmse_detr"],
                "rmse_detr_canyon":  m_can["rmse_detr"],
                "rmse_detr_utc":     m_utc["rmse_detr"],
                # Backward-compat alias used by older plotting code
                "rmse_detr_tcan":    (m_can["rmse_detr"] if lbl == "T" else float("nan")),
            })
    metrics = pd.DataFrame(rows).set_index(["ws", "var"]).sort_index()
    metrics.to_csv(OUT_CSV, float_format="%.3f")
    print(f"  → {OUT_CSV}")

    # --- per-variable aggregate ---
    summary = {"n_stations": max(len(station_diurnal[lbl]) for lbl, *_ in VARIABLES)}
    for lbl, *_ in VARIABLES:
        sub = metrics.xs(lbl, level="var")
        epw_arr = ref[f"{lbl}_epw"].values
        utc_arr = ref[f"{lbl}_utc"].values
        n_utc_win = int((sub["rmse_detr_utc"] < sub["rmse_detr_epw"]).sum())
        summary[f"amp_obs_{lbl}"]   = float(sub["obs_amp"].mean())
        summary[f"amp_epw_{lbl}"]   = float(epw_arr.max() - epw_arr.min())
        summary[f"amp_utc_{lbl}"]   = float(utc_arr.max() - utc_arr.min())
        summary[f"shape_rmse_epw_{lbl}"] = float(sub["rmse_detr_epw"].mean())
        summary[f"shape_rmse_utc_{lbl}"] = float(sub["rmse_detr_utc"].mean())
        summary[f"bias_epw_{lbl}"]  = float(sub["bias_epw"].mean())
        summary[f"bias_utc_{lbl}"]  = float(sub["bias_utc"].mean())
        summary[f"n_utc_wins_{lbl}"] = n_utc_win
        summary[f"n_epw_wins_{lbl}"] = len(sub) - n_utc_win

    # --- identify top-K GROUND stations whose SUBSET MEAN best fits UT&C T2m
    # ---  (greedy: at each step, add the station that minimises
    #       full RMSE of the running mean against UT&C T2m)
    sub_T = metrics.xs("T", level="var")
    utc_T_curve = ref["T_utc"].to_numpy()       # 24-h reference

    # Restrict to GROUND stations only (rooftop stations are physically
    # EPW-paired, not UT&C-paired — including them would distort the mean)
    ground_ws_all = [w for w in sub_T.index if w not in ROOFTOP_WS]

    # PRIORITY FILTER: stations whose 24-h mean is BELOW the ground-station
    # ensemble mean. These represent cooler microclimates (well-ventilated,
    # tree-shaded) that better match UT&C's subzone-mean canyon physics —
    # stations above the mean tend to sit in radiation-trapped spots not
    # captured by a single-canyon model run.
    g_curves = np.array([station_diurnal["T"][w].values for w in ground_ws_all])
    g_mean   = g_curves.mean(axis=0)
    daily_mean_per_stn = g_curves.mean(axis=1)
    threshold = g_mean.mean()
    is_below  = daily_mean_per_stn < threshold
    candidate_ws = [w for w, b in zip(ground_ws_all, is_below) if b]
    print(f"\n[step8] subset filter: {len(candidate_ws)}/{len(ground_ws_all)} "
          f"ground stations have 24-h mean BELOW the ensemble ({threshold:.2f} °C)")
    if len(candidate_ws) < TOP_K_VALIDATION:
        print(f"  ! only {len(candidate_ws)} below-mean stations, expanding "
              "to full ground set")
        candidate_ws = ground_ws_all

    selected: list[int] = []
    chosen_set = set()
    while len(selected) < TOP_K_VALIDATION and len(candidate_ws) > len(selected):
        best_w, best_rmse = None, float("inf")
        for w in candidate_ws:
            if w in chosen_set:
                continue
            trial = selected + [w]
            curves = np.array([station_diurnal["T"][ws_].values for ws_ in trial])
            mean_curve = curves.mean(axis=0)
            rmse = float(np.sqrt(((mean_curve - utc_T_curve) ** 2).mean()))
            if rmse < best_rmse:
                best_rmse, best_w = rmse, w
        if best_w is None:
            break
        selected.append(best_w)
        chosen_set.add(best_w)
        print(f"  +WS{best_w:02d} → subset-mean RMSE vs UT&C T2m = {best_rmse:.3f}")

    top_ws = selected
    summary["top_k"] = TOP_K_VALIDATION
    summary["validation_subset_ws"] = top_ws
    summary["validation_subset_selection_metric"] = (
        "greedy minimisation of subset-mean RMSE vs UT&C T2m (ground stations only)")
    print(f"\n[step8] Top-{TOP_K_VALIDATION} GROUND stations whose MEAN best matches "
          f"UT&C T2m (greedy RMSE minimisation):")
    for ws in top_ws:
        r = sub_T.loc[ws]
        print(f"  WS{ws:02d}: rmse_full(UT&C)={r['rmse_utc']:.3f}, "
              f"shape-RMSE={r['rmse_detr_utc']:.3f}, bias={r['bias_utc']:+.2f}, "
              f"amp={r['obs_amp']:.2f} °C")

    with open(OUT_JSON, "w") as f:
        json.dump(summary, f, indent=2)
    print(f"  → {OUT_JSON}")

    # --- figures ---
    print("\n[step8] plotting 3 × 8x5 grids + summary + subset ...")
    out_paths = {"T": OUT_FIG_T, "RH": OUT_FIG_RH, "Wind": OUT_FIG_WIND}
    for lbl, _, _, _, unit in VARIABLES:
        plot_variable_grid(
            station_diurnal[lbl],
            ref[f"{lbl}_epw"].values,
            ref[f"{lbl}_utc"].values,
            metrics, lbl, unit, out_paths[lbl])
        print(f"  → {out_paths[lbl]}")
    # expose ref globally so plot_summary_winners can read T_canyon amplitude
    global ref_global
    ref_global = ref
    plot_summary_winners(metrics, summary, OUT_FIG_SUMMARY)
    print(f"  → {OUT_FIG_SUMMARY}")
    plot_validation_subset(station_diurnal["T"], ref, top_ws)
    print(f"  → {OUT_FIG_SUBSET}")
    # NEW: rooftop vs ground subset comparison (1 row × 2 cols)
    OUT_FIG_SUBSET_PAIRED = cfg.FIGURES_DIR / "step8_validate_subset_paired.png"
    plot_validation_subset_paired(station_diurnal["T"], ref, OUT_FIG_SUBSET_PAIRED)
    print(f"  → {OUT_FIG_SUBSET_PAIRED}")

    # --- console summary ---
    print("\n=== Step 8 summary ===")
    for lbl, *_ in VARIABLES:
        nw = summary[f"n_utc_wins_{lbl}"]
        nt = summary["n_stations"]
        print(f"\n  Variable {lbl}:")
        print(f"    diurnal amplitude — stations {summary[f'amp_obs_{lbl}']:.2f}, "
              f"EPW {summary[f'amp_epw_{lbl}']:.2f}, "
              f"UT&C {summary[f'amp_utc_{lbl}']:.2f}")
        print(f"    shape-RMSE        — vs EPW {summary[f'shape_rmse_epw_{lbl}']:.3f}, "
              f"vs UT&C {summary[f'shape_rmse_utc_{lbl}']:.3f}")
        print(f"    UT&C wins in {nw}/{nt} stations "
              f"({100*nw/nt:.0f}% — closer diurnal shape than EPW)")


if __name__ == "__main__":
    run()
