"""Step 2 — UCM 栅格预处理。

任务：
1) 将 6 个 1m tif + 10m LAI 裁剪到 subzone 范围（+缓冲），全部对齐到同一 1m 网格
2) LAI 10m → 1m（双线性重采样）
3) 构建 subzone 内的 building mask、tree mask、roof_greening mask
4) 已知限制 #1：把高于建筑的树冠 clip 到对应位置的建筑高
5) 与建筑重合的植被算作"屋顶绿化"
6) 计算 UT&C 所需的若干 site parameters（覆盖率、平均建筑高、LAI 等）

输入：cfg.UCM_INPUT_DIR 下的 7 个 tif + SG_Subzone shp
输出：outputs/ucm_input_subzone/<SUBZONE>/
         {LC, DSM, DEM, CDSM, WH, WA, LAI, building_mask, tree_mask, roof_greening_mask}_1m.tif
         site_params.json
       outputs/figures/step2_<SUBZONE>_maps.png

LC 编码（SOLWEIG/UMEP 标准）：
    1=Paved, 2=Building, 3=Evergreen, 4=Deciduous, 5=Grass, 6=Bare soil, 7=Water
DEPOT ROAD 实测仅有 1/2/5 三类。
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Dict, Optional, Tuple

import geopandas as gpd
import matplotlib as mpl
import matplotlib.pyplot as plt
import numpy as np
import rasterio
from rasterio.enums import Resampling
from rasterio.features import rasterize
from rasterio.transform import from_bounds as transform_from_bounds
from rasterio.warp import reproject
from rasterio.windows import from_bounds as window_from_bounds

from . import config as cfg

# typing helper for plot_maps signature
try:
    from typing import Tuple
except ImportError:
    Tuple = tuple  # type: ignore

# LC 编码（SOLWEIG 标准）
LC_PAVED = 1
LC_BUILDING = 2
LC_EVERGREEN = 3
LC_DECIDUOUS = 4
LC_GRASS = 5
LC_BARE = 6
LC_WATER = 7

# 1m tif 文件名（不带前缀和扩展名）
RASTER_NAMES_1M = ["LC", "DSM", "DEM", "CDSM", "WH", "WA"]


# ---------------------------------------------------------------------------
# 工具
# ---------------------------------------------------------------------------

def _safe_name(s: str) -> str:
    """outputs/ 路径用的 subzone 命名 — 带 <NNN> 编号前缀。"""
    return cfg.subzone_tag(s)


def _aligned_window_bounds(src: rasterio.DatasetReader,
                           bounds: Tuple[float, float, float, float],
                           res: float = 1.0) -> Tuple[Tuple[float, float, float, float], rasterio.windows.Window]:
    """把 bounds 对齐到栅格的像元边界（以 src 的原点和 res 为基准）。

    返回 (aligned_bounds, window)。aligned_bounds 是真正像元对齐后的范围。
    """
    left_b, bottom_b, right_b, top_b = bounds
    transform = src.transform
    origin_x = transform.c
    origin_y = transform.f
    # 向外扩到最近的 res 整数倍
    left = origin_x + np.floor((left_b - origin_x) / res) * res
    right = origin_x + np.ceil((right_b - origin_x) / res) * res
    top = origin_y - np.floor((origin_y - top_b) / res) * res
    bottom = origin_y - np.ceil((origin_y - bottom_b) / res) * res
    aligned = (left, bottom, right, top)
    win = window_from_bounds(*aligned, transform=transform)
    return aligned, win


def _make_target_transform(bounds: Tuple[float, float, float, float], res: float = 1.0):
    """根据 aligned bounds 创建目标 1m 网格的仿射变换。"""
    left, bottom, right, top = bounds
    width = int(round((right - left) / res))
    height = int(round((top - bottom) / res))
    transform = transform_from_bounds(left, bottom, right, top, width, height)
    return transform, width, height


# ---------------------------------------------------------------------------
# 1) 裁剪 & 对齐
# ---------------------------------------------------------------------------

def clip_and_align_rasters(subzone_name: str, buffer_m: float = 50.0
                           ) -> Tuple[Path, Dict[str, np.ndarray], Dict]:
    """裁剪并对齐 6 个 1m tif + LAI 到 subzone 范围。

    返回 (output_dir, arrays_dict, profile_info)
    """
    cfg.ensure_output_dirs()
    out_dir = cfg.UCM_INPUT_SUBZONE_DIR / _safe_name(subzone_name)
    out_dir.mkdir(parents=True, exist_ok=True)

    # subzone bounds
    sub = gpd.read_file(cfg.SUBZONE_SHP).to_crs(cfg.CRS_SVY21)
    sel = sub[sub["SUBZONE_N"] == subzone_name]
    if sel.empty:
        raise ValueError(f"subzone '{subzone_name}' not found")
    sub_geom = sel.geometry.iloc[0]
    b = sel.total_bounds
    bounds_buf = (b[0] - buffer_m, b[1] - buffer_m, b[2] + buffer_m, b[3] + buffer_m)

    # 用第一个 1m tif 决定网格对齐
    ref_path = cfg.UCM_INPUT_DIR / f"SUB_SG_Polygon_{RASTER_NAMES_1M[0]}_1m.tif"
    with rasterio.open(ref_path) as ref:
        aligned_bounds, _ = _aligned_window_bounds(ref, bounds_buf, res=1.0)

    target_transform, width, height = _make_target_transform(aligned_bounds, res=1.0)
    print(f"  [step2] {subzone_name} target grid: {width}×{height} px, "
          f"bounds={aligned_bounds}")

    base_profile = dict(
        driver="GTiff",
        dtype="float32",
        count=1,
        width=width,
        height=height,
        transform=target_transform,
        crs=cfg.CRS_SVY21,
        compress="lzw",
    )

    arrays: Dict[str, np.ndarray] = {}

    # 6 个 1m tif：直接窗口读
    for name in RASTER_NAMES_1M:
        src_path = cfg.UCM_INPUT_DIR / f"SUB_SG_Polygon_{name}_1m.tif"
        with rasterio.open(src_path) as src:
            win = window_from_bounds(*aligned_bounds, transform=src.transform)
            arr = src.read(1, window=win, boundless=True, fill_value=np.nan).astype("float32")
            # 标准化 nodata 为 nan
            nd = src.nodata
            if nd is not None and not np.isnan(nd):
                arr = np.where(arr == nd, np.nan, arr)
            # 大幅 sentinel（如 -3.4e38）也归 nan
            arr = np.where(arr < -1e30, np.nan, arr)
            # LC 不允许 nan，回填 0
            if name == "LC":
                arr = np.nan_to_num(arr, nan=0.0)
        arrays[name] = arr

        prof = dict(base_profile)
        if name == "LC":
            prof["dtype"] = "uint8"
            data_out = arr.astype("uint8")
        else:
            prof["nodata"] = float("nan")
            data_out = arr
        with rasterio.open(out_dir / f"{name}_1m.tif", "w", **prof) as dst:
            dst.write(data_out, 1)

    # LAI: 10m → 1m bilinear
    lai_src_path = cfg.UCM_INPUT_DIR / "SG_LAI_SVY21_10m.tif"
    with rasterio.open(lai_src_path) as lai_src:
        lai_1m = np.zeros((height, width), dtype="float32")
        reproject(
            source=rasterio.band(lai_src, 1),
            destination=lai_1m,
            src_transform=lai_src.transform,
            src_crs=lai_src.crs,
            src_nodata=lai_src.nodata,
            dst_transform=target_transform,
            dst_crs=cfg.CRS_SVY21,
            dst_nodata=np.nan,
            resampling=Resampling.bilinear,
        )
        # LAI 的 nodata 是 6.0（异常约定），任何 >=5.99 视作无效（真实 LAI 一般 ≤5.94）
        lai_1m = np.where(lai_1m >= 5.99, np.nan, lai_1m)
        # 任何负值也无效
        lai_1m = np.where(lai_1m < 0, np.nan, lai_1m)
    arrays["LAI"] = lai_1m
    # NOTE: LAI_1m.tif saved BELOW after subzone mask is built (so we can apply
    # the polygon mask before writing — otherwise the bounding-box pixels OUTSIDE
    # the subzone polygon carry valid LAI values and contaminate any downstream
    # statistic that doesn't strictly apply & sub_mask. See 2026-05-28 audit.)

    # 2) Subzone mask
    sub_mask = rasterize(
        [(sub_geom, 1)],
        out_shape=(height, width),
        transform=target_transform,
        fill=0,
        all_touched=False,
        dtype="uint8",
    )
    arrays["subzone_mask"] = sub_mask
    prof = dict(base_profile); prof["dtype"] = "uint8"
    with rasterio.open(out_dir / "subzone_mask_1m.tif", "w", **prof) as dst:
        dst.write(sub_mask, 1)

    # 1b) SAVE LAI_1m.tif with subzone polygon mask applied to OUT-OF-POLYGON
    #     pixels (set to NaN). This prevents bounding-box leakage in any
    #     downstream script that reads LAI_1m.tif and means it without re-applying
    #     subzone_mask. The in-memory arrays["LAI"] keeps the unmasked raster so
    #     compute_site_params can still operate (it applies sub mask itself).
    lai_masked = np.where(sub_mask.astype(bool), lai_1m, np.nan).astype("float32")
    prof_lai = dict(base_profile); prof_lai["nodata"] = float("nan")
    with rasterio.open(out_dir / "LAI_1m.tif", "w", **prof_lai) as dst:
        dst.write(lai_masked, 1)

    return out_dir, arrays, {"bounds": aligned_bounds, "transform": target_transform,
                              "width": width, "height": height, "base_profile": base_profile}


# ---------------------------------------------------------------------------
# 2) 派生掩膜：building / tree / roof_greening；树高 clip
# ---------------------------------------------------------------------------

def derive_masks_and_clip_trees(arrays: Dict[str, np.ndarray],
                                tree_height_min: float = 2.0) -> Dict[str, np.ndarray]:
    """构建建筑/树/屋顶绿化 mask，并条件性 clip 树冠（已知限制 #1）。

    规则：
    - building_mask = (LC == 2)
    - building_height = DSM - DEM (only where building_mask)
    - 原始 tree_mask = (CDSM >= tree_height_min) & ~building_mask
    - roof_greening_mask = (CDSM >= 1.0) & building_mask
    - **条件 clip**：只有当 `mean(tree_h) > mean(bldg_h)` 时才把超过 p99 建筑高的树冠 clip 下来；
      否则保留原 CDSM。 (用户 2026-05-20 决定)
    """
    lc = arrays["LC"]
    dsm = arrays["DSM"]
    dem = arrays["DEM"]
    cdsm = arrays["CDSM"]
    sub_mask = arrays["subzone_mask"].astype(bool)

    building_mask = (lc.astype(int) == LC_BUILDING) & sub_mask
    building_height = np.where(building_mask, dsm - dem, 0.0).astype("float32")
    building_height = np.where(np.isfinite(building_height), building_height, 0.0)
    building_height = np.clip(building_height, 0, 300)

    cdsm_clean = np.where(np.isfinite(cdsm), cdsm, 0.0).astype("float32")

    # 候选树像元（subzone 内、非建筑、>= tree_height_min）
    tree_candidate = (cdsm_clean >= tree_height_min) & ~building_mask & sub_mask

    mean_bldg_h = float(building_height[building_mask].mean()) if building_mask.any() else 0.0
    mean_tree_h_raw = float(cdsm_clean[tree_candidate].mean()) if tree_candidate.any() else 0.0

    # 条件 clip：只有平均树高 > 平均建筑高才触发
    if mean_tree_h_raw > mean_bldg_h and building_mask.any():
        max_bldg_h = float(np.percentile(building_height[building_mask], 99))
        cdsm_clipped = np.where(sub_mask, np.minimum(cdsm_clean, max_bldg_h), cdsm_clean)
        clip_triggered = True
    else:
        max_bldg_h = float(np.percentile(building_height[building_mask], 99)) \
            if building_mask.any() else 0.0
        cdsm_clipped = cdsm_clean.copy()
        clip_triggered = False

    roof_green_mask = (cdsm_clean >= 1.0) & building_mask
    tree_mask = (cdsm_clipped >= tree_height_min) & ~building_mask & sub_mask

    return {
        "building_mask": building_mask.astype("uint8"),
        "building_height": building_height,
        "tree_mask": tree_mask.astype("uint8"),
        "roof_greening_mask": roof_green_mask.astype("uint8"),
        "cdsm_clipped": cdsm_clipped,
        "max_building_height_subzone": max_bldg_h,
        "mean_bldg_h_subzone": mean_bldg_h,
        "mean_tree_h_raw_subzone": mean_tree_h_raw,
        "tree_clip_triggered": clip_triggered,
    }


def merge_cdsm_into_lc(arrays: Dict[str, np.ndarray],
                       derived: Dict[str, np.ndarray]) -> np.ndarray:
    """把树冠覆盖区合并进 LC 作为 Evergreen (LC=3)。

    原始 LC 只有 1=Paved / 2=Building / 5=Grass。UT&C 需要 LC=3/4 区分树木以做
    canyon 内辐射/蒸腾计算。规则：tree_mask 为真的像元，LC 改写为 3（Evergreen）。
    """
    lc = arrays["LC"].astype("uint8").copy()
    tree_mask = derived["tree_mask"].astype(bool)
    lc[tree_mask] = LC_EVERGREEN
    return lc


def write_derived_tifs(derived: Dict[str, np.ndarray], out_dir: Path, profile_info: Dict,
                       lc_with_trees: Optional[np.ndarray] = None) -> None:
    base = profile_info["base_profile"]
    for key, dtype in [("building_mask", "uint8"),
                       ("tree_mask", "uint8"),
                       ("roof_greening_mask", "uint8"),
                       ("building_height", "float32"),
                       ("cdsm_clipped", "float32")]:
        prof = dict(base); prof["dtype"] = dtype
        if dtype == "float32":
            prof["nodata"] = float("nan")
        with rasterio.open(out_dir / f"{key}_1m.tif", "w", **prof) as dst:
            dst.write(derived[key].astype(dtype), 1)
    if lc_with_trees is not None:
        prof = dict(base); prof["dtype"] = "uint8"
        with rasterio.open(out_dir / "LC_with_trees_1m.tif", "w", **prof) as dst:
            dst.write(lc_with_trees, 1)


# ---------------------------------------------------------------------------
# 3) UT&C 关键 site parameters
# ---------------------------------------------------------------------------

def compute_site_params(arrays: Dict[str, np.ndarray],
                        derived: Dict[str, np.ndarray]) -> Dict:
    """从裁剪后的 1m 栅格计算 UT&C 主要 site parameters。

    输出字段（部分需在 Step 3 写入 Data_UEHM_site_SG.m）：
    - subzone_area_m2
    - building_footprint_share / canyon_share
    - tree_share / grass_share / paved_share / bare_share / water_share
    - roof_greening_share (相对建筑屋顶面积)
    - mean_building_height_m / median_building_height_m
    - effective_tree_height_m  (clip 后)
    - mean_LAI_canyon / mean_LAI_roof
    - canyon_width_proxy_m （从 1 - building_share 的平方根 / 简单估算）
    - H_over_W_proxy
    """
    sub = arrays["subzone_mask"].astype(bool)
    # **严格使用 SG 政府原始 LC**：树下 = 真实地表分类（grass/paved/bare/...）
    # 树冠层信息已经在 derived["tree_mask"] (CDSM ≥ 2 m) 里，
    # 不再把它合并进 LC（否则会把 grass 误归 Evergreen）。
    lc = arrays.get("LC_original", arrays["LC"]).astype(int)
    lai = arrays["LAI"]
    bld = derived["building_mask"].astype(bool)
    tree = derived["tree_mask"].astype(bool)
    roof_grn = derived["roof_greening_mask"].astype(bool)
    bld_h = derived["building_height"]
    cdsm_c = derived["cdsm_clipped"]

    total = sub.sum()
    if total == 0:
        return {}

    def share(mask):
        return float(mask[sub].sum()) / total

    n_paved = int(((lc == LC_PAVED) & sub).sum())
    n_bld = int(((lc == LC_BUILDING) & sub).sum())
    n_grass = int(((lc == LC_GRASS) & sub).sum())
    n_bare = int(((lc == LC_BARE) & sub).sum())
    n_water = int(((lc == LC_WATER) & sub).sum())
    n_evg = int(((lc == LC_EVERGREEN) & sub).sum())
    n_dec = int(((lc == LC_DECIDUOUS) & sub).sum())

    # 平均 / 中位建筑高
    bld_h_vals = bld_h[bld]
    mean_h = float(bld_h_vals.mean()) if bld_h_vals.size else 0.0
    med_h = float(np.median(bld_h_vals)) if bld_h_vals.size else 0.0

    # 屋顶绿化占屋顶比例
    roof_share = share(bld)
    roof_grn_share_of_roof = (float(roof_grn.sum()) / max(1, bld.sum())) if bld.any() else 0.0

    # 树高（clip 后；在 tree_mask 内的均值）
    tree_h_vals = cdsm_c[tree]
    mean_tree_h_raster = float(tree_h_vals.mean()) if tree_h_vals.size else 0.0

    # ---- Tree-shortening policy (UBEM 2026-05-29, updated 2026-05-30) ----
    # Trigger uses `derived.mean_tree_h_raw_subzone` (the raw raster CDSM mean
    # over the tree_candidate mask BEFORE conditional clip) — this is the same
    # value reported as `tree_height.mean_raw` and used by bypass_filter for
    # classification. Keeping the trigger consistent with the classifier avoids
    # near-threshold zones being mis-tagged (FRANKEL / CORONATION_ROAD bug).
    # Policy:
    #   bh < th_raw < 1.2 × bh → clamp canopy top to bh - max(0.01·bh, 0.3 m)
    #   th_raw ≥ 1.2 × bh     → bypass_filter redirects to passthrough EPW
    #
    # Why the 0.3 m floor on tree-to-roof gap (added 2026-05-30):
    #   Pure 0.99·bh gives gap = 0.01·bh, i.e. 0.10 m at bh=10 m. That is too
    #   small for UT&C's VF integration (parallel to the crown-to-ground floor
    #   in _compute_morphology_taihan) and triggered LWRabsorbedWithTrees
    #   energy-balance asserts for QUEENSWAY/mid_ssp126 etc. The 0.3 m floor
    #   matches CROWN_CLEARANCE_MIN_M, symmetric for top and bottom of canyon.
    TREE_TALLER_RATIO_THRESHOLD = 1.2
    TREE_BELOW_BUILDING_FRAC = 0.01     # canopy top must be ≥ this × bh below roof
    TREE_BELOW_BUILDING_MIN_M = 0.3     # absolute floor for VF numerics
    mean_tree_h_raw_subzone = float(derived.get("mean_tree_h_raw_subzone") or 0.0)
    tree_shortened_for_canyon = False
    if mean_h > 0 and mean_tree_h_raw_subzone > mean_h:
        ratio = mean_tree_h_raw_subzone / mean_h
        if ratio < TREE_TALLER_RATIO_THRESHOLD:
            gap = max(TREE_BELOW_BUILDING_FRAC * mean_h,
                      TREE_BELOW_BUILDING_MIN_M)
            mean_tree_h = max(mean_h - gap, 0.1)   # floor at 0.1 m for sanity
            tree_shortened_for_canyon = True
        else:
            mean_tree_h = mean_tree_h_raster   # passthrough zone — value unused
    else:
        mean_tree_h = mean_tree_h_raster

    # LAI — must use INTENSIVE definitions (per unit OWN-tile area) because
    # UT&C tiles each ground class separately:
    #   LAI_GC (grass)      = LAI averaged over GRASS pixels only
    #   LAI_TC (tree canopy)= LAI averaged over CDSM tree pixels (≥ 2 m)
    #   LAI_RC (roof veg)   = LAI averaged over BUILDING pixels (proxy for greenery)
    # The legacy `canyon` definition (mean over non-building) is EXTENSIVE:
    # it dilutes grass LAI by paved/water/bare (all LAI=0) pixels, making the
    # value depend on grass-fraction rather than grass quality.  Kept for
    # backwards compatibility but DO NOT use it as UT&C LAI_GC.
    def safe_mean(arr, mask):
        sel = arr[mask & np.isfinite(arr)]
        return float(sel.mean()) if sel.size else float("nan")
    # LEGACY (extensive, do not use for UT&C)
    lai_canyon_legacy = safe_mean(lai, sub & ~bld)
    # CORRECT intensive grass LAI (UT&C LAI_GC)
    grass_mask = (lc == LC_GRASS)
    lai_grass = safe_mean(lai, sub & grass_mask)
    # CORRECT intensive tree LAI (UT&C LAI_TC)
    lai_tree_canopy = safe_mean(lai, sub & tree)
    # Roof greenery proxy (per unit building area)
    lai_roof = safe_mean(lai, bld)

    # 简单 H/W proxy：把 subzone 视作均匀街区，建筑占 fb 比例
    # canyon width W ≈ 2 * sqrt(area_canyon / pi) / building_count_proxy …这里给一个保守经验估算：
    # 把 subzone 平均建筑高 H 和 canyon area share 联立，反推等效 H/W。
    canyon_share = 1.0 - roof_share
    H_over_W = (mean_h * roof_share / max(canyon_share, 1e-3)) / max(mean_h, 1.0) if canyon_share > 0 else float("nan")

    # ---- Taihan 2026 morphology (Eqs. 1–8) ----
    # 用 UMEP WH/WA 栅格推 λ_wall + canyon orientation + W_canyon / W_roof / r_tree / h_tree / d_tree
    morph_taihan = _compute_morphology_taihan(
        arrays=arrays, derived=derived,
        f_built=roof_share, f_tree_subzone=float(tree.sum()) / total,
        h_built=mean_h, mean_tree_h_top=mean_tree_h,
        subzone_area_px=int(total),
    )

    return {
        "subzone_area_m2": int(total),
        "shares": {
            "building": roof_share,
            "canyon": canyon_share,
            "paved":   n_paved / total,
            "grass":   n_grass / total,
            "bare":    n_bare / total,
            "water":   n_water / total,
            "evergreen": n_evg / total,
            "deciduous": n_dec / total,
            "tree_in_canyon": float(tree.sum()) / total,
            "lc_unknown_other": 1.0 - (n_paved + n_bld + n_grass + n_bare + n_water + n_evg + n_dec) / total,
        },
        "roof_greening_share_of_roof": roof_grn_share_of_roof,
        "building_height": {
            "mean": mean_h,
            "median": med_h,
            "std": float(bld_h_vals.std()) if bld_h_vals.size else 0.0,
            "p99_clip_for_tree": derived["max_building_height_subzone"],
            "max": float(bld_h_vals.max()) if bld_h_vals.size else 0.0,
        },
        "tree_height": {
            "mean_raw": derived.get("mean_tree_h_raw_subzone", float("nan")),
            "mean_post_clip": mean_tree_h,
            "mean_raster_in_canyon": mean_tree_h_raster,
            "shortened_for_canyon": tree_shortened_for_canyon,
            "shorten_gap_to_bh_m": (mean_h - mean_tree_h
                                    if tree_shortened_for_canyon else None),
            "tree_below_building_frac": TREE_BELOW_BUILDING_FRAC,
            "tree_below_building_min_m": TREE_BELOW_BUILDING_MIN_M,
            "tree_taller_ratio_threshold": TREE_TALLER_RATIO_THRESHOLD,
            "clip_triggered": bool(derived.get("tree_clip_triggered", False)),
        },
        "LAI": {
            "canyon":       lai_grass,          # INTENSIVE grass LAI → UT&C LAI_GC
            "canyon_legacy": lai_canyon_legacy, # extensive (kept for traceability)
            "tree_canopy":  lai_tree_canopy,    # INTENSIVE tree LAI → UT&C LAI_TC
            "roof":         lai_roof,           # roof greenery LAI proxy
        },
        "H_over_W_proxy": H_over_W,
        "morphology_taihan": morph_taihan,
    }


def _compute_morphology_taihan(*, arrays: Dict[str, np.ndarray],
                                derived: Dict[str, np.ndarray],
                                f_built: float,
                                f_tree_subzone: float,
                                h_built: float,
                                mean_tree_h_top: float,
                                subzone_area_px: int) -> Dict:
    """Taihan et al. 2026 (Build. Env., doi:10.1016/j.buildenv.2025.113760), Eqs. 1–8.

    Source rasters (per-subzone 1 m):
      - WH (wall height, from UMEP `Wall Height` module)
      - WA (wall aspect / azimuth in degrees, from UMEP `Wall Aspect`)
      - subzone_mask
    Returns dict with λ_wall, dominant canyon orientation, H/W,
    W_canyon, W_roof, r_tree, h_tree (to crown center), d_tree.
    Pixel size assumed 1 m so A_grid = subzone_area_px [m²].
    """
    sub  = arrays["subzone_mask"].astype(bool)
    WH   = np.where(np.isfinite(arrays.get("WH", np.zeros_like(sub, "float32"))),
                    arrays.get("WH", 0.0), 0.0).astype("float32")
    WA   = np.where(np.isfinite(arrays.get("WA", np.zeros_like(sub, "float32"))),
                    arrays.get("WA", 0.0), 0.0).astype("float32")

    wall_pix = sub & (WH > 0.1)
    n_wall = int(wall_pix.sum())
    A_grid = float(subzone_area_px)  # m² (1m raster)
    if n_wall == 0 or A_grid <= 0:
        return {"valid": False, "reason": "no wall pixels"}

    h_i = WH[wall_pix].astype("float64")
    theta_i_deg = WA[wall_pix].astype("float64")          # azimuth 0–360
    # cos correction: wall plane is perpendicular to its azimuth. The
    # canyon axis (built) is normal to the dominant wall set. So
    # cos(theta_wall,i) here means cosine between WA and canyon-perpendicular.
    # Paper writes h_i / cos(theta_wall,i) — interpreted as the projection
    # correction. We use cos of the WA folded to [0°, 90°] from canyon axis.
    # Practical clip: |cos|≥0.1 to avoid blow-up at near-glancing pixels.
    # Step 1: dominant orientation from 8-bin histogram of WA (mod 180°)
    wa_180 = np.mod(theta_i_deg, 180.0)
    bin_edges = np.linspace(0.0, 180.0, 9)               # 8 bins of 22.5°
    bin_idx = np.clip(np.digitize(wa_180, bin_edges) - 1, 0, 7)
    bin_counts = np.bincount(bin_idx, weights=h_i, minlength=8)  # weight by wall height
    dom_bin = int(bin_counts.argmax())
    dom_orient_deg = float(bin_edges[dom_bin] + 11.25)   # bin center
    # Wall azimuth relative to canyon axis (perpendicular to dominant)
    rel_deg = np.mod(theta_i_deg - dom_orient_deg, 180.0)
    rel_deg = np.where(rel_deg > 90.0, 180.0 - rel_deg, rel_deg)  # fold to [0,90]
    cos_rel = np.cos(np.deg2rad(rel_deg))
    cos_clip = np.maximum(np.abs(cos_rel), 0.1)
    lambda_wall = float(np.sum(h_i / cos_clip) / A_grid)

    # Eq. 3: H/W = λ_wall × f_built / (2 f_built (1-f_built)) = λ_wall / (2(1-f_built))
    f_canyon = max(1.0 - f_built, 1e-3)
    HoverW = lambda_wall / (2.0 * f_canyon)

    # Eq. 4: w_canyon = h_built / (H/W)
    W_canyon = h_built / max(HoverW, 1e-3)
    # Eq. 5: w_roof = 2 h_built f_built / λ_wall
    W_roof = 2.0 * h_built * f_built / max(lambda_wall, 1e-3)

    # Eq. 6 (canyon-relative interpretation): r_tree = (1/4) × canopy_cover × W_canyon
    # We adopt the canyon-relative `f_tree` (= f_tree_subzone / f_canyon) instead of
    # Taihan's literal grid-relative value, so the result is consistent with UT&C's
    # canyon-area-normalized `fveg_G`. Geometric derivation: two circular crowns
    # share total projected width canopy_cover × W_canyon, so 2·(2r) = c·W_canyon.
    f_canyon_share = max(1.0 - f_built, 1e-3)
    canopy_cover_canyon = min(f_tree_subzone / f_canyon_share, 0.95)
    r_tree_raw = 0.25 * canopy_cover_canyon * W_canyon
    r_tree = max(min(r_tree_raw, W_canyon / 4.0 - 0.2), 0.1)

    # Eq. 7: h_tree = mean(canopy top) − r_tree   (height to crown center)
    h_tree_center = max(mean_tree_h_top - r_tree, 0.5)

    # ---- Crown-clearance enforcement (UBEM 2026-05, updated 2026-05-29) ----
    # Geometric sanity: crown_bottom = h_tree_center − r_tree must stay above
    # ground. With Eq.6 + Eq.7, low-density / very wide-canyon zones can give
    # r_tree ≫ mean_tree_h_top, sinking the crown underground.
    #
    # Policy (Plan A): clearance = max(0.01 × mean_tree_h_top, 0.3 m)
    #   • Proportional rule (1% of tree height) honours user's 2026-05-29 ask.
    #   • Absolute floor of 0.3 m prevents the LWRabsorbedWithTrees energy-balance
    #     assert from blowing up: when crown_bottom < ~0.15 m the tree↔ground
    #     view-factor integration becomes singular (ground fills ~2π of the
    #     under-crown hemisphere) and the canyon LWR no longer sums to zero.
    #     Empirically (first-50 hist run 2026-05-29) every zone with
    #     crown_bottom < 0.15 m failed at LWR; every zone ≥ 2 m passed.
    CROWN_CLEARANCE_FRAC = 0.01
    CROWN_CLEARANCE_MIN_M = 0.3
    R_TREE_FLOOR_M = 0.3
    clearance = max(CROWN_CLEARANCE_FRAC * float(mean_tree_h_top),
                    CROWN_CLEARANCE_MIN_M)
    crown_bottom = h_tree_center - r_tree
    r_tree_shrunk = False
    if crown_bottom < clearance:
        target_top = max(float(mean_tree_h_top),
                         clearance + 2.0 * R_TREE_FLOOR_M)
        r_tree = max((target_top - clearance) / 2.0, R_TREE_FLOOR_M)
        h_tree_center = clearance + r_tree
        r_tree_shrunk = True

    # Eq. 8: d_tree = (1/4) W_canyon
    d_tree = 0.25 * W_canyon

    return {
        "valid": True,
        "n_wall_pixels": n_wall,
        "A_grid_m2": A_grid,
        "lambda_wall": lambda_wall,
        "dominant_orient_deg": dom_orient_deg,  # 0° = N, 90° = E (UMEP WA convention)
        "H_over_W": HoverW,
        "W_canyon_m": W_canyon,
        "W_roof_m":   W_roof,
        "r_tree_m":   r_tree,
        "r_tree_raw_m": r_tree_raw,            # before clearance enforcement
        "r_tree_shrunk_for_clearance": r_tree_shrunk,
        "h_tree_to_crown_center_m": h_tree_center,
        "d_tree_m":   d_tree,
        "source": "Taihan et al. 2026 Build.Env. (Eqs. 1–8); cos correction with clip≥0.1; "
                  "crown-bottom clearance enforced (>=0.5 m)",
    }


# ---------------------------------------------------------------------------
# 4) 出图
# ---------------------------------------------------------------------------

def _scale_bar_length_for(width_px: int) -> int:
    """Pick a sensible round-number bar length (m) for a panel of `width_px`
    pixels (= meters, since rasters are 1m). Aim for bar ≈ 15-25% of width."""
    if width_px <= 250:    return 50
    if width_px <= 600:    return 100
    if width_px <= 1500:   return 250
    if width_px <= 3000:   return 500
    if width_px <= 6000:   return 1000
    return 2000


def _add_image_scale_bar(ax, n_rows: int, n_cols: int,
                          length_m: Optional[int] = None,
                          corner: str = "br") -> None:
    """Draw a scale bar in DATA coordinates over an imshow axis.

    Because rasters are 1m/pixel, `length_m` meters == `length_m` data units.
    Corner: "br" (default), "bl", "tr" or "tl".
    """
    if length_m is None:
        length_m = _scale_bar_length_for(n_cols)
    pad_x = n_cols * 0.04
    pad_y = n_rows * 0.04
    if corner.startswith("t"):
        y_bar = pad_y * 2.8        # near top (imshow has y-down); leave room
                                   # for the label above the bar
    else:
        y_bar = n_rows - pad_y     # near bottom
    if corner.endswith("l"):
        x_start = pad_x
    else:                          # right
        x_start = n_cols - pad_x - length_m
    x_end = x_start + length_m
    # white halo behind for contrast over dark cmaps
    ax.plot([x_start, x_end], [y_bar, y_bar], color="white", lw=5,
            solid_capstyle="butt", zorder=20)
    ax.plot([x_start, x_end], [y_bar, y_bar], color="black", lw=2.2,
            solid_capstyle="butt", zorder=21)
    # End ticks
    tick_h = n_rows * 0.012
    for xt in (x_start, x_end):
        ax.plot([xt, xt], [y_bar - tick_h, y_bar + tick_h],
                color="white", lw=4, zorder=20)
        ax.plot([xt, xt], [y_bar - tick_h, y_bar + tick_h],
                color="black", lw=1.4, zorder=21)
    label = f"{length_m} m" if length_m < 1000 else f"{length_m/1000:g} km"
    ax.text((x_start + x_end) / 2.0, y_bar - tick_h * 2.5,
            label, ha="center", va="bottom",
            fontsize=8, fontweight="bold", zorder=22,
            bbox=dict(facecolor="white", edgecolor="0.6", alpha=0.9, pad=1.5))


def plot_maps(subzone_name: str, arrays: Dict[str, np.ndarray],
              derived: Dict[str, np.ndarray], params: Dict,
              out_path: Optional[Path] = None) -> Path:
    """6-panel UCM 输入诊断图（DSM / building H / tree CDSM / LC / LAI / 屋顶绿化）。

    out_path: 指定输出文件路径；默认 outputs/figures/step2_<tag>_maps.png。
    返回写出的文件路径。

    Scale: each figure auto-sizes to its own subzone (so small islands and
    large zones each display at appropriate scale). One scale bar is drawn
    on the bottom-right panel (Roof greening) — all 6 panels share the same
    extent so a single bar is enough for the whole figure. Bar length is
    auto-picked per zone (50/100/250/500/1000/2000 m).
    """
    safe = _safe_name(subzone_name)
    sub = arrays["subzone_mask"].astype(bool)
    H_px, W_px = sub.shape

    # 自适应 figsize：subzone 实际宽高比 → 每个子图理想宽高比
    panel_aspect = W_px / H_px
    panel_w = 4.5
    panel_h = panel_w / panel_aspect
    panel_h = max(min(panel_h, 6.0), 2.0)
    fig_w = panel_w * 3 + 2.0
    fig_h = panel_h * 2 + 1.2
    fig, axes = plt.subplots(2, 3, figsize=(fig_w, fig_h),
                             constrained_layout=True)

    # Auto-pick a scale-bar length (~15-25% of panel width) — used only once
    # on the bottom-right panel since all 6 panels share the same extent.
    bar_len_m = _scale_bar_length_for(W_px)

    def show(ax, arr, title, cmap="viridis", **kw):
        a = np.where(sub, arr, np.nan)
        im = ax.imshow(a, cmap=cmap, aspect="equal", **kw)
        ax.set_title(title, fontsize=10)
        ax.set_xticks([]); ax.set_yticks([])
        plt.colorbar(im, ax=ax, fraction=0.045, pad=0.02)

    show(axes[0, 0], arrays["DSM"], "DSM (m)", cmap="terrain")
    show(axes[0, 1], derived["building_height"], "Building height (m)", cmap="magma")
    show(axes[0, 2], derived["cdsm_clipped"], "Tree CDSM clipped (m)", cmap="Greens")

    # ===== LC: 分类色 + 图例（包含 Evergreen LC=3） =====
    from matplotlib.colors import ListedColormap, BoundaryNorm
    from matplotlib.patches import Patch
    LC_NAMES = {
        0: ("Outside", "#ffffff"),
        1: ("Paved",       "#7a7a7a"),
        2: ("Building",    "#c44e52"),
        3: ("Evergreen",   "#2e8b57"),
        4: ("Deciduous",   "#7fbf7b"),
        5: ("Grass",       "#d9d96b"),
        6: ("Bare",        "#c69c6d"),
        7: ("Water",       "#5599c7"),
    }
    lc_arr = np.where(sub, arrays["LC"], 0).astype(int)
    present_classes = sorted(set(np.unique(lc_arr)) - {0})
    boundaries = [-0.5] + [c + 0.5 for c in range(8)]
    cmap_lc = ListedColormap([LC_NAMES[k][1] for k in range(8)])
    norm_lc = BoundaryNorm(boundaries, cmap_lc.N)

    axes[1, 0].imshow(lc_arr, cmap=cmap_lc, norm=norm_lc, aspect="equal")
    axes[1, 0].set_title("Landcover", fontsize=10)
    axes[1, 0].set_xticks([]); axes[1, 0].set_yticks([])
    _add_image_scale_bar(axes[1, 0], H_px, W_px, length_m=bar_len_m, corner="tr")
    legend_patches = [
        Patch(color=LC_NAMES[k][1],
              label=f"{k} = {LC_NAMES[k][0]} ({(lc_arr==k).sum()/sub.sum()*100:.1f}%)")
        for k in present_classes
    ]
    axes[1, 0].legend(handles=legend_patches, loc="lower left", fontsize=7,
                      framealpha=0.85, ncol=1)
    # 让 LC 子图的 colorbar 占位与其他子图一致：加真 colorbar 然后隐藏，
    # 这样 constrained_layout 看得到，6 个 panel 的 ax box 完全相同
    # （否则 bbox_inches='tight' 会按可见内容裁剪，造成对齐错位）
    _sm0 = mpl.cm.ScalarMappable(cmap=cmap_lc, norm=norm_lc)
    _sm0.set_array([])
    cb0 = plt.colorbar(_sm0, ax=axes[1, 0], fraction=0.045, pad=0.02)
    cb0.ax.set_visible(False)

    show(axes[1, 1], arrays["LAI"], "LAI (resampled 1m)", cmap="YlGn")

    # Roof greening overlay
    rg = derived["roof_greening_mask"].astype(float)
    rg_disp = np.where(sub, rg, np.nan)
    axes[1, 2].imshow(np.where(derived["building_mask"], 0.3, np.nan),
                       cmap="gray", vmin=0, vmax=1, aspect="equal")
    axes[1, 2].imshow(np.where(rg_disp > 0, 1, np.nan),
                       cmap="Greens", vmin=0, vmax=1, aspect="equal")
    axes[1, 2].set_title(f"Roof greening (green) on buildings (gray)\n"
                          f"{params['roof_greening_share_of_roof']*100:.1f}% of roof area",
                         fontsize=10)
    axes[1, 2].set_xticks([]); axes[1, 2].set_yticks([])
    # Roof greening 多数像素 NaN（透明）→ 加白色背景，避免 bbox_inches='tight'
    # 因可见内容稀疏而把 panel 裁短，导致与其他 5 个 panel 错位
    axes[1, 2].set_facecolor("white")
    # 一个 scale bar 服务全图 6 个 panel（同一 subzone，同一空间范围）
    _add_image_scale_bar(axes[1, 2], H_px, W_px, length_m=bar_len_m, corner="br")
    # 同 LC：加真 colorbar 然后隐藏，保证 6 个 panel layout 一致
    _sm2 = mpl.cm.ScalarMappable(cmap="Greens")
    _sm2.set_array([])
    cb2 = plt.colorbar(_sm2, ax=axes[1, 2], fraction=0.045, pad=0.02)
    cb2.ax.set_visible(False)

    fig.suptitle(f"Step 2 — {subzone_name}: UCM inputs (1m, {W_px}×{H_px} px)",
                 fontsize=12)
    if out_path is None:
        out_path = cfg.FIGURES_DIR / f"step2_{safe}_maps.png"
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=140, bbox_inches="tight")
    plt.close(fig)
    return out_path


def load_arrays_for_plotting(zone: str) -> Tuple[Dict[str, np.ndarray],
                                                 Dict[str, np.ndarray],
                                                 Dict]:
    """Reload the per-subzone 1m rasters + site_params.json from disk into the
    dicts that `plot_maps()` expects.

    Used by `tools.plot_step2_maps_all` so we don't have to redo the
    clip/derive pipeline just to repaint.
    """
    tag = cfg.subzone_tag(zone)
    in_dir = cfg.UCM_INPUT_SUBZONE_DIR / tag

    def _read(name: str, dtype="float32") -> np.ndarray:
        path = in_dir / f"{name}_1m.tif"
        with rasterio.open(path) as src:
            arr = src.read(1).astype(dtype)
            if dtype.startswith("float"):
                nd = src.nodata
                if nd is not None and not np.isnan(nd):
                    arr = np.where(arr == nd, np.nan, arr)
        return arr

    arrays = {
        "DSM":  _read("DSM"),
        "DEM":  _read("DEM"),
        "CDSM": _read("CDSM"),
        "LC":   _read("LC", dtype="uint8"),
        "LAI":  _read("LAI"),
        "subzone_mask": _read("subzone_mask", dtype="uint8"),
    }
    derived = {
        "building_height":      _read("building_height"),
        "cdsm_clipped":         _read("cdsm_clipped"),
        "building_mask":        _read("building_mask", dtype="uint8"),
        "tree_mask":            _read("tree_mask", dtype="uint8"),
        "roof_greening_mask":   _read("roof_greening_mask", dtype="uint8"),
    }
    with open(in_dir / "site_params.json", "r", encoding="utf-8") as f:
        params = json.load(f)
    return arrays, derived, params


# ---------------------------------------------------------------------------
# 5) 主流程
# ---------------------------------------------------------------------------

def process_subzone(zone: str, buffer_m: float = 50.0,
                    skip_plots: bool = False, verbose: bool = True) -> Dict:
    """端到端处理单个 subzone（栅格裁剪 → 掩膜 → site_params → 可选出图）。

    返回该 zone 的 site_params dict（也已写入 site_params.json）。
    供 run() 串行调用与 run_step2_all 并行调用共享。
    """
    if verbose:
        print(f"\n=== [step2] {zone} ===")
    out_dir, arrays, prof_info = clip_and_align_rasters(zone, buffer_m=buffer_m)
    derived = derive_masks_and_clip_trees(arrays)

    # 备份原始 LC（用作 share 计算的"权威地表分类"）
    original_lc = arrays["LC"].copy()
    arrays["LC_original"] = original_lc

    # 合并 CDSM 到 LC（仅供 audit / 可视化使用；不再喂给 site_params）
    lc_with_trees = merge_cdsm_into_lc(arrays, derived)
    arrays["LC_with_trees"] = lc_with_trees

    write_derived_tifs(derived, out_dir, prof_info, lc_with_trees=lc_with_trees)
    # 落盘 LC_original_1m.tif 作 audit（与 LC_1m.tif 内容相同）
    prof = dict(prof_info["base_profile"]); prof["dtype"] = "uint8"
    with rasterio.open(out_dir / "LC_original_1m.tif", "w", **prof) as dst:
        dst.write(original_lc.astype("uint8"), 1)

    # site_params 严格用 LC_original（树冠层信息走 tree_mask + LAI）
    params = compute_site_params(arrays, derived)

    with open(out_dir / "site_params.json", "w", encoding="utf-8") as f:
        json.dump(params, f, indent=2, ensure_ascii=False, default=float)

    if not skip_plots:
        plot_maps(zone, arrays, derived, params)

    if verbose:
        clip_flag = "YES" if params["tree_height"]["clip_triggered"] else "NO"
        print(f"  area              : {params['subzone_area_m2']} m²")
        print(f"  building share    : {params['shares']['building']*100:.1f}%")
        print(f"  canyon share      : {params['shares']['canyon']*100:.1f}%")
        print(f"  paved/grass/tree(LC=3): {params['shares']['paved']*100:.1f}% / "
              f"{params['shares']['grass']*100:.1f}% / {params['shares']['evergreen']*100:.1f}%")
        print(f"  tree in canyon    : {params['shares']['tree_in_canyon']*100:.1f}% (from CDSM ≥ 2m)")
        print(f"  mean H (bldg)     : {params['building_height']['mean']:.1f} m")
        print(f"  mean tree H raw   : {params['tree_height']['mean_raw']:.1f} m  "
              f"[clip triggered: {clip_flag}]")
        print(f"  mean tree H post  : {params['tree_height']['mean_post_clip']:.1f} m")
        print(f"  LAI canyon/roof   : {params['LAI']['canyon']:.2f} / {params['LAI']['roof']:.2f}")
        print(f"  roof greening     : {params['roof_greening_share_of_roof']*100:.1f}% of roof area")
        print(f"  → outputs/ucm_input_subzone/{_safe_name(zone)}/")
    return params


def run(target_subzones: Optional[list[str]] = None, buffer_m: float = 50.0,
        skip_plots: bool = False) -> None:
    target_subzones = target_subzones or cfg.TARGET_SUBZONES
    for zone in target_subzones:
        process_subzone(zone, buffer_m=buffer_m, skip_plots=skip_plots)


if __name__ == "__main__":
    run()
