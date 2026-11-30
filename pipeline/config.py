"""SG_UBEM 全局配置：路径常量 + Archetype 映射。"""

from pathlib import Path

BASE = Path(__file__).resolve().parent.parent

# 输入数据
FORCING_EPW_DIR = BASE / "Forcing_epw"
IDF_DIR = BASE / "building schedule" / "AllArhcetypes_SGP_2025_V5 sheoboxes"
OCC_DENSITY_CSV = BASE / "building schedule" / "occupancy_density.csv"
BUILDINGS_GEOJSON = BASE / "building schedule" / "sg_buildings_v5" / "sg_buildings_v5.geojson"
SUBZONE_SHP = BASE / "Shp" / "SG_Subzone" / "SG_subzone boundary 2019_SVY21.shp"
SG_BUILDING_SHP = BASE / "Shp" / "SG_Building" / "SG_Building_SVY21.shp"
# OSM-derived 建筑 shp（含完整 height 列，3-266m，无 NaN/0），用于 step5 shading 邻居场景
# 和给 BUILDINGS_GEOJSON 的 subject 补全缺失 height
SG_BUILDING_SHP_TH = BASE / "Shp" / "SG_Building" / "SG_Building_SVY21_TH.shp"
JURONG_GATEWAY_SHP = BASE / "Shp" / "Jurong Gateway" / "UBEM_model_boundary.shp"
SUB_SG_POLYGON_SHP = BASE / "Shp" / "SUB_SG_polygon" / "SUB_SG_polygon.shp"
UCM_INPUT_DIR = BASE / "UCM input"

# 输出
OUTPUT_DIR = BASE / "outputs"
SCHEDULES_DIR = OUTPUT_DIR / "schedules"
AH_TIMESERIES_DIR = OUTPUT_DIR / "ah_timeseries"
FIGURES_DIR = OUTPUT_DIR / "figures"
DOMINANT_ARCHETYPE_DIR = OUTPUT_DIR / "dominant_archetype"
UCM_INPUT_SUBZONE_DIR = OUTPUT_DIR / "ucm_input_subzone"
DOWNSCALED_EPW_DIR = OUTPUT_DIR / "downscaled_epw"
EUI_DIR = OUTPUT_DIR / "eui"
EPLUS_WORK_DIR = OUTPUT_DIR / "eplus_runs"
PV_DIR = OUTPUT_DIR / "pv"

# 模型代码
EPPY_IDD = r"C:\EnergyPlusV24-2-0\Energy+.idd"
EPLUS_EXE = r"C:\EnergyPlusV24-2-0\energyplus.exe"
EPLUS_ROOT = r"C:\EnergyPlusV24-2-0"
# This repository bundles the UT&C package at <repo>/UTC_Model; the full SG_UBEM
# project tree keeps it under Module/UCM/UTC_ModelCode-main/UTC_Model.
_UTC_BUNDLED = BASE / "UTC_Model"
UTC_MODEL_DIR = (_UTC_BUNDLED if _UTC_BUNDLED.exists()
                 else BASE / "Module" / "UCM" / "UTC_ModelCode-main" / "UTC_Model")
MATLAB_BRIDGE_DIR = BASE / "matlab_bridge"

# CRS
CRS_SVY21 = "EPSG:3414"   # Singapore TM (used by SG_Subzone shp)
CRS_WGS84 = "EPSG:4326"   # geojson 默认

# Archetype 映射：occupancy_density.csv 里的名字 → IDF 文件名（不含扩展名）
# 注：mixed_development / shophouse 在 IDF 库里没有直接对应；shophouse 默认按 retail 处理，
# mixed_development 默认按 MFH 处理（住宅占主，混入零售更接近 MFH 而非 office）。
# industrial 默认走 B1（轻工业），后续若要细分到 B2 需要额外标注。
ARCHETYPE_TO_IDF = {
    "hdb":                "01_HDB_SGP_2025_V5",
    "landed_property":    "02_SFH_SGP_2025_V5",
    "private_apartment":  "03_MFH_SGP_2025_V5",
    "hotel":              "04_Hotel_SGP_2025_V5",
    "retail":             "05_Retail_SGP_2025_V5",
    "office":             "06_Office_SGP_2025_V5",
    "business_park":      "07_BusinessPark_SGP_2025_V5",
    "hospital":           "08_Hospital_SGP_2025_V5",
    "clinic":             "09_Polyclinic_SGP_2025_V5",
    "nursing_home":       "10_NursingHome_SGP_2025_V5",
    "ihl":                "11_IHL_SGP_2025_V5",
    "non_ihl":            "11_IHL_SGP_2025_V5",   # 临时映射：12_NonIHL.idf 缺 HVAC blocks → EUI=0 bug；用 11_IHL 代替（教育建筑近似）
    "industrial":         "13_IndustrialB1_SGP_2025_V5",
    "data_centre":        "15_DataCentre_SGP_2025_V5",
    "community_cultural": "16_CivicCommunity_Cultural_SGP_2025_V5",
    "sports":             "17_SportsRec_SGP_2025_V5",
    "restaurant":         "18_Restaurant_SGP_2025_V5",
    "hawker_centre":      "19_HawkerCentre_SGP_2025_V5",
    "supermarket":        "20_Supermarket_SGP_2025_V5",
    # 无直接 IDF，回退映射：
    "mixed_development":  "03_MFH_SGP_2025_V5",
    "shophouse":          "05_Retail_SGP_2025_V5",
}

# 目标 subzone（SUBZONE_N 列原值，含可能的撇号/空格）
# 主目标：NUS（IHL 高校）
# 对照 1：YISHUN EAST（HDB 住宅 89%，1.77 km² ≈ NUS）
# 对照 2：MARINA CENTRE（CBD 高密度办公 61%，平均建筑 GFA 83k m² → 30+ 层超高层）
TARGET_SUBZONES = [
    "NATIONAL UNIVERSITY OF S'PORE",
    "YISHUN EAST",
    "MARINA CENTRE",
]


def safe_name(subzone_n: str) -> str:
    """SUBZONE_N → pipeline 内部安全文件名（无序号前缀）。

    必须与 MSS 上游生成 Forcing_epw/<NNN>_<safe> 目录名时使用的规则一致：
    将 ` `, `/`, `'`, `(`, `)`, `-` 全替换成下划线，再折叠重复下划线并 strip。

    例：
      "NATIONAL UNIVERSITY OF S'PORE" → "NATIONAL_UNIVERSITY_OF_S_PORE"
      "MARINA EAST (MP)"              → "MARINA_EAST_MP"
      "NORTH-EASTERN ISLANDS"         → "NORTH_EASTERN_ISLANDS"
      "SHANGRI-LA"                    → "SHANGRI_LA"
    """
    s = subzone_n
    for ch in (" ", "/", "'", "(", ")", "-"):
        s = s.replace(ch, "_")
    while "__" in s:
        s = s.replace("__", "_")
    return s.strip("_")


def subzone_to_epw_stem(subzone_n: str) -> str:
    """SUBZONE_N → 对应 EPW 子目录 / 文件 stem，形如 "050_NATIONAL_UNIVERSITY_OF_S_PORE"。

    注意：EPW 文件前缀（如 050）是 MSS 处理流程自己的编号，**与 SG_Subzone shp 里的
    SUBZONE_NO 不一致**。所以通过 Forcing_epw/ 下的子目录名严格匹配 `<digits>_<safe_name>`，
    避免 `*_<safe>` glob 把 "041_KAMPONG_TIONG_BAHRU" 误匹配进 "TIONG BAHRU"。
    """
    import re
    name_safe = safe_name(subzone_n)
    pat = re.compile(rf"^\d+_{re.escape(name_safe)}$")
    candidates = [d for d in FORCING_EPW_DIR.iterdir()
                  if d.is_dir() and pat.match(d.name)]
    if not candidates:
        raise FileNotFoundError(
            f"在 Forcing_epw/ 下找不到 '<NNN>_{name_safe}' 子目录。"
            f" 请先跑 pipeline.organize_epw 重组。"
        )
    if len(candidates) > 1:
        raise RuntimeError(f"匹配到多个 EPW 子目录: {candidates}")
    return candidates[0].name


def subzone_tag(subzone_n: str) -> str:
    """outputs/ 用的统一 subzone 命名 = `<NNN>_<safe_name>` (alias for subzone_to_epw_stem)。
    例 "NATIONAL UNIVERSITY OF S'PORE" → "050_NATIONAL_UNIVERSITY_OF_S_PORE"。
    """
    return subzone_to_epw_stem(subzone_n)


def downscaled_epw_dir(subzone_n: str) -> Path:
    """outputs/downscaled_epw/<NNN_safe_name>/ — 与 Forcing_epw 同样的编号前缀。"""
    return DOWNSCALED_EPW_DIR / subzone_to_epw_stem(subzone_n)


def downscaled_epw_path(subzone_n: str, scenario: str, suffix: str = "TCanyon") -> Path:
    """outputs/downscaled_epw/<NNN_safe_name>/<NNN_safe_name>_<scenario>_<suffix>.epw"""
    stem = subzone_to_epw_stem(subzone_n)
    return downscaled_epw_dir(subzone_n) / f"{stem}_{scenario}_{suffix}.epw"


def resolve_epw_path(subzone_n: str, scenario: str) -> Path:
    """根据 subzone + scenario 解析 EPW 路径。

    2026-05-27: 用户合并 Forcing_epw + Forcing_epw_avg 后，目录现在含 332 个
    subzone，命名统一为 'NNN_NAME_<period>_<scenario>.epw'（下划线 + MSS 后缀）。
    旧 ' SSPxxx_avg.epw' 命名已废弃（已 7z 备份）。

    scenario 取值（与文件名后缀对应）：
        'hist_1995_2014'            -> '1995-2014_historical'
        'mid_2040_2059_ssp126/245/585' -> '2040-2059_ssp126/245/585'
        'end_2080_2099_ssp126/245/585' -> '2080-2099_ssp126/245/585'
    """
    stem = subzone_to_epw_stem(subzone_n)
    mapping = {
        "hist_1995_2014":        "1995-2014_historical",
        "mid_2040_2059_ssp126":  "2040-2059_ssp126",
        "mid_2040_2059_ssp245":  "2040-2059_ssp245",
        "mid_2040_2059_ssp585":  "2040-2059_ssp585",
        "end_2080_2099_ssp126":  "2080-2099_ssp126",
        "end_2080_2099_ssp245":  "2080-2099_ssp245",
        "end_2080_2099_ssp585":  "2080-2099_ssp585",
    }
    suffix = mapping.get(scenario)
    if suffix is None:
        raise KeyError(f"unknown scenario '{scenario}'. valid: {list(mapping)}")
    return FORCING_EPW_DIR / stem / f"{stem}_{suffix}.epw"

# 模拟年份（用于 8760h 时间索引；新加坡赤道，平年/闰年差异忽略）
DEFAULT_YEAR = 2020
TIMEZONE = "Asia/Singapore"


def ensure_output_dirs():
    """确保所有输出目录存在。"""
    for d in [OUTPUT_DIR, SCHEDULES_DIR, AH_TIMESERIES_DIR, FIGURES_DIR,
              DOMINANT_ARCHETYPE_DIR, UCM_INPUT_SUBZONE_DIR, DOWNSCALED_EPW_DIR,
              EUI_DIR, EPLUS_WORK_DIR, PV_DIR]:
        d.mkdir(parents=True, exist_ok=True)
