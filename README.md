# Localized Weather Data Downscaling Workflow

Downscales regional / climate-projection weather (MSS, SSP scenarios) to
**urban-canyon scale** for Singapore subzones, with **improved time-varying
anthropogenic heat (AH) schedules** injected into UT&C.

## Pipeline — 4 steps

| Step | File | What it does |
|------|------|------|
| **1** | `pipeline/Step1_archetype.py` | **AH schedule.** Parses 20 EnergyPlus Archetype IDF files; expands `Schedule:Year → Week:Daily → Day:Interval` into 8760 h fractions; computes **GFA-weighted anthropogenic heat time series** for each subzone (`Σ GFA_share(a) × AH(a,t)` across all archetypes present, not just the dominant one). |
| **2** | `pipeline/Step2_ucm_input.py` | **UCM raster pre-processing.** Clips 6 × 1 m rasters (LC / DSM / DEM / CDSM / WH / WA) + 10 m LAI to the subzone, resamples LAI to 1 m, merges CDSM-derived trees into the LC layer as class 3 (Evergreen), conditionally clips tree height to building height (only when `mean(tree_h) > mean(bldg_h)`), and derives site parameters (building share, canyon H/W, LAI canyon/roof, roof-greening share …) written to `site_params.json`. |
| **3** | `pipeline/Step3_utc_downscale.py` | **Improved-AH UT&C downscaling.** Core module. Converts forcing EPW to a `MeteoDataRaw .mat`; writes **subzone-specific** `Data_UEHM_site_SG_<safe>.m` and `UEHMForcingData_SG_<safe>.m` (where `Qf_canyon = AH_canyon(itt)` is injected as a time-varying 8760 h vector, replacing UT&C's hard-coded constant 10 W/m²); deploys files to the `UTC_Model/` package; launches MATLAB via `matlab.engine`; repacks the output `TCanyon / Humidity / Wind` back into a downscaled EPW. |
| **4** | `pipeline/Step4_validate.py` | **Validation** against 40 NUS station observations across AirTemp / RH / WindSpeed. Reports diurnal amplitude, detrended-RMSE pattern match and 24 h variability range for each station vs (a) EPW forcing and (b) UT&C downscaled; outputs a per-station CSV and summary figures. |

Supporting modules:
- `pipeline/config.py` — path constants, archetype→IDF mapping, `safe_name` / `subzone_tag` helpers
- `pipeline/epw_io.py` — EPW I/O + missing-LWR estimation (Berdahl–Martin) + short-wave PAR/NIR split

## The improved AH (what makes this workflow different)

Vanilla UT&C uses a single constant `Qf_canyon = 10 W/m²`. We replace it with
an hourly time series built from the subzone's actual building mix:

```
AH(t) = Σ_a  [ GFA_share(a) × ( people_density(a) × activity_W(a,t) × schedule(a,t) × 0.7
                                + equipment_W(a) × schedule(a,t)
                                + lighting_W(a) × schedule(a,t) ) ]
```

and then converted to a per-ground-area canyon forcing:

```
AH_canyon = AH_floor × (mean_building_height / 3 m) × building_footprint_share
```

Step 3 writes this vector into `MeteoDataRaw.AH_canyon` and injects it in
`UEHMForcingData_SG_<safe>.m` as `Qf_canyon = AH_canyon_ts(itt)`.

## Prerequisites

- Python 3.11+
- MATLAB R2024b / R2026a (Optimization Toolbox + Statistics & ML Toolbox required for UT&C)
- EnergyPlus 24.2 (only if running Step 1 end-to-end against the Archetype IDFs)
- `matlab.engine` for Python (`pip install matlabengine`)

See `requirements.txt` for Python dependencies.

## Repository layout

```
Localized-weather-Data-Downscaling-Workflow/
├── pipeline/
│   ├── __init__.py
│   ├── config.py
│   ├── epw_io.py
│   ├── Step1_archetype.py
│   ├── Step2_ucm_input.py
│   ├── Step3_utc_downscale.py
│   └── Step4_validate.py
├── UTC_Model/                        # Slim UT&C MATLAB source (Meili et al. 2020)
│   ├── +MRT  +OTC  +conductive_heat_functions
│   ├── +data_functions/              # Site/forcing/view-factor
│   │   ├── Data_UEHM_site_SG.m
│   │   ├── Data_UEHM_site_SG_NATIONAL_UNIVERSITY_OF_S_PORE.m   # NUS site params
│   │   ├── UEHMForcingData_SG_NATIONAL_UNIVERSITY_OF_S_PORE.m  # AH-injected forcing
│   │   ├── ViewFactor_SG_NATIONAL_UNIVERSITY_OF_S_PORE.mat     # ViewFactor cache (OPTION_RAY=1)
│   │   └── forcing_SG_NATIONAL_UNIVERSITY_OF_S_PORE_y2040_ssp126.mat   # example input
│   ├── +radiation_functions  +ray_tracing  +resistance_functions
│   ├── +soil_functions  +turbulent_heat_function  +water_functions
│   ├── ComputationSG.m / ComputationZurich.m
│   ├── EBSolver_canyon.m / EBSolver_roof.m / fSolver_canyon.m / fSolver_roof.m
│   ├── EB_WB_canyon.m / EB_WB_roof.m / EnergyBalanceCheck.m
│   ├── PlanAreaEnergyBalanceCalculation.m / UrbanClimateVariables.m
│   └── Run_NATIONAL_UNIVERSITY_OF_S_PORE_y2040_ssp126.m        # example driver
└── examples/
    └── nus_example_inputs/
        ├── site_params.json
        └── 050_NATIONAL_UNIVERSITY_OF_S_PORE_mid_2040_2059_ssp126_AH_W_per_m2_floor.csv
```

## Example end-to-end

```python
from pipeline import config as cfg
from pipeline.Step1_archetype import run as run_step1
from pipeline.Step2_ucm_input import run as run_step2
from pipeline.Step3_utc_downscale import run as run_step3, run_utc_via_matlab_engine, utc_output_to_epw

SUBZONE  = "NATIONAL UNIVERSITY OF S'PORE"
SCENARIO = "mid_2040_2059_ssp126"

# 1. Build GFA-weighted AH schedule for this subzone
run_step1(target_subzones=[SUBZONE])

# 2. UCM pre-processing (clip rasters, build site_params.json)
run_step2(target_subzones=[SUBZONE])

# 3. UT&C downscaling with improved AH
run_step3(subzone=SUBZONE, scenario=SCENARIO)                # stage forcing.mat + .m files
run_utc_via_matlab_engine(SUBZONE, SCENARIO)                 # launch MATLAB + UT&C
# → UTC_Model/CalculationSG_<safe>_<scenario>.mat

# → downscaled EPW
from pipeline import config as cfg
mat = cfg.UTC_MODEL_DIR / f"CalculationSG_{cfg.safe_name(SUBZONE)}_{SCENARIO}.mat"
utc_output_to_epw(mat,
                   cfg.resolve_epw_path(SUBZONE, SCENARIO),
                   cfg.downscaled_epw_path(SUBZONE, SCENARIO, "TCanyon"))

# 4. Validate against station observations (requires station CSVs under examples/ or project)
from pipeline.Step4_validate import run as run_step4
run_step4()
```

## Caveats

- **Hcan_max / Hcan_std must stay `NaN`** in `Data_UEHM_site_SG*.m` — setting
  non-NaN values triggers UT&C's variable-height code path, which diverges in
  the canopy-resistance `fzero` initial guess for the SG parameter range.
- **LAI_G lower-bound 1.0** — observed canyon LAI below ~1.0 causes the same
  divergence.
- **Zatm must exceed Height_canyon**. For dense CBD subzones (MARINA, mean
  H = 33 m) we use `Zatm = 60 m` as a safe default.
- Forcing EPW originally **has no precipitation** — the pipeline synthesises
  realistic SG climatology (~2500 mm/yr) in Step 3 via `epw_to_utc_forcing`'s
  `precip_mode="epw"` default (older runs used `"sg_climatology"`, which you
  should double-check against `MeteoDataRaw.rain.sum()`).

## References

- Meili, N. et al. (2020). An urban ecohydrological model to quantify the effect
  of vegetation on urban climate and hydrology (UT&C v1.0). *Geosci. Model Dev.*
  13, 335–362.
- MSS 2 km downscaling input: Singapore MSS 3rd National Climate Change Study.

## License

MIT (see `LICENSE`).
