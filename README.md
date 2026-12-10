# Localized Weather Data Downscaling Workflow

Downscales regional climate-projection weather files (EPW, per Singapore URA
subzone) to **street-canyon scale** with the urban ecohydrological model UT&C,
using a **time-varying anthropogenic heat (AH) schedule** derived from the
building stock of each subzone instead of constant value.

## Pipeline: four steps

| Step | File | Role |
|------|------|------|
| 1 | `pipeline/Step1_archetype.py` | **Anthropogenic heat.** Parses the EnergyPlus archetype IDFs, expands their schedules to hourly series, finds the archetype mix of each subzone by gross floor area (GFA), and writes a GFA-weighted hourly AH series (W/m² floor). |
| 2 | `pipeline/Step2_ucm_input.py` | **Pre-processing.** Clips and aligns the 1 m rasters (land cover, DSM, DEM, canopy DSM, wall height, wall aspect) and the 10 m LAI raster to the subzone, derives building / tree / roof-greening masks, merges canopy pixels into the land-cover layer, and computes the site parameters UT&C needs (cover fractions, building and tree height, LAI, canyon geometry) into `site_params.json`. |
| 3 | `pipeline/Step3_utc_downscale.py` | **Downscaling.** Converts the forcing EPW to a UT&C forcing `.mat` that carries the AH vector, generates the subzone-specific MATLAB site and forcing files, runs UT&C through the MATLAB Engine, and writes the canyon air temperature, humidity and wind back into a downscaled EPW. |
| 4 | `pipeline/Step4_validate.py` | **Validation.** Compares the annual-mean diurnal cycle of air temperature, relative humidity and wind speed at the NUS weather stations with (a) the forcing EPW and (b) the UT&C output, using diurnal amplitude, detrended RMSE and 24 h variability. |

Shared modules: `pipeline/config.py` (paths, archetype-to-IDF map, naming
helpers) and `pipeline/epw_io.py` (EPW reader, long-wave estimate when missing,
short-wave band split, precipitation mode).

## The improved anthropogenic heat module

UT&C's reference forcing file sets `Qf_canyon = 10` W/m² for every hour. Here
it is replaced by an hourly series built in Step 1 and injected in Step 3.

**Step 1: per-archetype heat, weighted by GFA (configuration of the published files)**

```
AH_floor(t) = sum over archetypes a of  w_a x Q_a(t)  +  5 W/m2
```

- `w_a`: share of the subzone's gross floor area that belongs to archetype `a`;
- `Q_a(t)`: internal gains of the archetype per floor area, i.e. occupant
  sensible heat + equipment + lighting, each following the schedule in the
  archetype IDF;
- `5 W/m2`: constant baseline for round-the-clock loads that the archetype
  schedules do not cover.

The schedules are laid out on the 2020 calendar and Step 3 uses the first
8760 hours. The series does not depend on the climate scenario: the historical
case and the six future cases of a subzone share the same series. These are the
defaults of `Step1_archetype.run()`.

**Step 3: conversion to ground area and injection**

```
AH_ground = AH_floor x (mean building height / 3 m) x building plan-area fraction
```

The vector is stored as `MeteoDataRaw.AH_canyon` in the forcing `.mat`, and the
generated `UEHMForcingData_SG_<subzone>.m` reads it each time step:

```matlab
Qf_canyon = AH_canyon_ts(itt,1);   % W/m^2 ground
```

**Optional modes (not used for the published files)**

- `run(cop_correction=True)` multiplies the internal gains by
  `(1 + AC_on / COP)` and splits the result into canyon and roof parts, using
  the per-archetype COP, AC-usage fraction and split in
  `outputs/schedules/archetype_cooling_params.csv`.
- `run(use_eplus=True)` replaces the internal gains by the EnergyPlus hourly
  cooling load of the archetype times `AC_usage x (1 + 1/COP)`.

Step 3 always injects the total series into `Qf_canyon`; UT&C does not apply a
roof term.

**Check against the published NUS forcing.** Running Step 1 with its defaults
for the NUS subzone gives `examples/nus_example_inputs/NUS_AH_W_m2_floor.csv`;
its first 8760 values equal the `AH_canyon_floor_basis` vector stored in the
example forcing file (mean 12.57 W/m2 floor). With the example
`site_params.json` the ground-area series averages 18.96 W/m2, the value in the
historical NUS forcing; the six future-scenario NUS forcings carry a factor
0.12 % lower (18.94 W/m2).

## Repository layout

```
pipeline/
    config.py  epw_io.py
    Step1_archetype.py  Step2_ucm_input.py  Step3_utc_downscale.py  Step4_validate.py
UTC_Model/                      UT&C MATLAB source (Meili et al. 2020) plus the NUS example
    +data_functions/
        Data_UEHM_site_SG_NATIONAL_UNIVERSITY_OF_S_PORE.m       site file written by Step 3
        UEHMForcingData_SG_NATIONAL_UNIVERSITY_OF_S_PORE.m      forcing file with AH injection
        ViewFactor_SG_NATIONAL_UNIVERSITY_OF_S_PORE.mat         view-factor cache
        forcing_SG_NATIONAL_UNIVERSITY_OF_S_PORE_y2040_ssp126.mat   example forcing
    ComputationSG.m             main loop used for Singapore runs
    Run_NATIONAL_UNIVERSITY_OF_S_PORE_y2040_ssp126.m            example driver
examples/nus_example_inputs/
    site_params.json                    Step 2 output for the NUS subzone
    NUS_AH_W_m2_floor.csv               Step 1 output for the NUS subzone (default settings)
```

## UT&C model source

The folder `UTC_Model/` contains the MATLAB source code of the urban
ecohydrological model Urban Tethys-Chloris (UT&C), developed by Naika Meili,
Simone Fatichi and co-authors. It was not written by the authors of this
workflow.

- **Source:** https://github.com/NaikaMeili/UTC_ModelCode, commit
  [`b7c4c06`](https://github.com/NaikaMeili/UTC_ModelCode/commit/b7c4c0617133681b678ec066cbcd881a8fb97aae)
  of 28 June 2024 (the UT&C code before the building energy model was added).
  93 files in `UTC_Model/` are unmodified copies from that repository. Its
  Zurich example data (`.mat` files) and `EssentialOutputVariables.docx` are
  not included here.
- **Model description:** Meili, N., et al. (2020). An urban ecohydrological
  model to quantify the effect of vegetation on urban climate and hydrology
  (UT&C v1.0). *Geoscientific Model Development*, 13, 335-362.
  https://doi.org/10.5194/gmd-13-335-2020. The archived release UT&C v1.0 is
  at https://doi.org/10.5281/zenodo.3548147.
- **Outdoor thermal comfort module:** Meili, N., et al. (2021). Vegetation
  cover and plant-trait effects on outdoor thermal comfort in a tropical city.
  *Building and Environment*, 195, 107733.
  https://doi.org/10.1016/j.buildenv.2021.107733

The other files in `UTC_Model/` come from this workflow
(`pipeline/Step3_utc_downscale.py`):

| File | Origin |
|------|--------|
| `ComputationSG.m` | UT&C's `ComputationZurich.m` from line 30 onward (the main loop), with the site names changed and the `nan*` statistics functions replaced by their `'omitnan'` forms |
| `+data_functions/Data_UEHM_site_SG*.m` | UT&C's `Data_UEHM_site_ZH.m` with the parameters of the Singapore subzone (geometry, cover fractions, LAI, surface and soil properties) |
| `+data_functions/UEHMForcingData_SG*.m` | forcing function written for this workflow; it follows the interface of UT&C's `UEHMForcingData_ZH.m` and reads the hourly AH series |
| `Run_NATIONAL_UNIVERSITY_OF_S_PORE_y2040_ssp126.m` | driver script of the NUS example |
| `+data_functions/ViewFactor_SG_*.mat`, `+data_functions/forcing_SG_*.mat` | view-factor cache and forcing data of the NUS example |

All rights in the UT&C code remain with its authors. If you use this workflow,
please cite the UT&C papers above.

## Inputs that are not in this repository

The steps read project data from folders next to `pipeline/` (see
`pipeline/config.py`):

| Folder | Used by | Content |
|--------|---------|---------|
| `building schedule/` | Step 1 | archetype IDFs, building footprints with archetype and GFA |
| `Shp/` | Steps 1-2 | subzone boundaries |
| `UCM input/` | Step 2 | 1 m rasters and 10 m LAI |
| `Forcing_epw/` | Step 3 | forcing EPW per subzone and scenario |
| `Valid data/` | Step 4 | station observations |

Published companions: downscaled weather files and the viewer are in the
public repositories `FutureWeather.sg-data` and `FutureWeather.sg`.

## Requirements

- Python 3.11 with the packages in `requirements.txt`
- MATLAB with the Optimization Toolbox, and `matlabengine` matching the MATLAB release
- The EnergyPlus `Energy+.idd` file (Step 1 reads IDFs with eppy)

## Usage

```python
from pipeline import config as cfg
from pipeline import Step1_archetype, Step2_ucm_input, Step3_utc_downscale, Step4_validate

subzone, scenario = "NATIONAL UNIVERSITY OF S'PORE", "mid_2040_2059_ssp126"

Step1_archetype.run(target_subzones=[subzone])        # AH schedule
Step2_ucm_input.run(target_subzones=[subzone])        # rasters -> site_params.json

Step3_utc_downscale.run(subzone=subzone, scenario=scenario)             # stage forcing + .m files
Step3_utc_downscale.run_utc_via_matlab_engine(subzone, scenario)        # run UT&C
mat = cfg.UTC_MODEL_DIR / f"CalculationSG_{cfg.safe_name(subzone)}_{scenario}.mat"
Step3_utc_downscale.utc_output_to_epw(
    mat,
    cfg.resolve_epw_path(subzone, scenario),
    cfg.downscaled_epw_path(subzone, scenario, "TCanyon"))

Step4_validate.run()                                  # station comparison
```

## Model settings worth knowing

- `Hcan_max` and `Hcan_std` stay `NaN` in the site file. Setting them switches
  UT&C to its variable-height branch, which fails to converge for these sites.
- `Zatm = max(60, 1.5 x canyon height)`; UT&C requires the forcing height to
  exceed the canyon height.
- Interior set-point upper bound `Tbmax = 28` degC.
- `epw_to_utc_forcing(..., precip_mode="epw")` is the default and takes hourly
  rain from the EPW; `"sg_climatology"` and `"zero"` are the alternatives.
  Step 3 warns when the staged annual rain differs from the EPW by more than 5 %.
- When a `ViewFactor_SG_<subzone>.mat` cache exists it is reused; otherwise the
  view factors are ray-traced on the first run.
- Step 4 writes its figures and tables with a `step8_` prefix, its position in
  the full project pipeline.

## Reference

Meili, N., et al. (2020). An urban ecohydrological model to quantify the effect
of vegetation on urban climate and hydrology (UT&C v1.0). *Geoscientific Model
Development*, 13, 335-362. https://doi.org/10.5194/gmd-13-335-2020

## License

The code written for this workflow (`pipeline/`, `examples/` and the workflow
files listed under "UT&C model source") is released under the MIT License, see
[`LICENSE`](LICENSE). The UT&C source code in `UTC_Model/` is third-party code
and is not covered by that license.
