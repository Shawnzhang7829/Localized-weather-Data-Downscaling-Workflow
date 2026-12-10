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

## Repository layout

```
pipeline/
    config.py  epw_io.py
    Step1_archetype.py  Step2_ucm_input.py  Step3_utc_downscale.py  Step4_validate.py
UTC_Model/                      NUS example files; the UT&C source is added here by the user
    README.md                   what belongs in this folder
    +data_functions/
        UEHMForcingData_SG_NATIONAL_UNIVERSITY_OF_S_PORE.m      forcing function with AH injection
        ViewFactor_SG_NATIONAL_UNIVERSITY_OF_S_PORE.mat         view-factor cache
        forcing_SG_NATIONAL_UNIVERSITY_OF_S_PORE_y2040_ssp126.mat   example forcing
    Run_NATIONAL_UNIVERSITY_OF_S_PORE_y2040_ssp126.m            example driver
examples/nus_example_inputs/
    site_params.json                    Step 2 output for the NUS subzone
    NUS_AH_W_m2_floor.csv               Step 1 output for the NUS subzone (default settings)
```

## Third-party code: UT&C

This workflow runs the urban ecohydrological model Urban Tethys-Chloris (UT&C),
developed by Naika Meili, Simone Fatichi and co-authors. **UT&C is not part of
this repository.** Obtain it from its authors before running Step 3:

1. Download https://github.com/NaikaMeili/UTC_ModelCode. The published weather
   files were produced with commit
   [`b7c4c06`](https://github.com/NaikaMeili/UTC_ModelCode/commit/b7c4c0617133681b678ec066cbcd881a8fb97aae)
   of 28 June 2024 (the UT&C code before the building energy model was added).
2. Copy the contents of its `UTC_Model/` folder into the `UTC_Model/` folder of
   this repository. No file of this repository is overwritten.

Step 3 writes the Singapore files into `UTC_Model/` from the UT&C originals:

| File | Origin |
|------|--------|
| `ComputationSG.m` | UT&C's `ComputationZurich.m` from line 30 onward (the main loop), with the site names changed and the `nan*` statistics functions replaced by their `'omitnan'` forms |
| `+data_functions/Data_UEHM_site_SG_<subzone>.m` | UT&C's `Data_UEHM_site_ZH.m` with the parameters of the subzone (geometry, cover fractions, LAI, surface and soil properties) |
| `+data_functions/UEHMForcingData_SG_<subzone>.m` | forcing function written for this workflow; it follows the interface of UT&C's `UEHMForcingData_ZH.m` and reads the hourly AH series |
| `Run_<subzone>_<scenario>.m` | driver script |

`.gitignore` keeps the UT&C source and the files derived from it out of version
control.

Please cite UT&C when you use this workflow:

- Meili, N., et al. (2020). An urban ecohydrological model to quantify the
  effect of vegetation on urban climate and hydrology (UT&C v1.0).
  *Geoscientific Model Development*, 13, 335-362.
  https://doi.org/10.5194/gmd-13-335-2020. The archived release UT&C v1.0 is
  at https://doi.org/10.5281/zenodo.3548147.
- Meili, N., et al. (2021). Vegetation cover and plant-trait effects on outdoor
  thermal comfort in a tropical city. *Building and Environment*, 195, 107733.
  https://doi.org/10.1016/j.buildenv.2021.107733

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

Published companions: the downscaled weather files are at figshare
(https://doi.org/10.6084/m9.figshare.35005411); the online viewer is at
https://shawnzhang7829.github.io/FutureWeather.sg/ (repository
`FutureWeather.sg`).

## Requirements

- Python 3.11 with the packages in `requirements.txt`
- MATLAB with the Optimization Toolbox, and `matlabengine` matching the MATLAB release
- The EnergyPlus `Energy+.idd` file (Step 1 reads IDFs with eppy)
- The UT&C source code in `UTC_Model/`, see "Third-party code: UT&C"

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

### NUS example without the project data

The repository carries the forcing data, the forcing function, the view-factor
cache and the driver of one case (NUS subzone, 2040-2059, SSP1-2.6). With UT&C
copied into `UTC_Model/`, write the two files that derive from UT&C:

```python
import json
from pipeline import config as cfg
from pipeline import Step3_utc_downscale as s3

sp = json.load(open("examples/nus_example_inputs/site_params.json", encoding="utf-8"))
s3.generate_computation_sg(cfg.UTC_MODEL_DIR / "ComputationSG.m")
s3.copy_or_template_site_m(
    sp,
    cfg.UTC_MODEL_DIR / "+data_functions" / "Data_UEHM_site_SG_NATIONAL_UNIVERSITY_OF_S_PORE.m",
    lai_tree_override=s3.urban_tree_lai_for(site_params=sp))
```

Then run `Run_NATIONAL_UNIVERSITY_OF_S_PORE_y2040_ssp126` in MATLAB with
`UTC_Model/` as the current folder.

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

The code in this repository is released under the MIT License, see
[`LICENSE`](LICENSE). UT&C is not part of this repository; all rights in the
UT&C code remain with its authors.

## How to cite

Zhang, S., & Ang, Y. Q. (2026). Localized Weather Data Downscaling Workflow
(v1.0.0). Zenodo. https://doi.org/10.5281/zenodo.25036131

This DOI identifies version 1.0.0; https://doi.org/10.5281/zenodo.25036130
always resolves to the latest version. The citation metadata are in
[`CITATION.cff`](CITATION.cff).
