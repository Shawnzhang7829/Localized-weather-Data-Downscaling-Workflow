# UTC_Model

This folder is where the workflow expects the MATLAB source code of the urban
ecohydrological model UT&C. **The UT&C source is not included in this
repository.** Download it from https://github.com/NaikaMeili/UTC_ModelCode and
copy the contents of its `UTC_Model/` folder into this folder; see
"Third-party code: UT&C" in the main README.

Files kept here (NUS subzone, 2040-2059, SSP1-2.6), all written by this
workflow:

| File | Content |
|------|---------|
| `Run_NATIONAL_UNIVERSITY_OF_S_PORE_y2040_ssp126.m` | driver script of the example |
| `+data_functions/UEHMForcingData_SG_NATIONAL_UNIVERSITY_OF_S_PORE.m` | forcing function with the hourly anthropogenic heat series; it follows the interface of UT&C's `UEHMForcingData_ZH.m` |
| `+data_functions/UEHMForcingData_SG.m` | the same function without a subzone suffix |
| `+data_functions/forcing_SG_NATIONAL_UNIVERSITY_OF_S_PORE_y2040_ssp126.mat` | forcing data of the example |
| `+data_functions/ViewFactor_SG_NATIONAL_UNIVERSITY_OF_S_PORE.mat` | view-factor cache of the example |

`ComputationSG.m` and `+data_functions/Data_UEHM_site_SG_<subzone>.m` derive
from UT&C files and are written by Step 3 once UT&C is in place. They are not
tracked by git.
