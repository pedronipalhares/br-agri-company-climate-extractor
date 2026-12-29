# Brazil · Agri company climate

Compare weather across listed farm portfolios. Changes in planted area and the mix of locations can move the weighted series even in a normal season.

**Climate and water** · Python 3.11 · [Portfolio index](https://github.com/pedronipalhares/br-slaughter-ibge-extractor/tree/portfolio)

> **Download verified** · The live run produced 4 local file(s) and passed the runner’s output checks. This confirms retrieval at test time. It does not establish that every historical period is complete.

## Data and method

**Source** — `power.larc.nasa.gov`

1. [br_agri_company_climate](extractors/br_agri_company_climate.py) → `BR_AGRI_COMPANY_CLIMATE_ASSET_MONTHLY.csv`, `BR_AGRI_COMPANY_CLIMATE_SEASON_INDICES.csv`, `BR_AGRI_COMPANY_CLIMATE_WEIGHTED_DAILY.csv` and additional files.

**Implementation guide** — [`load_registry()`](extractors/br_agri_company_climate.py#L123) · [`_fetch_point_daily()`](extractors/br_agri_company_climate.py#L183) · [`_fetch_history()`](extractors/br_agri_company_climate.py#L249) · [`fetch_asset_daily()`](extractors/br_agri_company_climate.py#L262) · [`build_season_indices()`](extractors/br_agri_company_climate.py#L459) · [`extract()`](extractors/br_agri_company_climate.py#L785) · [`run()`](extractors/br_agri_company_climate.py#L818)

Included reference files are [agri_company_assets.json](config/agri_company_assets.json). Review these mappings and assumptions when updating the methodology.

## Installation

Use an isolated environment. The commands below use macOS or Linux.

```sh
git clone https://github.com/pedronipalhares/br-agri-company-climate-extractor.git
cd br-agri-company-climate-extractor
python3.11 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
```

## Access and configuration

The code does not require an API key. Access remains subject to the source provider’s terms and availability.

## Run and verify

```sh
python -m unittest -v
python run.py --check
python run.py
```

The tests load the source modules with outbound connections disabled and check local file writes, empty results, path containment and log redaction. The second command prints the [execution plan](source.json) without downloading data. The final command runs the pipeline.

## Outputs

Look under `datasets/`. The runner checks for populated files and reports how many were written during this run. A prior file can remain available when the source has no update. Check observation dates before using it.

| File or pattern | Fields and units |
| --- | --- |
| `BR_AGRI_COMPANY_CLIMATE_ASSET_MONTHLY.csv` | `asset_id`, `company`, `asset_name`, `crop_class`, `state_province`, `Month`, `Temperature_C`, `Temp_Max_C`, `Temp_Min_C`, `Precipitation_mm`, `Rain_Days`, `Solar_MJ_m2`, `Humidity_pct`, `ET0_mm` and 2 more |
| `BR_AGRI_COMPANY_CLIMATE_SEASON_INDICES.csv` | `asset_id`, `company`, `asset_name`, `country`, `state_province`, `crop_class`, `calendar`, `crop`, `season`, `season_start_year`, `harvest_season`, `window_start`, `window_end`, `full_days` and 169 more |
| `BR_AGRI_COMPANY_CLIMATE_WEIGHTED_DAILY.csv` | `company`, `crop_class`, `Date`, `Temperature_C`, `Temp_Max_C`, `Temp_Min_C`, `Precipitation_mm`, `Solar_MJ_m2`, `Humidity_pct`, `ET0_mm`, `assets_in_perimeter`, `area_ha_in_perimeter`, `weight_basis` |
| `BR_AGRI_COMPANY_CLIMATE_ASSET_DAILY.csv` | Source-dependent fields. Inspect the output header. |

## Inspect a result

Run this from the repository root after a successful refresh.

```python
from pathlib import Path

import pandas as pd

files = sorted(Path("datasets").glob("BR_AGRI_COMPANY_CLIMATE_ASSET_MONTHLY.csv"))
if not files:
    raise FileNotFoundError("Check the download summary and available products.")
frame = pd.read_csv(files[0], low_memory=False)
print(files[0].name, frame.shape)
print(frame.columns.tolist())
print(frame.tail(5).to_string(index=False))
```

## Troubleshooting and reproducibility

- **Access error** — Check the provider’s availability and your access rights. For HTTP 429, wait before retrying. Keep certificate verification enabled.
- **Empty or changed output** — Compare the source release with the expected fields above. Review the parser before filling gaps or treating missing values as zero.
- **Revision history** — Archive dated copies outside Git and record the retrieval date and source release. Re-running the same query can revise prior periods.

The repository tracks code and declared reference files. Credentials, local inputs, downloaded data, logs and virtual environments stay out of Git. Review the original provider’s terms before sharing derived data.
