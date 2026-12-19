# Daily input files

## BiciMad example

[bicimad_sample.csv](bicimad_sample.csv) joins daily rental totals, weather
and holiday labels by Madrid local date. These 120 rows were assembled for
the example. They fall within the study's training period and contain no
individual trip or rider records.

The example uses the following split. Each forecast origin requires 49 days
of history and all three target dates must fall in the same partition.

| Sample partition | Dates in 2015 | Days | Forecast origins |
|---|---|---:|---:|
| Training | Jan 1 to Mar 25 | 84 | 29 |
| Validation | Mar 26 to Apr 6 | 12 | 6 |
| Test | Apr 7 to Apr 30 | 24 | 18 |

Use `Series(frame, "BiciMad", demo=True)` for this file. The
[sample preparation example](../README.md#prepare-the-sample-data) shows
how to read the CSV and build the context for one forecast origin.

The 18 origins in the final partition run from April 6 through April 23.
On this sample, both `full` and `fixed` select rainfall and temperature
at every origin. Both modes then use the current window to rank and
weight the factors, so their prompts coincide.

### Sample sources

- Daily rentals from Ayuntamiento de Madrid, [BiciMAD](https://datos.madrid.es/dataset/213155-0-bicimad-usos-usuarios), via the [skforecast dataset mirror](https://raw.githubusercontent.com/skforecast/skforecast-datasets/main/data/bicimad_users.csv).
- Daily rainfall and mean temperature derived from Copernicus Climate Change Service information (ERA5), processed via [Open-Meteo](https://open-meteo.com/en/docs/historical-weather-api). Weather data attribution under [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). The European Commission and ECMWF are not responsible for this use.
- Holiday labels from the Spanish and Madrid calendars in Python holidays. Only a binary holiday category and its phase are retained.

## Preparing a full CSV

Use UTF-8 CSV, one row per local calendar day in ascending order. Supply raw
units with no missing values, duplicated dates or gaps. Avoid fitting any scaling
or imputation on the entire series.

| Fields | Definition | Required for |
|---|---|---|
| `date`, `flow` | YYYY-MM-DD and nonnegative daily target in ten thousand passengers or individual bicycle rentals | Both |
| `holiday` | Official holiday type or the literal `None` | Both |
| `adjusted`, `phase` | Adjusted workday 0/1 and predetermined calendar phase, e.g. During or None | Both |
| `temperature`, `rain` | Daily mean temperature in °C and daily rainfall in mm | Both |
| `temp_max`, `temp_min`, `duration` | Temperature extremes and rainfall duration in consistent units | Metro |
| `aqi`, `pm25`, `pm10`, `so2`, `co`, `no2`, `o3` | Air quality indicators | Metro |
| `p92`, `p95`, `inflow`, `outflow`, `search` | Fuel prices, migration indices and search index | Metro |
| `confirmed_error` | Optional binary flag for a verified measurement error in the historical input | Both |

Metro holiday values must match the keys of `WINDOWS` in [data.py](../data.py).
Each holiday type must be represented in the training period. For BiciMad,
one possible encoding is `Public holiday` for all holidays, `None` otherwise,
and `adjusted=0` when there are no adjusted working days. Record any such
choices in your own experiment notes. Use only calendar information that was
available at the forecast origin.

A flag of 1 replaces a historical input with the median of earlier valid
observations for that weekday. Targets are preserved. Omit the column if no
verified correction log is available. Do not mark genuine closures as errors.
The model fits separate temperature and air-quality PCA transforms on the
metro training partition, retaining at least 90% of variance. Numerical inputs
are standardized using training statistics. Semantic indices use a separate
training-based min-max transform with clipping.

The example CSV quotes the multiword label `"Public holiday"`. Use
`pd.read_csv(path, keep_default_na=False)` to preserve `None` as a calendar
label. Keep private data and correction logs outside the checkout.
