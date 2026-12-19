# CASPTime

CASPTime selects and weights contextual factors from a 49-day window for
forecasts 1, 3 and 7 days ahead. This repository provides the model and
data preparation modules, plus a 120-day BiciMad sample. Reproducing the
reported forecast accuracy requires the full study inputs, training
configuration and fitted model weights.

| File | Contents |
|---|---|
| [data.py](data.py) | Chronological splits, feature preparation, factor selection and prompt construction |
| [model.py](model.py) | PyTorch modules for temporal encoding, semantic fusion and horizon-specific prediction heads |
| [examples/](examples/README.md) | BiciMad sample, data sources and CSV field definitions |

## Installation

Use Python 3.11 or 3.12. From the repository root, run

```bash
python -m pip install -r requirements.txt
```

## Prepare the sample data

```python
import pandas as pd
from data import H, Series

frame = pd.read_csv("examples/bicimad_sample.csv", keep_default_na=False)
series = Series(frame, "BiciMad", demo=True)
origin = series.splits[-1][0]
context = series.context(origin)
prompts = [series.prompt(origin, h, context) for h in H]
```

The sample uses a chronological 70/10/20 split. The first forecast for the
final partition uses 49 days of history ending on April 6, 2015. The three
prompts share that history and cover April 7, 9 and 13.

## Configuration

These defaults apply to this repository. To reproduce a specific run,
match its model settings, input feature count and prompt text.

### Model components

`CASPTime` takes a backbone and a `Series` object. With `mode="full"`, the
model uses bidirectional cross-attention and a learned fusion gate.
`load_gpt(path)` loads the tokenizer and a frozen GPT-2 Small backbone.

- For `Series(..., mode="no_cmaf")`, the default fusion adds the masked
  semantic mean to each temporal state. Setting `fusion="concat"` in
  `CASPTime` concatenates the features and projects them to 128 dimensions.
- `load_gpt(path, backbone="light")` builds a two-layer Transformer with
  hidden width 128, four attention heads and feed-forward width 256.
  Each prediction head defaults to 256 hidden units. For a model size
  comparison, `CASPTime(..., light_head_width=960)` widens the three
  prediction heads and keeps the encoder width fixed.

### Prompt format and factor selection

| Dataset | Default format | Factors in `full` | Layout |
|---|---|---|---|
| Beijing, Shanghai and Guangzhou | `concise` | Top 3 of 5 | Short task description and one shared header for all factors |
| BiciMad | `legacy` | Top 2 of 3 | Full task description and field labels repeated for each factor |

Set `prompt_format` in `Series.prompt` to override the dataset default.
The optional `compact` layout combines the full task description with a shared header.
All layouts preserve factor selection, order, numerical precision and
target-day calendar fields. They can produce different token counts and
truncation rates, so use the training layout for an existing checkpoint.

Set `mode` when constructing a `Series` to choose how factors enter the prompt.

| Mode | Which factors enter the prompt | Weights |
|---|---|---|
| `full` | Highest relevance in the current window | Window-specific |
| `fixed` | Highest relevance over the training partition | Window-specific |
| `random` | Sampled without replacement using the seed and origin | Window-specific |
| `uniform` | Same factors as `full` | Equal |

## Data sources

We will continue to update this repository.
For data and material requests, contact **Lu Liu** at
[luliu2025@lzu.edu.cn](mailto:luliu2025@lzu.edu.cn). Third-party data remain
subject to the providers' access conditions.

The following links identify the source providers. They do not download
the processed training files automatically. Some providers require an
account or restrict access to historical records.

### Beijing, Shanghai and Guangzhou (Table 4)

| Variables | Source |
|---|---|
| Daily metro passenger flow | [China Metro Information Network](https://metrodb.org) |
| Public holidays and adjusted working days | [Chinese Government](https://www.gov.cn) |
| Temperature, rainfall and rainfall duration | [China Meteorological Data Network](http://weather.cma.cn) |
| AQI and air pollutant concentrations | [National Urban Air Quality Real-time Publishing Platform](https://air.cnemc.cn:18007) |
| No. 92 and No. 95 gasoline prices | [Eastmoney](https://www.eastmoney.com) |
| Search activity | [Baidu Index](https://index.baidu.com) |
| Inbound and outbound mobility | [Baidu Migration](https://qianxi.baidu.com) |

### Madrid (Section 4.1.5)

| Variables | Source |
|---|---|
| Daily bicycle rentals | [Ayuntamiento de Madrid, BiciMAD. Alta de usuarios y usos por día del servicio público de bicicleta eléctrica](https://datos.madrid.es/dataset/213155-0-bicimad-usos-usuarios) |
| Temperature and precipitation | [Copernicus Climate Data Store, ERA5](https://cds.climate.copernicus.eu/datasets/reanalysis-era5-single-levels?tab=overview) |
| Holidays | [Madrid municipal calendar](https://datos.madrid.es/dataset/300082-0-calendario_laboral) and [Python holidays](https://holidays.readthedocs.io/) |

See the [sample documentation](examples/README.md) for the data sources
and field definitions. Calendar fields use local dates. ERA5 observations
are aligned retrospectively by date, without modeling publication delays.

## Full study periods

Use the [input schema](examples/README.md) for units, calendar encoding and
optional error flags. For full datasets, omit `demo=True` and use the
city name `Beijing`, `Shanghai`, `Guangzhou` or `BiciMad`.

| Dataset | Inclusive period | Training / validation / test days | Joint forecast origins | Default K |
|---|---|---|---|---|
| Beijing, Shanghai, Guangzhou individually | 2021-01-01 to 2025-10-31 | 1235 / 176 / 354 | 1180 / 170 / 348 | 3 of 5 |
| BiciMad | 2014-08-21 to 2021-06-16 | 1744 / 249 / 499 | 1689 / 243 / 493 | 2 of 3 |

All three targets must belong to the same partition. Earlier observations
can be used as history. The loaders enforce these periods for comparability.
Other periods require explicit changes to the split definitions in `data.py`.
