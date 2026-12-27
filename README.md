# Forecasting Next-Day Air Quality Categories at NSW Monitoring Stations

**TECH3300 Machine Learning Applications – Assessment 3 – Group 3**
Scenario code: **A3-G03-EN-CL-TAB** (Environmental · Classification · Tabular)

Group members: Om Prasad Poudel (1890414), Sagar Adhikari (1869404), Angel Lyka Cineta (1872776)

## Contributors
| Contributor | Work in this repository |
|---|---|
| Om Prasad Poudel ([@omp2026](https://github.com/omp2026)) | Dataset, data functions, data preparation and exploratory analysis (notebook 01); baseline, neural network and model comparison (notebooks 02–04, developed with AI assistance) |

## Use of generative AI
Claude (Anthropic) was used to write code and draft findings for the baseline, neural network and model comparison (notebooks 02–04).

## Project goal
Predict tomorrow's air quality category (Good, Fair, Poor or worse) at NSW monitoring stations, so that agencies and councils can warn sensitive people a day ahead. A random forest baseline is compared with a deep neural network and a simple persistence forecast.

## Status (Week 10 checkpoint)
**Completed**
- [x] Dataset downloaded (14 stations, 2018–2024)
- [x] Reusable data-loading and cleaning functions (`src/data_utils.py`), with tests in notebook 01
- [x] Data cleaning, exploratory analysis, features and next-day target (`01_data_preparation_and_eda.ipynb`)
- [x] Persistence benchmark and random forest baseline (`02_baseline_random_forest.ipynb`)
- [x] Deep neural network, tuned on 2023 (`03_deep_neural_network.ipynb`)
- [x] Model comparison on the 2024 test year (`04_final_comparison.ipynb`)

**Still to do**
- [ ] Confirm the cause of Albury's category labels (see Known data issues)
- [ ] Final report
- [ ] Individual videos

## Dataset
- **Source:** NSW Government, [NSW Air Quality Data Services](https://www.airquality.nsw.gov.au/air-quality-data-services), retrieved through the NSW Air Quality API
- **Licence:** Creative Commons Attribution 3.0 Australia
- **File:** `data/raw/nsw_air_quality_daily_2018_2024.csv` (35,798 rows)
- **Columns:** station, region, date, daily averages of PM2.5, PM10, NO2, ozone, CO and SO2, and the official daily site air quality category

To download the data again, use the NSW Air Quality data download facility: choose *Site averages → Daily* for the six pollutants and *Site AQC → Daily* for the category, for the same 14 stations and 1 Jan 2018 to 31 Dec 2024.

## Results (2024 test year, macro F1)
| Model | All 12 stations | Without Albury |
|---|---|---|
| Persistence (tomorrow = today) | 0.684 | 0.401 |
| Random forest | 0.684 | 0.401 |
| Deep neural network (mean of 5 seeds) | 0.693 | 0.429 |

Neither model clearly beats persistence. Only 4 of the 307 Poor days in 2024 are outside Albury, so the test year says little about Poor days elsewhere.

## Known data issues
- Tamworth and Wagga Wagga North have no category labels, so the models cover 12 stations.
- From October 2021, most Albury days are labelled Poor or worse although its PM2.5 and PM10 are low. The cause is unconfirmed, so results are reported with and without Albury.

## Repository structure
```
├── data/raw/                          raw CSV (unchanged)
├── src/data_utils.py                  reusable loading, cleaning, feature and split functions
├── src/model_utils.py                 reusable model and evaluation functions
├── src/dnn_utils.py                   reusable neural network preprocessing, model and training
├── 01_data_preparation_and_eda.ipynb  cleaning, function tests, charts, features
├── 02_baseline_random_forest.ipynb    persistence benchmark, random forest, validation results
├── 03_deep_neural_network.ipynb       tuning, training and validation of the neural network
├── 04_final_comparison.ipynb          2024 test results for all three forecasts
├── docs/                              project proposal
├── requirements.txt
└── README.md
```

## How to run
1. Install Python 3.10 or later.
2. Clone this repository and open the folder in PyCharm (or a terminal).
3. Install the packages: `pip install -r requirements.txt`
4. Open `01_data_preparation_and_eda.ipynb` and run all cells from the repository's root folder.
   It creates `data/processed/model_ready.csv`, the model-ready data.
5. Open `02_baseline_random_forest.ipynb` and run all cells. It prepares the same data directly from the raw CSV.
6. Open `03_deep_neural_network.ipynb` and run all cells (about 2 minutes on 4 CPU cores).
7. Open `04_final_comparison.ipynb` and run all cells.
