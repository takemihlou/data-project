# Forecasting road speeds in Lyon from floating car data

DS-PAP 2026-2027 data science project by LLOMI Flori, MELLOUKI Anisse.

> **Question.** How well can we forecast the mean speed of each road segment of Lyon one hour ahead, and does a model learnt in normal conditions survive the shock of the March 2020 lockdown?

The project uses a single model, a **random forest**, and only methods practised in the DS-PAP labs: pandas, geopandas, haversine distance, k-means, random forest, `GridSearchCV`, `TimeSeriesSplit` and linear regression.

## Data

Supplied by the teaching team and **not versioned**. Put them in `data/fcd_data/`:

- 35 daily CSV files of GPS points of probe vehicles, without header: `device_id, lat, lon, speed, heading, datetime, link_id` (4-17 Nov. 2019, 3-9 Feb. 2020 and 11-24 Mar. 2020, 24.5 million points);
- `Lyon SIG/`: the shapefile of the road network (59 644 segments, HERE/NAVTEQ attributes).

## Method

1. **Cleaning** (notebook 01). Duplicates, points outside the Lyon area, speeds above 160 km/h and parked vehicles (speed 0 for more than 2 minutes) are removed: 3.3 % of the points. A **GPS jump** (more than 200 km/h between two points of a vehicle, haversine distance) is not removed: the trajectory is cut and the points after the jump count as a **new vehicle** (2 433 jumps).
2. **Zones of Lyon** (notebook 01). k-means on the position of the road segments splits the city into **6 zones**; the number of zones is chosen with the inertia (elbow) and the silhouette score.
3. **Unit of analysis.** One road segment during one hour of one day, kept when at least 3 different vehicles were observed: 2.0 million cells. The target is the mean speed of the cell.
4. **Features** (notebook 02). 20 candidates with simple names, all known before the hour starts (road, calendar, usual speed, previous hour). They are ranked by importance and added one by one; we keep the smallest set whose validation MAE is within 0.1 km/h of the best one, i.e. **7 features**:

| Feature | What it says | Importance |
| --- | --- | --- |
| `usual_speed_this_hour` | mean speed of the segment at the same hour and type of day in November | 44 % |
| `usual_speed_all_day` | mean speed of the segment over all hours in November | 30 % |
| `speed_last_hour` | mean speed of the segment during the previous hour | 17 % |
| `speed_class` | speed category of the segment, 1 = fastest ... 8 = slowest | 5 % |
| `n_obs_all_day` | number of November hours behind `usual_speed_all_day` (how reliable it is) | 2 % |
| `city_speed_last_hour` | mean speed in the whole city during the previous hour | 2 % |
| `n_obs_this_hour` | number of November hours behind `usual_speed_this_hour` (how reliable it is) | 1 % |

1. **Random forest** of 100 trees with `max_features = 0.5` and `min_samples_leaf = 5`, chosen with `GridSearchCV` and a 5-fold `TimeSeriesSplit` on a sample of the training data.
2. **Evaluation.** Chronological split: train on Nov. 2019, validation on Feb. 2020, test on 11-16 Mar. 2020, stress test on the lockdown (17-24 Mar. 2020). For each period a linear regression *predicted = a × observed + b* shows how close the forecasts are to the diagonal.

## Results (notebook 03)

| Period | MAE (km/h) | R² | Mean error (km/h) | Slope *a* |
| --- | --- | --- | --- | --- |
| Train (Nov. 2019) | 4.38 | 0.94 | 0.0 | 0.92 |
| Validation (Feb. 2020) | 6.21 | 0.89 | -0.5 | 0.88 |
| Test (11-16 Mar. 2020) | 6.56 | 0.88 | -1.6 | 0.87 |
| Lockdown (17-24 Mar. 2020) | 11.87 | 0.66 | -9.1 | 0.78 |

A negative mean error means that the forecasts are too slow.

- In normal conditions the forest forecasts the next-hour speed of a segment with an average error of 6.6 km/h. Most of the information comes from the usual speed of the segment and from its speed one hour before.
- During the lockdown the city had about 23 % of its usual activity, never below 75 % in training. The forest cannot extrapolate: it still expects congestion at peak hours and predicts about 9 km/h too slow.
- Forecasting further ahead costs little in normal conditions: test MAE 6.79 km/h at 2 hours and 6.87 km/h at 3 hours.

## Repository

```
├── notebooks/
│   ├── utils.py                                    reading, haversine, cleaning, road network, features
│   ├── plotting.py                                 map of the road network
│   ├── 01_data_preparation_and_exploration.ipynb   cleaning, zones of Lyon, exploration
│   ├── 02_features_and_tuning.ipynb                features, GridSearchCV, choice of the features
│   └── 03_random_forest_results.ipynb              final forest, regression by period, errors
├── results/
│   ├── figures/                                    figures of the report
│   └── tables/                                     tables of the report (CSV)
├── Report/Report_EN.pdf                            project report
├── Final presentation/                             final presentation (pptx and pdf)
└── requirements.txt
```

Not versioned: `data/fcd_data/` (supplied data) and `data/prepared/` (tables written by the notebooks).

## How to run

```
python -m venv .venv
source .venv/bin/activate            # Windows: .venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
```

Put the data in `data/fcd_data/`, then run the three notebooks in order from the `notebooks/` folder. Each one starts with a SETUP cell, as in the labs. Notebooks 01 and 02 save their tables in `data/prepared/`, which the next notebooks read.
