# Part 1: EDA, data preparation and AutoViML on Kaggle datasets

**Video walkthrough (code + user journey):** [YouTube: Part 1](https://youtu.be/PART1_VIDEO_ID)

| Notebook | Dataset | Task |
|---|---|---|
| [`01_airbnb_nyc_tabular.ipynb`](01_airbnb_nyc_tabular.ipynb) | Airbnb NYC 2019: 48,895 listings, 16 columns of mixed types (IDs, free text, low- and high-cardinality categoricals, lat/long, skewed counts, dates) | Regression: nightly price |
| [`02_delhi_climate_timeseries.ipynb`](02_delhi_climate_timeseries.ipynb) | Daily Delhi Climate: 1,462 + 114 days, 4 weather variables | One-step-ahead forecast of mean temperature |

Both notebooks follow the same pipeline, so they can be compared step by step:

| Step | Airbnb (tabular) | Delhi (time series) |
|---|---|---|
| **Automated EDA** | `pandas_dq` data-quality report, Sweetviz, AutoViz | the same, plus a Sweetviz *train vs test* comparison |
| **Manual EDA** | missingness structure, target transform, borough × room type, geo maps, Pearson vs Spearman, text keywords | date-index checks, rolling means, monthly boxplots, STL decomposition, ACF/PACF, ADF + KPSS |
| **Cleaning** | $0 prices, structural missingness → 0 + flag, recency feature, capping `minimum_nights` | train/test date overlap (leakage), physical-range rules |
| **Imputation** | mean vs median vs KNN vs iterative, scored on artificially hidden values | ffill vs linear vs seasonal (STL) vs KNN, scored on hidden single days **and** 7-day gaps |
| **Anomalies** | IQR, Isolation Forest, LOF, then a 2-of-3 vote | physical rules, rolling robust z-score, STL residuals, Isolation Forest |
| **Clustering** | K-Means location micro-markets (elbow + silhouette), DBSCAN hotspots, host-behaviour clusters | K-Means + GMM weather regimes, compared against the calendar |
| **Feature engineering** | distance to Times Square, name keywords, frequency encoding, log counts, cluster IDs | lags, rolling mean/std, differences, Fourier day-of-year terms, trend index |
| **Feature selection** | correlation filter, mutual information, permutation importance, then AutoViML's SULOV + recursive XGBoost | the same, with a time-ordered validation split |
| **Models** | baselines, Random Forest, AutoViML (raw vs engineered features) | persistence, climatology, Ridge, AutoViML (3 framings) |

## Key findings

**Airbnb**
* All 10,052 missing `reviews_per_month` values belong to listings with **zero reviews**. The missingness is structural, so the right fill is 0 plus a flag, not a statistical imputer.
* Only 313 listings (0.6%) were flagged by at least 2 of the 3 anomaly detectors. They were $10,000/night "rooms" and $10 placeholder prices. Any single detector would have flagged about 1,000 rows, including real luxury listings.
* Location clusters span a 2.8× range in median price. Host-behaviour clustering isolates a "professional operator" segment (hosts with a median of 49 listings, 30-night minimums).
* AutoViML on raw cleaned columns cut dollar MAE by 36% against the naive baseline. With the engineered features it tied a hand-built Random Forest (RMSE 0.40 for both, MAE $48.3 vs $48.8).

**Delhi climate**
* The train and test files **overlap on 2017-01-01** with different values. That row was removed from train to prevent leakage.
* 9 impossible pressure readings (−3 to 7,679 hPa), all from 2016, look like a sensor fault. Temperature and wind "outliers" were mostly real weather, so they were kept.
* Clustering rediscovered Delhi's four seasons (winter, transition, pre-monsoon summer, monsoon) without being given the date.
* Persistence is a tough baseline (MAE 1.32 °C). AutoViML's tree ensembles did worse than persistence when predicting the temperature *level*. Reframing the target as the *daily change* brought AutoViML within 0.05 °C of persistence. Only a Ridge model on the engineered lags beat persistence (1.29 °C).

## Files

* `data/`: raw CSVs as downloaded from Kaggle
* `reports/airbnb/`, `reports/delhi/`: Sweetviz HTML reports (download and open in a browser) and AutoViz PNG charts
* `requirements.txt`: pinned versions that make AutoViML 0.2.x import cleanly on Python 3.12
