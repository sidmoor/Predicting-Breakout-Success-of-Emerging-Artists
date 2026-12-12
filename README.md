# Release Impact Forecaster

**Will a new release bring an artist listening growth that lasts?**

This project forecasts how a planned single or album will affect an artist's ListenBrainz audience, using only what is known on release day. A Streamlit app (`app.py`) lets you pick an artist, a release type and a date, and returns the probability that listening is still at least 20% above its pre-release level 8 to 11 weeks after release.

The repository keeps its original name, *Predicting Breakout Success of Emerging Artists*. We changed the question because the artists who later broke out had very few ListenBrainz listeners beforehand, so breakout labels were too noisy. Release bumps can be measured for any artist with an existing audience, and every release becomes a training example.

Forecasts describe **ListenBrainz listeners only**, not total streams or an artist's whole audience.

## Pipeline at a glance

```
1. Data retrieval   scripts/fetch_releases.py      ListenBrainz fresh-releases API  -> 1.44M releases
                    scripts/scan_dump_weekly.py    ListenBrainz Spark dump (257 GB) -> weekly aggregates
2. Cleaning         scripts/build_panels.py        exact weekly panels: artist, recording, platform
                    scripts/build_release_dataset.py  filters, targets, features, splits -> 112,415 releases
3. Calendar         scripts/add_calendar_features.py  holidays, events, crowding (also run inside step 2)
4. Export           release_dataset_calendar.csv   the dataset as CSV, used by the notebook and the app
5. Model training   logistic_model_training_and_evaluation.ipynb  -> random_forest_pipeline.pkl
6. App              app.py                          reads the CSV + the .pkl, serves forecasts
```

Steps 1 to 3 take several hours and only need to run when the data changes. To retrain the model or run the app, you only need `release_dataset_calendar.csv`, which is committed.

## Repository layout

| Path | What it is |
|---|---|
| `app.py` | Streamlit app: artist lookup, sustained-growth forecast, release history chart |
| `random_forest_pipeline.pkl` | Trained model artifact loaded by the app (model, feature list, threshold) |
| `release_dataset_calendar.csv` | Modeling dataset with calendar features: 112,415 rows × 86 columns. Input to the notebook and the app. |
| `logistic_model_training_and_evaluation.ipynb` | Model training, threshold selection, evaluation, and the cell that saves the `.pkl` |
| `scripts/` | Data pipeline steps 1 to 3 |
| `src/release_impact/` | Shared pipeline code: `lb_dump.py` (dump streaming), `enrich.py` (metadata APIs), `release_calendar.py` (calendar features, also imported by the app), `config.py` (paths and time windows) |
| `data/reference/industry_events.csv` | Hand-compiled dates for Spotify Wrapped, the Grammys, the Grammy eligibility cutoff and Coachella, 2020 to 2026 |
| `src/claude_calendar_effects_eda.ipynb` | Analysis of how holidays, seasons and industry events relate to release lift |
| `data_retrieval.ipynb` | Small runnable examples of every API and dump call |
| `data/processed/release_dataset.csv` | An earlier 69-column export without calendar features. Superseded by `release_dataset_calendar.csv`. |
| `MusicBrainzDataImport.ipynb`, `emerging_artist_features_*.csv`, `lb_top_artists_cache.csv` | From the earlier breakout-artist approach. Not used by the pipeline, notebook or app. |

## Use the published application

Access the working application here: [Open the Release Impact Forecaster](https://predicting-release-impact.streamlit.app/).

If the app is asleep, you’ll see a prompt to click **“Yes, get this app back up!”** You do not need to install dependencies or run any code to use the published app. 

## Optional: Run the app locally

```
pip install streamlit altair "pandas>=2.2" "numpy>=2" scikit-learn
streamlit run app.py
```

Run from the repository root. The `.pkl` was saved with NumPy 2, so NumPy 1.x cannot load it. If loading fails with a scikit-learn version error, retrain the model (step 5) in your environment.

## 1. Data retrieval

| Source | What we take | Access | Licence |
|---|---|---|---|
| ListenBrainz Spark full dump | Every public listen: time, user ID, artist, recording and release IDs | HTTP range requests into a ~257 GB tar at `data.metabrainz.org` | CC0 |
| ListenBrainz `fresh-releases` API | Release dates for every MusicBrainz release, 2020 to 2026 | `api.listenbrainz.org` | CC0 |
| ListenBrainz and MusicBrainz metadata APIs | Artist type, area, genres, labels, track lists | `api.listenbrainz.org`, `musicbrainz.org` (1 request per second) | Core data CC0; genres and tags CC BY-NC-SA |

**`scripts/fetch_releases.py`** (about 15 minutes) calls `fresh-releases` in 90-day windows and fills any empty days with 3-day calls. Every response is cached in `data/raw/lb_api/`, so a rerun fetches only missing windows. Output: `data/interim/releases_raw.parquet` with 1,441,185 releases.

**`scripts/scan_dump_weekly.py`** (about 2.5 hours, resumable) reads the listening history without downloading the archive:

1. It indexes the tar by reading each member's 512-byte header with range requests, and caches the index in `data/raw/lb_dumps/`.
2. It binary-searches the time-ordered files to find the 836 covering 2021-01-01 to 2026-10-29.
3. It reads only 5 columns from each file and aggregates them in DuckDB into user × artist × week, recording × week and user × week tables. Raw listens are never stored.
4. It downloads 4 files in parallel, retries when the server throttles, and writes each output atomically, so a crash never leaves a partial file.

Output: about 5.6 GB in `data/interim/weekly_scan_<dump id>/`. ListenBrainz replaces full dumps every few weeks, so a rerun uses a newer dump and gives slightly different counts.

## 2. Cleaning and dataset construction

**`scripts/build_panels.py`** combines the per-file counts into exact weekly totals. A week's listens span about 2 dump files, so distinct listeners are counted only after combining. Weeks start on **Friday**, the usual release day. Artists are processed in 16 hash buckets to keep memory under 8 GB. It writes 4 panels to `data/processed/`:

| Panel | Grain | Rows |
|---|---|---|
| `platform_week.parquet` | week | 304 |
| `artist_week.parquet` | artist × week: listens, listeners, repeat and new listeners | 16.8 million |
| `recording_week.parquet` | recording × week: listens | 68 million |
| `release_recordings.parquet` | which recordings were heard on which release | 4.1 million |

**`scripts/build_release_dataset.py`** (a few hours, mostly MusicBrainz at 1 request per second) builds one row per **artist × release group**. Week 0 contains the release date. Features use only weeks −12 to −1; targets use weeks 0 to 11.

| Filter | Releases left |
|---|---|
| Release groups fetched, 2020 to 2026 | 1,441,185 |
| Studio album, EP or single with a credited artist (no live albums, compilations or remixes) | 1,258,593 |
| 12 full weeks of data before and after (released 2021-03-25 to 2026-08-12) | 1,010,648 |
| Artist averaged at least 20 weekly listeners in weeks −12 to −1 | **112,415** (14,120 artists) |
| Clean: no other release by the artist in weeks −2 to +3 (flagged as `is_clean`, not dropped) | 72,043 |

The script also:
- **Builds the targets:** 4-week lift, `sustained` (weeks 8–11 at least 20% above baseline, used by the app), decay time, new-listener retention and catalog spillover.
- **Builds the features:** pre-release audience size, trend, volatility and engagement; release history; track lists (matched by recording, so lead singles aren't split from their albums); featured artists; and metadata.
- **Assigns the split by release date:** `train` before 2024, `val` 2024, `test` 2025 onward.
- **Writes a quality report:** `data/processed/release_dataset_quality.md`, with row counts after each filter, split sizes and column coverage.

Known data limitations:
- **Missing artist IDs:** about 14% of listens have no MusicBrainz artist ID and are dropped.
- **Snapshot metadata:** genre, area and labels are current values, not values as of release day.
- **Missing genres:** 23.5% of releases have no genre.
- **Short "new" history:** "new listener" counts from 2021-01-01 onward only.

## 3. Calendar features

`src/release_impact/release_calendar.py` adds features that are known before release:
- **Season and week of year**
- **US holidays:** release within ±7 days of a major US holiday, and whether a holiday or Christmas falls in the baseline or outcome window
- **Industry events:** days to Spotify Wrapped and to the Grammy cutoff, and whether an event falls in the outcome window (dates from `data/reference/industry_events.csv`)
- **Crowding:** releases on the same Friday
- **Platform seasonality:** expected platform lift from earlier years

Two columns, `platform_lift_4w` and `log_lift_4w_platform_adj`, use post-release weeks. They are for analysis only and must never be used as features.

`build_release_dataset.py` adds these on a full build. To change a holiday, an event date or a calendar feature without a rebuild that takes hours, run:

```
python scripts/add_calendar_features.py --csv
```

It rewrites only the calendar columns of `data/processed/release_dataset.parquet`. It refuses to save unless the row count and all other columns are unchanged and a leakage check on 200 rows passes. With `--csv` it also writes `data/processed/release_dataset.csv`.

## 4. Export for the notebook and the app

The notebook and the app both read `release_dataset_calendar.csv` from the repository root. After any rebuild, refresh it:

```
python scripts/add_calendar_features.py --csv
cp data/processed/release_dataset.csv release_dataset_calendar.csv
```

The file has 112,415 rows. The notebook warns if a copy has a different count, because an earlier shared copy was missing test rows.

## 5. Model training

Open `logistic_model_training_and_evaluation.ipynb`, locally or in Colab (upload `release_dataset_calendar.csv` to the Files panel first), and run all cells.

- **Target:** `sustained`.
- **Rows:** only clean releases. Training has 34,386 releases (21.5% sustained), validation 14,253 (19.4%) and test 23,404 (23.7%).
- **Features (17):**
  - Audience: `pre_listeners_12w`, `pre_listener_slope_12w`, `pre_growth_4v8`, `pre_listener_cv_12w`, `pre_listens_per_listener`, `pre_repeat_listener_ratio`
  - History: `n_prior_releases`, `days_since_last_release`
  - Release: `primary_genre`, `release_type`
  - Calendar: `season`, `near_us_holiday`, `nearest_us_holiday`, `christmas_in_baseline`, `days_to_wrapped`, `days_to_grammy_cutoff`, `n_releases_same_week`
- **Preprocessing:** the median fills missing numeric values (also scaled for Logistic Regression) and the most frequent value fills missing categorical ones, which are then one-hot encoded. This runs inside each scikit-learn `Pipeline`, so it is fit on training data only.
- **Models:** Logistic Regression and a Random Forest (200 trees, `min_samples_leaf=5`, balanced class weights).
- **Threshold:** the cutoff from 0.05 to 0.80 with the best F1 on the 2024 validation set, chosen separately for each model.
- **Artifact:** the cell after threshold selection saves `random_forest_pipeline.pkl`, a dict with `model` (the fitted Random Forest pipeline), `features`, `numeric_features` and `threshold`.

The 2025+ test releases are held back for one final evaluation and are not used to choose models or thresholds.

**Validation results** (2024 releases, from the run saved in the notebook):

| Model | Threshold | ROC-AUC | PR-AUC | Precision | Recall | F1 |
|---|---|---|---|---|---|---|
| Random Forest | 0.30 | 0.665 | 0.330 | 0.257 | 0.749 | 0.383 |
| Logistic Regression | 0.20 | 0.651 | 0.319 | 0.280 | 0.583 | 0.378 |

Sustained growth is 19.4% of validation releases, so a random ranking would score a PR-AUC of about 0.19. These saved outputs come from a run with 16 features, before `release_type` was added. Rerun the notebook to get metrics for the current 17-feature model.

## 6. The app (`app.py`)

At startup the app loads `release_dataset_calendar.csv` and `random_forest_pipeline.pkl`. It checks that the artifact has a model, features and a threshold, that `release_type` is among the features, and that every feature is a column in the dataset.

For a chosen artist, release type (Single or Album) and future date, it builds one input row as follows:

| Inputs | Where they come from |
|---|---|
| Audience features and `primary_genre` | The artist's most recent release in the dataset, as a stand-in for their current audience |
| `n_prior_releases`, `days_since_last_release` | That release's count plus 1, and the days from it to the planned date |
| `season`, `near_us_holiday`, `nearest_us_holiday`, `christmas_in_baseline` | Computed for the planned date with the same holiday rules as the pipeline (`us_holidays` from `release_calendar.py`) |
| `days_to_wrapped`, `days_to_grammy_cutoff`, `n_releases_same_week` | Medians over past release weeks within ±1 week of the same week of the year |

The app shows the Random Forest's probability of sustained growth and a yes/no call at the saved threshold. If any input is missing, it says which ones; the pipeline's imputers fill them. Below the forecast are the artist's type, area and genres, a table of their releases with 12-week-before and 4-week-after listeners, and a chart of those averages around each release.

Things to keep in mind when reading a forecast:
- **Stale audience data:** the audience data comes from the artist's latest release in the dataset (which ends August 2026), not from live listening.
- **Limited coverage:** only the 14,120 artists in the dataset can be looked up, and EPs are not offered as a release type.
- **Associations, not causes:** the forecast reflects historical patterns, not the effect of choosing a particular date.

## Full rebuild

```
python scripts/fetch_releases.py
python scripts/scan_dump_weekly.py
python scripts/build_panels.py
python scripts/build_release_dataset.py
python scripts/add_calendar_features.py --csv
cp data/processed/release_dataset.csv release_dataset_calendar.csv
# then rerun logistic_model_training_and_evaluation.ipynb to regenerate random_forest_pipeline.pkl
```

The pipeline needs Python 3.10+ with `requests`, `pandas`, `numpy`, `pyarrow` and `duckdb`, and is run from the repository root. `data/raw/`, `data/interim/` and the parquet files in `data/processed/` are local working files: the scripts recreate them, and they are too large for GitHub.
