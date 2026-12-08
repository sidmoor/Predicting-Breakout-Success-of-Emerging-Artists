import altair as alt
import numpy as np
import pandas as pd
import streamlit as st
import pickle
import json
from datetime import date, timedelta
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).parent / "src"))
from release_impact.release_calendar import us_holidays

st.set_page_config(page_title="Release Impact Forecaster", layout="wide")

@st.cache_data
def load_data():
    # Load release dataset with calendar and listener metrics
    data = pd.read_csv(Path(__file__).parent / "release_dataset_calendar.csv")
    data["release_date"] = pd.to_datetime(data["release_date"], errors="coerce")
    return data


def calendar_prediction_features(release_date, history):
    # Extract calendar and market features for a hypothetical release on release_date
    # Uses artist's historical release patterns to estimate seasonal and competitive context
    release_date = pd.Timestamp(release_date)
    t0_week = release_date + pd.Timedelta(days=(4 - release_date.day_of_week) % 7)

    holidays = us_holidays(
        start=(release_date - pd.DateOffset(years=1)).strftime("%Y-%m-%d"),
        end=(release_date + pd.DateOffset(years=1)).strftime("%Y-%m-%d"),
    )
    holiday_dates = pd.to_datetime(holidays["date"])
    days_from_holiday = (release_date - holiday_dates).dt.days
    nearest_holiday_index = days_from_holiday.abs().idxmin()
    days_to_nearest_holiday = int(days_from_holiday.loc[nearest_holiday_index])
    near_holiday = abs(days_to_nearest_holiday) <= 7

    christmas_dates = holiday_dates.loc[holidays["holiday"].eq("Christmas")]
    christmas_in_baseline = (
        christmas_dates.gt(t0_week - pd.Timedelta(weeks=12))
        & christmas_dates.lt(t0_week)
    ).any()

    # Extract seasonal patterns from artist's historical release schedule
    weekly_history = history[
        ["t0_week", "days_to_wrapped", "days_to_grammy_cutoff", "n_releases_same_week"]
    ].copy()
    weekly_history["t0_week"] = pd.to_datetime(
        weekly_history["t0_week"], errors="coerce"
    )
    weekly_history = weekly_history.dropna(subset=["t0_week"]).drop_duplicates(
        "t0_week"
    )
    target_week = (t0_week.day_of_year - 1) // 7
    historical_week = (weekly_history["t0_week"].dt.day_of_year - 1) // 7
    week_distance = (historical_week - target_week).abs()
    week_distance = np.minimum(week_distance, 53 - week_distance)
    seasonal_history = weekly_history.loc[week_distance <= 1]

    def seasonal_median(column):
        values = seasonal_history[column].dropna()
        return float(values.median()) if not values.empty else float("nan")

    month = release_date.month
    season = (
        "winter" if month in (12, 1, 2)
        else "spring" if month in (3, 4, 5)
        else "summer" if month in (6, 7, 8)
        else "fall"
    )
    return {
        "season": season,
        "near_us_holiday": near_holiday,
        "nearest_us_holiday": (
            holidays.loc[nearest_holiday_index, "holiday"] if near_holiday else "none"
        ),
        "christmas_in_baseline": bool(christmas_in_baseline),
        "days_to_wrapped": seasonal_median("days_to_wrapped"),
        "days_to_grammy_cutoff": seasonal_median("days_to_grammy_cutoff"),
        "n_releases_same_week": seasonal_median("n_releases_same_week"),
    }


def make_prediction_input(profile, release_date, release_type, history, features):
    # Prepare input vector for the prediction model by combining listener history,
    # calendar features, and release metadata into a single feature row
    prediction = profile.reindex(features).to_dict()
    latest_release_date = profile["release_date"]
    prediction.update(calendar_prediction_features(release_date, history))
    prediction["release_type"] = release_type
    prediction["n_prior_releases"] = profile["n_prior_releases"] + 1
    prediction["days_since_last_release"] = (
        (pd.Timestamp(release_date) - latest_release_date).days
        if pd.notna(latest_release_date)
        else float("nan")
    )
    return pd.DataFrame([prediction], columns=features)

df = load_data()

# User input section: select artist and planned release parameters
st.title("Release Impact Forecaster", text_alignment="center")
st.caption(
    "Explore an artist's listening history and plan a future release.",
    text_alignment="center",
)

artists = sorted(df["artist_name"].dropna().unique())
today = date.today()
minimum_release_date = today + timedelta(days=1)
with st.container(border=True):
    st.subheader("Plan a release", text_alignment="center")
    artist_col, type_col, date_col = st.columns([2, 1, 1])
    with artist_col:
        artist = st.selectbox(
            "Search for an artist", artists, index=None, placeholder="Choose an artist"
        )
    with type_col:
        release_type = st.selectbox("Planned release type", ["Single", "Album"])
    with date_col:
        release_date = st.date_input(
            "Planned release date",
            value=today + timedelta(days=30),
            min_value=minimum_release_date,
        )

@st.cache_resource
def load_model():
    # Load trained random forest classifier and associated metadata
    path = Path(__file__).parent / "random_forest_pipeline.pkl"
    with path.open("rb") as file:
        artifact = pickle.load(file)
    if not isinstance(artifact, dict) or not {
        "model", "features", "threshold"
    }.issubset(artifact):
        raise ValueError("The saved prediction artifact has an invalid format.")
    return artifact

if artist is None:
    st.info("Choose an artist to see their release history and forecast.")
    st.stop()

# Retrieve the artist's most recent release to use as a listener-history baseline
artist_releases = df.loc[df["artist_name"].eq(artist)].sort_values("release_date")
profile = artist_releases.iloc[-1]
genres = profile["mb_genres"]
if pd.notna(genres):
    genres = ", ".join(genre.strip().title() for genre in genres.split(";"))

st.subheader(artist, text_alignment="center")
type_col, area_col, genre_col = st.columns([1, 1, 2])
for column, label, value in [
    (type_col, ":material/person:  Artist type", profile["artist_type"]),
    (area_col, ":material/location_on:  Area", profile["area"]),
    (genre_col, ":material/music_note:  Genres", genres),
]:
    with column.container(border=True, height="stretch"):
        st.caption(label)
        st.write(value if pd.notna(value) else "Not available")

# Load model and validate compatibility with dataset
artifact = load_model()
features = artifact["features"]
if "release_type" not in features:
    raise ValueError(
        "The saved model does not include release type. Retrain it using "
        "logistic_model_training_and_evaluation.ipynb."
    )
missing_columns = sorted(set(features) - set(df.columns))
if missing_columns:
    raise ValueError(
        f"The release dataset is missing model feature columns: {', '.join(missing_columns)}"
    )

# Generate prediction for the planned release
prediction_input = make_prediction_input(profile, release_date, release_type, df, features)
model = artifact["model"]
classes = list(model.classes_)
if 1 not in classes:
    raise ValueError("The saved model does not include the sustained-growth class.")
probability = float(
    model.predict_proba(prediction_input)[0][classes.index(1)]
)
threshold = float(artifact["threshold"])
if not 0 <= threshold <= 1:
    raise ValueError("The saved model threshold must be between 0 and 1.")

st.subheader("Sustained-growth prediction", text_alignment="center")
_, metric_col, result_col, _ = st.columns([1, 4, 6, 1], vertical_alignment="center")
with metric_col:
    st.metric("Probability of sustained growth", f"{probability:.1%}", border=True)
with result_col:
    if probability >= threshold:
        st.success(f"Predicted sustained growth (model threshold: {threshold:.0%})")
    else:
        st.info(f"Predicted no sustained growth (model threshold: {threshold:.0%})")

# Check for missing features that the model will impute from training data
missing_input_features = prediction_input.columns[
    prediction_input.isna().any()
].tolist()
if missing_input_features:
    st.warning(
        f"Some inputs are unavailable ({', '.join(missing_input_features)}). "
        "The model fills them using values from its training data."
    )
st.caption(
    f"Uses listener-history features from the artist's latest recorded release "
    f"({profile['release_date']:%b %Y}) as a proxy for the planned release. "
    "Calendar and market-crowding estimates use comparable historical weeks. "
    "Sustained growth means listener activity stays at least 20% above baseline "
    "in weeks 8-11 after release. "
    "This estimate is not a guarantee of future performance."
)


chart_slot = st.container()
chart_slot.subheader("Release impact on listening", text_alignment="center")
chart_slot.caption(
    "All dated albums and singles for the selected artist are marked by vertical lines "
    "(gray dashed for albums and blue dotted for singles). Points show "
    "the average weekly unique listeners in the 12 weeks before and 4 weeks "
    "after each release, placed approximately at the midpoint of each window. "
    "The dashed line connects these averages, including overlapping windows, and  "
    "it does not show observed weekly counts. Hover over points or release "
    "markers for details. Select a release in the table to highlight it."
)

st.subheader("Releases and listener metrics", text_alignment="center")
columns = {
    "release_name": "Release Name",
    "release_type": "Release Type",
    "release_date": "Release Date",
    "pre_listeners_12w": "Listeners Before (12 Weeks)",
    "post_listeners_4w": "Listeners After (4 Weeks)",
    "lift_4w": st.column_config.NumberColumn(
        "Listener Lift (4 Weeks)", format="%+.1f%%"
    ),
}
table_data = artist_releases[list(columns)].copy()
# lift_4w is a post/pre ratio (1.45 = 45% above baseline); show the change as a percent
table_data["lift_4w"] = (table_data["lift_4w"] - 1) * 100
event = st.dataframe(
    table_data,
    hide_index=True,
    column_config=columns,
    on_select="rerun",
    selection_mode="single-row",
    key=f"releases_{artist}",
)
selected_index = (
    artist_releases.index[event.selection.rows[0]]
    if event.selection.rows else None
)

chart_releases = artist_releases.loc[
    artist_releases["release_type"].str.casefold().isin(["album", "single"])
].copy()
chart_releases["release_type"] = chart_releases["release_type"].str.title()
chart_releases["release_date"] = pd.to_datetime(
    chart_releases["release_date"], errors="coerce"
)
undated_count = chart_releases["release_date"].isna().sum()
chart_releases = chart_releases.dropna(subset=["release_date"])

if undated_count:
    chart_slot.caption(f"{undated_count} album or single release(s) without a valid date are not shown.")

if chart_releases.empty:
    chart_slot.info("No albums or singles with valid release dates are available for this artist.")
else:
    # Prepare data for visualization: separate baseline and outcome periods
    chart_releases["release_index"] = chart_releases.index
    chart_columns = ["release_name", "release_type", "release_date", "release_index"]
    baseline = chart_releases[chart_columns].assign(
        period="12 weeks before",
        date=chart_releases["release_date"] - pd.Timedelta(weeks=6.5),
        listeners=chart_releases["pre_listeners_12w"],
    )
    outcome = chart_releases[chart_columns].assign(
        period="4 weeks after",
        date=chart_releases["release_date"] + pd.Timedelta(weeks=2.5),
        listeners=chart_releases["post_listeners_4w"],
    )
    chart_data = pd.concat([baseline, outcome], ignore_index=True)
    chart_data = chart_data.loc[chart_data["listeners"].ge(0)].sort_values("date")

    if chart_data.empty:
        chart_slot.info("No listener averages are available for these albums or singles.")
    else:
        date_axis = alt.Axis(
            format="%b %Y",
            tickCount=6,
            labelAngle=0,
            labelOverlap="greedy",
            grid=True,
        )
        # Overlay release markers (vertical lines) showing when each release occurred
        release_markers = alt.Chart(chart_releases).mark_rule(
            strokeWidth=3
        ).encode(
            x=alt.X("release_date:T", title="Month and year", axis=date_axis),
            color=alt.Color(
                "release_type:N",
                title="Release type",
                scale=alt.Scale(domain=["Album", "Single"], range=["#888888", "#0072B2"]),
            ),
            strokeDash=alt.StrokeDash(
                "release_type:N",
                title="Release type",
                scale=alt.Scale(domain=["Album", "Single"], range=[[4, 4], [1, 3]]),
            ),
            tooltip=[
                alt.Tooltip("release_name:N", title="Release"),
                alt.Tooltip("release_type:N", title="Release type"),
                alt.Tooltip("release_date:T", title="Release date", format="%Y-%m-%d"),
            ],
        )
        # Connect listener averages to show listener trends
        averages = alt.Chart(chart_data).mark_line(
            point=True, strokeDash=[5, 4], strokeWidth=4,
        ).encode(
            x=alt.X("date:T", title="Month and year", axis=date_axis),
            y=alt.Y("listeners:Q", title="Average weekly unique listeners"),
            tooltip=[
                alt.Tooltip("release_name:N", title="Release"),
                alt.Tooltip("release_type:N", title="Release type"),
                alt.Tooltip("release_date:T", title="Release date", format="%Y-%m-%d"),
                alt.Tooltip("period:N", title="Averaging window"),
                alt.Tooltip("listeners:Q", title="Average listeners", format=".2f"),
            ],
        )
        chart = release_markers + averages
        if selected_index is not None:
            selected_release = chart_releases.loc[chart_releases.index == selected_index]
            if selected_release.empty:
                chart_slot.info("The selected release is not shown in the chart.")
            else:
                highlight = alt.Chart(selected_release).mark_rule(
                    color="#FF4B4B", strokeWidth=5
                ).encode(
                    x="release_date:T",
                    tooltip=[
                        alt.Tooltip("release_name:N", title="Release"),
                        alt.Tooltip("release_type:N", title="Release type"),
                        alt.Tooltip("release_date:T", title="Release date", format="%Y-%m-%d"),
                    ],
                )
                selected_points = alt.Chart(
                    chart_data.loc[chart_data["release_index"] == selected_index]
                ).mark_point(color="#FF4B4B", filled=True, size=120).encode(
                    x="date:T",
                    y="listeners:Q",
                    tooltip=[
                        alt.Tooltip("release_name:N", title="Release"),
                        alt.Tooltip("period:N", title="Averaging window"),
                        alt.Tooltip("listeners:Q", title="Average listeners", format=".2f"),
                    ],
                )
                chart = chart + highlight + selected_points

        chart_slot.altair_chart(
            chart.properties(height=320),
            width="stretch",
            alt="Average weekly listeners around album and single releases",
        )
