import altair as alt
import pandas as pd
import streamlit as st

st.set_page_config(page_title="Release Impact Forecaster", layout="wide")

@st.cache_data
def load_data():
    return pd.read_csv("release_dataset.csv")

df = load_data()

st.title("Release Impact Forecaster")
artists = sorted(df["artist_name"].dropna().unique())
artist = st.selectbox(
    "Search for an artist", artists, index=None, placeholder="Choose an artist"
)

if artist is None:
    st.stop()

artist_releases = df.loc[df["artist_name"].eq(artist)]
profile = artist_releases.iloc[0]
genres = profile["mb_genres"]
if pd.notna(genres):
    genres = ", ".join(genre.strip().title() for genre in genres.split(";"))

st.subheader(artist)
type_col, area_col, genre_col = st.columns([1, 1, 2])
for column, label, value in [
    (type_col, ":material/person:  Artist type", profile["artist_type"]),
    (area_col, ":material/location_on:  Area", profile["area"]),
    (genre_col, ":material/music_note:  Genres", genres),
]:
    with column.container(border=True):
        st.caption(label)
        st.write(value if pd.notna(value) else "Not available")

st.subheader("Releases and listener metrics")
columns = {
    "release_name": "Release Name",
    "release_type": "Release Type",
    "release_date": "Release Date",
    "pre_listeners_12w": "Listeners Before (12 Weeks)",
    "post_listeners_4w": "Listeners After (4 Weeks)",
    "lift_4w": "Listener Lift (4 Weeks)",
}
st.dataframe(artist_releases[list(columns)], hide_index=True, column_config=columns)

st.subheader("Figure 1: Release impact on listening")
st.caption(
    "All dated albums and singles for the selected artist are marked by vertical lines "
    "(gray dashed for albums and blue dotted for singles). Points show "
    "the average weekly unique listeners in the 12 weeks before and 4 weeks "
    "after each release, placed approximately at the midpoint of each window. "
    "The dashed line connects these averages, including overlapping windows, and  "
    "it does not show observed weekly counts. Hover over points or release "
    "markers for details."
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
    st.caption(f"{undated_count} album or single release(s) without a valid date are not shown.")

if chart_releases.empty:
    st.info("No albums or singles with valid release dates are available for this artist.")
else:
    baseline = chart_releases[["release_name", "release_type", "release_date"]].assign(
        period="12 weeks before",
        date=chart_releases["release_date"] - pd.Timedelta(weeks=6.5),
        listeners=chart_releases["pre_listeners_12w"],
    )
    outcome = chart_releases[["release_name", "release_type", "release_date"]].assign(
        period="4 weeks after",
        date=chart_releases["release_date"] + pd.Timedelta(weeks=2.5),
        listeners=chart_releases["post_listeners_4w"],
    )
    chart_data = pd.concat([baseline, outcome], ignore_index=True)
    chart_data = chart_data.loc[chart_data["listeners"].ge(0)].sort_values("date")

    if chart_data.empty:
        st.info("No listener averages are available for these albums or singles.")
    else:
        date_axis = alt.Axis(
            format="%b %Y",
            tickCount=6,
            labelAngle=0,
            labelOverlap="greedy",
            grid=True,
        )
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
        st.altair_chart(
            (release_markers + averages).properties(height=320),
            width="stretch",
            alt="Average weekly listeners around album and single releases",
        )