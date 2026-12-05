"""Calendar, holiday and industry-event features for the release dataset (feature group F).

Everything here is known before release: dates, the holiday calendar, scheduled industry events and
platform listening from *earlier years*. The only post-release values are `platform_lift_4w` and
`log_lift_4w_platform_adj`, which are for analysis and must never be used as model features.

Holidays are the major US holidays, each with a +/-7-day window. Dates are the actual calendar dates
(not the "observed" Monday or Friday off), because listening follows the holiday, not the day off.
"""
import numpy as np
import pandas as pd
from pandas.tseries.holiday import (Holiday, USLaborDay, USMartinLutherKingJr, USMemorialDay,
                                    USThanksgivingDay)

from .config import PRE_WEEKS, ROOT

HOLIDAY_WINDOW_DAYS = 7
OUTCOME_WEEKS = 4  # targets' main window: weeks 0-3
EVENTS_CSV = ROOT / "data" / "reference" / "industry_events.csv"

US_HOLIDAYS = [
    Holiday("New Year's Day", month=1, day=1),
    USMartinLutherKingJr,
    Holiday("Valentine's Day", month=2, day=14),
    USMemorialDay,
    Holiday("Independence Day", month=7, day=4),
    USLaborDay,
    Holiday("Halloween", month=10, day=31),
    USThanksgivingDay,
    Holiday("Christmas", month=12, day=25),
]
HOLIDAY_NAMES = {
    "Birthday of Martin Luther King, Jr.": "MLK Day", "Memorial Day": "Memorial Day",
    "Labor Day": "Labor Day", "Thanksgiving Day": "Thanksgiving",
}

# Model-ready features (the analysis-only columns are excluded on purpose)
CALENDAR_FEATURES = [
    "season", "week_of_year_sin", "week_of_year_cos", "is_summer",
    "near_us_holiday", "nearest_us_holiday", "days_to_nearest_us_holiday",
    "holiday_in_outcome_window", "holiday_in_baseline", "christmas_in_baseline",
    "days_to_wrapped", "event_in_outcome_window", "days_to_grammy_cutoff",
    "n_releases_same_week", "expected_platform_lift",
]
ANALYSIS_ONLY = ["platform_lift_4w", "log_lift_4w_platform_adj"]
QUALITY_HEADER = "## Calendar features (group F)"


def us_holidays(start="2019-10-01", end="2027-03-31"):
    """DataFrame of (date, holiday) for the major US holidays between start and end."""
    rows = []
    for h in US_HOLIDAYS:
        for d in h.dates(start, end):
            rows.append((d, HOLIDAY_NAMES.get(h.name, h.name)))
    return pd.DataFrame(rows, columns=["date", "holiday"]).sort_values("date").reset_index(drop=True)


def load_events(path=EVENTS_CSV):
    ev = pd.read_csv(path, comment="#", parse_dates=["date"])
    return ev.sort_values("date").reset_index(drop=True)


def _nearest(dates, ref_dates):
    """Signed days from each date to the nearest ref date (date - ref) and that ref's index."""
    d = dates.to_numpy("datetime64[D]").astype(np.int64)
    r = ref_dates.to_numpy("datetime64[D]").astype(np.int64)
    diff = d[:, None] - r[None, :]
    j = np.abs(diff).argmin(1)
    return diff[np.arange(len(d)), j], j


def _any_in_window(dates, ref_dates, lo_days, hi_days):
    """True where any ref date falls in [date + lo_days, date + hi_days]."""
    d = dates.to_numpy("datetime64[D]").astype(np.int64)[:, None]
    r = ref_dates.to_numpy("datetime64[D]").astype(np.int64)[None, :]
    return ((r >= d + lo_days) & (r <= d + hi_days)).any(1)


def _days_until_next(dates, ref_dates):
    """Days from each date to the next ref date on or after it (NaN if none)."""
    d = dates.to_numpy("datetime64[D]").astype(np.int64)[:, None]
    r = ref_dates.to_numpy("datetime64[D]").astype(np.int64)[None, :]
    ahead = np.where(r >= d, r - d, np.iinfo(np.int64).max)
    out = ahead.min(1).astype(float)
    out[out == np.iinfo(np.int64).max] = np.nan
    return out


def _week_of_year(weeks):
    """0-52 index of a Friday-start week within its year (stable across years)."""
    return (weeks.dt.dayofyear - 1) // 7


def platform_lift_by_week(platform_week):
    """Platform lift for each possible T0 week: mean active users in weeks 0-3 / weeks -12..-1.
    NaN when either window falls outside the panel."""
    p = platform_week.assign(week=pd.to_datetime(platform_week["week"])).set_index("week")["active_users"]
    p = p.asfreq("7D")
    post = p.rolling(OUTCOME_WEEKS).mean().shift(-(OUTCOME_WEEKS - 1))
    pre = p.rolling(PRE_WEEKS).mean().shift(1)
    lift = (post / pre).rename("platform_lift_4w")
    return lift


def expected_platform_lift(t0_weeks, lift):
    """Leak-free seasonal expectation: mean platform lift for the same week of year (+/-1 week)
    in strictly earlier calendar years. Every matched week's outcome window ends before T0."""
    hist = lift.dropna().to_frame()
    hist["year"], hist["woy"] = hist.index.year, _week_of_year(hist.index.to_series()).to_numpy()
    out = {}
    for t0 in pd.DatetimeIndex(t0_weeks.unique()):
        woy = (t0.dayofyear - 1) // 7
        m = hist[(hist["year"] < t0.year) & ((hist["woy"] - woy).abs() <= 1)
                 & (hist.index + pd.Timedelta(weeks=OUTCOME_WEEKS) <= t0)]
        out[t0] = m["platform_lift_4w"].mean() if len(m) else np.nan
    return t0_weeks.map(out).astype(float)


def calendar_features(ds, platform_week, events=None):
    """New calendar columns for `ds` (needs release_date, t0_week; log_lift_4w for the analysis column).
    Returns a DataFrame aligned to ds.index."""
    rd, t0 = pd.to_datetime(ds["release_date"]), pd.to_datetime(ds["t0_week"])
    out = pd.DataFrame(index=ds.index)

    # Season and annual cycle (Northern Hemisphere; ListenBrainz is mostly US/EU)
    m = rd.dt.month
    out["season"] = np.select([m.isin([12, 1, 2]), m.isin([3, 4, 5]), m.isin([6, 7, 8])],
                              ["winter", "spring", "summer"], "fall")
    ang = 2 * np.pi * (rd.dt.dayofyear - 1) / 365.25
    out["week_of_year_sin"], out["week_of_year_cos"] = np.sin(ang), np.cos(ang)
    out["is_summer"] = m.isin([6, 7, 8])

    # US holidays, +/-7 days. Overlapping windows (Christmas / New Year) go to the closer holiday.
    hol = us_holidays()
    diff, j = _nearest(rd, hol["date"])
    near = np.abs(diff) <= HOLIDAY_WINDOW_DAYS
    out["near_us_holiday"] = near
    out["nearest_us_holiday"] = np.where(near, hol["holiday"].to_numpy()[j], "none")
    out["days_to_nearest_us_holiday"] = np.where(near, diff, np.nan)  # release minus holiday
    out["holiday_in_outcome_window"] = _any_in_window(t0, hol["date"], 0, OUTCOME_WEEKS * 7 - 1)
    out["holiday_in_baseline"] = _any_in_window(t0, hol["date"], -PRE_WEEKS * 7, -1)
    xmas = hol.loc[hol["holiday"] == "Christmas", "date"]
    out["christmas_in_baseline"] = _any_in_window(t0, xmas, -PRE_WEEKS * 7, -1)

    # Scheduled industry events
    ev = load_events() if events is None else events
    wrapped = ev.loc[ev["event"] == "spotify_wrapped", "date"]
    out["days_to_wrapped"] = _nearest(rd, wrapped)[0].astype(float)
    big = ev.loc[ev["event"].isin(["spotify_wrapped", "grammys", "coachella_w1", "coachella_w2"]), "date"]
    out["event_in_outcome_window"] = _any_in_window(t0, big, 0, OUTCOME_WEEKS * 7 - 1)
    out["days_to_grammy_cutoff"] = _days_until_next(rd, ev.loc[ev["event"] == "grammy_cutoff", "date"])

    # Crowding: eligible releases sharing the same T0 week
    out["n_releases_same_week"] = t0.map(t0.value_counts()).astype(int)

    # Platform seasonality
    lift = platform_lift_by_week(platform_week)
    out["expected_platform_lift"] = expected_platform_lift(t0, lift)
    out["platform_lift_4w"] = t0.map(lift).astype(float)  # analysis only: uses weeks 0-3
    if "log_lift_4w" in ds:
        out["log_lift_4w_platform_adj"] = ds["log_lift_4w"] - np.log(out["platform_lift_4w"])
    return out


def add_calendar_features(ds, platform_week, events=None):
    """ds with the calendar columns replaced (idempotent)."""
    cal = calendar_features(ds, platform_week, events)
    return pd.concat([ds.drop(columns=[c for c in cal.columns if c in ds]), cal], axis=1)


def write_calendar_quality(ds, path):
    """Append (or replace) the calendar section of the dataset quality report."""
    text = path.read_text(encoding="utf-8") if path.exists() else ""
    text = text.split(QUALITY_HEADER)[0].rstrip() + "\n\n"
    cols = CALENDAR_FEATURES + ANALYSIS_ONLY
    lines = [QUALITY_HEADER, "", f"Added {pd.Timestamp.now():%Y-%m-%d %H:%M} by scripts/add_calendar_features.py.", "",
             "| Column | Non-null | Mean / top value |", "|---|---|---|"]
    for c in cols:
        s = ds[c]
        summary = (f"{s.mean():.3f}" if pd.api.types.is_numeric_dtype(s) or pd.api.types.is_bool_dtype(s)
                   else f"{s.value_counts().index[0]} ({s.value_counts(normalize=True).iloc[0]:.1%})")
        lines.append(f"| `{c}` | {s.notna().mean():.1%} | {summary} |")
    near = ds.groupby("nearest_us_holiday").size().sort_values(ascending=False)
    lines += ["", "Releases within 7 days of each US holiday:", "",
              "| Holiday | Rows |", "|---|---|"] + [f"| {k} | {v:,} |" for k, v in near.items()]
    path.write_text(text + "\n".join(lines) + "\n", encoding="utf-8")
