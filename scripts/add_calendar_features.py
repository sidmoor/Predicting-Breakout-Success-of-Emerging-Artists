"""Add (or refresh) the calendar feature group on the existing release dataset, without a full rebuild.

build_release_dataset.py adds the same columns on a full build; this script exists because that build
takes hours (dump queries plus MusicBrainz at 1 req/s).

    python scripts/add_calendar_features.py [--csv]

Checks before writing: row count and every existing column are unchanged, and expected_platform_lift
matches a recomputation from the platform panel cut at each row's T0 (leakage check, 200 rows).
"""
import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from release_impact.config import PROCESSED  # noqa: E402
from release_impact.release_calendar import (ANALYSIS_ONLY, CALENDAR_FEATURES, add_calendar_features,  # noqa: E402
                                             expected_platform_lift, platform_lift_by_week,
                                             write_calendar_quality)


def leakage_check(ds, platform_week, n=200, seed=0):
    """Recompute expected_platform_lift with the platform panel cut at each sampled row's T0."""
    rows = ds.sample(n, random_state=seed)
    weeks = pd.to_datetime(platform_week["week"])
    bad = 0
    for _, r in rows.iterrows():
        cut = platform_week[weeks < r["t0_week"]]
        v = expected_platform_lift(pd.Series([r["t0_week"]]), platform_lift_by_week(cut)).iloc[0]
        same = (np.isnan(v) and np.isnan(r["expected_platform_lift"])) or np.isclose(v, r["expected_platform_lift"])
        bad += not same
    return bad


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--csv", action="store_true", help="also write release_dataset.csv (for Colab)")
    args = ap.parse_args()
    path = PROCESSED / "release_dataset.parquet"
    ds = pd.read_parquet(path)
    platform_week = pd.read_parquet(PROCESSED / "platform_week.parquet")

    new_cols = set(CALENDAR_FEATURES + ANALYSIS_ONLY)
    keep = [c for c in ds.columns if c not in new_cols]
    before = pd.util.hash_pandas_object(ds[keep], index=False).sum()

    out = add_calendar_features(ds, platform_week)

    assert len(out) == len(ds), "row count changed"
    assert pd.util.hash_pandas_object(out[keep], index=False).sum() == before, "existing columns changed"
    bad = leakage_check(out, platform_week)
    assert bad == 0, f"leakage check failed on {bad} of 200 rows"
    assert out.loc[out["release_date"].dt.year == 2021, "expected_platform_lift"].isna().all()

    tmp = path.with_suffix(".tmp.parquet")
    out.to_parquet(tmp, index=False)
    tmp.replace(path)
    print(f"Saved {path}: {len(out):,} rows x {out.shape[1]} columns (leakage check passed on 200 rows)")
    if args.csv:
        out.to_csv(PROCESSED / "release_dataset.csv", index=False)
        print(f"Saved {PROCESSED / 'release_dataset.csv'}")
    write_calendar_quality(out, PROCESSED / "release_dataset_quality.md")


if __name__ == "__main__":
    main()
