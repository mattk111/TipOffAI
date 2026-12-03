from __future__ import annotations

import argparse
import math

import numpy as np
import pandas as pd

from config.settings import NBA_ARENAS, PROCESSED_DATA_DIR


def haversine_miles(lat1: float, lon1: float, lat2: float, lon2: float) -> float:
    """Great-circle distance in miles between two (lat, lon) coordinates."""
    if any(math.isnan(v) for v in (lat1, lon1, lat2, lon2)):
        return 0.0
    if lat1 == lat2 and lon1 == lon2:
        return 0.0

    radius_miles = 3958.7613
    phi1, phi2 = math.radians(lat1), math.radians(lat2)
    d_phi = math.radians(lat2 - lat1)
    d_lambda = math.radians(lon2 - lon1)

    a = (
        math.sin(d_phi / 2.0) ** 2
        + math.cos(phi1) * math.cos(phi2) * math.sin(d_lambda / 2.0) ** 2
    )
    c = 2.0 * math.atan2(math.sqrt(a), math.sqrt(1.0 - a))
    return radius_miles * c


def _venue_for_row(row: pd.Series) -> tuple[float, float, float]:
    """Return (lat, lon, tz_offset) for the game's host arena."""
    home_abbr = str(row["TEAM_ABBR"]) if bool(row["IS_HOME"]) else str(row.get("OPP_TEAM_ABBR", ""))
    arena = NBA_ARENAS.get(home_abbr)
    if arena is None:
        return (np.nan, np.nan, np.nan)
    return (float(arena[0]), float(arena[1]), float(arena[2]))


def compute_schedule_travel_features(games_df: pd.DataFrame) -> pd.DataFrame:
    """Compute leak-free rest days, back-to-back flags, and arena travel metrics."""
    df = games_df.copy()
    df["GAME_DATE"] = pd.to_datetime(df["GAME_DATE"])

    # Attach opponent team abbreviation if not already present
    if "OPP_TEAM_ABBR" not in df.columns:
        opp_abbr_map = df[["GAME_ID", "TEAM_ID", "TEAM_ABBR"]].rename(
            columns={"TEAM_ID": "OPP_TEAM_ID", "TEAM_ABBR": "OPP_TEAM_ABBR"}
        )
        df = df.merge(opp_abbr_map, on=["GAME_ID", "OPP_TEAM_ID"], how="left")

    venues = df.apply(_venue_for_row, axis=1)
    df["venue_lat"] = [v[0] for v in venues]
    df["venue_lon"] = [v[1] for v in venues]
    df["venue_tz"] = [v[2] for v in venues]

    ordered = df.sort_values(["TEAM_ID", "GAME_DATE", "GAME_ID"]).reset_index(drop=True)
    grouped = ordered.groupby("TEAM_ID", sort=False)

    prev_date = grouped["GAME_DATE"].shift(1)
    prev_season = grouped["SEASON_STR"].shift(1)
    prev_lat = grouped["venue_lat"].shift(1)
    prev_lon = grouped["venue_lon"].shift(1)
    prev_tz = grouped["venue_tz"].shift(1)

    same_season = prev_season == ordered["SEASON_STR"]
    raw_days_gap = (ordered["GAME_DATE"] - prev_date).dt.days

    # Rest days = days strictly between games (1 day apart -> 0 rest days -> back-to-back)
    rest_days = np.where(same_season & raw_days_gap.notna(), (raw_days_gap - 1).clip(lower=0), 3)
    ordered["rest_days"] = pd.Series(rest_days, index=ordered.index).astype(float)
    ordered["is_b2b"] = (same_season & (raw_days_gap == 1)).astype(int)

    travel_miles: list[float] = []
    tz_shift: list[float] = []
    for idx in range(len(ordered)):
        if not bool(same_season.iloc[idx]):
            travel_miles.append(0.0)
            tz_shift.append(0.0)
            continue

        miles = haversine_miles(
            float(prev_lat.iloc[idx]),
            float(prev_lon.iloc[idx]),
            float(ordered["venue_lat"].iloc[idx]),
            float(ordered["venue_lon"].iloc[idx]),
        )
        travel_miles.append(miles)

        if pd.notna(prev_tz.iloc[idx]) and pd.notna(ordered["venue_tz"].iloc[idx]):
            tz_shift.append(float(ordered["venue_tz"].iloc[idx]) - float(prev_tz.iloc[idx]))
        else:
            tz_shift.append(0.0)

    ordered["travel_miles"] = travel_miles
    ordered["tz_shift"] = tz_shift
    ordered["abs_tz_shift"] = ordered["tz_shift"].abs()

    # Merge opponent pre-tipoff schedule/travel features
    opp_sched_cols = ["rest_days", "is_b2b", "travel_miles", "tz_shift", "abs_tz_shift"]
    opp_lookup = ordered[["GAME_ID", "TEAM_ID"] + opp_sched_cols].rename(
        columns={
            "TEAM_ID": "OPP_TEAM_ID",
            **{c: f"opp_{c}" for c in opp_sched_cols},
        }
    )
    merged = ordered.merge(opp_lookup, on=["GAME_ID", "OPP_TEAM_ID"], how="left")

    merged["rest_diff"] = merged["rest_days"] - merged["opp_rest_days"]
    merged["travel_miles_diff"] = merged["travel_miles"] - merged["opp_travel_miles"]
    merged["tz_shift_diff"] = merged["tz_shift"] - merged["opp_tz_shift"]

    return (
        merged.drop(columns=["venue_lat", "venue_lon", "venue_tz"], errors="ignore")
        .sort_values(["GAME_DATE", "GAME_ID", "TEAM_ID"])
        .reset_index(drop=True)
    )


def main() -> None:
    parser = argparse.ArgumentParser(description="Compute schedule and travel features for TipOffAI.")
    parser.add_argument(
        "--input",
        type=str,
        default=str(PROCESSED_DATA_DIR / "games_features_rolling.parquet"),
        help="Input parquet file with rolling features.",
    )
    parser.add_argument(
        "--output",
        type=str,
        default=str(PROCESSED_DATA_DIR / "games_features_full.parquet"),
        help="Output parquet file with schedule and travel features added.",
    )
    args = parser.parse_args()

    df = pd.read_parquet(args.input)
    result = compute_schedule_travel_features(df)

    PROCESSED_DATA_DIR.mkdir(parents=True, exist_ok=True)
    result.to_parquet(args.output, index=False)
    print(f"Saved {len(result)} rows with {result.shape[1]} columns to {args.output}")


if __name__ == "__main__":
    main()