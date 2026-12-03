from __future__ import annotations

import argparse

import numpy as np
import pandas as pd

from config.settings import PROCESSED_DATA_DIR, ROLLING_WINDOWS


def _safe_divide(numerator: pd.Series, denominator: pd.Series, *, fill: float = 0.0) -> pd.Series:
    """Divide two series safely, avoiding division-by-zero NaNs/infs."""
    denom = denominator.replace(0, np.nan)
    return (numerator / denom).fillna(fill)


def add_game_ratings_and_four_factors(games_df: pd.DataFrame) -> pd.DataFrame:
    """Compute per-game possessions, ratings, and Four Factors for each team-game row."""
    df = games_df.copy()

    # Pair opponent defensive rebounds (and opponent possessions) via GAME_ID + OPP_TEAM_ID
    opp_cols = ["GAME_ID", "TEAM_ID", "DREB", "FGA", "OREB", "TOV", "FTA", "PTS"]
    available_opp_cols = [c for c in opp_cols if c in df.columns]
    opp_df = df[available_opp_cols].rename(
        columns={
            "TEAM_ID": "OPP_TEAM_ID",
            "DREB": "OPP_DREB",
            "FGA": "OPP_FGA",
            "OREB": "OPP_OREB",
            "TOV": "OPP_TOV",
            "FTA": "OPP_FTA",
            "PTS": "OPP_PTS_PAIR",
        }
    )
    merged = df.merge(opp_df, on=["GAME_ID", "OPP_TEAM_ID"], how="left")

    if "OPP_PTS" not in merged.columns and "OPP_PTS_PAIR" in merged.columns:
        merged["OPP_PTS"] = merged["OPP_PTS_PAIR"]

    poss = 0.96 * (
        merged["FGA"].astype(float)
        - merged["OREB"].astype(float)
        + merged["TOV"].astype(float)
        + 0.44 * merged["FTA"].astype(float)
    ).clip(lower=1.0)

    opp_poss = 0.96 * (
        merged["OPP_FGA"].astype(float)
        - merged["OPP_OREB"].astype(float)
        + merged["OPP_TOV"].astype(float)
        + 0.44 * merged["OPP_FTA"].astype(float)
    ).clip(lower=1.0)

    merged["poss"] = poss
    merged["opp_poss"] = opp_poss
    merged["pace"] = poss  # Standard per-game possession proxy
    merged["off_rtg"] = 100.0 * _safe_divide(merged["PTS"].astype(float), poss)
    merged["def_rtg"] = 100.0 * _safe_divide(merged["OPP_PTS"].astype(float), opp_poss)
    merged["net_rtg"] = merged["off_rtg"] - merged["def_rtg"]
    merged["point_diff"] = merged["PTS"].astype(float) - merged["OPP_PTS"].astype(float)

    # Four Factors (team offense & opponent defense)
    merged["efg_pct"] = _safe_divide(
        merged["FGM"].astype(float) + 0.5 * merged["FG3M"].astype(float),
        merged["FGA"].astype(float),
    )
    merged["tov_pct"] = _safe_divide(merged["TOV"].astype(float), poss)
    merged["orb_pct"] = _safe_divide(
        merged["OREB"].astype(float),
        merged["OREB"].astype(float) + merged["OPP_DREB"].astype(float),
    )
    merged["ftr"] = _safe_divide(merged["FTA"].astype(float), merged["FGA"].astype(float))

    return merged


def compute_rolling_features(
    games_df: pd.DataFrame,
    *,
    windows: list[int] | None = None,
) -> pd.DataFrame:
    """Compute leak-free shifted rolling & season-to-date features plus matchup differentials."""
    windows = ROLLING_WINDOWS if windows is None else windows
    enriched = add_game_ratings_and_four_factors(games_df)
    ordered = enriched.sort_values(["TEAM_ID", "GAME_DATE", "GAME_ID"]).reset_index(drop=True)

    stat_cols = [
        "WIN",
        "point_diff",
        "pace",
        "off_rtg",
        "def_rtg",
        "net_rtg",
        "efg_pct",
        "tov_pct",
        "orb_pct",
        "ftr",
    ]
    existing_stats = [c for c in stat_cols if c in ordered.columns]

    grouped = ordered.groupby("TEAM_ID", sort=False)
    new_feature_cols: dict[str, pd.Series] = {}

    for col in existing_stats:
        # Strictly shift by 1 before rolling or expanding so current game outcome never leaks
        shifted = grouped[col].shift(1)

        # Season-to-date pre-tipoff average within each SEASON_STR
        season_shifted = ordered.groupby(["TEAM_ID", "SEASON_STR"], sort=False)[col].shift(1)
        new_feature_cols[f"pre_{col}_szn_avg"] = (
            season_shifted.groupby([ordered["TEAM_ID"], ordered["SEASON_STR"]])
            .expanding(min_periods=1)
            .mean()
            .reset_index(level=[0, 1], drop=True)
        )

        for w in windows:
            new_feature_cols[f"pre_{col}_l{w}"] = (
                shifted.groupby(ordered["TEAM_ID"])
                .rolling(window=w, min_periods=1)
                .mean()
                .reset_index(level=0, drop=True)
            )

    features_df = pd.DataFrame(new_feature_cols, index=ordered.index)
    out = pd.concat([ordered, features_df], axis=1)

    # Merge opponent's pre-tipoff rolling features for matchup comparisons
    pre_cols = list(features_df.columns)
    opp_lookup = out[["GAME_ID", "TEAM_ID"] + pre_cols].rename(
        columns={
            "TEAM_ID": "OPP_TEAM_ID",
            **{c: f"opp_{c}" for c in pre_cols},
        }
    )
    out = out.merge(opp_lookup, on=["GAME_ID", "OPP_TEAM_ID"], how="left")

    # Key matchup differentials (team vs. opponent pre-tipoff form)
    for w in windows:
        if f"pre_net_rtg_l{w}" in out.columns and f"opp_pre_net_rtg_l{w}" in out.columns:
            out[f"diff_net_rtg_l{w}"] = out[f"pre_net_rtg_l{w}"] - out[f"opp_pre_net_rtg_l{w}"]
        if f"pre_efg_pct_l{w}" in out.columns and f"opp_pre_efg_pct_l{w}" in out.columns:
            out[f"diff_efg_pct_l{w}"] = out[f"pre_efg_pct_l{w}"] - out[f"opp_pre_efg_pct_l{w}"]
        if f"pre_tov_pct_l{w}" in out.columns and f"opp_pre_tov_pct_l{w}" in out.columns:
            # Lower TOV% is better, so invert sign when taking team advantage
            out[f"diff_tov_adv_l{w}"] = out[f"opp_pre_tov_pct_l{w}"] - out[f"pre_tov_pct_l{w}"]
        if f"pre_orb_pct_l{w}" in out.columns and f"opp_pre_orb_pct_l{w}" in out.columns:
            out[f"diff_orb_pct_l{w}"] = out[f"pre_orb_pct_l{w}"] - out[f"opp_pre_orb_pct_l{w}"]
        if f"pre_ftr_l{w}" in out.columns and f"opp_pre_ftr_l{w}" in out.columns:
            out[f"diff_ftr_l{w}"] = out[f"pre_ftr_l{w}"] - out[f"opp_pre_ftr_l{w}"]

    return out.sort_values(["GAME_DATE", "GAME_ID", "TEAM_ID"]).reset_index(drop=True)


def main() -> None:
    parser = argparse.ArgumentParser(description="Compute leak-free rolling stats for TipOffAI.")
    parser.add_argument(
        "--input",
        type=str,
        default=str(PROCESSED_DATA_DIR / "games_with_elo.parquet"),
        help="Input parquet file (defaults to Elo-enriched game logs).",
    )
    parser.add_argument(
        "--output",
        type=str,
        default=str(PROCESSED_DATA_DIR / "games_features_rolling.parquet"),
        help="Output parquet file with rolling features.",
    )
    args = parser.parse_args()

    df = pd.read_parquet(args.input)
    result = compute_rolling_features(df)

    PROCESSED_DATA_DIR.mkdir(parents=True, exist_ok=True)
    result.to_parquet(args.output, index=False)
    print(f"Saved {len(result)} rows with {result.shape[1]} columns to {args.output}")


if __name__ == "__main__":
    main()