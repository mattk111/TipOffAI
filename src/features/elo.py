from __future__ import annotations

import argparse
import math
from typing import Any

import pandas as pd

from config.settings import (
    ELO_HOME_ADVANTAGE,
    ELO_INITIAL,
    ELO_K_FACTOR,
    ELO_SEASON_REGRESSION,
    PROCESSED_DATA_DIR,
    RAW_DATA_DIR,
)


def expected_win_prob(rating_a: float, rating_b: float) -> float:
    """Standard Elo expected win probability for rating_a against rating_b."""
    return 1.0 / (1.0 + 10.0 ** ((rating_b - rating_a) / 400.0))


def mov_multiplier(point_diff: float, elo_diff: float) -> float:
    """Margin-of-victory multiplier with autocorrelation dampening."""
    abs_margin = max(abs(float(point_diff)), 1.0)
    return math.log(abs_margin + 1.0) * (2.2 / ((abs(elo_diff) * 0.001) + 2.2))


def regress_to_mean(
    rating: float,
    *,
    mean_rating: float = ELO_INITIAL,
    regression: float = ELO_SEASON_REGRESSION,
) -> float:
    """Blend a team's end-of-season Elo toward the baseline between seasons."""
    return (1.0 - regression) * rating + regression * mean_rating


def compute_elo_features(games_df: pd.DataFrame) -> pd.DataFrame:
    """Compute leak-free pre-tipoff Elo ratings for each team-game row.

    Expects normalized game logs with one row per team per game, containing:
    GAME_ID, GAME_DATE, SEASON_STR, TEAM_ID, OPP_TEAM_ID, IS_HOME, WIN, PTS, OPP_PTS.
    """
    ordered = games_df.sort_values(["GAME_DATE", "GAME_ID", "TEAM_ID"]).reset_index(drop=True)

    current_elo: dict[int, float] = {}
    last_season: dict[int, str] = {}
    pre_elo_map: dict[tuple[str, int], float] = {}
    pre_opp_elo_map: dict[tuple[str, int], float] = {}
    post_elo_map: dict[tuple[str, int], float] = {}

    for game_id, game_rows in ordered.groupby("GAME_ID", sort=False):
        if len(game_rows) != 2:
            continue

        row_a, row_b = game_rows.iloc[0], game_rows.iloc[1]
        home_row, away_row = (row_a, row_b) if bool(row_a["IS_HOME"]) else (row_b, row_a)

        home_id = int(home_row["TEAM_ID"])
        away_id = int(away_row["TEAM_ID"])
        home_season = str(home_row["SEASON_STR"])
        away_season = str(away_row["SEASON_STR"])

        if home_id not in current_elo:
            current_elo[home_id] = ELO_INITIAL
        elif last_season.get(home_id) != home_season:
            current_elo[home_id] = regress_to_mean(current_elo[home_id])

        if away_id not in current_elo:
            current_elo[away_id] = ELO_INITIAL
        elif last_season.get(away_id) != away_season:
            current_elo[away_id] = regress_to_mean(current_elo[away_id])

        last_season[home_id] = home_season
        last_season[away_id] = away_season

        pre_home = current_elo[home_id]
        pre_away = current_elo[away_id]

        # Store strictly pre-game ratings
        pre_elo_map[(str(game_id), home_id)] = pre_home
        pre_opp_elo_map[(str(game_id), home_id)] = pre_away
        pre_elo_map[(str(game_id), away_id)] = pre_away
        pre_opp_elo_map[(str(game_id), away_id)] = pre_home

        # Expected home win probability with home-court advantage
        p_home_exp = expected_win_prob(pre_home + ELO_HOME_ADVANTAGE, pre_away)
        home_actual = float(home_row["WIN"])
        away_actual = 1.0 - home_actual

        home_margin = float(home_row["PTS"]) - float(home_row["OPP_PTS"])
        elo_diff_winner = (pre_home - pre_away) if home_actual == 1.0 else (pre_away - pre_home)
        mult = mov_multiplier(home_margin, elo_diff_winner)

        delta_home = ELO_K_FACTOR * mult * (home_actual - p_home_exp)
        post_home = pre_home + delta_home
        post_away = pre_away - delta_home

        current_elo[home_id] = post_home
        current_elo[away_id] = post_away

        post_elo_map[(str(game_id), home_id)] = post_home
        post_elo_map[(str(game_id), away_id)] = post_away

    records: list[dict[str, Any]] = []
    for _, row in ordered.iterrows():
        gid = str(row["GAME_ID"])
        tid = int(row["TEAM_ID"])
        pre_e = pre_elo_map.get((gid, tid), ELO_INITIAL)
        pre_opp_e = pre_opp_elo_map.get((gid, tid), ELO_INITIAL)
        is_home_val = 1.0 if bool(row["IS_HOME"]) else 0.0
        adj_pre_e = pre_e + (ELO_HOME_ADVANTAGE * is_home_val)

        records.append(
            {
                "GAME_ID": gid,
                "TEAM_ID": tid,
                "pre_elo": pre_e,
                "pre_opp_elo": pre_opp_e,
                "pre_elo_diff": pre_e - pre_opp_e,
                "pre_elo_home_adj_diff": adj_pre_e - pre_opp_e,
                "pre_elo_win_prob": expected_win_prob(adj_pre_e, pre_opp_e),
                "post_elo": post_elo_map.get((gid, tid), pre_e),
            }
        )

    elo_df = pd.DataFrame(records)
    return ordered.merge(elo_df, on=["GAME_ID", "TEAM_ID"], how="left")


def main() -> None:
    parser = argparse.ArgumentParser(description="Compute leak-free Elo features for TipOffAI.")
    parser.add_argument(
        "--input",
        type=str,
        default=str(RAW_DATA_DIR / "nba_regular_season_games.parquet"),
        help="Path to normalized game logs parquet file.",
    )
    parser.add_argument(
        "--output",
        type=str,
        default=str(PROCESSED_DATA_DIR / "games_with_elo.parquet"),
        help="Path to save Elo-enriched parquet file.",
    )
    args = parser.parse_args()

    games = pd.read_parquet(args.input)
    enriched = compute_elo_features(games)

    out_path = PROCESSED_DATA_DIR / "games_with_elo.parquet" if args.output is None else args.output
    PROCESSED_DATA_DIR.mkdir(parents=True, exist_ok=True)
    enriched.to_parquet(out_path, index=False)
    print(f"Saved {len(enriched)} rows with Elo features to {out_path}")


if __name__ == "__main__":
    main()