from __future__ import annotations

import pandas as pd

from src.features.elo import compute_elo_features
from src.features.rolling_stats import compute_rolling_features
from src.features.schedule_travel import compute_schedule_travel_features


def _sample_games() -> pd.DataFrame:
    """Create a small two-team, four-game chronological dataset across two dates."""
    rows = [
        # Game 1 (2025-10-22): BOS (1610612738) @ NYK (1610612752)
        {
            "SEASON_STR": "2025-26",
            "SEASON_TYPE": "Regular Season",
            "GAME_ID": "0022500001",
            "GAME_DATE": pd.Timestamp("2025-10-22"),
            "TEAM_ID": 1610612738,
            "TEAM_ABBR": "BOS",
            "OPP_TEAM_ID": 1610612752,
            "OPP_TEAM_ABBR": "NYK",
            "IS_HOME": False,
            "WL": "W",
            "WIN": 1,
            "PTS": 118,
            "OPP_PTS": 109,
            "FGM": 44,
            "FGA": 88,
            "FG3M": 16,
            "FG3A": 40,
            "FTM": 14,
            "FTA": 18,
            "OREB": 10,
            "DREB": 34,
            "TOV": 12,
        },
        {
            "SEASON_STR": "2025-26",
            "SEASON_TYPE": "Regular Season",
            "GAME_ID": "0022500001",
            "GAME_DATE": pd.Timestamp("2025-10-22"),
            "TEAM_ID": 1610612752,
            "TEAM_ABBR": "NYK",
            "OPP_TEAM_ID": 1610612738,
            "OPP_TEAM_ABBR": "BOS",
            "IS_HOME": True,
            "WL": "L",
            "WIN": 0,
            "PTS": 109,
            "OPP_PTS": 118,
            "FGM": 40,
            "FGA": 90,
            "FG3M": 12,
            "FG3A": 35,
            "FTM": 17,
            "FTA": 22,
            "OREB": 11,
            "DREB": 31,
            "TOV": 14,
        },
        # Game 2 (2025-10-24): NYK @ BOS
        {
            "SEASON_STR": "2025-26",
            "SEASON_TYPE": "Regular Season",
            "GAME_ID": "0022500002",
            "GAME_DATE": pd.Timestamp("2025-10-24"),
            "TEAM_ID": 1610612738,
            "TEAM_ABBR": "BOS",
            "OPP_TEAM_ID": 1610612752,
            "OPP_TEAM_ABBR": "NYK",
            "IS_HOME": True,
            "WL": "L",
            "WIN": 0,
            "PTS": 102,
            "OPP_PTS": 105,
            "FGM": 38,
            "FGA": 86,
            "FG3M": 13,
            "FG3A": 38,
            "FTM": 13,
            "FTA": 16,
            "OREB": 8,
            "DREB": 32,
            "TOV": 15,
        },
        {
            "SEASON_STR": "2025-26",
            "SEASON_TYPE": "Regular Season",
            "GAME_ID": "0022500002",
            "GAME_DATE": pd.Timestamp("2025-10-24"),
            "TEAM_ID": 1610612752,
            "TEAM_ABBR": "NYK",
            "OPP_TEAM_ID": 1610612738,
            "OPP_TEAM_ABBR": "BOS",
            "IS_HOME": False,
            "WL": "W",
            "WIN": 1,
            "PTS": 105,
            "OPP_PTS": 102,
            "FGM": 39,
            "FGA": 85,
            "FG3M": 14,
            "FG3A": 34,
            "FTM": 13,
            "FTA": 17,
            "OREB": 9,
            "DREB": 33,
            "TOV": 13,
        },
    ]
    return pd.DataFrame(rows)


def _build_full_features(df: pd.DataFrame) -> pd.DataFrame:
    out = compute_elo_features(df)
    out = compute_rolling_features(out, windows=[5])
    out = compute_schedule_travel_features(out)
    return out.sort_values(["GAME_DATE", "GAME_ID", "TEAM_ID"]).reset_index(drop=True)


def test_future_game_mutation_does_not_change_earlier_features() -> None:
    base = _build_full_features(_sample_games())

    mutated_raw = _sample_games()
    game2_mask = mutated_raw["GAME_ID"] == "0022500002"
    mutated_raw.loc[game2_mask & (mutated_raw["TEAM_ID"] == 1610612738), ["PTS", "WL", "WIN"]] = [150, "W", 1]
    mutated_raw.loc[game2_mask & (mutated_raw["TEAM_ID"] == 1610612752), ["OPP_PTS", "WL", "WIN"]] = [150, "L", 0]

    mutated = _build_full_features(mutated_raw)

    base_g1 = base[base["GAME_ID"] == "0022500001"].reset_index(drop=True)
    mut_g1 = mutated[mutated["GAME_ID"] == "0022500001"].reset_index(drop=True)

    feature_cols = [c for c in base.columns if c.startswith(("pre_", "diff_", "opp_pre_", "rest_", "travel_"))]
    pd.testing.assert_frame_equal(base_g1[feature_cols], mut_g1[feature_cols])


def test_current_game_score_mutation_does_not_change_own_pre_features() -> None:
    base = _build_full_features(_sample_games())

    mutated_raw = _sample_games()
    g2_bos = (mutated_raw["GAME_ID"] == "0022500002") & (mutated_raw["TEAM_ID"] == 1610612738)
    mutated_raw.loc[g2_bos, "PTS"] = 200
    mutated_raw.loc[g2_bos, "FGM"] = 70

    mutated = _build_full_features(mutated_raw)

    base_g2_bos = base[(base["GAME_ID"] == "0022500002") & (base["TEAM_ID"] == 1610612738)].reset_index(drop=True)
    mut_g2_bos = mutated[(mutated["GAME_ID"] == "0022500002") & (mutated["TEAM_ID"] == 1610612738)].reset_index(drop=True)

    pre_cols = [c for c in base.columns if c.startswith("pre_")]
    pd.testing.assert_frame_equal(base_g2_bos[pre_cols], mut_g2_bos[pre_cols])