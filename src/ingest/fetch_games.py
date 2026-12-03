from __future__ import annotations

import argparse
import time
from typing import Iterable

import pandas as pd
from nba_api.stats.endpoints import (
    BoxScoreAdvancedV3,
    BoxScoreTraditionalV3,
    ScoreboardV3,
    TeamGameLogs,
)

from config.settings import RAW_DATA_DIR, SEASONS


def _request_with_retry(
    fetch_fn,
    *,
    max_retries: int = 3,
    base_sleep: float = 0.8,
):
    """Execute an nba_api endpoint call with polite pacing and simple backoff."""
    for attempt in range(1, max_retries + 1):
        try:
            return fetch_fn()
        except Exception as exc:
            if attempt == max_retries:
                raise RuntimeError(f"nba_api request failed after {max_retries} attempts") from exc
            sleep_for = base_sleep * (2 ** (attempt - 1))
            print(f"[retry {attempt}/{max_retries}] {exc} -> sleeping {sleep_for:.1f}s")
            time.sleep(sleep_for)


def fetch_season_team_logs(
    season: str,
    *,
    season_type: str = "Regular Season",
    pause_seconds: float = 0.8,
    force_refresh: bool = False,
) -> pd.DataFrame:
    """Fetch team game logs for one NBA season and cache to data/raw/."""
    RAW_DATA_DIR.mkdir(parents=True, exist_ok=True)
    safe_type = season_type.lower().replace(" ", "_")
    cache_path = RAW_DATA_DIR / f"team_game_logs_{season}_{safe_type}.parquet"

    if cache_path.exists() and not force_refresh:
        return pd.read_parquet(cache_path)

    endpoint = _request_with_retry(
        lambda: TeamGameLogs(
            season_nullable=season,
            season_type_nullable=season_type,
        )
    )
    frames = endpoint.get_data_frames()
    if not frames or frames[0].empty:
        raise ValueError(f"No TeamGameLogs returned for season={season!r}, type={season_type!r}")

    df = frames[0].copy()
    df["SEASON_STR"] = season
    df["SEASON_TYPE"] = season_type
    df.to_parquet(cache_path, index=False)
    time.sleep(pause_seconds)
    return df


def fetch_scoreboard_v3(game_date: str) -> dict[str, pd.DataFrame]:
    """Pull V3 scoreboard datasets for a date formatted as YYYY-MM-DD."""
    endpoint = _request_with_retry(lambda: ScoreboardV3(game_date=game_date))
    data_dict = endpoint.get_dict().get("scoreboard", {})
    games = data_dict.get("games", [])
    return pd.json_normalize(games) if games else pd.DataFrame()


def fetch_boxscore_v3(game_id: str, *, advanced: bool = False) -> dict[str, pd.DataFrame]:
    """Pull V3 traditional or advanced box score datasets for a zero-padded 10-char game_id."""
    game_id_str = str(game_id).zfill(10)
    endpoint_cls = BoxScoreAdvancedV3 if advanced else BoxScoreTraditionalV3
    endpoint = _request_with_retry(lambda: endpoint_cls(game_id=game_id_str))
    names = endpoint.get_data_frames()
    return {
        f"df_{idx}": frame
        for idx, frame in enumerate(names)
        if isinstance(frame, pd.DataFrame) and not frame.empty
    }


def normalize_game_logs(raw_logs: pd.DataFrame) -> pd.DataFrame:
    """Standardize team game logs into one clean row per team-game sorted chronologically."""
    df = raw_logs.copy()
    df["GAME_ID"] = df["GAME_ID"].astype(str).str.zfill(10)
    df["GAME_DATE"] = pd.to_datetime(df["GAME_DATE"])
    df["IS_HOME"] = ~df["MATCHUP"].astype(str).str.contains("@", regex=False)
    df["TEAM_ABBR"] = df["MATCHUP"].astype(str).str.slice(0, 3)
    df["WIN"] = (df["WL"] == "W").astype(int)

    # Derive opponent points from paired rows sharing GAME_ID
    opp_lookup = df[["GAME_ID", "TEAM_ID", "PTS"]].rename(
        columns={"TEAM_ID": "OPP_TEAM_ID", "PTS": "OPP_PTS"}
    )
    merged = df.merge(opp_lookup, on="GAME_ID", how="left")
    merged = merged[merged["TEAM_ID"] != merged["OPP_TEAM_ID"]].copy()

    keep_cols = [
        "SEASON_STR",
        "SEASON_TYPE",
        "GAME_ID",
        "GAME_DATE",
        "TEAM_ID",
        "TEAM_ABBR",
        "OPP_TEAM_ID",
        "IS_HOME",
        "WL",
        "WIN",
        "MIN",
        "PTS",
        "OPP_PTS",
        "FGM",
        "FGA",
        "FG_PCT",
        "FG3M",
        "FG3A",
        "FG3_PCT",
        "FTM",
        "FTA",
        "FT_PCT",
        "OREB",
        "DREB",
        "REB",
        "AST",
        "STL",
        "BLK",
        "TOV",
        "PF",
        "PLUS_MINUS",
    ]
    existing_cols = [col for col in keep_cols if col in merged.columns]
    clean = (
        merged[existing_cols]
        .sort_values(["GAME_DATE", "GAME_ID", "TEAM_ID"])
        .reset_index(drop=True)
    )
    return clean


def ingest_seasons(
    seasons: Iterable[str] = SEASONS,
    *,
    force_refresh: bool = False,
) -> pd.DataFrame:
    """Ingest all configured seasons and save a combined cached game log table."""
    season_frames: list[pd.DataFrame] = []
    for season in seasons:
        print(f"Fetching season {season}...")
        season_df = fetch_season_team_logs(season, force_refresh=force_refresh)
        season_frames.append(season_df)

    combined_raw = pd.concat(season_frames, ignore_index=True)
    normalized = normalize_game_logs(combined_raw)

    RAW_DATA_DIR.mkdir(parents=True, exist_ok=True)
    normalized.to_parquet(RAW_DATA_DIR / "nba_regular_season_games.parquet", index=False)
    print(f"Saved {len(normalized)} normalized team-game rows to {RAW_DATA_DIR}")
    return normalized


def main() -> None:
    parser = argparse.ArgumentParser(description="Ingest NBA game logs via nba_api.")
    parser.add_argument(
        "--seasons",
        nargs="+",
        default=SEASONS,
        help="Seasons to fetch (e.g., 2024-25 2025-26)",
    )
    parser.add_argument(
        "--force-refresh",
        action="store_true",
        help="Re-fetch from nba_api even if cached parquet exists.",
    )
    args = parser.parse_args()
    ingest_seasons(seasons=args.seasons, force_refresh=args.force_refresh)


if __name__ == "__main__":
    main()