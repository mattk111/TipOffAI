"""Download NBA team game logs and save two clean tables.

    games.parquet       one row per game: who played, who won
    team_games.parquet  two rows per game: each team's box score + opponent's

Run from the project root:

    python -m src.ingest.fetch_games
    python -m src.ingest.fetch_games --seasons 2024-25 2025-26
    python -m src.ingest.fetch_games --refresh

LEAKAGE WARNING: every box-score and result column here is only known AFTER
the game. Nothing in these tables may be used as a feature until it has been
shifted by one game within each team (see src/features/).
"""

from __future__ import annotations

import argparse
import logging
import time
from collections.abc import Callable
from datetime import date, datetime
from pathlib import Path

import pandas as pd
from nba_api.stats.endpoints import leaguegamelog

from config import settings

log = logging.getLogger(__name__)

REGULAR, PLAY_IN, PLAYOFFS = "Regular Season", "PlayIn", "Playoffs"
FIRST_PLAY_IN_YEAR = 2019

REQUEST_PAUSE_S = 1.0  # be polite: stats.nba.com throttles rapid callers
TIMEOUT_S = 60
MAX_ATTEMPTS = 4

BOX_STATS = [
    "fgm", "fga", "fg3m", "fg3a", "ftm", "fta", "oreb", "dreb",
    "ast", "stl", "blk", "tov", "pf", "pts",
]

Fetcher = Callable[[str, str], pd.DataFrame]


# --- Download --------------------------------------------------------------
def call_api(season: str, season_type: str) -> pd.DataFrame:
    """One season of team game logs in one request, retrying on failure."""
    for attempt in range(1, MAX_ATTEMPTS + 1):
        try:
            response = leaguegamelog.LeagueGameLog(
                season=season,
                season_type_all_star=season_type,
                player_or_team_abbreviation="T",
                timeout=TIMEOUT_S,
            )
            time.sleep(REQUEST_PAUSE_S)
            return response.league_game_log.get_data_frame()
        except Exception as exc:  # timeouts, resets and non-JSON error pages
            if attempt == MAX_ATTEMPTS:
                raise RuntimeError(
                    f"stats.nba.com failed {MAX_ATTEMPTS} times for "
                    f"{season} {season_type}"
                ) from exc
            wait = 5 * 2 ** (attempt - 1)
            log.warning("Attempt %d failed (%s); retrying in %ds", attempt, exc, wait)
            time.sleep(wait)
    raise AssertionError("unreachable")


def _cache_is_final(path: Path, season: str) -> bool:
    """True if the file was saved after its season ended, so it can't be stale."""
    if not path.exists():
        return False
    season_over = date(settings.season_start_year(season) + 1, 7, 1)
    return datetime.fromtimestamp(path.stat().st_mtime).date() >= season_over


def load_raw(
    season: str, season_type: str, refresh: bool = False, fetcher: Fetcher = call_api
) -> pd.DataFrame:
    """Return raw logs, downloading unless a final copy is already cached."""
    path = settings.RAW_DIR / f"{season}_{season_type.replace(' ', '')}.parquet"
    if not refresh and _cache_is_final(path, season):
        log.info("%s %s: cached", season, season_type)
        return pd.read_parquet(path)

    raw = fetcher(season, season_type)
    log.info("%s %s: downloaded %d rows", season, season_type, len(raw))
    if raw.empty:
        # Normal before a phase begins, but never for a finished regular season.
        if season_type == REGULAR and season != settings.current_season():
            raise ValueError(f"No regular-season games returned for {season}")
        return raw
    path.parent.mkdir(parents=True, exist_ok=True)
    raw.to_parquet(path, index=False)
    return raw


# --- Clean -----------------------------------------------------------------
def build_team_games(raw: pd.DataFrame) -> pd.DataFrame:
    """Raw logs -> validated table with one row per team per completed game."""
    df = raw.rename(columns=str.lower).rename(
        columns={"team_abbreviation": "team", "min": "minutes"}
    )
    df["game_id"] = df["game_id"].astype(str).str.zfill(10)
    df["game_date"] = pd.to_datetime(df["game_date"])

    # Drop games in progress. If either row lacks a result, drop both.
    finished = df["wl"].isin(["W", "L"]).groupby(df["game_id"]).transform("all")
    df = df[finished].copy()

    # 'BOS vs. NYK' -> BOS is home; 'NYK @ BOS' -> BOS is home.
    parts = df["matchup"].str.extract(r"^(\w{3}) (vs\.|@) (\w{3})$")
    if parts.isna().any(axis=None):
        bad = df.loc[parts.isna().any(axis=1), "matchup"].unique()[:5]
        raise ValueError(f"Unrecognized MATCHUP values: {list(bad)}")
    home_team = parts[0].where(parts[1] == "vs.", parts[2])
    df["is_home"] = df["team"] == home_team

    # Some neutral-site games (Paris, Mexico City, NBA Cup in Las Vegas) don't
    # list exactly one home team. Fill the home slot alphabetically, which says
    # nothing about the result, and flag the game so features can remove home
    # advantage. The 2020 bubble gets the same flag.
    no_host = df.groupby("game_id")["is_home"].transform("sum") != 1
    first_by_name = df["team"] == df.groupby("game_id")["team"].transform("min")
    df["is_home"] = df["is_home"].where(~no_host, first_by_name)
    in_bubble = df["game_date"].between(
        pd.Timestamp(settings.BUBBLE_START), pd.Timestamp(settings.BUBBLE_END)
    )
    df["neutral_site"] = no_host | in_bubble
    for matchup in df.loc[no_host].drop_duplicates("game_id")["matchup"]:
        log.info("Neutral site, no single home team listed: %s", matchup)

    df["win"] = (df["wl"] == "W").astype("int8")

    keep = ["game_id", "season", "season_type", "game_date", "team_id", "team",
            "is_home", "neutral_site", "win", "minutes", *BOX_STATS]
    df = df[keep]
    _validate(df)

    opponent = df[["game_id", "is_home", "team_id", "team", *BOX_STATS]].rename(
        columns={"team": "opponent", "team_id": "opp_team_id"}
        | {stat: f"opp_{stat}" for stat in BOX_STATS}
    )
    opponent["is_home"] = ~opponent["is_home"]
    out = df.merge(opponent, on=["game_id", "is_home"], validate="one_to_one")
    return out.sort_values(["game_date", "game_id", "is_home"], ignore_index=True)


def _validate(df: pd.DataFrame) -> None:
    """Fail loudly on bad data rather than letting it reach the model."""
    if df.duplicated(["game_id", "team_id"]).any():
        raise ValueError("Duplicate team rows for the same game")
    per_game = df.groupby("game_id").agg(
        rows=("team", "size"), homes=("is_home", "sum"), wins=("win", "sum")
    )
    bad = per_game[(per_game != [2, 1, 1]).any(axis=1)]
    if not bad.empty:
        raise ValueError(
            f"{len(bad)} games lack exactly two teams, one home and one winner, "
            f"e.g. {bad.index[:5].tolist()}"
        )
    if df[BOX_STATS].isna().any(axis=None):
        raise ValueError("Missing box-score values in completed games")
    points = 2 * df["fgm"] + df["fg3m"] + df["ftm"]
    if (points != df["pts"]).any():
        raise ValueError("Points do not add up from made shots")
    won = df["win"] == 1
    winner_pts = df[won].set_index("game_id")["pts"].sort_index()
    loser_pts = df[~won].set_index("game_id")["pts"].sort_index()
    if not (winner_pts > loser_pts).all():
        raise ValueError("A recorded winner did not outscore its opponent")
    unknown = set(df["team"]) - set(settings.ARENAS)
    if unknown:
        raise ValueError(f"Teams missing from settings.ARENAS: {sorted(unknown)}")


def build_games(team_games: pd.DataFrame) -> pd.DataFrame:
    """Collapse to one row per game, from the home team's point of view."""
    home = team_games[team_games["is_home"]]
    return home[[
        "game_id", "season", "season_type", "game_date",
        "team_id", "team", "opp_team_id", "opponent", "pts", "opp_pts", "win",
        "neutral_site",
    ]].rename(columns={
        "team_id": "home_team_id", "team": "home_team",
        "opp_team_id": "away_team_id", "opponent": "away_team",
        "pts": "home_pts", "opp_pts": "away_pts", "win": "home_win",
    }).reset_index(drop=True)


# --- Run -------------------------------------------------------------------
def run(
    seasons: list[str], refresh: bool = False, fetcher: Fetcher = call_api
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Download, clean and save the given seasons. Returns (games, team_games)."""
    frames = []
    for season in seasons:
        phases = [REGULAR, PLAYOFFS]
        if settings.season_start_year(season) >= FIRST_PLAY_IN_YEAR:
            phases.insert(1, PLAY_IN)
        for phase in phases:
            raw = load_raw(season, phase, refresh, fetcher)
            if not raw.empty:
                frames.append(raw.assign(season=season, season_type=phase))
    if not frames:
        raise ValueError("No games were returned for the requested seasons")

    team_games = build_team_games(pd.concat(frames, ignore_index=True))
    games = build_games(team_games)
    settings.PROCESSED_DIR.mkdir(parents=True, exist_ok=True)
    team_games.to_parquet(settings.TEAM_GAMES_PATH, index=False)
    games.to_parquet(settings.GAMES_PATH, index=False)
    return games, team_games


def main() -> None:
    latest = settings.season_start_year(settings.current_season())
    every_season = settings.season_range(settings.FIRST_SEASON_YEAR, latest)

    parser = argparse.ArgumentParser(description="Download NBA game logs.")
    parser.add_argument("--seasons", nargs="+", default=every_season,
                        choices=every_season, metavar="YYYY-YY",
                        help="seasons to include; output holds only these")
    parser.add_argument("--refresh", action="store_true", help="ignore the cache")
    args = parser.parse_args()

    logging.basicConfig(level=logging.INFO, format="%(message)s")
    games, _ = run(args.seasons, args.refresh)

    summary = games.groupby("season").agg(
        games=("game_id", "size"), first=("game_date", "min"),
        last=("game_date", "max"), home_win_rate=("home_win", "mean"),
        neutral=("neutral_site", "sum"),
    )
    summary["home_win_rate"] = summary["home_win_rate"].round(3)
    print(f"\n{summary.to_string()}\n\nSaved {len(games):,} games to "
          f"{settings.PROCESSED_DIR}")


if __name__ == "__main__":
    main()