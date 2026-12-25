"""Project-wide constants: paths, seasons, splits, model windows, arenas.

Nothing here does network or file I/O, so any module can import it safely.
"""

from __future__ import annotations

from datetime import date
from pathlib import Path
from typing import NamedTuple

# --- Paths -----------------------------------------------------------------
ROOT = Path(__file__).resolve().parents[1]
RAW_DIR = ROOT / "data" / "raw"
PROCESSED_DIR = ROOT / "data" / "processed"
MODEL_DIR = ROOT / "models"

GAMES_PATH = PROCESSED_DIR / "games.parquet"            # one row per game
TEAM_GAMES_PATH = PROCESSED_DIR / "team_games.parquet"  # two rows per game

RANDOM_SEED = 42


# --- Seasons ---------------------------------------------------------------
def season_label(start_year: int) -> str:
    """2025 -> '2025-26', the format stats.nba.com expects."""
    return f"{start_year}-{(start_year + 1) % 100:02d}"


def season_start_year(season: str) -> int:
    """'2025-26' -> 2025."""
    return int(season[:4])


def current_season(today: date | None = None) -> str:
    """Season in progress, or the most recent one during the offseason."""
    today = today or date.today()
    return season_label(today.year if today.month >= 10 else today.year - 1)


def season_range(first: int, last: int) -> list[str]:
    """Season labels from first to last start year, inclusive."""
    return [season_label(year) for year in range(first, last + 1)]


# 2014-15 is the first season with today's 30 team abbreviations.
FIRST_SEASON_YEAR = 2014

# Splits are whole seasons, in time order. Each one has a single job.
BURN_IN_SEASONS = season_range(2014, 2014)  # warms up Elo; never trained on
TRAIN_SEASONS = season_range(2015, 2022)
VAL_SEASONS = season_range(2023, 2023)      # tuning and early stopping
CALIB_SEASONS = season_range(2024, 2024)    # fits the calibrator only
TEST_SEASONS = season_range(2025, 2025)     # scored once, at the end

# --- Feature parameters ----------------------------------------------------
ROLLING_WINDOWS = (5, 10, 20)

# Starting values. Tune on VAL_SEASONS only.
ELO_INITIAL = 1500.0
ELO_K = 20.0
ELO_HOME_ADVANTAGE = 70.0
ELO_SEASON_CARRYOVER = 0.75  # share of a team's rating kept between seasons


# --- Arenas ----------------------------------------------------------------
class Arena(NamedTuple):
    lat: float
    lon: float
    tz: str  # IANA name, so daylight saving is handled per date


_ET, _CT = "America/New_York", "America/Chicago"
_MT, _PT = "America/Denver", "America/Los_Angeles"

ARENAS: dict[str, Arena] = {
    "ATL": Arena(33.7573, -84.3963, _ET),
    "BKN": Arena(40.6826, -73.9754, _ET),
    "BOS": Arena(42.3662, -71.0621, _ET),
    "CHA": Arena(35.2251, -80.8392, _ET),
    "CHI": Arena(41.8807, -87.6742, _CT),
    "CLE": Arena(41.4965, -81.6882, _ET),
    "DAL": Arena(32.7905, -96.8103, _CT),
    "DEN": Arena(39.7487, -105.0077, _MT),
    "DET": Arena(42.3411, -83.0553, "America/Detroit"),
    "GSW": Arena(37.7680, -122.3877, _PT),
    "HOU": Arena(29.7508, -95.3621, _CT),
    "IND": Arena(39.7640, -86.1555, "America/Indiana/Indianapolis"),
    "LAC": Arena(33.9450, -118.3431, _PT),
    "LAL": Arena(34.0430, -118.2673, _PT),
    "MEM": Arena(35.1382, -90.0506, _CT),
    "MIA": Arena(25.7814, -80.1870, _ET),
    "MIL": Arena(43.0451, -87.9172, _CT),
    "MIN": Arena(44.9795, -93.2761, _CT),
    "NOP": Arena(29.9490, -90.0821, _CT),
    "NYK": Arena(40.7505, -73.9934, _ET),
    "OKC": Arena(35.4634, -97.5151, _CT),
    "ORL": Arena(28.5392, -81.3839, _ET),
    "PHI": Arena(39.9012, -75.1720, _ET),
    "PHX": Arena(33.4457, -112.0712, "America/Phoenix"),
    "POR": Arena(45.5316, -122.6668, _PT),
    "SAC": Arena(38.5802, -121.4997, _PT),
    "SAS": Arena(29.4270, -98.4375, _CT),
    "TOR": Arena(43.6435, -79.3791, "America/Toronto"),
    "UTA": Arena(40.7683, -111.9011, _MT),
    "WAS": Arena(38.8981, -77.0209, _ET),
}

# Earlier homes: team -> (first start year, last start year, arena).
_FORMER_ARENAS: dict[str, tuple[int, int, Arena]] = {
    "DET": (2014, 2016, Arena(42.6969, -83.2456, "America/Detroit")),  # Auburn Hills
    "GSW": (2014, 2018, Arena(37.7503, -122.2030, _PT)),               # Oakland
    "LAC": (2014, 2023, Arena(34.0430, -118.2673, _PT)),               # Downtown LA
    "MIL": (2014, 2017, Arena(43.0436, -87.9169, _CT)),                # Bradley Center
    "SAC": (2014, 2015, Arena(38.6491, -121.5180, _PT)),               # Natomas
    "TOR": (2020, 2020, Arena(27.9428, -82.4519, _ET)),                # Tampa, COVID
}

# Every 2019-20 game in this window was played at Disney World: no travel and
# no true home court.
BUBBLE_START = date(2020, 7, 30)
BUBBLE_END = date(2020, 10, 11)
BUBBLE_ARENA = Arena(28.3372, -81.5558, _ET)


def home_arena(team: str, season: str) -> Arena:
    """Where a team played its home games in a given season."""
    if team in _FORMER_ARENAS:
        first, last, arena = _FORMER_ARENAS[team]
        if first <= season_start_year(season) <= last:
            return arena
    return ARENAS[team]