from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = PROJECT_ROOT / "data"
RAW_DATA_DIR = DATA_DIR / "raw"
PROCESSED_DATA_DIR = DATA_DIR / "processed"

# Regular seasons to pull (adjust window as desired)
SEASONS: list[str] = [
    "2019-20",
    "2020-21",
    "2021-22",
    "2022-23",
    "2023-24",
    "2024-25",
    "2025-26",
]

# Dynamic Elo settings
ELO_INITIAL: float = 1500.0
ELO_K_FACTOR: float = 20.0
ELO_HOME_ADVANTAGE: float = 65.0
ELO_SEASON_REGRESSION: float = 0.25  # Blend toward ELO_INITIAL between seasons

# Rolling feature windows (applied after shift(1) to prevent leakage)
ROLLING_WINDOWS: list[int] = [5, 15]

# NBA arena coordinates: team_abbreviation -> (latitude, longitude, utc_offset_standard)
NBA_ARENAS: dict[str, tuple[float, float, int]] = {
    "ATL": (33.7573, -84.3963, -5),
    "BOS": (42.3662, -71.0621, -5),
    "BKN": (40.6826, -73.9754, -5),
    "CHA": (35.2251, -80.8392, -5),
    "CHI": (41.8807, -87.6742, -6),
    "CLE": (41.4965, -81.6882, -5),
    "DAL": (32.7905, -96.8103, -6),
    "DEN": (39.7487, -105.0077, -7),
    "DET": (42.3410, -83.0550, -5),
    "GSW": (37.7680, -122.3877, -8),
    "HOU": (29.7508, -95.3621, -6),
    "IND": (39.7640, -86.1555, -5),
    "LAC": (33.7437, -118.1536, -8),
    "LAL": (34.0430, -118.2673, -8),
    "MEM": (35.1382, -90.0505, -6),
    "MIA": (25.7814, -80.1870, -5),
    "MIL": (43.0451, -87.9172, -6),
    "MIN": (44.9795, -93.2760, -6),
    "NOP": (29.9490, -90.0821, -6),
    "NYK": (40.7505, -73.9934, -5),
    "OKC": (35.4634, -97.5151, -6),
    "ORL": (28.5392, -81.3839, -5),
    "PHI": (39.9012, -75.1720, -5),
    "PHX": (33.4457, -112.0712, -7),
    "POR": (45.5316, -122.6668, -8),
    "SAC": (38.5802, -121.4997, -8),
    "SAS": (29.4270, -98.4375, -6),
    "TOR": (43.6435, -79.3791, -5),
    "UTA": (40.7683, -111.9011, -7),
    "WAS": (38.8981, -77.0209, -5),
}