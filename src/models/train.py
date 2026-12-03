from __future__ import annotations

import argparse
import json
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.calibration import CalibratedClassifierCV
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import brier_score_loss, log_loss
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from xgboost import XGBClassifier

from config.settings import PROCESSED_DATA_DIR

MODEL_DIR = PROCESSED_DATA_DIR.parent / "artifacts"

FEATURE_COLUMNS: list[str] = [
    "IS_HOME",
    "pre_elo_diff",
    "pre_elo_home_adj_diff",
    "pre_elo_win_prob",
    "pre_net_rtg_l5_diff",
    "pre_net_rtg_l15_diff",
    "pre_efg_pct_l5_diff",
    "pre_efg_pct_l15_diff",
    "pre_tov_adv_l5_diff",
    "pre_tov_adv_l15_diff",
    "pre_orb_pct_l5_diff",
    "pre_orb_pct_l15_diff",
    "pre_ftr_l5_diff",
    "pre_ftr_l15_diff",
    "rest_diff",
    "is_b2b",
    "opp_is_b2b",
    "travel_miles_diff",
    "tz_shift_diff",
]


def _ensure_diff_aliases(df: pd.DataFrame) -> pd.DataFrame:
    """Ensure rolling differential column names match FEATURE_COLUMNS cleanly."""
    out = df.copy()
    out["IS_HOME"] = out["IS_HOME"].astype(float)
    alias_map = {
        "pre_net_rtg_l5_diff": "diff_net_rtg_l5",
        "pre_net_rtg_l15_diff": "diff_net_rtg_l15",
        "pre_efg_pct_l5_diff": "diff_efg_pct_l5",
        "pre_efg_pct_l15_diff": "diff_efg_pct_l15",
        "pre_tov_adv_l5_diff": "diff_tov_adv_l5",
        "pre_tov_adv_l15_diff": "diff_tov_adv_l15",
        "pre_orb_pct_l5_diff": "diff_orb_pct_l5",
        "pre_orb_pct_l15_diff": "diff_orb_pct_l15",
        "pre_ftr_l5_diff": "diff_ftr_l5",
        "pre_ftr_l15_diff": "diff_ftr_l15",
    }
    for target_col, source_col in alias_map.items():
        if target_col not in out.columns and source_col in out.columns:
            out[target_col] = out[source_col]
    return out


def _build_base_estimator(model_type: str):
    if model_type == "logreg":
        return Pipeline(
            steps=[
                ("imputer", SimpleImputer(strategy="median")),
                ("scaler", StandardScaler()),
                ("clf", LogisticRegression(C=0.5, max_iter=1000)),
            ]
        )
    if model_type == "xgboost":
        return Pipeline(
            steps=[
                ("imputer", SimpleImputer(strategy="median")),
                (
                    "clf",
                    XGBClassifier(
                        n_estimators=250,
                        max_depth=3,
                        learning_rate=0.03,
                        subsample=0.8,
                        colsample_bytree=0.8,
                        eval_metric="logloss",
                        random_state=42,
                    ),
                ),
            ]
        )
    raise ValueError(f"Unsupported model_type: {model_type!r}")


def train_and_evaluate(
    df: pd.DataFrame,
    *,
    val_season: str,
    test_season: str,
    model_type: str = "xgboost",
    calibration_method: str = "sigmoid",
) -> dict:
    """Train on seasons prior to val_season, calibrate on val_season, and score test_season."""
    prepared = _ensure_diff_aliases(df).sort_values(["GAME_DATE", "GAME_ID", "TEAM_ID"]).reset_index(drop=True)
    active_features = [c for c in FEATURE_COLUMNS if c in prepared.columns]
    if not active_features:
        raise ValueError("No expected feature columns found in input DataFrame.")

    seasons_sorted = sorted(prepared["SEASON_STR"].astype(str).unique())
    train_mask = prepared["SEASON_STR"].astype(str) < val_season
    val_mask = prepared["SEASON_STR"].astype(str) == val_season
    test_mask = prepared["SEASON_STR"].astype(str) == test_season

    if not train_mask.any() or not val_mask.any() or not test_mask.any():
        raise ValueError(
            f"Split check failed for seasons={seasons_sorted}, val_season={val_season}, test_season={test_season}."
        )

    X_train = prepared.loc[train_mask, active_features]
    y_train = prepared.loc[train_mask, "WIN"].astype(int).to_numpy()

    X_val = prepared.loc[val_mask, active_features]
    y_val = prepared.loc[val_mask, "WIN"].astype(int).to_numpy()

    X_test = prepared.loc[test_mask, active_features]
    y_test = prepared.loc[test_mask, "WIN"].astype(int).to_numpy()

    base_model = _build_base_estimator(model_type)
    base_model.fit(X_train, y_train)

    # Fit post-hoc calibration strictly on out-of-fold validation season predictions
    val_raw_probs = base_model.predict_proba(X_val)[:, 1].reshape(-1, 1)
    calibrator = LogisticRegression() if calibration_method == "sigmoid" else None
    if calibrator is not None:
        calibrator.fit(val_raw_probs, y_val)
        test_raw_probs = base_model.predict_proba(X_test)[:, 1].reshape(-1, 1)
        test_probs = calibrator.predict_proba(test_raw_probs)[:, 1]
    else:
        calibrated_wrapper = CalibratedClassifierCV(base_model, method="isotonic", cv="prefit")
        calibrated_wrapper.fit(X_val, y_val)
        test_probs = calibrated_wrapper.predict_proba(X_test)[:, 1]
        calibrator = calibrated_wrapper

    test_probs = np.clip(test_probs, 1e-6, 1.0 - 1e-6)
    metrics = {
        "model_type": model_type,
        "calibration_method": calibration_method,
        "train_rows": int(len(X_train)),
        "val_rows": int(len(X_val)),
        "test_rows": int(len(X_test)),
        "val_season": val_season,
        "test_season": test_season,
        "features_used": active_features,
        "test_brier_score": float(brier_score_loss(y_test, test_probs)),
        "test_log_loss": float(log_loss(y_test, test_probs)),
        "test_accuracy": float(np.mean((test_probs >= 0.5).astype(int) == y_test)),
    }

    return {
        "base_model": base_model,
        "calibrator": calibrator,
        "metrics": metrics,
        "test_predictions": prepared.loc[test_mask, ["GAME_ID", "GAME_DATE", "TEAM_ID", "TEAM_ABBR", "OPP_TEAM_ID", "WIN"]].assign(
            pred_win_prob=test_probs
        ),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Train calibrated NBA win probability model for TipOffAI.")
    parser.add_argument(
        "--input",
        type=str,
        default=str(PROCESSED_DATA_DIR / "games_features_full.parquet"),
        help="Input parquet file with Elo, rolling, and schedule/travel features.",
    )
    parser.add_argument("--val-season", type=str, default="2024-25", help="Season used for probability calibration.")
    parser.add_argument("--test-season", type=str, default="2025-26", help="Held-out season for final evaluation.")
    parser.add_argument(
        "--model-type",
        type=str,
        choices=["xgboost", "logreg"],
        default="xgboost",
        help="Base classifier architecture.",
    )
    parser.add_argument(
        "--output-dir",
        type=str,
        default=str(MODEL_DIR),
        help="Directory where trained model artifacts and metrics are saved.",
    )
    args = parser.parse_args()

    df = pd.read_parquet(args.input)
    bundle = train_and_evaluate(
        df,
        val_season=args.val_season,
        test_season=args.test_season,
        model_type=args.model_type,
    )

    out_dir = Path(args.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    joblib.dump(
        {
            "base_model": bundle["base_model"],
            "calibrator": bundle["calibrator"],
            "features_used": bundle["metrics"]["features_used"],
        },
        out_dir / f"tipoff_{args.model_type}_calibrated.joblib",
    )
    (out_dir / f"metrics_{args.model_type}.json").write_text(json.dumps(bundle["metrics"], indent=2))
    bundle["test_predictions"].to_parquet(out_dir / f"test_preds_{args.model_type}.parquet", index=False)

    print(json.dumps(bundle["metrics"], indent=2))


if __name__ == "__main__":
    main()