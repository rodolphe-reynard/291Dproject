"""
Train and export the final f1_linear classifier and severity regressor.

Expected project structure:
    project/
        outputs/
            features.csv
            ems_table.csv

Run from the project root:
    python src/project291d/ml/export_weights.py

The exported bundle is written to:
    outputs/fvt/f1_linear.joblib

Both models are fitted on ALL available scenarios. This is a deployment
model, not a LOSO fold model; do not use its training performance as an
estimate of out-of-scenario generalization.
"""

import json
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression, Ridge
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

PROJECT_ROOT = Path(__file__).resolve().parents[3]
OUTPUTS_DIR = PROJECT_ROOT / "outputs"
FEATURES_FILE = OUTPUTS_DIR / "features.csv"
EMS_FILE = OUTPUTS_DIR / "ems_table.csv"
MODEL_DIR = OUTPUTS_DIR / "fvt"
MODEL_FILE = MODEL_DIR / "f1_linear.joblib"

HEALTHY_END = "1998-08-04"
TEMP_RANGE = (0.0, 35.0)
DATES = {
    1: "1998-08-04",
    2: "1998-08-09",
    3: "1998-08-10",
    4: "1998-08-12",
    5: "1998-08-17",
    6: "1998-08-18",
    8: "1998-08-20",
}
TEMP_CORRECTION = True
MAX_MM = 95.0


def main():
    feat = pd.read_csv(FEATURES_FILE)
    ems = pd.read_csv(EMS_FILE, parse_dates=["time"])

    # Reproduce the cubic temperature law used in train_loso.py.
    healthy = ems[ems["time"] < HEALTHY_END].dropna(
        subset=["temperature", "f1"]
    )
    healthy = healthy[healthy["temperature"].between(*TEMP_RANGE)]

    per_degree = healthy.groupby(
        np.floor(healthy["temperature"])
    )["f1"].agg(["median", "size"])
    per_degree = per_degree[per_degree["size"] >= 20]

    if len(per_degree) < 4:
        raise ValueError(
            "Cannot fit the cubic temperature law: fewer than four "
            "temperature bins contain at least 20 observations."
        )

    temperature_coef = np.polyfit(
        per_degree.index + 0.5,
        per_degree["median"],
        deg=3,
        w=np.sqrt(per_degree["size"]),
    )

    # Reproduce the scenario-specific correction used by train_loso.py.
    correction_by_scenario = {}
    for scenario_id, day in DATES.items():
        temperatures = ems.loc[
            ems["time"].dt.strftime("%Y-%m-%d") == day,
            "temperature",
        ].dropna()

        night_temperature = (
            float(temperatures.mean()) if len(temperatures) else 15.0
        )
        factor = (
            float(
                np.polyval(temperature_coef, 15.0)
                / np.polyval(temperature_coef, night_temperature)
            )
            if TEMP_CORRECTION
            else 1.0
        )
        correction_by_scenario[scenario_id] = {
            "night_temperature": round(night_temperature, 2),
            "factor": factor,
        }

    factors = feat["scenario"].map(
        {
            scenario_id: values["factor"]
            for scenario_id, values in correction_by_scenario.items()
        }
    )
    if factors.isna().any():
        unknown = sorted(feat.loc[factors.isna(), "scenario"].unique())
        raise ValueError(
            f"No temperature correction available for scenarios: {unknown}"
        )

    # Same single feature and temperature correction as the f1_linear LOSO run.
    corrected_f1 = feat["f1"].to_numpy(dtype=float) * factors.to_numpy(dtype=float)
    X = corrected_f1.reshape(-1, 1)

    y_damaged = feat["damaged"].to_numpy()
    y_settlement = feat["settlement_mm"].to_numpy(dtype=float)

    # Same classifier and regressor configurations as train_loso.py.
    classifier = make_pipeline(
        StandardScaler(),
        LogisticRegression(
            C=0.1,
            class_weight="balanced",
            max_iter=5000,
        ),
    )
    regressor = make_pipeline(
        StandardScaler(),
        Ridge(alpha=1.0),
    )

    classifier.fit(X, y_damaged)
    regressor.fit(X, y_settlement)

    MODEL_DIR.mkdir(parents=True, exist_ok=True)

    bundle = {
        "classifier": classifier,
        "regressor": regressor,
        "temperature_coef": np.asarray(temperature_coef, dtype=float),
        "temperature_correction_enabled": TEMP_CORRECTION,
        "correction_by_scenario": correction_by_scenario,
        "feature": "f1",
        "severity_max_mm": MAX_MM,
        "probability_threshold": 0.5,
        "training_scenarios": sorted(
            int(s) for s in feat["scenario"].dropna().unique()
        ),
    }
    joblib.dump(bundle, MODEL_FILE)

    correction_file = MODEL_DIR / "temperature_correction.json"
    with correction_file.open("w", encoding="utf-8") as file:
        json.dump(correction_by_scenario, file, indent=2)

    print(f"Exported classifier and regressor: {MODEL_FILE}")
    print(f"Training rows: {len(feat)}")
    print(f"Training scenarios: {bundle['training_scenarios']}")


if __name__ == "__main__":
    main()
