"""
Scenario-level inference interface for the exported f1_linear models.

Expected project structure:
    project/
        outputs/
            features.csv
            fvt/
                f1_linear.joblib

Each function returns ONE value per scenario. The scenario's segment-level
predictions are aggregated in the same way as train_loso.py:
    - probability: mean p(damaged) across all segments in the scenario
    - binary prediction: 1 if that mean probability >= 0.5, else 0
    - severity: mean of segment-level regression predictions, each clipped
      to [0, 95] mm before averaging.

The f1 values in features.csv are corrected using the scenario-specific
temperature correction saved in f1_linear.joblib during export.
"""

from pathlib import Path

import joblib
import numpy as np
import pandas as pd

# classifier.py is at project/src/project291d/ml/.
PROJECT_ROOT = Path(__file__).resolve().parents[3]
FEATURES_FILE = PROJECT_ROOT / "outputs" / "features.csv"
MODEL_FILE = PROJECT_ROOT / "outputs" / "fvt" / "f1_linear.joblib"

if not MODEL_FILE.is_file():
    raise FileNotFoundError(
        f"Model bundle not found at {MODEL_FILE}. "
        "Run src/project291d/ml/export_weights.py from the project root first."
    )

if not FEATURES_FILE.is_file():
    raise FileNotFoundError(
        f"Feature file not found at {FEATURES_FILE}."
    )

_BUNDLE = joblib.load(MODEL_FILE)
_CLASSIFIER = _BUNDLE["classifier"]
_REGRESSOR = _BUNDLE["regressor"]
_CORRECTION_BY_SCENARIO = _BUNDLE["correction_by_scenario"]
_MAX_MM = float(_BUNDLE["severity_max_mm"])
_THRESHOLD = float(_BUNDLE["probability_threshold"])

_FEATURES = pd.read_csv(FEATURES_FILE)


def _scenario_segments(scenario_number):
    """Return corrected f1 values for all segments of one scenario."""
    try:
        scenario_number = int(scenario_number)
    except (TypeError, ValueError):
        raise ValueError("scenario_number must be an integer.") from None

    if isinstance(scenario_number, bool):
        raise ValueError("scenario_number must be an integer, not a boolean.")  # noqa: TRY004

    segments = _FEATURES.loc[
        _FEATURES["scenario"] == scenario_number
    ]

    if segments.empty:
        available = sorted(
            int(value) for value in _FEATURES["scenario"].dropna().unique()
        )
        raise ValueError(
            f"Scenario {scenario_number} was not found in features.csv. "
            f"Available scenarios: {available}"
        )

    correction = _CORRECTION_BY_SCENARIO.get(
        str(scenario_number),
        _CORRECTION_BY_SCENARIO.get(scenario_number),
    )
    if correction is None:
        raise ValueError(
            f"No saved temperature correction for scenario {scenario_number}."
        )

    factor = float(correction["factor"])
    f1 = segments["f1"].to_numpy(dtype=float) * factor

    if not np.isfinite(f1).all():
        raise ValueError(
            f"Scenario {scenario_number} contains non-finite f1 measurements."
        )

    return f1.reshape(-1, 1)


def get_probability(scenario_number):
    """
    Return the scenario-level p(damaged).

    This is the mean of the classifier's segment-level probabilities.
    """
    X = _scenario_segments(scenario_number)
    segment_probabilities = _CLASSIFIER.predict_proba(X)[:, 1]
    return float(segment_probabilities.mean())


def get_prediction(scenario_number):
    """
    Return ONE binary prediction for the scenario.

    Returns 1 when the mean segment-level p(damaged) is >= 0.5,
    otherwise returns 0.
    """
    return int(get_probability(scenario_number) >= _THRESHOLD)


def get_severity(scenario_number):
    """
    Return ONE estimated settlement value for the scenario, in millimetres.

    Each segment's regression estimate is first clipped to [0, 95] mm;
    the returned value is the mean across the scenario's segments.
    """
    X = _scenario_segments(scenario_number)
    segment_severities = _REGRESSOR.predict(X)
    segment_severities = np.clip(segment_severities, 0.0, _MAX_MM)
    return float(segment_severities.mean())
