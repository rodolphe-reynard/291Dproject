# Step 2: leave-one-scenario-out (LOSO) prediction on FVT data - version 3
#
# Changes from version 2:
#   - temperature CORRECTION instead of augmentation: every natural frequency is converted to its value at 15 degC
#     with the EMS temperature law and the mean temperature of its test night
#           f_corrected = f * f1_law(15 degC) / f1_law(T_night)
#   - few, physical features (default: the corrected first natural frequency f1)
#   - simple models by default: logistic regression for p_damaged, linear (ridge) regression for the settlement
#
# Several configurations can be run at once (CONFIGS). Each one writes its own outputs, and a comparison table is
# written when more than one configuration is run.
#
# For each held-out scenario s (one recording night), the models are trained on the other scenarios only:
#   p_damaged    : classifier, reference (1, 2, 8) vs pier settlement (3-6)
#   severity_hat : regressor of the settlement in mm (0 for the references)
#
# Evaluation levels: segment (41 s) / recording (one setup = mean of its segments) / k setups of the same night
#
# Inputs : features.csv (step 1), EMS table built in version 1 (prediction_ting1120/ems_table.csv)
# Outputs: pred_recordings_<tag>.csv   one row per (scenario, setup) = interface for the control part
#          pred_segments_<tag>.csv     one row per segment
#          summary_<tag>.txt           results
#          compare_table.csv           one row per configuration (only when several are run)
#          temperature_correction.json night temperatures and correction factors (used by the plots)
# Run from the project folder:  python src/project291d/ml/train_loso.py

import json
import os

import numpy as np
import pandas as pd
from sklearn.ensemble import (
    HistGradientBoostingClassifier,
    HistGradientBoostingRegressor,
    RandomForestClassifier,
    RandomForestRegressor,
)
from sklearn.linear_model import LogisticRegression, Ridge
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

FOLDER = "outputs"
EMS_TABLE = os.path.join(FOLDER, "ems_table.csv")

# (feature set, model). Feature sets: "f1", "f1_f3", "f1_f2_f3", "all" (34 bands + f1, f2, f3)
#                       Models: "linear" (logistic + ridge), "hgb" (gradient boosting), "rf" (random forest)
CONFIGS = [("f1", "linear")]
COMPARE_ALL = True  # True: run every feature set x model (takes several minutes) and write compare_table.csv
if COMPARE_ALL:
    CONFIGS = [(fs, m) for fs in ("f1", "f1_f3", "f1_f2_f3", "all") for m in ("linear", "hgb", "rf")]

TEMP_CORRECTION = True
N_DRAWS = 200            # random draws per scenario for the k-setup evaluation
HEALTHY_END = "1998-08-04"
TEMP_RANGE = (0.0, 35.0)
DATES = {1: "1998-08-04", 2: "1998-08-09", 3: "1998-08-10", 4: "1998-08-12",
         5: "1998-08-17", 6: "1998-08-18", 8: "1998-08-20"}          # KU Leuven Table 1
MAX_MM = 95.0
rng = np.random.default_rng(0)

feat = pd.read_csv(os.path.join(FOLDER, "features.csv"))
FOLDER = os.path.join(FOLDER, "fvt")  # no files to read after this. This is the output folder
os.makedirs(FOLDER, exist_ok=True)
band_names = [c for c in feat.columns if c.startswith("band_")]
FEATURE_SETS = {"f1": ["f1"], "f1_f3": ["f1", "f3"], "f1_f2_f3": ["f1", "f2", "f3"],
                "all": band_names + ["f1", "f2", "f3"]}

# ---------------------------------------------------------------- temperature correction of the frequencies
ems = pd.read_csv(EMS_TABLE, parse_dates=["time"])
healthy = ems[ems["time"] < HEALTHY_END].dropna(subset=["temperature", "f1"])
healthy = healthy[healthy["temperature"].between(*TEMP_RANGE)]
per_degree = healthy.groupby(np.floor(healthy["temperature"]))["f1"].agg(["median", "size"])
per_degree = per_degree[per_degree["size"] >= 20]
coef = np.polyfit(per_degree.index + 0.5, per_degree["median"], deg=3, w=np.sqrt(per_degree["size"]))

correction = {}
for s, day in DATES.items():
    t = ems.loc[ems["time"].dt.strftime("%Y-%m-%d") == day, "temperature"].dropna()
    T = float(t.mean()) if len(t) else 15.0
    factor = float(np.polyval(coef, 15.0) / np.polyval(coef, T)) if TEMP_CORRECTION else 1.0
    correction[s] = {"night_temperature": round(T, 2), "factor": factor}
with open(os.path.join(FOLDER, "temperature_correction.json"), "w") as fh:
    json.dump(correction, fh, indent=1)

factor = feat["scenario"].map({s: c["factor"] for s, c in correction.items()})
for mode in ("f1", "f2", "f3"):
    feat[mode] = feat[mode] * factor
header = (f"Temperature correction: {TEMP_CORRECTION} (frequencies converted to 15 degC). Night temperatures: "
          + ", ".join(f"{s}: {c['night_temperature']:.1f}" for s, c in correction.items()))
print(header)

# ---------------------------------------------------------------- run every configuration
ID_COLS = ["scenario", "setup", "block", "half", "settlement_mm", "damaged"]
compare_rows = []
for feature_set, model in CONFIGS:
    tag = f"{feature_set}_{model}"
    cols = FEATURE_SETS[feature_set]
    print(f"\n=== {tag}: {len(cols)} features")

    parts = []
    for s in sorted(feat["scenario"].unique()):
        train = feat["scenario"] != s
        test = feat["scenario"] == s
        if model == "linear":
            clf = make_pipeline(StandardScaler(), LogisticRegression(C=0.1, class_weight="balanced", max_iter=5000))
            reg = make_pipeline(StandardScaler(), Ridge(alpha=1.0))
        elif model == "hgb":
            clf = HistGradientBoostingClassifier(max_iter=300, learning_rate=0.05, class_weight="balanced", random_state=0)
            reg = HistGradientBoostingRegressor(max_iter=300, learning_rate=0.05, random_state=0)
        else:
            clf = RandomForestClassifier(n_estimators=300, min_samples_leaf=5, class_weight="balanced",
                                         n_jobs=-1, random_state=0)
            reg = RandomForestRegressor(n_estimators=300, min_samples_leaf=5, n_jobs=-1, random_state=0)
        clf.fit(feat.loc[train, cols], feat.loc[train, "damaged"])
        reg.fit(feat.loc[train, cols], feat.loc[train, "settlement_mm"])

        out = feat.loc[test, ID_COLS].copy()
        out["p_damaged"] = clf.predict_proba(feat.loc[test, cols])[:, 1]
        out["severity_hat_mm"] = np.clip(reg.predict(feat.loc[test, cols]), 0, MAX_MM)
        parts.append(out)

    seg = pd.concat(parts)
    seg["severity_hat"] = seg["severity_hat_mm"] / MAX_MM
    seg.to_csv(os.path.join(FOLDER, f"pred_segments_{tag}.csv"), index=False)

    rec = seg.groupby(["scenario", "setup"]).agg(
        settlement_mm=("settlement_mm", "first"), damaged=("damaged", "first"),
        n_segments=("p_damaged", "size"), p_damaged=("p_damaged", "mean"),
        severity_hat_mm=("severity_hat_mm", "mean")).reset_index()
    rec["severity_hat"] = rec["severity_hat_mm"] / MAX_MM
    rec.to_csv(os.path.join(FOLDER, f"pred_recordings_{tag}.csv"), index=False)

    # ---- segment and recording levels
    lines = [f"FVT only - features: {feature_set} ({len(cols)}) - model: {model}", header]
    level_scores = {}
    for level, df in (("SEGMENT (one 41 s segment)", seg), ("RECORDING (one setup = mean of its segments)", rec)):
        pred_d = df["p_damaged"] >= 0.5
        correct = pred_d == (df["damaged"] == 1)
        conf = np.maximum(df["p_damaged"], 1 - df["p_damaged"])
        tpr = pred_d[df["damaged"] == 1].mean()
        tnr = 1 - pred_d[df["damaged"] == 0].mean()
        dmg = df["damaged"] == 1
        mae = (df.loc[dmg, "severity_hat_mm"] - df.loc[dmg, "settlement_mm"]).abs().mean()
        level_scores[level.split()[0]] = ((tpr + tnr) / 2, mae)
        per_sc = df.assign(called_damaged=pred_d).groupby("scenario").agg(
            true_mm=("settlement_mm", "first"), n=("p_damaged", "size"), mean_p_damaged=("p_damaged", "mean"),
            called_damaged=("called_damaged", "mean"), mean_severity_hat_mm=("severity_hat_mm", "mean"))
        lines += ["", f"=== {level}", per_sc.round(3).to_string(), "",
                  f"Balanced accuracy : {(tpr + tnr) / 2:.3f}   (damage detected {tpr:.3f}, reference recognised {tnr:.3f})",
                  f"Accuracy          : {correct.mean():.3f}   (majority class: {max(dmg.mean(), 1 - dmg.mean()):.3f})",
                  f"Severity MAE      : {mae:.1f} mm",
                  f"Confidence        : {conf[correct].mean():.3f} when correct, "  # noqa: ISC004
                  f"{conf[~correct].mean() if (~correct).any() else float('nan'):.3f} when wrong"]

    # ---- combining k setups of the same scenario
    k_rows = []
    for k in range(1, int(rec.groupby("scenario").size().min()) + 1):
        called, truth = [], []
        for s, g in rec.groupby("scenario"): # type: ignore
            for _ in range(N_DRAWS):
                pick = g.sample(k, random_state=int(rng.integers(1_000_000_000)))
                called.append(pick["p_damaged"].mean() >= 0.5)
                truth.append(g["damaged"].iloc[0] == 1)
        called, truth = np.array(called), np.array(truth)
        tpr, fpr = called[truth].mean(), called[~truth].mean()
        k_rows.append({"k_setups": k, "balanced_acc": (tpr + 1 - fpr) / 2, "damage_detected": tpr, "false_alarm": fpr})
    lines += ["", f"=== COMBINING k SETUPS of the same scenario ({N_DRAWS} random draws per scenario)",
              pd.DataFrame(k_rows).round(3).to_string(index=False)]

    summary = "\n".join(lines)
    print(summary)
    with open(os.path.join(FOLDER, f"summary_{tag}.txt"), "w") as fh:
        fh.write(summary + "\n")

    compare_rows.append({"features": feature_set, "model": model, "n_features": len(cols),
                         "balanced_acc_segment": level_scores["SEGMENT"][0],
                         "balanced_acc_recording": level_scores["RECORDING"][0],
                         "balanced_acc_9_setups": k_rows[-1]["balanced_acc"],
                         "severity_mae_mm_recording": level_scores["RECORDING"][1]})

if len(CONFIGS) > 1:
    cmp_table = pd.DataFrame(compare_rows)
    cmp_table.to_csv(os.path.join(FOLDER, "compare_table.csv"), index=False)
    print("\n=== COMPARISON\n" + cmp_table.round(3).to_string(index=False))


# ========== OUTPUT ==========
# Temperature correction: True (frequencies converted to 15 degC). Night temperatures: 1: 17.8, 2: 25.8, 3: 27.3, 4: 29.1, 5: 26.1, 6: 25.1, 8: 23.4

# === f1_linear: 1 features
# FVT only - features: f1 (1) - model: linear
# Temperature correction: True (frequencies converted to 15 degC). Night temperatures: 1: 17.8, 2: 25.8, 3: 27.3, 4: 29.1, 5: 26.1, 6: 25.1, 8: 23.4

# === SEGMENT (one 41 s segment)
#           true_mm    n  mean_p_damaged  called_damaged  mean_severity_hat_mm
# scenario                                                                    
# 1               0  144           0.281           0.000                 8.781
# 2               0  144           0.372           0.139                18.374
# 3              20  144           0.286           0.007                13.309
# 4              40  144           0.291           0.000                 9.168
# 5              80  144           0.798           1.000                58.593
# 6              95  144           0.973           1.000                94.993
# 8               0  144           0.475           0.424                25.599

# Balanced accuracy : 0.657   (damage detected 0.502, reference recognised 0.812)
# Accuracy          : 0.635   (majority class: 0.571)
# Severity MAE      : 14.9 mm
# Confidence        : 0.767 when correct, 0.682 when wrong

# === RECORDING (one setup = mean of its segments)
#           true_mm  n  mean_p_damaged  called_damaged  mean_severity_hat_mm
# scenario                                                                  
# 1               0  9           0.281           0.000                 8.781
# 2               0  9           0.372           0.000                18.374
# 3              20  9           0.286           0.000                13.309
# 4              40  9           0.291           0.000                 9.168
# 5              80  9           0.798           1.000                58.593
# 6              95  9           0.973           1.000                94.993
# 8               0  9           0.475           0.222                25.599

# Balanced accuracy : 0.713   (damage detected 0.500, reference recognised 0.926)
# Accuracy          : 0.683   (majority class: 0.571)
# Severity MAE      : 14.7 mm
# Confidence        : 0.742 when correct, 0.695 when wrong

# === COMBINING k SETUPS of the same scenario (200 random draws per scenario)
#  k_setups  balanced_acc  damage_detected  false_alarm
#         1         0.717              0.5        0.067
#         2         0.720              0.5        0.060
#         3         0.730              0.5        0.040
#         4         0.730              0.5        0.040
#         5         0.750              0.5        0.000
#         6         0.750              0.5        0.000
#         7         0.750              0.5        0.000
#         8         0.750              0.5        0.000
#         9         0.750              0.5        0.000