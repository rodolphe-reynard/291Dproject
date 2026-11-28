# Leave-one-scenario-out (LOSO) prediction on SIMULATED AVT data
#
# The data comes from get_environment(): each scenario signature + the effect of a random hour of weather
# + sensor noise. For each held-out scenario s, the models are trained on the other scenarios only:
#   p_damaged    : classifier, reference (1, 2, 8) vs pier settlement (3-6)
#   severity_hat : regressor of the settlement in mm (0 for the references)
#
# Evaluation levels: segment / recording (one setup = mean of its segments) / k setups of the same scenario
#
# Outputs: pred_recordings_<tag>.csv   one row per (scenario, setup)
#          pred_segments_<tag>.csv     one row per segment
#          summary_<tag>.txt           results
#          compare_table.csv           one row per configuration (only when several are run)
# Run from the project folder:  python src/project291d/ml/train_avt.py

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

from project291d.data.environment import get_environment

FOLDER = "outputs/avt"
CONFIGS = [("f1", "linear"), ("f1_f2", "linear"), ("f1_f2_weather", "hgb")]

N_SETUPS = 9  # simulated setups per scenario
N_SEGMENTS = 20  # simulated segments per setup
N_DRAWS = 200  # random draws per scenario for the k-setup evaluation
MAX_MM = 95.0
SETTLEMENT_MM = {1: 0, 2: 0, 8: 0, 3: 20, 4: 40, 5: 80, 6: 95}  # references + pier settlement
rng = np.random.default_rng(0)

os.makedirs(FOLDER, exist_ok=True)
environment = get_environment()


def simulate_feat(environment, rng):
    """One row per simulated segment: frequencies + weather of the setup"""
    rows = []
    for scenario, mm in SETTLEMENT_MM.items():
        for setup in range(1, N_SETUPS + 1):
            hour = rng.integers(len(environment.env_values))  # weather of this setup
            for segment in range(N_SEGMENTS):
                # signature + weather effect + random sensor noise
                f = environment.clean[scenario] + environment.env_effect[hour] + rng.normal(0, environment.noise_std)
                row = {
                    "scenario": scenario, "setup": setup, "segment": segment,
                    "settlement_mm": mm, "damaged": int(mm > 0), "f1": f[0], "f2": f[1]
                }
                # weather as features, to separate cold from damage
                row.update({f"w{j}": v for j, v in enumerate(environment.env_values[hour])})
                rows.append(row)
    return pd.DataFrame(rows)


feat = simulate_feat(environment, rng)
weather_cols = [c for c in feat.columns if c.startswith("w")]
FEATURE_SETS = {"f1": ["f1"], "f1_f2": ["f1", "f2"], "f1_f2_weather": ["f1", "f2"] + weather_cols}
header = f"Simulated data: {N_SETUPS} setups x {N_SEGMENTS} segments per scenario, random weather per setup"

# ---------------------------------------------------------------- run every configuration
ID_COLS = ["scenario", "setup", "segment", "settlement_mm", "damaged"]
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
    lines = [f"Simulated AVT - features: {feature_set} ({len(cols)}) - model: {model}", header]
    level_scores = {}
    for level, df in (("SEGMENT (one simulated segment)", seg), ("RECORDING (one setup = mean of its segments)", rec)):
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
        lines += [
            "", f"=== {level}", per_sc.round(3).to_string(), "",
            f"Balanced accuracy : {(tpr + tnr) / 2:.3f}   (damage detected {tpr:.3f}, reference recognised {tnr:.3f})",
            f"Accuracy          : {correct.mean():.3f}   (majority class: {max(dmg.mean(), 1 - dmg.mean()):.3f})",
            f"Severity MAE      : {mae:.1f} mm",
            f"Confidence        : {conf[correct].mean():.3f} when correct, "  # noqa: ISC004
            f"{conf[~correct].mean() if (~correct).any() else float('nan'):.3f} when wrong"
        ]

    # ---- combining k setups of the same scenario
    k_rows = []
    for k in range(1, int(rec.groupby("scenario").size().min()) + 1):
        called, truth = [], []
        for s, g in rec.groupby("scenario"):  # type: ignore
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
# === f1_linear: 1 features
# Simulated AVT - features: f1 (1) - model: linear
# Simulated data: 9 setups x 20 segments per scenario, random weather per setup

# === SEGMENT (one simulated segment)
#           true_mm    n  mean_p_damaged  called_damaged  mean_severity_hat_mm
# scenario                                                                    
# 1               0  180           0.452           0.383                31.486
# 2               0  180           0.327           0.072                16.616
# 3              20  180           0.506           0.567                36.970
# 4              40  180           0.316           0.183                19.941
# 5              80  180           0.668           1.000                42.924
# 6              95  180           0.716           0.889                42.080
# 8               0  180           0.508           0.644                35.940

# Balanced accuracy : 0.647   (damage detected 0.660, reference recognised 0.633)
# Accuracy          : 0.648   (majority class: 0.571)
# Severity MAE      : 32.1 mm
# Confidence        : 0.681 when correct, 0.665 when wrong

# === RECORDING (one setup = mean of its segments)
#           true_mm  n  mean_p_damaged  called_damaged  mean_severity_hat_mm
# scenario                                                                  
# 1               0  9           0.452           0.333                31.486
# 2               0  9           0.327           0.000                16.616
# 3              20  9           0.506           0.444                36.970
# 4              40  9           0.316           0.111                19.941
# 5              80  9           0.668           1.000                42.924
# 6              95  9           0.716           0.889                42.080
# 8               0  9           0.508           0.667                35.940

# Balanced accuracy : 0.639   (damage detected 0.611, reference recognised 0.667)
# Accuracy          : 0.635   (majority class: 0.571)
# Severity MAE      : 32.0 mm
# Confidence        : 0.683 when correct, 0.654 when wrong

# === COMBINING k SETUPS of the same scenario (200 random draws per scenario)
#  k_setups  balanced_acc  damage_detected  false_alarm
#         1         0.642            0.620        0.337
#         2         0.672            0.669        0.325
#         3         0.675            0.670        0.320
#         4         0.692            0.625        0.242
#         5         0.701            0.636        0.235
#         6         0.704            0.642        0.235
#         7         0.712            0.642        0.218
#         8         0.754            0.638        0.130
#         9         0.708            0.750        0.333

# === f1_f2_linear: 2 features
# Simulated AVT - features: f1_f2 (2) - model: linear
# Simulated data: 9 setups x 20 segments per scenario, random weather per setup

# === SEGMENT (one simulated segment)
#           true_mm    n  mean_p_damaged  called_damaged  mean_severity_hat_mm
# scenario                                                                    
# 1               0  180           0.556           0.678                40.794
# 2               0  180           0.367           0.328                17.579
# 3              20  180           0.504           0.500                37.037
# 4              40  180           0.356           0.289                20.656
# 5              80  180           0.668           0.994                42.883
# 6              95  180           0.700           0.889                41.118
# 8               0  180           0.595           0.661                38.791

# Balanced accuracy : 0.556   (damage detected 0.668, reference recognised 0.444)
# Accuracy          : 0.572   (majority class: 0.571)
# Severity MAE      : 32.2 mm
# Confidence        : 0.696 when correct, 0.692 when wrong

# === RECORDING (one setup = mean of its segments)
#           true_mm  n  mean_p_damaged  called_damaged  mean_severity_hat_mm
# scenario                                                                  
# 1               0  9           0.556           0.778                40.794
# 2               0  9           0.367           0.444                17.579
# 3              20  9           0.504           0.556                37.037
# 4              40  9           0.356           0.222                20.656
# 5              80  9           0.668           1.000                42.883
# 6              95  9           0.700           0.889                41.118
# 8               0  9           0.595           0.667                38.791

# Balanced accuracy : 0.519   (damage detected 0.667, reference recognised 0.370)
# Accuracy          : 0.540   (majority class: 0.571)
# Severity MAE      : 32.1 mm
# Confidence        : 0.701 when correct, 0.670 when wrong

# === COMBINING k SETUPS of the same scenario (200 random draws per scenario)
#  k_setups  balanced_acc  damage_detected  false_alarm
#         1         0.512            0.671        0.647
#         2         0.589            0.666        0.488
#         3         0.570            0.675        0.535
#         4         0.568            0.658        0.522
#         5         0.541            0.646        0.565
#         6         0.537            0.632        0.558
#         7         0.498            0.658        0.662
#         8         0.506            0.679        0.667
#         9         0.542            0.750        0.667

# === f1_f2_weather_hgb: 35 features
# Simulated AVT - features: f1_f2_weather (35) - model: hgb
# Simulated data: 9 setups x 20 segments per scenario, random weather per setup

# === SEGMENT (one simulated segment)
#           true_mm    n  mean_p_damaged  called_damaged  mean_severity_hat_mm
# scenario                                                                    
# 1               0  180           0.778           0.778                30.061
# 2               0  180           0.446           0.444                22.968
# 3              20  180           0.245           0.244                17.200
# 4              40  180           0.414           0.444                 7.552
# 5              80  180           0.817           0.817                50.035
# 6              95  180           0.444           0.444                39.247
# 8               0  180           0.850           0.878                32.028

# Balanced accuracy : 0.394   (damage detected 0.487, reference recognised 0.300)
# Accuracy          : 0.407   (majority class: 0.571)
# Severity MAE      : 32.6 mm
# Confidence        : 0.960 when correct, 0.973 when wrong

# === RECORDING (one setup = mean of its segments)
#           true_mm  n  mean_p_damaged  called_damaged  mean_severity_hat_mm
# scenario                                                                  
# 1               0  9           0.778           0.778                30.061
# 2               0  9           0.446           0.444                22.968
# 3              20  9           0.245           0.222                17.200
# 4              40  9           0.414           0.444                 7.552
# 5              80  9           0.817           0.778                50.035
# 6              95  9           0.444           0.444                39.247
# 8               0  9           0.850           0.889                32.028

# Balanced accuracy : 0.384   (damage detected 0.472, reference recognised 0.296)
# Accuracy          : 0.397   (majority class: 0.571)
# Severity MAE      : 31.7 mm
# Confidence        : 0.949 when correct, 0.950 when wrong

# === COMBINING k SETUPS of the same scenario (200 random draws per scenario)
#  k_setups  balanced_acc  damage_detected  false_alarm
#         1         0.391            0.491        0.710
#         2         0.370            0.429        0.688
#         3         0.319            0.439        0.800
#         4         0.341            0.426        0.743
#         5         0.324            0.434        0.787
#         6         0.293            0.384        0.798
#         7         0.322            0.389        0.745
#         8         0.275            0.365        0.815
#         9         0.292            0.250        0.667

# === COMPARISON
#      features  model  n_features  balanced_acc_segment  balanced_acc_recording  balanced_acc_9_setups  severity_mae_mm_recording
#            f1 linear           1                 0.647                   0.639                  0.708                     31.976
#         f1_f2 linear           2                 0.556                   0.519                  0.542                     32.108
# f1_f2_weather    hgb          35                 0.394                   0.384                  0.292                     31.691
