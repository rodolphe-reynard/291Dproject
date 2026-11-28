# Step 3: figures of the LOSO results
#
# Reads the outputs of step 2 for one setting (TAG) and saves PNG figures in figures_<TAG>/:
#   1_p_damaged.png      probability of damage on each held-out night (segments and setup recordings)
#   2_severity.png       predicted settlement vs true settlement
#   3_k_setups.png       how detection and false alarms change when k setups are combined
#   4_frequencies.png    first natural frequency of each scenario, before and after the temperature correction
#   5_calibration.png    is the predicted probability trustworthy? (reliability diagram)
#   overview.png         figures 1-4 on one page
#
#   6_compare.png        all configurations side by side (only if step 2 ran with COMPARE_ALL = True)
#
# Run from the project folder:  python src/project291d/ml/plots.py

import json
import os

import matplotlib
import numpy as np
import pandas as pd

matplotlib.use("Agg")
import matplotlib.pyplot as plt

DATA = "fvt"  # you can switch to avt but it's not fully done yet
FOLDER = "outputs"
TAG = "f1_linear"  # must match a run of step 2: "<features>_<model>", e.g. "f1_linear", "all_hgb"
N_DRAWS = 200

OUT = os.path.join(FOLDER, f"{DATA}_{TAG}")
seg = pd.read_csv(os.path.join(FOLDER, DATA, f"pred_segments_{TAG}.csv"))
rec = pd.read_csv(os.path.join(FOLDER, DATA, f"pred_recordings_{TAG}.csv"))
os.makedirs(OUT, exist_ok=True)

feat = pd.read_csv(os.path.join(FOLDER, "features.csv"))

# scenarios in a readable order: references first, then increasing settlement
ORDER = [s for s in [1, 2, 8, 3, 4, 5, 6] if s in set(rec["scenario"])]
NAMES = {1: "Ref 1", 2: "Ref 2", 8: "Ref 8", 3: "20 mm", 4: "40 mm", 5: "80 mm", 6: "95 mm"}
TRUE_MM = {1: 0, 2: 0, 8: 0, 3: 20, 4: 40, 5: 80, 6: 95}
labels = [NAMES[s] for s in ORDER]
x = np.arange(len(ORDER))

# colours (validated reference palette): reference = blue, damaged = orange; text and grid stay neutral
C_REF, C_DMG, C_3 = "#2a78d6", "#eb6834", "#1baf7a"
INK, MUTED, GRID = "#0b0b0b", "#52514e", "#e4e3df"
COLOR = {s: (C_REF if TRUE_MM[s] == 0 else C_DMG) for s in ORDER}

plt.rcParams.update({
    "font.size": 10, "axes.edgecolor": MUTED, "axes.labelcolor": INK, "text.color": INK,
    "xtick.color": MUTED, "ytick.color": MUTED, "axes.spines.top": False, "axes.spines.right": False,
    "axes.grid": True, "grid.color": GRID, "grid.linewidth": 0.8, "axes.axisbelow": True,
    "figure.facecolor": "white", "axes.facecolor": "white", "savefig.dpi": 160, "savefig.bbox": "tight",
})
rng = np.random.default_rng(0)

# ---------------------------------------------------------------- data for figure 3 (combining k setups)
k_rows = []
for k in range(1, int(rec.groupby("scenario").size().min()) + 1):
    called, truth = [], []
    for s, g in rec.groupby("scenario"):
        for _ in range(N_DRAWS):
            pick = g.sample(k, random_state=int(rng.integers(1_000_000_000)))
            called.append(pick["p_damaged"].mean() >= 0.5)
            truth.append(g["damaged"].iloc[0] == 1)
    called, truth = np.array(called), np.array(truth)
    tpr, fpr = called[truth].mean(), called[~truth].mean()
    k_rows.append({"k": k, "balanced": (tpr + 1 - fpr) / 2, "detected": tpr, "false_alarm": fpr})
kt = pd.DataFrame(k_rows)

# ---------------------------------------------------------------- the four panels (drawn twice: alone and on the overview)
for target in ("single", "overview"):
    if target == "overview":
        fig, axes = plt.subplots(2, 2, figsize=(13, 9))
        axes = axes.ravel()
    else:
        axes = [None] * 4

    # ---- 1. probability of damage per held-out scenario
    ax = axes[0] if target == "overview" else plt.subplots(figsize=(8, 4.5))[1]
    data = [seg.loc[seg["scenario"] == s, "p_damaged"] for s in ORDER]
    assert ax is not None
    bp = ax.boxplot(data, positions=x, widths=0.5, patch_artist=True, showfliers=False,
                    medianprops={"color": INK, "linewidth": 1.5}, whiskerprops={"color": MUTED},
                    capprops={"color": MUTED})
    for patch, s in zip(bp["boxes"], ORDER):
        patch.set_facecolor(COLOR[s]); patch.set_alpha(0.25); patch.set_edgecolor(COLOR[s])
    for i, s in enumerate(ORDER):
        r = rec[rec["scenario"] == s]
        ax.scatter(i + rng.uniform(-0.12, 0.12, len(r)), r["p_damaged"], s=36, color=COLOR[s],
                   edgecolor="white", linewidth=1, zorder=3)
    ax.axhline(0.5, color=MUTED, linestyle="--", linewidth=1)
    ax.text(len(ORDER) - 0.5, 0.52, "decision threshold", color=MUTED, ha="right", va="bottom", fontsize=9)
    ax.set_xticks(x, labels); ax.set_ylim(-0.03, 1.03); ax.set_ylabel("p(damaged)")
    ax.set_title("Probability of damage on held-out nights\nboxes = 41 s segments, dots = one setup recording each",
                 loc="left", fontsize=11)
    ax.scatter([], [], color=C_REF, label="reference (truth)"); ax.scatter([], [], color=C_DMG, label="settlement (truth)")
    ax.legend(loc="center left", frameon=False, fontsize=9)
    if target == "single":
        plt.savefig(os.path.join(OUT, "1_p_damaged.png")); plt.close()

    # ---- 2. predicted vs true settlement
    ax = axes[1] if target == "overview" else plt.subplots(figsize=(8, 4.5))[1]
    data = [rec.loc[rec["scenario"] == s, "severity_hat_mm"] for s in ORDER]
    assert ax is not None
    bp = ax.boxplot(data, positions=x, widths=0.5, patch_artist=True, showfliers=False,
                    medianprops={"color": INK, "linewidth": 1.5}, whiskerprops={"color": MUTED},
                    capprops={"color": MUTED})
    for patch, s in zip(bp["boxes"], ORDER):
        patch.set_facecolor(COLOR[s]); patch.set_alpha(0.25); patch.set_edgecolor(COLOR[s])
    ax.scatter(x, [TRUE_MM[s] for s in ORDER], marker="D", s=45, color=INK, zorder=3, label="true settlement")
    ax.set_xticks(x, labels); ax.set_ylim(-5, 105); ax.set_ylabel("settlement (mm)")
    ax.set_title("Predicted settlement per setup recording vs truth", loc="left", fontsize=11)
    ax.legend(loc="upper left", frameon=False, fontsize=9)
    if target == "single":
        plt.savefig(os.path.join(OUT, "2_severity.png")); plt.close()

    # ---- 3. combining k setups
    ax = axes[2] if target == "overview" else plt.subplots(figsize=(8, 4.5))[1]
    for col, name, c in (("balanced", "balanced accuracy", C_REF), ("detected", "damage detected", C_DMG),
                         ("false_alarm", "false alarm", C_3)):
        assert ax is not None
        ax.plot(kt["k"], kt[col], color=c, linewidth=2, marker="o", markersize=6, label=name)
        ax.text(kt["k"].iloc[-1] + 0.15, kt[col].iloc[-1], name, color=INK, va="center", fontsize=9)
    ax.set_xlim(0.7, kt["k"].max() + 2.2); ax.set_ylim(-0.03, 1.03)
    ax.set_xticks(kt["k"]); ax.set_xlabel("number of setups combined (k)"); ax.set_ylabel("rate")
    ax.set_title("Does measuring more setups help?\n(mean p(damaged) over k random setups of the same night)",
                 loc="left", fontsize=11)
    ax.legend(loc="center left", frameon=False, fontsize=9)
    if target == "single":
        plt.savefig(os.path.join(OUT, "3_k_setups.png")); plt.close()

    # ---- 4. first natural frequency, before and after the temperature correction
    ax = axes[3] if target == "overview" else plt.subplots(figsize=(8, 4.5))[1]
    corr = json.load(open(os.path.join(FOLDER, DATA, "temperature_correction.json")))  # noqa: SIM115
    fac = feat["scenario"].map({int(s): c["factor"] for s, c in corr.items()})
    for col, values, c, dx in (("measured", feat["f1"], C_REF, -0.12),
                               ("corrected to 15 degC", feat["f1"] * fac, C_DMG, 0.12)):
        v = pd.DataFrame({"scenario": feat["scenario"], "f": values})
        ref_mean = v.loc[v["scenario"].isin([1, 2, 8]), "f"].mean()
        g = v.groupby("scenario")["f"].agg(["mean", "std"])
        assert ax is not None
        ax.errorbar(x + dx, [(g.loc[s, "mean"] / ref_mean - 1) * 100 for s in ORDER], # type: ignore
                    yerr=[g.loc[s, "std"] / ref_mean * 100 for s in ORDER], fmt="o", color=c, markersize=7, # type: ignore
                    capsize=3, linewidth=1.5, label=f"f1 {col}")
    ax.axhline(0, color=MUTED, linewidth=1)
    ax.set_xticks(x, labels); ax.set_ylabel("change vs mean of the references (%)")
    ax.set_title("First natural frequency f1 (real FVT segments, mean ± std)", loc="left", fontsize=11)
    ax.legend(loc="lower left", frameon=False, fontsize=9)
    if target == "single":
        plt.savefig(os.path.join(OUT, "4_frequencies.png")); plt.close()

    if target == "overview":
        fig.suptitle(f"Pier settlement - LOSO on FVT ({TAG})", x=0.01, ha="left", fontsize=13, fontweight="bold")
        fig.tight_layout()
        plt.savefig(os.path.join(OUT, "overview.png")); plt.close()

# ---------------------------------------------------------------- 5. calibration (segments)
fig, ax = plt.subplots(figsize=(5.5, 5))
bins = np.linspace(0, 1, 11)
idx = np.clip(np.digitize(seg["p_damaged"], bins) - 1, 0, 9)
cal = seg.assign(bin=idx).groupby("bin").agg(p=("p_damaged", "mean"), obs=("damaged", "mean"), n=("damaged", "size"))
cal = cal[cal["n"] >= 10]                                   # bins with very few segments are not shown
ax.plot([0, 1], [0, 1], color=MUTED, linestyle="--", linewidth=1, label="perfect calibration")
ax.plot(cal["p"], cal["obs"], color=C_REF, linewidth=2, marker="o", markersize=7, label="model")
for _, r in cal.iterrows():
    ax.annotate(f"n={int(r['n'])}", (r["p"], r["obs"]), textcoords="offset points", xytext=(6, -10),
                fontsize=8, color=MUTED)
ax.set_xlim(-0.02, 1.02); ax.set_ylim(-0.02, 1.02)
ax.set_xlabel("predicted p(damaged)"); ax.set_ylabel("fraction actually damaged")
ax.set_title("Is the probability trustworthy?\n(41 s segments of held-out nights, bins with >= 10 segments)", loc="left", fontsize=11)
ax.legend(loc="lower right", frameon=False, fontsize=9)
plt.savefig(os.path.join(OUT, "5_calibration.png")); plt.close()

# ---------------------------------------------------------------- 6. comparison of configurations
cmp_path = os.path.join(FOLDER, DATA, "compare_table.csv")
    
if os.path.exists(cmp_path):  # only if several configs were run
    cmp_table = pd.read_csv(cmp_path)
    fsets = list(dict.fromkeys(cmp_table["features"]))
    models = list(dict.fromkeys(cmp_table["model"]))
    colors = dict(zip(models, [C_REF, C_DMG, C_3]))
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.5))
    w = 0.8 / len(models)
    for j, mdl in enumerate(models):
        sub = cmp_table[cmp_table["model"] == mdl].set_index("features").reindex(fsets)
        pos = np.arange(len(fsets)) - 0.4 + w * (j + 0.5)
        axes[0].bar(pos, sub["balanced_acc_recording"], width=w * 0.92, color=colors[mdl], label=mdl)
        axes[1].bar(pos, sub["severity_mae_mm_recording"], width=w * 0.92, color=colors[mdl], label=mdl)
    axes[0].axhline(0.5, color=MUTED, linestyle="--", linewidth=1)
    axes[0].text(len(fsets) - 0.5, 0.51, "chance", color=MUTED, ha="right", va="bottom", fontsize=9)
    axes[0].set_ylim(0, 1); axes[0].set_ylabel("balanced accuracy (one setup recording)")
    axes[0].set_title("Damage detection - higher is better", loc="left", fontsize=11)
    axes[1].set_ylabel("settlement error on damaged nights (mm)")
    axes[1].set_title("Severity error - lower is better", loc="left", fontsize=11)
    for ax in axes:
        ax.set_xticks(np.arange(len(fsets)), fsets); ax.set_xlabel("feature set")
        ax.legend(frameon=False, fontsize=9, title="model", title_fontsize=9)
    fig.tight_layout()
    plt.savefig(os.path.join(OUT, "6_compare.png")); plt.close()

print(f"Figures saved in {OUT}:")
for f in sorted(os.listdir(OUT)):
    print("  ", f)
