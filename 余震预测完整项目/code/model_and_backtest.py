"""Small-sample baseline and leave-one-mainshock-out backtest.

Primary target is explicitly the largest observed Mw-family event, not a
cross-scale maximum. Uses numpy/pandas/matplotlib only.
"""
from pathlib import Path
import csv
import math
import json
import json
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parent.parent
PROC = ROOT / "data" / "processed"
RESULTS = ROOT / "results"
FIG = ROOT / "figures"
RESULTS.mkdir(exist_ok=True)
FIG.mkdir(exist_ok=True)

data = pd.read_csv(PROC / "window_targets.csv", encoding="utf-8-sig", dtype={"sequence_id": str})
main = pd.read_csv(PROC / "mainshock_summary.csv", encoding="utf-8-sig", dtype={"sequence_id": str})
df = data.merge(main[["sequence_id", "mainshock_depth_km", "mainshock_mag_catalog"]], on="sequence_id", how="left")
df["y_mag"] = pd.to_numeric(df["largest_mw_family_mag"], errors="coerce")
df["y_time"] = pd.to_numeric(df["largest_mw_family_hours"], errors="coerce")
df["main_mag"] = pd.to_numeric(df["mainshock_mag_catalog"], errors="coerce")
df["depth"] = pd.to_numeric(df["mainshock_depth_km"], errors="coerce")
df["early_n"] = 0.0
df["early_max_mw"] = 0.0

# Derive only information available at each forecast deadline.
from datetime import datetime
catalog_path = ROOT / "data" / "raw" / "test_eq_catalog.csv"
cat = pd.read_csv(catalog_path)
cat["sequence_id"] = cat.apply(lambda r: f"{int(r.Year):04d}{int(r.Month):02d}{int(r.Day):02d}{int(r.Hour):02d}{int(r.Minute):02d}{int(r.Second):02d}", axis=1)
cat_idx = cat.set_index("sequence_id")
windows = {"T1": (0, 0), "T2": (24, 24), "T3": (72, 72)}
mw_types = {"mw", "mwc", "mwb", "mwr", "mww"}
for i, r in df.iterrows():
    cutoff = windows[r.window][1]
    if cutoff <= 0:
        continue
    p = ROOT / "data" / "raw" / "test_eq_data" / f"{r.sequence_id}_eq.csv"
    ev = pd.read_csv(p)
    ev["dt"] = pd.to_datetime(ev["Date"].astype(str) + " " + ev["Time"].astype(str), errors="coerce")
    origin = pd.to_datetime("%s-%s-%s %s:%s:%s" % tuple(int(cat_idx.loc[r.sequence_id][k]) for k in ["Year","Month","Day","Hour","Minute","Second"]))
    ev["hours"] = (ev.dt - origin).dt.total_seconds() / 3600
    early = ev[(ev.hours > 0) & (ev.hours <= cutoff)]
    df.loc[i, "early_n"] = len(early)
    early_mw = early[early.MagType.astype(str).str.lower().isin(mw_types)]
    if not early_mw.empty:
        df.loc[i, "early_max_mw"] = pd.to_numeric(early_mw.Mag, errors="coerce").max()

features = ["main_mag", "depth", "early_n", "early_max_mw"]
pred_rows = []
for window in ["T1", "T2", "T3"]:
    part = df[(df.window == window) & df.y_mag.notna() & df.y_time.notna()].copy().reset_index(drop=True)
    if len(part) < 3:
        continue
    X = part[features].to_numpy(float)
    ym = part.y_mag.to_numpy(float)
    yt = np.log(part.y_time.to_numpy(float).clip(1e-3))
    for hold in range(len(part)):
        train = np.arange(len(part)) != hold
        med_mag = float(np.median(ym[train]))
        med_time = float(np.exp(np.median(yt[train])))
        mu = np.nanmean(X[train], axis=0)
        mu = np.where(np.isfinite(mu), mu, 0)
        Xtr = np.where(np.isfinite(X[train]), X[train], mu)
        xh = np.where(np.isfinite(X[hold]), X[hold], mu)
        sd = Xtr.std(axis=0)
        sd[sd == 0] = 1
        Z = (Xtr - mu) / sd
        zh = (xh - mu) / sd
        # Ridge with an unpenalized intercept and fixed regularization.
        A = np.column_stack([np.ones(len(Z)), Z])
        Ah = np.r_[1.0, zh]
        penalty = np.diag([0.0] + [10.0] * len(features))
        bm = np.linalg.solve(A.T @ A + penalty, A.T @ ym[train])
        bt = np.linalg.solve(A.T @ A + penalty, A.T @ yt[train])
        pred_rows.append({
            "sequence_id": part.loc[hold, "sequence_id"], "window": window,
            "target_mag_mw_family": ym[hold], "pred_mag_median": med_mag,
            "pred_mag_ridge": float(Ah @ bm), "target_hours": float(np.exp(yt[hold])),
            "pred_hours_median": med_time, "pred_hours_ridge": float(np.exp(Ah @ bt)),
            "n_train": int(train.sum()),
        })

pred = pd.DataFrame(pred_rows)
pred.to_csv(RESULTS / "leave_one_sequence_predictions.csv", index=False, encoding="utf-8-sig")
summary = []
for w, p in pred.groupby("window"):
    for model in ["median", "ridge"]:
        mag_err = np.abs(p[f"pred_mag_{model}"] - p.target_mag_mw_family)
        time_err = np.abs(p[f"pred_hours_{model}"] - p.target_hours)
        summary.append({"window": w, "model": model, "n": len(p), "mag_MAE": mag_err.mean(), "time_MAE_hours": time_err.mean()})
summary = pd.DataFrame(summary)
summary.to_csv(RESULTS / "backtest_metrics.csv", index=False, encoding="utf-8-sig")
valid_training = df[df.y_mag.notna() & df.y_time.notna()].copy()
valid_training[["sequence_id", "window", *features, "y_mag", "y_time"]].to_csv(
    RESULTS / "training_features.csv", index=False, encoding="utf-8-sig")
selected = {}
for window in ["T1", "T2", "T3"]:
    s = summary[summary.window == window]
    selected[window] = {
        "magnitude": str(s.loc[s.mag_MAE.idxmin(), "model"]),
        "time": str(s.loc[s.time_MAE_hours.idxmin(), "model"]),
    }
(RESULTS / "selected_models.json").write_text(json.dumps(selected, indent=2), encoding="utf-8")
valid_training = df[df.y_mag.notna() & df.y_time.notna()].copy()
valid_training[["sequence_id", "window", *features, "y_mag", "y_time"]].to_csv(
    RESULTS / "training_features.csv", index=False, encoding="utf-8-sig")
selected = {}
for window in ["T1", "T2", "T3"]:
    s = summary[summary.window == window]
    selected[window] = {
        "magnitude": str(s.loc[s.mag_MAE.idxmin(), "model"]),
        "time": str(s.loc[s.time_MAE_hours.idxmin(), "model"]),
    }
(RESULTS / "selected_models.json").write_text(json.dumps(selected, indent=2), encoding="utf-8")

fig, axes = plt.subplots(1, 2, figsize=(10, 4))
for model, label in [("median", "Median baseline"), ("ridge", "Ridge")]:
    axes[0].plot(summary[summary.model == model].window, summary[summary.model == model].mag_MAE, marker="o", label=label)
    axes[1].plot(summary[summary.model == model].window, summary[summary.model == model].time_MAE_hours, marker="o", label=label)
axes[0].set_ylabel("Magnitude MAE (Mw family)")
axes[1].set_ylabel("Time MAE (hours)")
for ax in axes:
    ax.set_xlabel("Forecast window")
    ax.grid(alpha=.25)
    ax.legend()
fig.tight_layout()
fig.savefig(FIG / "backtest_metrics.pdf")
fig.savefig(FIG / "backtest_metrics.png", dpi=180)
plt.close(fig)

fig, axes = plt.subplots(2, 3, figsize=(12, 7))
for j, window in enumerate(["T1", "T2", "T3"]):
    p = pred[pred.window == window]
    for row, target, m1, m2, xlabel in [
        (0, "target_mag_mw_family", "pred_mag_median", "pred_mag_ridge", "Observed Mw-family magnitude"),
        (1, "target_hours", "pred_hours_median", "pred_hours_ridge", "Observed hours after mainshock"),
    ]:
        ax = axes[row, j]
        ax.scatter(p[target], p[m1], label="Median", alpha=.8)
        ax.scatter(p[target], p[m2], label="Ridge", marker="x", alpha=.8)
        lo = min(p[target].min(), p[m1].min(), p[m2].min())
        hi = max(p[target].max(), p[m1].max(), p[m2].max())
        ax.plot([lo, hi], [lo, hi], "k--", lw=1)
        ax.set_title(f"{window} | {'Magnitude' if row == 0 else 'Time'}")
        ax.set_xlabel(xlabel)
        ax.set_ylabel("Predicted")
        ax.grid(alpha=.2)
axes[0, 0].legend()
fig.tight_layout()
fig.savefig(FIG / "observed_vs_predicted.pdf")
fig.savefig(FIG / "observed_vs_predicted.png", dpi=180)
plt.close(fig)

print(summary.to_string(index=False))
print(f"Rows evaluated: {len(pred)}; outputs in {RESULTS}")
