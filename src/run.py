"""Train and evaluate the valuation model on public data, then run the leakage demonstration.

    python3 src/run.py

Writes results/metrics.json, results/cleaning_log.json and the charts in figures/.
"""
import json

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.metrics import r2_score

import data
import features

SEED = 42
TEST_MONTHS, CALIB_MONTHS = 12, 6
COVERAGE = 0.80
RESULTS, FIGURES = data.ROOT / "results", data.ROOT / "figures"


def metrics(y_true, y_pred) -> dict:
    ape = np.abs(y_pred - y_true) / y_true
    return {"median_error_pct": round(100 * float(np.median(ape)), 1),
            "within_10pct": round(100 * float(np.mean(ape <= 0.10)), 1),
            "within_20pct": round(100 * float(np.mean(ape <= 0.20)), 1),
            "r2_log": round(float(r2_score(np.log(y_true), np.log(y_pred))), 3)}


def split(df):
    """Time split: test = last 12 months, calibration = the 6 months before, train = everything earlier."""
    end = df["date"].max()
    test_start = end - pd.DateOffset(months=TEST_MONTHS)
    calib_start = test_start - pd.DateOffset(months=CALIB_MONTHS)
    return (df["date"] < calib_start), (df["date"] >= calib_start) & (df["date"] < test_start), (df["date"] >= test_start)


def fit(X, y):
    model = HistGradientBoostingRegressor(max_iter=800, learning_rate=0.05, max_leaf_nodes=63,
                                          min_samples_leaf=50, l2_regularization=1.0,
                                          categorical_features="from_dtype", random_state=SEED)
    return model.fit(X, np.log(y))


def main():
    data.download()
    df, clean_log = data.load_sales()
    tr, ca, te = split(df)
    y = df["price_adj"].to_numpy()
    print(f"sales: {len(df):,}  train {tr.sum():,}  calibration {ca.sum():,}  test {te.sum():,}")

    out = {"data": {"sales": len(df), "train": int(tr.sum()), "calibration": int(ca.sum()), "test": int(te.sum()),
                    "test_period": f"{df.loc[te, 'date'].min():%Y-%m} to {df.loc[te, 'date'].max():%Y-%m}",
                    "prices_expressed_at": clean_log["index_reference_month"]}}

    # Baseline 1: county median of the training period
    county_med = df[tr].groupby("county")["price_adj"].median()
    out["baseline_county_median"] = metrics(y[te], df.loc[te, "county"].map(county_med).to_numpy())

    # Leak-free features
    X = features.build(df)

    # Baseline 2: most local earlier-sales median available (street -> locality -> Eircode area -> county)
    local = X["street_median"].fillna(X["locality_median"]).fillna(X["eircode_median"]).fillna(X["county_median"])
    local = np.exp(local.fillna(np.log(df["county"].map(county_med))))
    out["baseline_local_median"] = metrics(y[te], local[te].to_numpy())

    # Model
    model = fit(X[tr], y[tr])
    pred = np.exp(model.predict(X))
    out["model"] = metrics(y[te], pred[te])

    # Calibrated 80% price range (split conformal on log residuals from the calibration period)
    res = np.log(y[ca]) - np.log(pred[ca])
    lo, hi = np.quantile(res, [(1 - COVERAGE) / 2, 1 - (1 - COVERAGE) / 2])
    inside = (np.log(y[te]) >= np.log(pred[te]) + lo) & (np.log(y[te]) <= np.log(pred[te]) + hi)
    out["price_range_80pct"] = {"target_coverage": 80.0,
                                "test_coverage": round(100 * float(inside.mean()), 1),
                                "range_pct": [round(100 * (np.exp(lo) - 1), 1), round(100 * (np.exp(hi) - 1), 1)]}

    # Error by county (test period)
    ape = np.abs(pred[te] - y[te]) / y[te]
    by_county = pd.Series(ape, index=df.loc[te, "county"]).groupby(level=0).median().mul(100).round(1).sort_values()
    out["median_error_pct_by_county"] = by_county.to_dict()

    # Leakage demonstration: identical model, but area medians computed over ALL sales
    X_leak = features.build(df, leaky=True)
    leak_model = fit(X_leak[tr], y[tr])
    out["leaky_model"] = metrics(y[te], np.exp(leak_model.predict(X_leak[te])))

    RESULTS.mkdir(exist_ok=True)
    (RESULTS / "metrics.json").write_text(json.dumps(out, indent=2, ensure_ascii=False))
    (RESULTS / "cleaning_log.json").write_text(json.dumps(clean_log, indent=2))
    print(json.dumps(out, indent=2, ensure_ascii=False))
    charts(out, y[te], pred[te])


def charts(out, y_true, y_pred):
    FIGURES.mkdir(exist_ok=True)
    plt.rcParams.update({"font.size": 11, "axes.spines.top": False, "axes.spines.right": False})

    # 1. leakage demo
    names = ["County median\n(baseline)", "Local median of\nearlier sales", "Model\n(leak-free)", "Model with\nleaky area average"]
    vals = [out["baseline_county_median"]["median_error_pct"], out["baseline_local_median"]["median_error_pct"],
            out["model"]["median_error_pct"], out["leaky_model"]["median_error_pct"]]
    fig, ax = plt.subplots(figsize=(8, 4.5))
    bars = ax.bar(names, vals, color=["#b8c4d6", "#8aa0bf", "#2f5d8a", "#c0504d"])
    ax.bar_label(bars, labels=[f"{v:.1f}%" for v in vals], padding=3)
    ax.set_ylabel("Median error on unseen sales (%)"); ax.set_ylim(0, max(vals) * 1.15)
    ax.set_title("A leaky feature makes the model look better than it is", loc="left")
    fig.tight_layout(); fig.savefig(FIGURES / "leakage_demo.png", dpi=150); plt.close(fig)

    # 2. predicted vs actual
    fig, ax = plt.subplots(figsize=(5.5, 5.5))
    ax.hexbin(y_true / 1e3, y_pred / 1e3, gridsize=60, bins="log", cmap="Blues", extent=(0, 1200, 0, 1200))
    ax.plot([0, 1200], [0, 1200], color="#c0504d", lw=1)
    ax.set_xlabel("Sale price (€k, index-adjusted)"); ax.set_ylabel("Predicted (€k)")
    ax.set_title("Test period: predicted vs actual", loc="left")
    fig.tight_layout(); fig.savefig(FIGURES / "predicted_vs_actual.png", dpi=150); plt.close(fig)

    # 3. error by county
    s = pd.Series(out["median_error_pct_by_county"])
    fig, ax = plt.subplots(figsize=(7, 7))
    ax.barh(s.index, s.values, color="#2f5d8a")
    ax.set_xlabel("Median error (%)"); ax.set_title("Median error by county (test period)", loc="left")
    fig.tight_layout(); fig.savefig(FIGURES / "error_by_county.png", dpi=150); plt.close(fig)


if __name__ == "__main__":
    main()
