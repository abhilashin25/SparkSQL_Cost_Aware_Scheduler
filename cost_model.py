"""
cost_model.py  (Member 2)

Train + evaluate the cost model and produce the handoff files.

    python cost_model.py --csv feature_runs.csv --heavy-percentile 70

Outputs:
    cost_model.joblib      final model (for estimating NEW queries)
    query_estimates.csv    per query: est_cost, heavy, actual runtime   -> Members 3 and 4
    cost_model_metrics.json  MAE / Spearman / heavy accuracy             -> your report section
    cost_model_cv.png      predicted vs actual chart                      -> your report section

How it is tested: LEAVE-ONE-TEMPLATE-OUT. All parameter variants of a template are
held out together, so the model is always scored on query shapes it has never seen.
Target is log(runtime) because runtimes span orders of magnitude; MAE is reported
back in seconds.
"""
import argparse
import json

import joblib
import numpy as np
import pandas as pd
from scipy.stats import spearmanr
from sklearn.dummy import DummyRegressor
from sklearn.impute import SimpleImputer
from sklearn.linear_model import RidgeCV
from sklearn.model_selection import LeaveOneGroupOut
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from features import ALL_FEATURES, CORE_FEATURES

ALPHAS = [0.01, 0.1, 1, 10, 100]


def load_per_query(csv):
    runs = pd.read_csv(csv)
    agg = {"runtime_seconds": "median", "template": "first"}
    agg.update({c: "first" for c in ALL_FEATURES})
    q = runs.groupby("query_name", as_index=False).agg(agg)
    q["runtime_cv"] = runs.groupby("query_name")["runtime_seconds"].apply(
        lambda s: s.std() / s.mean() if len(s) > 1 else np.nan).values
    return q


def make_model(kind):
    if kind == "mean":
        return DummyRegressor(strategy="mean")
    return make_pipeline(SimpleImputer(strategy="median"), StandardScaler(), RidgeCV(alphas=ALPHAS))


MODELS = {  # name -> (estimator kind, feature list)
    "mean_baseline": ("mean", CORE_FEATURES),
    "ridge_core": ("ridge", CORE_FEATURES),
    "ridge_all": ("ridge", ALL_FEATURES),
}


def cross_validate(q, name):
    kind, cols = MODELS[name]
    X, y = q[cols].to_numpy(float), np.log1p(q["runtime_seconds"].to_numpy())
    pred = np.zeros(len(q))
    for tr, te in LeaveOneGroupOut().split(X, y, groups=q["template"]):
        m = make_model(kind).fit(X[tr], y[tr])
        pred[te] = m.predict(X[te])
    return np.expm1(pred).clip(min=0.0)


def score(actual, pred, thr):
    rho = spearmanr(actual, pred).correlation if np.std(pred) > 0 else float("nan")
    return {
        "MAE_seconds": float(np.mean(np.abs(actual - pred))),
        "Spearman": None if rho != rho else float(rho),
        "heavy_accuracy": float(np.mean((actual >= thr) == (pred >= thr))),
    }


def make_chart(q, preds, thr, path):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, ax = plt.subplots(figsize=(5.5, 5))
    for name, marker in [("mean_baseline", "x"), (BEST[0], "o")]:
        ax.scatter(q["runtime_seconds"], preds[name], marker=marker, label=name, alpha=.8)
    lim = [min(q["runtime_seconds"].min(), 0.05), q["runtime_seconds"].max() * 1.5]
    ax.plot(lim, lim, "k--", lw=1, label="perfect")
    ax.axhline(thr, color="red", lw=.7, ls=":"); ax.axvline(thr, color="red", lw=.7, ls=":")
    ax.set_xscale("log"); ax.set_yscale("log")
    ax.set_xlabel("actual isolated runtime (s)"); ax.set_ylabel("predicted on unseen template (s)")
    ax.set_title("Cost model: leave-one-template-out"); ax.legend(); fig.tight_layout()
    fig.savefig(path, dpi=200)


def estimate_sql(spark, sql, tables=(), model_path="cost_model.joblib"):
    """Estimate a NEW query (Member 4 can call this when a job arrives).
    Returns (est_cost_seconds, heavy)."""
    from features import extract_features

    bundle = joblib.load(model_path)
    f = extract_features(spark, sql, tables)
    x = np.array([[f[c] for c in bundle["cols"]]], float)
    cost = float(np.expm1(bundle["model"].predict(x))[0])
    return cost, cost >= bundle["heavy_threshold"]


def load_estimates(path="query_estimates.csv"):
    """Lookup for queries from QUERIES: {name: (est_cost, heavy)}"""
    d = pd.read_csv(path)
    return {r.query_name: (float(r.est_cost), bool(r.heavy)) for r in d.itertuples()}


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--csv", default="feature_runs.csv")
    ap.add_argument("--heavy-percentile", type=float, default=70,
                    help="queries whose measured runtime is above this percentile are 'heavy'")
    ap.add_argument("--heavy-seconds", type=float, default=None, help="or set the threshold directly")
    ap.add_argument("--out-prefix", default="")
    a = ap.parse_args()

    q = load_per_query(a.csv)
    n_t = q["template"].nunique()
    print(f"{len(q)} queries, {n_t} templates:")
    print(q.groupby("template")["query_name"].apply(list).to_string())
    if n_t < 3:
        raise SystemExit("Need at least 3 templates for leave-one-template-out. "
                         "Check template_of() in common.py.")

    thr = a.heavy_seconds or float(np.percentile(q["runtime_seconds"], a.heavy_percentile))
    actual = q["runtime_seconds"].to_numpy()

    preds, metrics = {}, {}
    for name in MODELS:
        preds[name] = cross_validate(q, name)
        metrics[name] = score(actual, preds[name], thr)
    BEST = (min([m for m in MODELS if m != "mean_baseline"], key=lambda m: metrics[m]["MAE_seconds"]),)
    metrics["_best_ridge"] = BEST[0]
    metrics["_heavy_threshold_seconds"] = thr
    metrics["_n_queries"], metrics["_n_templates"] = len(q), n_t
    print("\nLeave-one-template-out results (threshold = %.2fs):" % thr)
    print(pd.DataFrame({k: v for k, v in metrics.items() if not k.startswith("_")}).T.round(3))
    print("best ridge variant:", BEST[0])

    # final model on ALL data
    kind, cols = MODELS[BEST[0]]
    final = make_model(kind).fit(q[cols].to_numpy(float), np.log1p(actual))
    joblib.dump({"model": final, "cols": cols, "heavy_threshold": thr}, a.out_prefix + "cost_model.joblib")

    # handoff: est_cost comes from the unseen-template predictions (honest estimate)
    est = pd.DataFrame({
        "query_name": q["query_name"], "template": q["template"],
        "est_cost": preds[BEST[0]].round(4),
        "heavy": preds[BEST[0]] >= thr,
        "actual_runtime_s": actual.round(4),
        "actual_heavy": actual >= thr,
        "n_sortmerge_joins": q["n_sortmerge_joins"], "n_broadcast_joins": q["n_broadcast_joins"],
        "n_exchange": q["n_exchange"],
    }).sort_values("est_cost")
    est.to_csv(a.out_prefix + "query_estimates.csv", index=False)
    with open(a.out_prefix + "cost_model_metrics.json", "w") as f:
        json.dump(metrics, f, indent=2)
    make_chart(q, preds, thr, a.out_prefix + "cost_model_cv.png")

    if BEST[0] == "ridge_core" or kind == "ridge":
        ridge = final.steps[-1][1]
        print("\nRidge alpha:", ridge.alpha_)
        print(pd.Series(ridge.coef_, index=cols).sort_values().round(3).to_string())
    print("\nWrote cost_model.joblib, query_estimates.csv, cost_model_metrics.json, cost_model_cv.png")
