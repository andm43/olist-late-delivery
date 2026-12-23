"""Melatih dan mengevaluasi model prediksi keterlambatan.

Jalankan dari folder proyek:  python -m src.train
Hasil: reports/metrics.json, reports/pr_auc_by_period.png, reports/pr_curve_latest.png,
reports/feature_importance.png
"""
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.impute import SimpleImputer
from sklearn.inspection import permutation_importance
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, precision_recall_curve, precision_score, recall_score
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

from src.db import ROOT, get_engine
from src.features import CATEGORICAL, NUMERIC, RouteSlack, build_features
from src.recent import RECENT, recent_features

# Backtest: tiap periode uji, model dilatih dengan SEMUA pesanan sebelum periode itu.
WINDOWS = [
    ("2017-10-01", "2018-01-01"),
    ("2018-03-01", "2018-06-01"),
    ("2018-06-01", "2018-09-01"),
]
TOP_SHARE = 0.20
REPORTS = ROOT / "reports"
MODEL_NUMERIC = NUMERIC + ["typical_days", "est_slack"] + RECENT
LABELS = {
    "baseline_always_on_time": "Random guess",
    "baseline_short_estimate": "Rule: shortest estimate",
    "logistic_regression": "Logistic Regression",
    "gradient_boosting": "Gradient Boosting",
}


def time_split(base: pd.DataFrame, test_start: str, test_end: str):
    """Latih = sebelum test_start, uji = [test_start, test_end). RouteSlack dipelajari dari data latih saja."""
    X, y = build_features(base)
    X = X.join(recent_features(base))
    b = base.set_index("order_id")
    purchase = pd.to_datetime(b["purchase_ts"])
    duration = (pd.to_datetime(b["delivered_ts"]) - purchase).dt.total_seconds() / 86400
    is_train = purchase < test_start
    is_test = (purchase >= test_start) & (purchase < test_end)
    slack = RouteSlack().fit(X[is_train], duration)
    return slack.transform(X[is_train]), slack.transform(X[is_test]), y[is_train], y[is_test]


def preprocessor(scale: bool) -> ColumnTransformer:
    num_steps = [("impute", SimpleImputer(strategy="median"))]
    if scale:
        num_steps.append(("scale", StandardScaler()))
    return ColumnTransformer([
        ("num", Pipeline(num_steps), MODEL_NUMERIC),
        ("cat", OneHotEncoder(handle_unknown="ignore", min_frequency=50), CATEGORICAL),
    ], sparse_threshold=0)


def make_models() -> dict:
    return {
        "logistic_regression": Pipeline([
            ("prep", preprocessor(scale=True)),
            ("clf", LogisticRegression(class_weight="balanced", max_iter=2000)),
        ]),
        "gradient_boosting": Pipeline([
            ("prep", preprocessor(scale=False)),
            ("clf", HistGradientBoostingClassifier(max_iter=300, learning_rate=0.05,
                                                   class_weight="balanced", random_state=42)),
        ]),
    }


def period_label(start: str, end: str) -> str:
    """'2017-10-01', '2018-01-01' -> 'Oct-Dec 2017' (end is exclusive)."""
    first = pd.Timestamp(start)
    last = pd.Timestamp(end) - pd.Timedelta(days=1)
    return f"{first:%b}-{last:%b %Y}" if first.year == last.year else f"{first:%b %Y}-{last:%b %Y}"


def recall_at_top(y_true: pd.Series, score: np.ndarray, share: float = TOP_SHARE) -> float:
    """Porsi pesanan terlambat yang tertangkap kalau `share` pesanan berskor tertinggi ditandai."""
    n = int(np.ceil(len(score) * share))
    top = np.argsort(-score, kind="stable")[:n]
    return float(y_true.to_numpy()[top].sum() / y_true.sum())


def evaluate(name: str, y_true, score, flag) -> dict:
    return {
        "model": name,
        "pr_auc": round(float(average_precision_score(y_true, score)), 4),
        "precision": round(float(precision_score(y_true, flag, zero_division=0)), 4),
        "recall": round(float(recall_score(y_true, flag, zero_division=0)), 4),
        f"recall_at_top_{int(TOP_SHARE * 100)}pct": round(recall_at_top(y_true, score), 4),
    }


def run_window(base, test_start, test_end):
    X_tr, X_te, y_tr, y_te = time_split(base, test_start, test_end)
    rng = np.random.default_rng(42)
    results, scores = [], {}
    random_score = rng.random(len(y_te))  # skor acak: setara menebak tanpa informasi
    results.append(evaluate("baseline_always_on_time", y_te, random_score, np.zeros(len(y_te))))
    rule = -X_te["est_days"].to_numpy()
    cutoff = np.quantile(X_tr["est_days"], TOP_SHARE)
    results.append(evaluate("baseline_short_estimate", y_te, rule, (X_te["est_days"] <= cutoff).astype(int)))
    scores["baseline_short_estimate"] = rule
    models = make_models()
    for name, model in models.items():
        model.fit(X_tr, y_tr)
        proba = model.predict_proba(X_te)[:, 1]
        results.append(evaluate(name, y_te, proba, (proba >= 0.5).astype(int)))
        scores[name] = proba
    info = {"test_start": test_start, "test_end": test_end, "n_train": int(len(y_tr)),
            "n_test": int(len(y_te)), "late_rate_test": round(float(y_te.mean()), 4), "results": results}
    return info, (X_te, y_te, scores, models)


def plot_by_period(windows: list, path: Path) -> None:
    names = list(LABELS)
    periods = [period_label(w["test_start"], w["test_end"]) for w in windows]
    width = 0.2
    fig, ax = plt.subplots(figsize=(8, 4.5))
    for k, name in enumerate(names):
        vals = [next(r["pr_auc"] for r in w["results"] if r["model"] == name) for w in windows]
        ax.bar(np.arange(len(windows)) + (k - 1.5) * width, vals, width, label=LABELS[name])
    ax.set_xticks(np.arange(len(windows)), periods)
    ax.set_ylabel("PR-AUC (higher is better)")
    ax.set_title("Backtest by test period (trained on all earlier orders)")
    ax.legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def plot_pr_curve(y_te, scores: dict, title: str, path: Path) -> None:
    fig, ax = plt.subplots(figsize=(7, 5))
    for name, s in scores.items():
        p, r, _ = precision_recall_curve(y_te, s)
        ax.plot(r, p, label=f"{LABELS[name]} (PR-AUC {average_precision_score(y_te, s):.3f})")
    ax.axhline(y_te.mean(), color="grey", linestyle="--", label=f"Late rate ({y_te.mean():.3f})")
    ax.set_xlabel("Recall (share of late orders caught)")
    ax.set_ylabel("Precision (share of flagged orders that were late)")
    ax.set_title(title)
    ax.legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def run(base: pd.DataFrame, reports: Path = REPORTS) -> dict:
    reports.mkdir(exist_ok=True)
    windows, last = [], None
    for start, end in WINDOWS:
        info, last = run_window(base, start, end)
        windows.append(info)
        print(f"{start} s.d. {end}: selesai")
    plot_by_period(windows, reports / "pr_auc_by_period.png")

    X_te, y_te, scores, models = last
    plot_pr_curve(y_te, scores, f"Precision-recall, latest period ({period_label(*WINDOWS[-1])})",
                  reports / "pr_curve_latest.png")

    sample = X_te.sample(min(5000, len(X_te)), random_state=42)
    imp = permutation_importance(models["gradient_boosting"], sample, y_te.loc[sample.index],
                                 scoring="average_precision", n_repeats=5, random_state=42)
    importance = pd.Series(imp.importances_mean, index=sample.columns).sort_values()
    fig, ax = plt.subplots(figsize=(7, 5))
    importance.tail(10).plot.barh(ax=ax, color="#2a7ab0")
    ax.set_xlabel("Drop in PR-AUC when the feature is shuffled")
    ax.set_title("Top 10 features (Gradient Boosting, latest period)")
    fig.tight_layout()
    fig.savefig(reports / "feature_importance.png", dpi=150)
    plt.close(fig)

    summary = {
        "windows": windows,
        "top_features_latest": {k: round(float(v), 4)
                                for k, v in importance.sort_values(ascending=False).head(10).items()},
    }
    (reports / "metrics.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    return summary


if __name__ == "__main__":
    base = pd.read_sql("select * from dw.v_model_base order by order_id", get_engine())
    print(json.dumps(run(base), indent=2))
