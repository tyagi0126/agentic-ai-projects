"""Training, scoring and SHAP explanations for the churn model.

* One-hot encoding with a fixed column list, so training and serving can't drift apart.
* Early stopping on a validation split; the reported metrics come from a held-out test split.
* The decision threshold is chosen on validation to maximise F1 (churn is imbalanced, so 0.5 is a poor default).
* SHAP values are computed in log-odds space by TreeExplainer and **grouped back to the original
  features**, so "contract" is one driver instead of three one-hot columns.
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import shap
import xgboost as xgb
from sklearn.metrics import average_precision_score, f1_score, precision_score, recall_score, roc_auc_score
from sklearn.model_selection import train_test_split

from churn.data import CATEGORIES, CATEGORICAL, FEATURES, NUMERIC, generate

ARTIFACTS = Path(__file__).resolve().parent.parent / "artifacts"


def encode(df: pd.DataFrame) -> pd.DataFrame:
    """Deterministic one-hot encoding: the same columns in the same order for any input."""
    out = df[NUMERIC].astype(float).copy()
    for col in CATEGORICAL:
        for value in CATEGORIES[col]:
            out[f"{col}={value}"] = (df[col] == value).astype(float)
    return out


def source_feature(encoded_col: str) -> str:
    return encoded_col.split("=", 1)[0]


def train(df: pd.DataFrame | None = None, out_dir: Path = ARTIFACTS, seed: int = 42) -> dict[str, Any]:
    df = generate() if df is None else df
    X, y = encode(df), df["churned"].to_numpy()
    X_tmp, X_test, y_tmp, y_test = train_test_split(X, y, test_size=0.2, stratify=y, random_state=seed)
    X_train, X_val, y_train, y_val = train_test_split(X_tmp, y_tmp, test_size=0.2, stratify=y_tmp, random_state=seed)

    model = xgb.XGBClassifier(
        n_estimators=600, learning_rate=0.05, max_depth=4, subsample=0.9, colsample_bytree=0.9,
        min_child_weight=3, reg_lambda=1.0, eval_metric="aucpr", early_stopping_rounds=40, random_state=seed,
    )
    model.fit(X_train, y_train, eval_set=[(X_val, y_val)], verbose=False)

    val_p = model.predict_proba(X_val)[:, 1]
    thresholds = np.linspace(0.1, 0.9, 81)
    threshold = float(thresholds[np.argmax([f1_score(y_val, val_p >= t) for t in thresholds])])

    test_p = model.predict_proba(X_test)[:, 1]
    pred = test_p >= threshold
    metrics = {
        "roc_auc": round(roc_auc_score(y_test, test_p), 4),
        "pr_auc": round(average_precision_score(y_test, test_p), 4),
        "f1": round(f1_score(y_test, pred), 4),
        "precision": round(precision_score(y_test, pred), 4),
        "recall": round(recall_score(y_test, pred), 4),
        "threshold": round(threshold, 3),
        "base_churn_rate": round(float(y.mean()), 4),
        "best_iteration": int(model.best_iteration),
        "n_train": len(X_train), "n_test": len(X_test),
    }
    out_dir.mkdir(parents=True, exist_ok=True)
    model.save_model(out_dir / "model.json")
    (out_dir / "metadata.json").write_text(json.dumps({"columns": list(X.columns), "metrics": metrics}, indent=2))
    df.to_parquet(out_dir / "customers.parquet") if _has_parquet() else df.to_csv(out_dir / "customers.csv", index=False)
    return metrics


def _has_parquet() -> bool:
    try:
        import pyarrow  # noqa: F401

        return True
    except ImportError:
        return False


@dataclass
class Explanation:
    customer_id: str
    probability: float
    risk: str
    base_probability: float
    contributions: list[dict[str, Any]]  # sorted by |impact|, grouped by original feature


class ChurnModel:
    def __init__(self, artifacts: Path = ARTIFACTS):
        if not (artifacts / "model.json").exists():
            train(out_dir=artifacts)
        meta = json.loads((artifacts / "metadata.json").read_text())
        self.columns, self.metrics = meta["columns"], meta["metrics"]
        self.threshold = self.metrics["threshold"]
        self.model = xgb.XGBClassifier()
        self.model.load_model(artifacts / "model.json")
        self.explainer = shap.TreeExplainer(self.model)
        parquet, csv = artifacts / "customers.parquet", artifacts / "customers.csv"
        self.customers = (pd.read_parquet(parquet) if parquet.exists() else pd.read_csv(csv)).set_index("customer_id")

    # ------------------------------------------------------------------ scoring
    def _X(self, df: pd.DataFrame) -> pd.DataFrame:
        return encode(df)[self.columns]

    def predict_proba(self, df: pd.DataFrame) -> np.ndarray:
        return self.model.predict_proba(self._X(df))[:, 1]

    def risk_band(self, p: float) -> str:
        return "high" if p >= self.threshold else "medium" if p >= self.threshold * 0.6 else "low"

    def customer(self, customer_id: str) -> pd.Series:
        if customer_id not in self.customers.index:
            raise KeyError(f"Unknown customer_id {customer_id!r} (expected e.g. C00042)")
        return self.customers.loc[customer_id]

    def profile(self, customer_id: str) -> dict[str, Any]:
        row = self.customer(customer_id)
        return {"customer_id": customer_id, **{f: _py(row[f]) for f in FEATURES}}

    # ------------------------------------------------------------------ explanations
    def explain_row(self, row: pd.Series, customer_id: str = "custom") -> Explanation:
        X = self._X(row[FEATURES].to_frame().T)
        sv = self.explainer(X)
        values, base = sv.values[0], float(np.ravel(sv.base_values)[0])
        grouped: dict[str, float] = {}
        for col, v in zip(self.columns, values):
            grouped[source_feature(col)] = grouped.get(source_feature(col), 0.0) + float(v)
        prob = float(self.model.predict_proba(X)[:, 1][0])
        contributions = sorted(
            ({"feature": f, "value": _py(row[f]), "shap_log_odds": round(v, 4), "direction": "raises risk" if v > 0 else "lowers risk"}
             for f, v in grouped.items()),
            key=lambda c: abs(c["shap_log_odds"]), reverse=True,
        )
        return Explanation(customer_id, round(prob, 4), self.risk_band(prob), round(_sigmoid(base), 4), contributions)

    def explain(self, customer_id: str) -> Explanation:
        return self.explain_row(self.customer(customer_id), customer_id)

    def what_if(self, customer_id: str, changes: dict[str, Any]) -> dict[str, Any]:
        unknown = set(changes) - set(FEATURES)
        if unknown:
            raise ValueError(f"Unknown feature(s) {sorted(unknown)}. Valid: {FEATURES}")
        for col, value in changes.items():
            if col in CATEGORIES and value not in CATEGORIES[col]:
                raise ValueError(f"{col} must be one of {CATEGORIES[col]}")
        before = self.explain(customer_id)
        row = self.customer(customer_id).copy()
        for col, value in changes.items():
            row[col] = value
        after = self.explain_row(row, customer_id)
        return {
            "customer_id": customer_id, "changes": changes,
            "probability_before": before.probability, "probability_after": after.probability,
            "delta_pct_points": round(100 * (after.probability - before.probability), 2),
            "risk_before": before.risk, "risk_after": after.risk,
        }

    def at_risk(self, n: int = 10, **filters: Any) -> list[dict[str, Any]]:
        df = self.customers[self.customers["churned"] == 0]  # current customers only
        for col, value in filters.items():
            if value is not None:
                df = df[df[col] == value]
        probs = self.predict_proba(df)
        top = np.argsort(probs)[::-1][:n]
        return [{"customer_id": df.index[i], "probability": round(float(probs[i]), 4), "contract": df.iloc[i]["contract"],
                 "tenure_months": int(df.iloc[i]["tenure_months"]), "monthly_charges": float(df.iloc[i]["monthly_charges"])} for i in top]

    def global_importance(self, sample: int = 1500) -> list[dict[str, Any]]:
        X = self._X(self.customers.sample(min(sample, len(self.customers)), random_state=0).reset_index())
        values = self.explainer(X).values
        grouped: dict[str, float] = {}
        for j, col in enumerate(self.columns):
            grouped[source_feature(col)] = grouped.get(source_feature(col), 0.0) + float(np.abs(values[:, j]).mean())
        return [{"feature": f, "mean_abs_shap": round(v, 4)} for f, v in sorted(grouped.items(), key=lambda kv: kv[1], reverse=True)]


def _sigmoid(x: float) -> float:
    return float(1 / (1 + np.exp(-x)))


def _py(v: Any) -> Any:
    return v.item() if hasattr(v, "item") else v


if __name__ == "__main__":
    print(json.dumps(train(), indent=2))
