from pathlib import Path
import json

import joblib
import matplotlib.pyplot as plt
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    average_precision_score,
    roc_auc_score,
    precision_recall_curve,
    confusion_matrix,
)
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

TARGET = "fraud"


def train_and_evaluate(frame, output_dir="artifacts", seed=42, threshold=0.35):
    out = Path(output_dir)
    out.mkdir(parents=True, exist_ok=True)
    X, y = frame.drop(columns=TARGET), frame[TARGET]
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=.25, random_state=seed, stratify=y
    )
    models = {
        "logistic_regression": Pipeline([
            ("imputer", SimpleImputer(strategy="median")),
            ("scale", StandardScaler()),
            ("model", LogisticRegression(max_iter=1500, class_weight="balanced")),
        ]),
        "random_forest": Pipeline([
            ("imputer", SimpleImputer(strategy="median")),
            ("model", RandomForestClassifier(
                n_estimators=250,
                min_samples_leaf=3,
                class_weight="balanced",
                random_state=seed,
                n_jobs=-1,
            )),
        ]),
    }
    report = {}
    fitted = {}
    for name, model in models.items():
        model.fit(X_train, y_train)
        score = model.predict_proba(X_test)[:, 1]
        pred = (score >= threshold).astype(int)
        tn, fp, fn, tp = confusion_matrix(y_test, pred, labels=[0, 1]).ravel()
        report[name] = {
            "average_precision": float(average_precision_score(y_test, score)),
            "roc_auc": float(roc_auc_score(y_test, score)),
            "threshold": threshold,
            "precision_at_threshold": float(tp / (tp + fp)) if tp + fp else 0.0,
            "recall_at_threshold": float(tp / (tp + fn)) if tp + fn else 0.0,
            "review_rate": float(pred.mean()),
            "confusion_matrix_tn_fp_fn_tp": [int(tn), int(fp), int(fn), int(tp)],
        }
        fitted[name] = model

    best_name = max(report, key=lambda name: report[name]["average_precision"])
    best = fitted[best_name]
    joblib.dump(best, out / "fraud_pipeline.joblib")
    with (out / "metrics.json").open("w") as f:
        json.dump({"selected_model": best_name, "models": report}, f, indent=2)

    scores = best.predict_proba(X_test)[:, 1]
    precision, recall, _ = precision_recall_curve(y_test, scores)
    plt.plot(recall, precision)
    plt.xlabel("Recall")
    plt.ylabel("Precision")
    plt.title(f"Precision-recall curve — {best_name}")
    plt.tight_layout()
    plt.savefig(out / "precision_recall_curve.png", dpi=160)
    plt.close()

    pd.DataFrame({
        "actual_fraud": y_test.to_numpy(),
        "fraud_risk_score": scores,
        "flag_for_review": scores >= threshold,
    }).to_csv(out / "scored_transactions.csv", index=False)
    return {"selected_model": best_name, "metrics": report}
