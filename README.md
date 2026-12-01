# Credit Card Fraud Detection and Risk Analytics

**Fraud Classification · Imbalanced Learning · Risk Scoring · Precision-Recall Analysis**

A reproducible binary-classification workflow for identifying potentially fraudulent transactions and prioritizing manual review.

> **Portfolio/demo note:** all transactions are synthetic. This is an educational prototype, not a payment-control system and not evidence of real-world fraud savings or model performance.

## What it demonstrates
- Rare-event classification and class imbalance.
- Logistic Regression and Random Forest baselines.
- Precision-recall analysis, average precision, ROC-AUC, and confusion matrix.
- Threshold selection as a business decision rather than assuming 0.50 is optimal.
- Risk-score export for downstream review workflows.

## Quick start
```bash
python -m venv .venv
source .venv/bin/activate  # Windows: .venv\Scripts\activate
pip install -r requirements.txt
python -m src.run
```

Generated outputs appear in `artifacts/`.

## Repository structure
```text
src/data.py       # synthetic transaction generation
src/modeling.py   # pipelines, metrics, threshold analysis
src/run.py        # end-to-end workflow
tests/            # schema and imbalance checks
```

## Methodology
1. Simulate transaction amount, hour, account age, distance from usual location, transaction velocity, device novelty, and international status.
2. Generate a low-prevalence fraud label from a transparent synthetic probability function.
3. Split data using stratification.
4. Train class-weighted Logistic Regression and Random Forest models.
5. Compare average precision and ROC-AUC; report precision and recall at a configurable review threshold.
6. Export test-set scores for analyst review.

## Metrics
- **Average precision:** summarizes precision-recall performance and is useful for rare positives.
- **Recall:** fraction of fraud cases detected.
- **Precision:** fraction of flagged transactions that are fraud.
- **Review rate:** share of transactions sent for review at a chosen threshold.

## Responsible-use and operational considerations
Fraud detection is an evolving adversarial problem. A production workflow needs delayed-label handling, temporal validation, drift monitoring, investigator feedback, privacy controls, explainability, and a documented false-positive review process. Do not automatically block customers based only on this demo model.

All reported results are generated from synthetic data and should not be presented as real-world business impact.


## Interactive dashboard

Start the local dashboard with `streamlit run app.py` after installing `requirements.txt`. The dashboard uses the existing project workflow and clearly labels sample data and model limitations.
