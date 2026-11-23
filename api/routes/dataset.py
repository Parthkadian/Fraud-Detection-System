"""
api/routes/dataset.py
=====================
Dataset ingestion, batch evaluation, scoring, and retraining router.

Endpoints:
  POST /dataset/score            — Upload and score a CSV or JSON dataset
  GET  /dataset/download/{file_id} — Download the full scored CSV with predictions
  POST /dataset/sample           — Run instant evaluation on built-in sample dataset
  POST /dataset/train            — Retrain / fine-tune model on uploaded labeled dataset
"""

from __future__ import annotations

import io
import json
import logging
import os
from pathlib import Path
import time
from typing import Any, Optional
import uuid

from fastapi import APIRouter, Depends, File, Form, HTTPException, UploadFile
from fastapi.responses import FileResponse
import numpy as np
import pandas as pd
from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
)

from api.middleware import verify_api_key
from src.features.feature_engineering import FeatureEngineering
from src.rules.rule_engine import BusinessRuleEngine

logger = logging.getLogger("fraud_detection_logger")

router = APIRouter(prefix="/dataset", tags=["Dataset Operations"])

_CACHE_DIR = Path("data/scored_cache")
_CACHE_DIR.mkdir(parents=True, exist_ok=True)

_SAMPLE_PATH = Path("data/raw/upload_sample.csv")


# ── Column Normalization Helper ─────────────────────────────────────────────

def _normalize_dataset_columns(df: pd.DataFrame) -> tuple[pd.DataFrame, Optional[pd.Series]]:
    """
    Normalise common dataset column synonyms to canonical names:
      Amount, Time, V1..V28, Class
    Returns:
      (normalized_df, ground_truth_series_or_None)
    """
    df = df.copy()
    col_mapping = {}

    for col in df.columns:
        c_lower = col.strip().lower()
        if c_lower in ("amount", "amt", "transaction_amount", "value", "price", "tx_amount"):
            col_mapping[col] = "Amount"
        elif c_lower in ("time", "timestamp", "step", "date", "tx_time", "seconds"):
            col_mapping[col] = "Time"
        elif c_lower in ("class", "is_fraud", "isfraud", "fraud", "label", "target"):
            col_mapping[col] = "Class"
        elif c_lower.startswith("v") and c_lower[1:].isdigit():
            v_num = c_lower[1:]
            col_mapping[col] = f"V{v_num}"

    df.rename(columns=col_mapping, inplace=True)

    ground_truth = None
    if "Class" in df.columns:
        try:
            ground_truth = df["Class"].astype(int)
        except Exception:
            ground_truth = None

    if "Amount" not in df.columns:
        df["Amount"] = 0.0
    if "Time" not in df.columns:
        df["Time"] = 0.0

    for i in range(1, 29):
        v_col = f"V{i}"
        if v_col not in df.columns:
            df[v_col] = 0.0

    return df, ground_truth


# ── Scoring Core Logic ──────────────────────────────────────────────────────

def _score_dataframe(
    raw_df: pd.DataFrame,
    filename: str = "dataset.csv"
) -> dict[str, Any]:
    from api.main import MODEL_ERROR, MODEL_LOADED, batch_predictor, predictor
    if not MODEL_LOADED or batch_predictor is None:
        raise HTTPException(status_code=503, detail=f"Model not loaded: {MODEL_ERROR}")

    start_time = time.time()

    normalized_df, ground_truth = _normalize_dataset_columns(raw_df)

    scored_df = batch_predictor.predict_dataframe(normalized_df)

    # Evaluate business rules
    rule_engine = BusinessRuleEngine()
    fe = FeatureEngineering()
    fe_df = fe.transform(normalized_df.drop(columns=["Class"], errors="ignore"), is_train=False)

    rule_names = []
    decisions = []
    for idx in range(len(scored_df)):
        row_feat = fe_df.iloc[idx].to_dict()
        prob = float(scored_df.iloc[idx]["fraud_probability"])
        res = rule_engine.evaluate(row_feat, fraud_probability=prob)

        risk = scored_df.iloc[idx]["risk_level"]
        rule_name = res.rule_name if res.triggered else None
        rule_names.append(rule_name)

        if res.action == "override_high" or risk == "HIGH":
            dec = "BLOCK"
        elif risk == "MEDIUM" or res.triggered:
            dec = "REVIEW"
        else:
            dec = "APPROVE"
        decisions.append(dec)

    scored_df["decision"] = decisions
    scored_df["rule_triggered"] = rule_names

    duration_ms = round((time.time() - start_time) * 1000, 2)

    # Metrics computation if ground truth is present
    metrics = None
    if ground_truth is not None:
        try:
            preds = scored_df["prediction"].values
            gt = ground_truth.values
            acc = float(accuracy_score(gt, preds))
            prec = float(precision_score(gt, preds, zero_division=0))
            rec = float(recall_score(gt, preds, zero_division=0))
            f1 = float(f1_score(gt, preds, zero_division=0))

            tn, fp, fn, tp = confusion_matrix(gt, preds, labels=[0, 1]).ravel()
            metrics = {
                "has_ground_truth": True,
                "accuracy": round(acc, 4),
                "precision": round(prec, 4),
                "recall": round(rec, 4),
                "f1_score": round(f1, 4),
                "true_positives": int(tp),
                "false_positives": int(fp),
                "true_negatives": int(tn),
                "false_negatives": int(fn),
                "actual_fraud_count": int((gt == 1).sum()),
                "actual_legitimate_count": int((gt == 0).sum()),
            }
        except Exception as exc:
            logger.warning(f"Failed to calculate ground truth metrics: {exc}")

    # Summary calculations
    total_rows = len(scored_df)
    fraud_count = int((scored_df["prediction"] == 1).sum())
    fraud_pct = round((fraud_count / total_rows * 100), 2) if total_rows > 0 else 0.0

    high_risk = int((scored_df["risk_level"] == "HIGH").sum())
    med_risk = int((scored_df["risk_level"] == "MEDIUM").sum())
    low_risk = int((scored_df["risk_level"] == "LOW").sum())

    total_vol = round(float(scored_df["Amount"].sum()), 2)
    fraud_vol = round(float(scored_df.loc[scored_df["prediction"] == 1, "Amount"].sum()), 2)
    avg_prob = round(float(scored_df["fraud_probability"].mean()), 4)

    # Cache scored CSV for download
    file_id = str(uuid.uuid4())
    cache_path = _CACHE_DIR / f"{file_id}.csv"
    scored_df.to_csv(cache_path, index=False)

    # Top risk rows
    top_risks = (
        scored_df.sort_values(by="fraud_probability", ascending=False)
        .head(10)
        .replace({np.nan: None})
        .to_dict(orient="records")
    )

    # Preview rows (first 100)
    preview = (
        scored_df.head(100)
        .replace({np.nan: None})
        .to_dict(orient="records")
    )

    # ── Probability Distribution Bins ───────────────────────────
    prob_bins = [0.0, 0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9, 1.0]
    prob_labels = ["0-10%", "10-20%", "20-30%", "30-40%", "40-50%", "50-60%", "60-70%", "70-80%", "80-90%", "90-100%"]
    binned_probs = pd.cut(scored_df["fraud_probability"], bins=prob_bins, labels=prob_labels, include_lowest=True)
    prob_hist = [{"bin": str(k), "count": int(v)} for k, v in binned_probs.value_counts(sort=False).items()]

    # ── Decision Distribution ──────────────────────────────────
    dec_counts = {
        "APPROVE": int((scored_df["decision"] == "APPROVE").sum()),
        "REVIEW": int((scored_df["decision"] == "REVIEW").sum()),
        "BLOCK": int((scored_df["decision"] == "BLOCK").sum()),
    }

    # ── Temporal Trend (if Time column has variance) ───────────
    time_series = []
    if "Time" in scored_df.columns and len(scored_df) > 1:
        try:
            min_t, max_t = float(scored_df["Time"].min()), float(scored_df["Time"].max())
            if max_t > min_t:
                intervals = 10
                t_bins = np.linspace(min_t, max_t, intervals + 1)
                scored_df["_t_bin"] = pd.cut(scored_df["Time"], bins=t_bins, include_lowest=True)
                for idx, (interval, grp) in enumerate(scored_df.groupby("_t_bin", observed=False)):
                    time_series.append({
                        "step": idx + 1,
                        "time_range": f"{int(interval.left)}s - {int(interval.right)}s",
                        "total": len(grp),
                        "fraud": int((grp["prediction"] == 1).sum()),
                        "volume": round(float(grp["Amount"].sum()), 2)
                    })
                scored_df.drop(columns=["_t_bin"], inplace=True, errors="ignore")
        except Exception as e:
            logger.warning(f"Could not compute time series trend: {e}")

    # ── Feature Drift Analysis (Fraud vs Clean) ────────────────
    feature_insights = []
    key_features = ["V14", "V17", "V12", "V10", "V4"]
    for kf in key_features:
        if kf in scored_df.columns:
            clean_mean = float(scored_df.loc[scored_df["prediction"] == 0, kf].mean()) if (scored_df["prediction"] == 0).any() else 0.0
            fraud_mean = float(scored_df.loc[scored_df["prediction"] == 1, kf].mean()) if (scored_df["prediction"] == 1).any() else 0.0
            feature_insights.append({
                "feature": kf,
                "clean_mean": round(clean_mean, 3),
                "fraud_mean": round(fraud_mean, 3),
                "divergence": round(abs(fraud_mean - clean_mean), 3)
            })

    # ── Amount Bracket Breakdown ──────────────────────────────
    amount_brackets = []
    try:
        amt_bins = [-0.01, 20, 100, 500, 2000, float("inf")]
        amt_labels = ["< $20", "$20 - $100", "$100 - $500", "$500 - $2,000", "> $2,000"]
        scored_df["_amt_bin"] = pd.cut(scored_df["Amount"], bins=amt_bins, labels=amt_labels)
        for lbl in amt_labels:
            grp = scored_df[scored_df["_amt_bin"] == lbl]
            tot = len(grp)
            fr = int((grp["prediction"] == 1).sum())
            amount_brackets.append({
                "bracket": lbl,
                "total": tot,
                "fraud": fr,
                "rate": round((fr / tot * 100), 2) if tot > 0 else 0.0,
                "volume": round(float(grp["Amount"].sum()), 2)
            })
        scored_df.drop(columns=["_amt_bin"], inplace=True, errors="ignore")
    except Exception as exc:
        logger.warning(f"Could not calculate amount brackets: {exc}")

    # ── 2D PCA Scatter Points Sample ───────────────────────────
    pca_points = []
    try:
        sample_size = min(120, len(scored_df))
        sample_scatter = scored_df.sample(sample_size, random_state=42) if len(scored_df) > sample_size else scored_df
        for _, r in sample_scatter.iterrows():
            pca_points.append({
                "x": round(float(r.get("V1", 0.0)), 2),
                "y": round(float(r.get("V2", 0.0)), 2),
                "amount": round(float(r.get("Amount", 0.0)), 2),
                "prob": round(float(r.get("fraud_probability", 0.0)), 3),
                "is_fraud": int(r.get("prediction", 0))
            })
    except Exception as exc:
        logger.warning(f"Could not calculate PCA scatter points: {exc}")

    columns = list(scored_df.columns)

    return {
        "file_id": file_id,
        "filename": filename,
        "summary": {
            "total_rows": total_rows,
            "fraud_detected_count": fraud_count,
            "fraud_percentage": fraud_pct,
            "high_risk_count": high_risk,
            "medium_risk_count": med_risk,
            "low_risk_count": low_risk,
            "total_volume_usd": total_vol,
            "fraud_volume_usd": fraud_vol,
            "average_fraud_probability": avg_prob,
            "processing_time_ms": duration_ms,
        },
        "metrics": metrics,
        "analytics": {
            "probability_histogram": prob_hist,
            "decision_distribution": dec_counts,
            "time_trend": time_series,
            "feature_insights": feature_insights,
            "amount_brackets": amount_brackets,
            "pca_points": pca_points,
            "amounts": {
                "clean_volume": round(total_vol - fraud_vol, 2),
                "fraud_volume": fraud_vol,
                "total_volume": total_vol
            }
        },
        "columns": columns,
        "preview": preview,
        "top_risks": top_risks,
    }


# ══════════════════════════════════════════════════════════════════════════ #
#  POST /dataset/score
# ══════════════════════════════════════════════════════════════════════════ #

@router.post(
    "/score",
    summary="Upload and score an entire transaction dataset",
    description="Accepts a CSV or JSON file containing transactions, scores all records, and returns analytics.",
)
async def score_dataset(
    file: Optional[UploadFile] = File(None),
    _: None = Depends(verify_api_key),
):
    if file is None or not file.filename:
        raise HTTPException(status_code=400, detail="No dataset file provided. Please upload a .csv or .json file.")

    content = await file.read()
    if not content:
        raise HTTPException(status_code=400, detail="Uploaded file is empty.")

    try:
        if file.filename.endswith(".json"):
            df = pd.read_json(io.BytesIO(content))
        else:
            df = pd.read_csv(io.BytesIO(content))
    except Exception as exc:
        raise HTTPException(status_code=422, detail=f"Could not parse dataset file: {exc}")

    if df.empty:
        raise HTTPException(status_code=400, detail="Dataset contains 0 rows.")

    return _score_dataframe(df, filename=file.filename)


# ══════════════════════════════════════════════════════════════════════════ #
#  POST /dataset/sample
# ══════════════════════════════════════════════════════════════════════════ #

@router.post(
    "/sample",
    summary="Score built-in sample dataset",
    description="Runs batch scoring on the benchmark 100-transaction sample dataset.",
)
def score_sample_dataset(_: None = Depends(verify_api_key)):
    if not _SAMPLE_PATH.exists():
        raise HTTPException(status_code=404, detail="Sample dataset not found on server.")
    df = pd.read_csv(_SAMPLE_PATH)
    return _score_dataframe(df, filename="upload_sample.csv")


# ══════════════════════════════════════════════════════════════════════════ #
#  GET /dataset/download/{file_id}
# ══════════════════════════════════════════════════════════════════════════ #

@router.get(
    "/download/{file_id}",
    summary="Download full scored CSV dataset",
    description="Downloads the complete processed CSV with predictions, probabilities, risk tiers, and decisions.",
)
def download_scored_dataset(file_id: str):
    cache_path = _CACHE_DIR / f"{file_id}.csv"
    if not cache_path.exists():
        raise HTTPException(status_code=404, detail="Scored dataset expired or not found. Please re-run scoring.")

    return FileResponse(
        path=cache_path,
        media_type="text/csv",
        filename=f"scored_dataset_{file_id[:8]}.csv",
    )


# ══════════════════════════════════════════════════════════════════════════ #
#  POST /dataset/train
# ══════════════════════════════════════════════════════════════════════════ #

@router.post(
    "/train",
    summary="Train model on custom labeled dataset",
    description="Upload a CSV with a 'Class' column (0=legit, 1=fraud) to train and update the active model.",
)
async def train_on_dataset(
    file: UploadFile = File(...),
    _: None = Depends(verify_api_key),
):
    content = await file.read()
    try:
        df = pd.read_csv(io.BytesIO(content))
    except Exception as exc:
        raise HTTPException(status_code=422, detail=f"Failed to read CSV: {exc}")

    normalized_df, ground_truth = _normalize_dataset_columns(df)
    if ground_truth is None or "Class" not in normalized_df.columns:
        raise HTTPException(
            status_code=400,
            detail="Dataset must contain a ground truth label column ('Class', 'is_fraud', or 'label') for supervised training."
        )

    fraud_count = int((ground_truth == 1).sum())
    if fraud_count < 2:
        raise HTTPException(
            status_code=400,
            detail=f"Dataset must contain at least 2 positive fraud examples (found {fraud_count})."
        )

    from src.features.feature_engineering import FeatureEngineering
    from src.training.train import FraudModelTrainer

    try:
        # Save uploaded training data to data/raw/uploaded_train.csv
        upload_path = Path("data/raw/custom_training_data.csv")
        df.to_csv(upload_path, index=False)

        trainer = FraudModelTrainer()
        # Run training loop using custom dataset
        fe = FeatureEngineering()
        engineered = fe.transform(normalized_df, is_train=True)

        from src.preprocessing.splitter import DataSplitter
        splitter = DataSplitter()
        X_train, X_val, X_test, y_train, y_val, y_test = splitter.split(engineered)

        trainer.train(X_train, y_train, X_val, y_val, model_name="xgboost", skip_cv=True)
        eval_metrics = trainer.evaluator.evaluate_test(X_test, y_test)

        # Reload live predictor in memory
        import api.main as main_app
        from src.inference.batch_predict import BatchPredictor
        from src.inference.predict import FraudPredictor

        main_app.predictor = FraudPredictor()
        main_app.batch_predictor = BatchPredictor()
        main_app.MODEL_LOADED = True

        return {
            "status": "success",
            "message": "Model successfully trained and deployed into memory!",
            "rows_trained": len(df),
            "fraud_examples": fraud_count,
            "metrics": eval_metrics,
        }
    except Exception as exc:
        logger.error(f"Custom dataset training failed: {exc}")
        raise HTTPException(status_code=500, detail=f"Training failed: {str(exc)}")
