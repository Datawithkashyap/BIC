import pandas as pd
import core.telemetry as telemetry
from core.analyst_workbench import (
    build_executive_report_html,
    handle_missing_and_outliers,
    profile_dataset,
    run_hypothesis_test,
    run_kmeans_pca,
    run_supervised_ml,
)
from core.forecaster import forecast_metric
from core.sql_engine import load_dataframe

def test_cleaning_and_outliers():
    vals = [float(10 + i) for i in range(15)] + [None, 9999.0]
    cats = ["A" if i % 2 == 0 else "B" for i in range(len(vals))]
    df = pd.DataFrame({"val": vals, "cat": cats})

    cleaned, log = handle_missing_and_outliers(df, "Auto (Skew-Aware)", "IQR Winsorize (Cap 1.5xIQR)")
    assert int(cleaned.isna().sum().sum()) == 0
    assert cleaned["val"].max() < 9999.0
    assert len(log) > 0

    cleaned_z, _ = handle_missing_and_outliers(df, "KNN Imputer", "Z-Score Cap (|Z| > 3)")
    assert int(cleaned_z.isna().sum().sum()) == 0

def test_profile_and_hypothesis():
    df = load_dataframe("data/sample_sales.csv")
    prof = profile_dataset(df)
    assert len(prof) == len(df.columns)
    hyp_num = run_hypothesis_test(df, "revenue", "profit")
    assert hyp_num["test"] == "Pearson Correlation"
    hyp_cat = run_hypothesis_test(df, "region", "revenue")
    assert hyp_cat["test"] == "One-Way ANOVA"

def test_ml_clustering_and_report():
    df = pd.DataFrame({
        "f1": [float(i) for i in range(30)],
        "f2": [float(i * 2 + (i % 3)) for i in range(30)],
        "cat": ["X" if i % 2 == 0 else "Y" for i in range(30)],
        "target_clf": [0 if i < 15 else 1 for i in range(30)],
        "target_reg": [float(i * 10 + 5) for i in range(30)],
    })
    clf_res = run_supervised_ml(df.drop(columns=["target_reg"]), "target_clf", "Random Forest")
    assert clf_res["task"] == "Classification"
    assert "Accuracy" in clf_res["metrics"]

    reg_res = run_supervised_ml(df.drop(columns=["target_clf"]), "target_reg", "Linear Regression")
    assert reg_res["task"] == "Regression"
    assert "R2 Score" in reg_res["metrics"]

    km = run_kmeans_pca(df, k=2)
    assert "silhouette" in km

    html = build_executive_report_html("test_tbl", df, ["Clean"], [{"question": "Q", "sql": "SELECT 1", "insight": "OK"}])
    assert "test_tbl" in html

def test_forecaster():
    df = load_dataframe("data/sample_sales.csv")
    preds = forecast_metric(df, "order_date", "revenue", periods=3, freq="MS")
    assert len(preds) == 3

def test_telemetry_summary(tmp_path, monkeypatch):
    temp_log = tmp_path / "query_metrics.csv"
    monkeypatch.setattr(telemetry, "LOG_PATH", str(temp_log))
    telemetry.log_query_event("Test query", 1.25, False, True)
    summary = telemetry.get_telemetry_summary()
    assert summary["queries"] == 1
    assert summary["avg_latency_s"] == 1.25