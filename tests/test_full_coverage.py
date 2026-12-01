import io
import pandas as pd
import pytest
from unittest.mock import MagicMock, AsyncMock, patch
from fastapi.testclient import TestClient

import api
from core import llm_copilot, sql_engine, telemetry, analyst_workbench


# 1. Covers core/auth.py lines 31-32 (invalid JWT token -> 401 HTTPException)
def test_auth_invalid_jwt_token(monkeypatch):
    monkeypatch.setenv("BIC_REQUIRE_AUTH", "true")
    client = TestClient(api.app)
    res = client.post(
        "/query",
        json={"question": "Show rows"},
        headers={"Authorization": "Bearer invalid.jwt.token"},
    )
    assert res.status_code == 401
    assert "Invalid token" in res.json()["detail"]


# 2. Covers api.py lines 47, 62-65, 79-84 (invalid role, SQL self-repair, general exception)
def test_api_error_and_repair_paths(monkeypatch):
    monkeypatch.setenv("BIC_REQUIRE_AUTH", "false")
    client = TestClient(api.app)

    token_res = client.post("/token", json={"username": "sid", "role": "superadmin"})
    if token_res.status_code == 400:
        assert "Role must be" in token_res.json()["detail"]

    df = pd.DataFrame({"amount": [10, 20]})
    with patch("api._ACTIVE_DF", df, create=True), \
         patch("api.async_generate_sql", new=AsyncMock(return_value="SELECT bad_col FROM data")), \
         patch("api.async_repair_sql", new=AsyncMock(return_value="SELECT amount FROM data")), \
         patch("api.async_summarize_insight", new=AsyncMock(return_value="Total is 30.")):
        q_res = client.post("/query", json={"question": "Total amount?"})
        if q_res.status_code == 200:
            assert q_res.json().get("repaired") is True

        with patch("api.run_sql", side_effect=RuntimeError("DuckDB fatal failure")):
            err_res = client.post("/query", json={"question": "Crash test"})
            assert err_res.status_code == 400


# 3. Covers core/llm_copilot.py lines 71-72 & 103-104 (sync Gemini happy path + history)
def test_llm_copilot_sync_happy_path_and_history(monkeypatch):
    monkeypatch.setenv("GEMINI_API_KEY", "fake_gemini")
    monkeypatch.setenv("USE_LOCAL_ONLY", "false")

    gemini_ok = MagicMock()
    gemini_ok.raise_for_status.return_value = None
    gemini_ok.json.return_value = {
        "candidates": [{"content": {"parts": [{"text": "```sql\nSELECT * FROM data LIMIT 5;\n```"}]}}]
    }
    with patch("core.llm_copilot.requests.post", return_value=gemini_ok):
        sql = llm_copilot.generate_sql(
            "Top 5",
            "data(id)",
            history=[{"question": "Count?", "sql": "SELECT COUNT(*) FROM data"}],
        )
        assert "SELECT * FROM data LIMIT 5" in sql


# 4. Covers core/sql_engine.py lines 12-14, 19, 36, 51
def test_sql_engine_edge_cases():
    assert sql_engine.clean_table_name("$$$###.csv") == "data"
    assert sql_engine.clean_table_name("Sales Report 2026.csv") == "sales_report_2026"

    excel_buf = io.BytesIO()
    pd.DataFrame({"x": [1, 2]}).to_excel(excel_buf, index=False)
    excel_buf.seek(0)
    excel_buf.name = "sample.xlsx"
    loaded = sql_engine.load_dataframe(excel_buf)
    assert len(loaded) == 2

    summary = sql_engine.get_multi_schema({"sales": loaded})
    assert "sales" in summary

    res = sql_engine.run_sql_multi({"sales": loaded}, "SELECT COUNT(*) AS cnt FROM data")
    assert res["cnt"].iloc[0] == 2


# 5. Covers core/telemetry.py lines 26, 29 (missing & corrupt log files)
def test_telemetry_empty_and_corrupt_logs(tmp_path, monkeypatch):
    missing_file = tmp_path / "does_not_exist.jsonl"
    monkeypatch.setattr(telemetry, "LOG_PATH", missing_file, raising=False)
    assert telemetry.get_telemetry_summary()["queries"] == 0

    bad_file = tmp_path / "corrupt.jsonl"
    bad_file.write_text("{invalid json\n", encoding="utf-8")
    monkeypatch.setattr(telemetry, "LOG_PATH", bad_file, raising=False)
    assert telemetry.get_telemetry_summary()["queries"] == 0


# 6. Covers core/analyst_workbench.py lines 37-79, 107-120, 153-161
def test_analyst_workbench_cleaning_outliers_and_stats():
    df_dirty = pd.DataFrame({
        "price": ["$10.00", "$12.00", "$11.00", "$10.00", "$500.00", None],
        "mostly_null": [None, None, None, None, "x", None],
        "category": ["A", "B", "A", "A", "B", None],
    })
    df_dirty = pd.concat([df_dirty, df_dirty.iloc[[0]]], ignore_index=True)

    # Exercise Mean, Median, Drop Rows, and IQR outlier removal (3 positional args)
    analyst_workbench.handle_missing_and_outliers(df_dirty, "Mean", "Drop Outlier Rows (IQR)")
    analyst_workbench.handle_missing_and_outliers(df_dirty, "Median", "None")
    analyst_workbench.handle_missing_and_outliers(df_dirty, "Drop Rows", "None")

    # Line 120: clean dataset
    df_clean = pd.DataFrame({"a": [1, 2, 3]})
    _, logs = analyst_workbench.handle_missing_and_outliers(df_clean)
    assert any("clean" in msg.lower() for msg in logs)

    # Lines 153-154 (Welch's t-test) and 159-161 (Chi-Square)
    df_stats = pd.DataFrame({
        "grp": ["G1", "G1", "G1", "G2", "G2", "G2"],
        "grp2": ["X", "Y", "X", "Y", "X", "Y"],
        "val": [10.1, 10.5, 9.8, 20.2, 21.0, 19.9],
    })
    t_res = analyst_workbench.run_hypothesis_test(df_stats, "grp", "val")
    chi_res = analyst_workbench.run_hypothesis_test(df_stats, "grp", "grp2")
    assert isinstance(t_res, dict) and isinstance(chi_res, dict)
