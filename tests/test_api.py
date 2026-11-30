from unittest.mock import AsyncMock, patch
from fastapi.testclient import TestClient
import pytest
from api import app
from core.sql_engine import load_dataframe, run_sql

client = TestClient(app)

def test_health_endpoint():
    r = client.get("/health")
    assert r.status_code == 200
    assert r.json()["status"] == "ok"

def test_profile_endpoint():
    r = client.get("/profile")
    assert r.status_code == 200
    assert r.json()["rows"] > 0

def test_query_endpoint_with_mocked_llm():
    with patch("api.async_generate_sql", new_callable=AsyncMock, return_value="SELECT region, SUM(revenue) AS rev FROM data GROUP BY region"), \
         patch("api.async_summarize_insight", new_callable=AsyncMock, return_value="North leads total revenue."):
        r = client.post("/query", json={"question": "Total revenue by region"})
    assert r.status_code == 200
    assert len(r.json()["rows"]) == 4

def test_blocks_duckdb_file_exfiltration():
    df = load_dataframe("data/sample_sales.csv")
    with pytest.raises(ValueError):
        run_sql(df, "SELECT * FROM read_csv('secret.csv')")

def test_blocks_path_traversal():
    r = client.get("/profile?dataset_path=../app.py")
    assert r.status_code == 400

def test_jwt_auth_and_rbac(monkeypatch):
    monkeypatch.setenv("BIC_REQUIRE_AUTH", "true")
    assert client.get("/admin/telemetry").status_code == 401

    viewer_tok = client.post("/token", json={"username": "u1", "role": "viewer"}).json()["access_token"]
    assert client.get("/admin/telemetry", headers={"Authorization": f"Bearer {viewer_tok}"}).status_code == 403

    admin_tok = client.post("/token", json={"username": "a1", "role": "admin"}).json()["access_token"]
    assert client.get("/admin/telemetry", headers={"Authorization": f"Bearer {admin_tok}"}).status_code == 200
def test_history_endpoint():
    assert client.get("/history").status_code == 200

def test_jwt_secret_minimum_length_guard(monkeypatch):
    import pytest
    from core.auth import create_access_token

    monkeypatch.setenv("BIC_JWT_SECRET", "too-short-secret")
    with pytest.raises(ValueError, match="at least 32 bytes"):
        create_access_token("alice")
