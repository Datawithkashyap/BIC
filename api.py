import os
import time
import pandas as pd
from fastapi import Depends, FastAPI, HTTPException, Request
from pydantic import BaseModel
from slowapi import Limiter, _rate_limit_exceeded_handler
from slowapi.errors import RateLimitExceeded
from slowapi.util import get_remote_address
from core.auth import create_access_token, require_role
from core.sql_engine import load_dataframe, get_schema_summary, run_sql
from core.llm_copilot import async_generate_sql, async_repair_sql, async_summarize_insight
from core.storage import get_recent_queries, save_query_record
from core.analyst_workbench import profile_dataset
from core.telemetry import get_telemetry_summary, log_query_event

limiter = Limiter(key_func=get_remote_address)
app = FastAPI(title="BIC Analytics API", version="1.1.0")
app.state.limiter = limiter
app.add_exception_handler(RateLimitExceeded, _rate_limit_exceeded_handler)

class QueryRequest(BaseModel):
    question: str
    dataset_path: str = "data/sample_sales.csv"

class TokenRequest(BaseModel):
    username: str
    role: str = "viewer"

def _safe_data_path(dataset_path: str) -> str:
    base_dir = os.path.abspath("data")
    target = os.path.abspath(dataset_path)
    if not target.startswith(base_dir + os.sep):
        raise HTTPException(status_code=400, detail="dataset_path must reside inside data/")
    return target

def _df_to_json_records(df: pd.DataFrame) -> list[dict]:
    clean = df.astype(object).where(df.notna(), None)
    return clean.to_dict(orient="records")

@app.get("/health")
def health():
    return {"status": "ok", "service": "BIC Analytics API"}

@app.post("/token")
def issue_token(req: TokenRequest):
    if req.role not in ("admin", "viewer"):
        raise HTTPException(status_code=400, detail="Role must be 'admin' or 'viewer'")
    return {"access_token": create_access_token(req.username, req.role), "token_type": "bearer"}

@app.post("/query")
@limiter.limit("30/minute")
async def query_data(request: Request, req: QueryRequest, user: dict = Depends(require_role("admin", "viewer"))):
    t0 = time.perf_counter()
    repaired = False
    try:
        safe_path = _safe_data_path(req.dataset_path)
        df = load_dataframe(safe_path)
        schema = get_schema_summary(df)
        sql = await async_generate_sql(req.question, schema)
        try:
            res = run_sql(df, sql)
        except Exception as err:
            repaired = True
            sql = await async_repair_sql(req.question, schema, sql, str(err))
            res = run_sql(df, sql)
        insight = await async_summarize_insight(req.question, res.head(15).to_string(index=False))
        dt = round(time.perf_counter() - t0, 3)
        log_query_event(req.question, dt, repaired, True)
        save_query_record(req.question, sql, dt, repaired)
        save_query_record(req.question, sql, dt, repaired)
        return {
            "question": req.question,
            "sql": sql,
            "repaired": repaired,
            "latency_s": dt,
            "rows": _df_to_json_records(res),
            "insight": insight,
        }
    except HTTPException:
        raise
    except Exception as exc:
        dt = round(time.perf_counter() - t0, 3)
        log_query_event(req.question, dt, repaired, False, str(exc))
        raise HTTPException(status_code=400, detail=str(exc))

@app.get("/profile")
@limiter.limit("30/minute")
def profile(request: Request, dataset_path: str = "data/sample_sales.csv", user: dict = Depends(require_role("admin", "viewer"))):
    safe_path = _safe_data_path(dataset_path)
    df = load_dataframe(safe_path)
    prof = profile_dataset(df)
    return {"rows": len(df), "columns": _df_to_json_records(prof)}

@app.get("/admin/telemetry")
def admin_telemetry(user: dict = Depends(require_role("admin"))):
    return get_telemetry_summary()
@app.get("/history")
def history(user: dict = Depends(require_role("admin", "viewer"))):
    return {"items": get_recent_queries()}

