import asyncio
import sys
import types
from unittest.mock import MagicMock, AsyncMock, patch
import pytest
import requests
from core import llm_copilot


def test_get_secret_env_streamlit_and_default(monkeypatch):
    monkeypatch.setenv("TEST_KEY_ENV", "from_env")
    assert llm_copilot._get_secret("TEST_KEY_ENV") == "from_env"

    monkeypatch.delenv("TEST_KEY_ENV", raising=False)
    fake_st = types.SimpleNamespace(secrets={"TEST_KEY_ST": "from_streamlit"})
    with patch.dict(sys.modules, {"streamlit": fake_st}):
        assert llm_copilot._get_secret("TEST_KEY_ST") == "from_streamlit"
        assert llm_copilot._get_secret("NON_EXISTENT_KEY", "fallback_val") == "fallback_val"


def test_call_ollama_streaming():
    mock_resp = MagicMock()
    mock_resp.raise_for_status.return_value = None
    mock_resp.iter_lines.return_value = [
        "",
        '{"response": "SELECT ", "done": false}',
        '{"response": "1;", "done": true}',
        '{"response": "ignored_after_done", "done": true}',
    ]
    with patch("core.llm_copilot.requests.post", return_value=mock_resp):
        assert llm_copilot._call_ollama("test prompt", max_tokens=20) == "SELECT 1;"


def test_local_ollama_check(monkeypatch):
    # Replace warm_ollama with the exact def name from line 50 of core/llm_copilot.py
    check_fn = getattr(llm_copilot, "warm_ollama")

    monkeypatch.setenv("GEMINI_API_KEY", "fake_gemini_key")
    monkeypatch.setenv("USE_LOCAL_ONLY", "false")
    assert check_fn() is False

    monkeypatch.setenv("USE_LOCAL_ONLY", "true")
    with patch("core.llm_copilot._call_ollama", return_value="OK"):
        assert check_fn() is True

    with patch("core.llm_copilot._call_ollama", side_effect=RuntimeError("Ollama offline")):
        assert check_fn() is False


def test_sync_ask_llm_fallbacks_sql_and_insights(monkeypatch):
    monkeypatch.setenv("GEMINI_API_KEY", "fake_gemini")
    monkeypatch.setenv("GROQ_API_KEY", "fake_groq")
    monkeypatch.setenv("USE_LOCAL_ONLY", "false")

    groq_ok = MagicMock()
    groq_ok.raise_for_status.return_value = None
    groq_ok.json.return_value = {"choices": [{"message": {"content": "Revenue grew 15% to $120K."}}]}

    # Route by URL instead of counting list items so adding/removing Gemini models never breaks the test
    def _route_post(url, *args, **kwargs):
        if "generativelanguage.googleapis.com" in url:
            raise requests.exceptions.RequestException("Gemini unavailable")
        return groq_ok

    # 1. Gemini fails -> Ollama fails -> Groq succeeds -> summarize_insight
    with patch("core.llm_copilot.requests.post", side_effect=_route_post), \
         patch("core.llm_copilot._call_ollama", side_effect=RuntimeError("no local ollama")):
        insight = llm_copilot.summarize_insight("How is revenue?", "total: 120000")
        assert "120K" in insight

    # 2. All providers fail -> raises RuntimeError
    with patch("core.llm_copilot.requests.post", side_effect=requests.exceptions.RequestException("down")), \
         patch("core.llm_copilot._call_ollama", side_effect=RuntimeError("down")):
        with pytest.raises(RuntimeError, match="Gemini API failed"):
            llm_copilot._ask_llm("test prompt")

    # 3. Local-only mode + sync generate_sql / repair_sql (covers lines 88-91, 101-120)
    monkeypatch.setenv("USE_LOCAL_ONLY", "true")
    with patch("core.llm_copilot._call_ollama", return_value="```sql\nSELECT 1;\n```"):
        assert "SELECT 1" in llm_copilot.generate_sql("Test", "t(id)")
        assert "SELECT 1" in llm_copilot.repair_sql("Test", "t(id)", "SEL 1", "err")

    with patch("core.llm_copilot._call_ollama", side_effect=RuntimeError("offline")):
        with pytest.raises(RuntimeError):
            llm_copilot._ask_llm("test")


def test_async_copilot_pipelines(monkeypatch):
    monkeypatch.setenv("GEMINI_API_KEY", "fake_gemini")
    monkeypatch.setenv("GROQ_API_KEY", "fake_groq")
    monkeypatch.setenv("USE_LOCAL_ONLY", "false")

    async def _run_all():
        gemini_resp = MagicMock()
        gemini_resp.raise_for_status.return_value = None
        gemini_resp.json.return_value = {
            "candidates": [{"content": {"parts": [{"text": "```sql\nSELECT * FROM sales;\n```"}]}}]
        }
        mock_client = AsyncMock()
        mock_client.post.return_value = gemini_resp
        mock_cm = MagicMock()
        mock_cm.__aenter__ = AsyncMock(return_value=mock_client)
        mock_cm.__aexit__ = AsyncMock(return_value=None)

        with patch("core.llm_copilot.httpx.AsyncClient", return_value=mock_cm):
            sql = await llm_copilot.async_generate_sql(
                "Show sales", "sales(id, amount)", history=[{"question": "Hi", "sql": "SELECT 1"}]
            )
            assert "SELECT * FROM sales" in sql

        groq_resp = MagicMock()
        groq_resp.raise_for_status.return_value = None
        groq_resp.json.return_value = {
            "choices": [{"message": {"content": "```sql\nSELECT id FROM sales;\n```"}}]
        }

        async def _async_route(url, *args, **kwargs):
            if "generativelanguage.googleapis.com" in url:
                raise RuntimeError("Gemini async down")
            return groq_resp

        mock_client_fb = AsyncMock()
        mock_client_fb.post.side_effect = _async_route
        mock_cm_fb = MagicMock()
        mock_cm_fb.__aenter__ = AsyncMock(return_value=mock_client_fb)
        mock_cm_fb.__aexit__ = AsyncMock(return_value=None)

        with patch("core.llm_copilot.httpx.AsyncClient", return_value=mock_cm_fb):
            repaired = await llm_copilot.async_repair_sql("Get IDs", "sales(id)", "SEL id", "Syntax error")
            assert "SELECT id FROM sales" in repaired

        mock_client_fail = AsyncMock()
        mock_client_fail.post.side_effect = RuntimeError("network down")
        mock_cm_fail = MagicMock()
        mock_cm_fail.__aenter__ = AsyncMock(return_value=mock_client_fail)
        mock_cm_fail.__aexit__ = AsyncMock(return_value=None)

        with patch("core.llm_copilot.httpx.AsyncClient", return_value=mock_cm_fail), \
             patch("core.llm_copilot._call_ollama", return_value="Sales totaled $500."):
            summary = await llm_copilot.async_summarize_insight("Total?", "500")
            assert summary == "Sales totaled $500."

    asyncio.run(_run_all())
