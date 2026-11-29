from unittest.mock import MagicMock, patch
import core.llm_copilot as llm

def test_extract_and_prompt_helpers():
    mock_resp = MagicMock()
    mock_resp.status_code = 200
    mock_resp.json.return_value = {
        "candidates": [{"content": {"parts": [{"text": "```sql\nSELECT 1\n```"}]}}]
    }
    with patch.object(llm, "_get_secret", side_effect=lambda k, d="": "fake_key" if k == "GEMINI_API_KEY" else d), \
         patch("core.llm_copilot.requests.post", return_value=mock_resp):
        sql = llm.generate_sql("Count rows", "Table: data", history=[{"question": "Hi", "sql": "SELECT 1"}])
        assert sql == "SELECT 1"
        repaired = llm.repair_sql("Count rows", "Table: data", "BAD", "syntax error")
        assert repaired == "SELECT 1"