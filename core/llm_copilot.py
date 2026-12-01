import json
import os
import re
import socket
import requests
import urllib3.util.connection as urllib3_cn
from dotenv import load_dotenv

load_dotenv()
urllib3_cn.allowed_gai_family = lambda: socket.AF_INET

def _get_secret(key: str, default: str = "") -> str:
    val = os.getenv(key, "").strip()
    if val:
        return val
    try:
        import streamlit as st
        if key in st.secrets:
            return str(st.secrets[key]).strip()
    except Exception:
        pass
    return default

def _call_ollama(prompt: str, max_tokens: int = 280) -> str:
    ollama_url = _get_secret("OLLAMA_URL", "http://127.0.0.1:11434/api/generate").replace("localhost", "127.0.0.1")
    model = _get_secret("OLLAMA_MODEL", "llama3.2:3b")
    r = requests.post(
        ollama_url,
        json={
            "model": model,
            "prompt": prompt,
            "stream": True,
            "keep_alive": "30m",
            "options": {"num_predict": max_tokens, "temperature": 0.1},
        },
        stream=True,
        timeout=(5, 180),
    )
    r.raise_for_status()
    chunks = []
    for line in r.iter_lines(decode_unicode=True):
        if not line:
            continue
        data = json.loads(line)
        chunks.append(data.get("response", ""))
        if data.get("done"):
            break
    return "".join(chunks)

def warm_ollama() -> bool:
    if _get_secret("GEMINI_API_KEY") and _get_secret("USE_LOCAL_ONLY", "false").lower() != "true":
        return False
    try:
        _call_ollama("Reply OK.", max_tokens=5)
        return True
    except Exception:
        return False

def _ask_llm(prompt: str) -> str:
    gemini_key = _get_secret("GEMINI_API_KEY")
    use_local = _get_secret("USE_LOCAL_ONLY", "false").lower() == "true"

    if gemini_key and not use_local:
        preferred = _get_secret("GEMINI_MODEL", "gemini-2.5-flash")
        candidates = [preferred] + [m for m in ("gemini-2.5-flash-lite", "gemini-2.5-flash", "gemini-2.0-flash", "gemini-2.0-flash-lite", "gemini-flash-latest") if m != preferred]
        last_err = None
        for model_name in candidates:
            url = f"https://generativelanguage.googleapis.com/v1beta/models/{model_name}:generateContent"
            try:
                r = requests.post(url, headers={"Content-Type": "application/json", "x-goog-api-key": gemini_key}, json={"contents": [{"parts": [{"text": prompt}]}]}, timeout=(5, 25))
                r.raise_for_status()
                return r.json()["candidates"][0]["content"]["parts"][0]["text"]
            except requests.exceptions.RequestException as err:
                last_err = f"{model_name}: {err}"
        try:
            return _call_ollama(prompt)
        except Exception:
            groq_key = _get_secret("GROQ_API_KEY", "")
        if groq_key:
            try:
                gr = requests.post("https://api.groq.com/openai/v1/chat/completions", headers={"Authorization": f"Bearer {groq_key}", "Content-Type": "application/json"}, json={"model": "openai/gpt-oss-120b", "messages": [{"role": "user", "content": prompt}]}, timeout=(5, 25))
                gr.raise_for_status()
                return gr.json()["choices"][0]["message"]["content"]
            except Exception as gerr:
                last_err = f"{last_err} | groq: {gerr}"
        raise RuntimeError(f"Gemini API failed ({last_err}). Check GEMINI_API_KEY or GROQ_API_KEY in Streamlit Secrets.")

    try:
        return _call_ollama(prompt)
    except Exception as err:
        raise RuntimeError(
            "No GEMINI_API_KEY found in Streamlit Secrets, and local Ollama is unreachable. "
            "Add GEMINI_API_KEY in Streamlit Cloud Settings -> Secrets."
        ) from err

def _extract_sql(raw: str) -> str:
    m = re.search(r"```sql\s*(.*?)\s*```", raw, re.DOTALL | re.IGNORECASE)
    return (m.group(1) if m else raw).strip().strip("`")

def generate_sql(question: str, schema: str, history: list[dict] | None = None) -> str:
    ctx = ""
    if history:
        recent = history[-3:]
        ctx = "Previous conversation:\n" + "\n".join(
            f"- Q: {h['question']} | SQL: {h.get('sql', '')}" for h in recent
        ) + "\n\n"
    prompt = (
        f"You are a DuckDB SQL expert. Available schema:\n{schema}\n\n{ctx}"
        f"Write ONE valid DuckDB SELECT query to answer: {question}\n"
        "Return ONLY the SQL query inside ```sql ... ``` with no explanation."
    )
    return _extract_sql(_ask_llm(prompt))

def repair_sql(question: str, schema: str, bad_sql: str, error_msg: str) -> str:
    prompt = (
        f"Fix this DuckDB SQL query.\nSchema:\n{schema}\n"
        f"Question: {question}\nBroken SQL: {bad_sql}\nError: {error_msg}\n"
        "Return ONLY the corrected SQL inside ```sql ... ```."
    )
    return _extract_sql(_ask_llm(prompt))

def summarize_insight(question: str, df_preview: str) -> str:
    prompt = (
        f"User question: {question}\nSQL query result:\n{df_preview}\n\n"
        "Give a concise 2-3 sentence business insight with exact numbers from the result."
    )
    return _ask_llm(prompt).strip()


import httpx

async def _async_ask_llm(prompt: str) -> str:
    gemini_key = _get_secret("GEMINI_API_KEY")
    groq_key = _get_secret("GROQ_API_KEY")
    use_local = _get_secret("USE_LOCAL_ONLY", "false").lower() == "true"
    errors = []

    async with httpx.AsyncClient() as client:
        if gemini_key and not use_local:
            preferred = _get_secret("GEMINI_MODEL", "gemini-2.5-flash")
            candidates = [preferred] + [m for m in ("gemini-2.5-flash", "gemini-2.5-flash-lite", "gemini-2.0-flash") if m != preferred]
            for model_name in candidates:
                url = f"https://generativelanguage.googleapis.com/v1beta/models/{model_name}:generateContent"
                try:
                    r = await client.post(
                        url,
                        headers={"x-goog-api-key": gemini_key},
                        json={"contents": [{"parts": [{"text": prompt}]}]},
                        timeout=20.0,
                    )
                    r.raise_for_status()
                    return r.json()["candidates"][0]["content"]["parts"][0]["text"]
                except Exception as err:
                    errors.append(f"{model_name}: {err}")

        if groq_key and not use_local:
            try:
                r = await client.post(
                    "https://api.groq.com/openai/v1/chat/completions",
                    headers={"Authorization": f"Bearer {groq_key}"},
                    json={"model": "llama-3.1-8b-instant", "messages": [{"role": "user", "content": prompt}], "temperature": 0.1},
                    timeout=30.0,
                )
                r.raise_for_status()
                return r.json()["choices"][0]["message"]["content"]
            except Exception as err:
                errors.append(f"groq: {err}")

    return _call_ollama(prompt)

async def async_generate_sql(question: str, schema: str, history: list[dict] | None = None) -> str:
    ctx = ""
    if history:
        ctx = "Previous conversation:\n" + "\n".join(f"- Q: {h['question']} | SQL: {h.get('sql', '')}" for h in history[-3:]) + "\n\n"
    prompt = (
        f"You are a DuckDB SQL expert. Available schema:\n{schema}\n\n{ctx}"
        f"Write ONE valid DuckDB SELECT query to answer: {question}\n"
        "Return ONLY the SQL query inside ```sql ... ``` with no explanation."
    )
    return _extract_sql(await _async_ask_llm(prompt))

async def async_repair_sql(question: str, schema: str, bad_sql: str, error_msg: str) -> str:
    prompt = (
        f"Fix this DuckDB SQL query.\nSchema:\n{schema}\n"
        f"Question: {question}\nBroken SQL: {bad_sql}\nError: {error_msg}\n"
        "Return ONLY the corrected SQL inside ```sql ... ```."
    )
    return _extract_sql(await _async_ask_llm(prompt))

async def async_summarize_insight(question: str, df_preview: str) -> str:
    prompt = (
        f"User question: {question}\nSQL query result:\n{df_preview}\n\n"
        "Give a concise 2-3 sentence business insight with exact numbers from the result."
    )
    return (await _async_ask_llm(prompt)).strip()

import httpx

async def _async_ask_llm(prompt: str) -> str:
    gemini_key = _get_secret("GEMINI_API_KEY")
    groq_key = _get_secret("GROQ_API_KEY")
    use_local = _get_secret("USE_LOCAL_ONLY", "false").lower() == "true"
    errors = []

    async with httpx.AsyncClient() as client:
        if gemini_key and not use_local:
            preferred = _get_secret("GEMINI_MODEL", "gemini-2.5-flash")
            candidates = [preferred] + [m for m in ("gemini-2.5-flash", "gemini-2.5-flash-lite", "gemini-3.8-flash") if m != preferred]
            for model_name in candidates:
                url = f"https://generativelanguage.googleapis.com/v1beta/models/{model_name}:generateContent"
                try:
                    r = await client.post(
                        url,
                        headers={"x-goog-api-key": gemini_key},
                        json={"contents": [{"parts": [{"text": prompt}]}]},
                        timeout=20.0,
                    )
                    r.raise_for_status()
                    return r.json()["candidates"][0]["content"]["parts"][0]["text"]
                except Exception as err:
                    errors.append(f"{model_name}: {err}")

        if groq_key and not use_local:
            try:
                r = await client.post(
                    "https://api.groq.com/openai/v1/chat/completions",
                    headers={"Authorization": f"Bearer {groq_key}"},
                    json={"model": "llama-3.1-8b-instant", "messages": [{"role": "user", "content": prompt}], "temperature": 0.1},
                    timeout=30.0,
                )
                r.raise_for_status()
                return r.json()["choices"][0]["message"]["content"]
            except Exception as err:
                errors.append(f"groq: {err}")

    return _call_ollama(prompt)

async def async_generate_sql(question: str, schema: str, history: list[dict] | None = None) -> str:
    ctx = ""
    if history:
        ctx = "Previous conversation:\n" + "\n".join(f"- Q: {h['question']} | SQL: {h.get('sql', '')}" for h in history[-3:]) + "\n\n"
    prompt = (
        f"You are a DuckDB SQL expert. Available schema:\n{schema}\n\n{ctx}"
        f"Write ONE valid DuckDB SELECT query to answer: {question}\n"
        "Return ONLY the SQL query inside ```sql ... ``` with no explanation."
    )
    return _extract_sql(await _async_ask_llm(prompt))

async def async_repair_sql(question: str, schema: str, bad_sql: str, error_msg: str) -> str:
    prompt = (
        f"Fix this DuckDB SQL query.\nSchema:\n{schema}\n"
        f"Question: {question}\nBroken SQL: {bad_sql}\nError: {error_msg}\n"
        "Return ONLY the corrected SQL inside ```sql ... ```."
    )
    return _extract_sql(await _async_ask_llm(prompt))

async def async_summarize_insight(question: str, df_preview: str) -> str:
    prompt = (
        f"User question: {question}\nSQL query result:\n{df_preview}\n\n"
        "Give a concise 2-3 sentence business insight with exact numbers from the result."
    )
    return (await _async_ask_llm(prompt)).strip()
