"""
run_multi_provider.py
Sends the 5 static questions to the chatbot API once for each configured
LLM provider and merges all responses into data/chatbot_responses.json.

Configure providers via .env:
  CHATBOT_PROVIDERS=openai,kimi,deepseek

Each output record gains a "provider" field so the report can show
per-provider comparison.

Usage:
  python run_multi_provider.py
  CHATBOT_PROVIDERS=openai,kimi python run_multi_provider.py
"""

import json
import os
import time

import requests
from dotenv import load_dotenv

load_dotenv()

STATIC_QUESTIONS_PATH = "data/static_questions.json"
OUTPUT_PATH           = "data/chatbot_responses.json"
REQUEST_DELAY         = 1.0   # seconds between calls

BASE_URL          = os.getenv("CHATBOT_BASE_URL", "http://68.178.165.24:8027")
SESSION_START_URL = f"{BASE_URL}/api/chatbot/session/start"
CHAT_URL          = f"{BASE_URL}/api/chatbot/chat"
WIDGET_KEY        = os.getenv("WIDGET_KEY",       "csk_9904d8747208084cca81c419cb03bf50")
DOMAIN            = os.getenv("CHATBOT_DOMAIN",   "eoaths.com")
USER_TYPE         = "client"

CHAT_HEADERS = {
    "Content-Type":   "application/json",
    "Origin":         "https://eoaths.com",
    "Referer":        "https://eoaths.com/",
    "Sec-Fetch-Site": "cross-site",
    "Sec-Fetch-Mode": "cors",
    "Sec-Fetch-Dest": "empty",
}


def _get_providers() -> list[str]:
    raw = os.getenv("CHATBOT_PROVIDERS", "").strip()
    if raw:
        return [p.strip() for p in raw.split(",") if p.strip()]
    return [os.getenv("LLM_PROVIDER", "openai")]


def start_session() -> str:
    payload = {"widget_key": WIDGET_KEY, "domain": DOMAIN, "user_type": USER_TYPE}
    resp = requests.post(SESSION_START_URL, json=payload, headers=CHAT_HEADERS, timeout=120)
    resp.raise_for_status()
    data = resp.json()
    session_id = data.get("data", {}).get("session_id", "")
    if not session_id:
        raise ValueError(f"No session_id in response: {data}")
    return session_id


def ask_question(question: str, session_id: str, provider: str) -> dict:
    payload = {
        "message":    question,
        "widgetKey":  WIDGET_KEY,
        "domain":     DOMAIN,
        "user_type":  USER_TYPE,
        "session_id": session_id,
        "llm":        provider,
    }
    try:
        resp = requests.post(CHAT_URL, json=payload, headers=CHAT_HEADERS, timeout=120)
        resp.raise_for_status()
        data            = resp.json()
        answer          = data.get("data", {}).get("answer", "") or data.get("answer", "")
        conversation_id = data.get("data", {}).get("conversation_id", "")
        return {
            "answer":          answer,
            "conversation_id": conversation_id,
            "sources":         data.get("data", {}).get("sources", []),
            "status":          "success",
        }
    except requests.exceptions.Timeout:
        return {"answer": "", "conversation_id": "", "sources": [], "status": "timeout"}
    except requests.exceptions.RequestException as e:
        return {"answer": "", "conversation_id": "", "sources": [], "status": f"error: {e}"}


def main():
    print("📋 Loading static questions...")
    with open(STATIC_QUESTIONS_PATH, "r", encoding="utf-8") as f:
        questions = json.load(f)
    print(f"   {len(questions)} questions loaded")

    providers = _get_providers()
    total_calls = len(providers) * len(questions)
    print(f"\n🔌 Providers : {', '.join(providers)}")
    print(f"   Questions  : {len(questions)}")
    print(f"   Total calls: {total_calls}\n")

    results = []

    for provider in providers:
        print(f"\n{'─'*50}")
        print(f"  Provider: {provider.upper()}")
        print(f"{'─'*50}")
        for i, q in enumerate(questions):
            question = q["question"]
            print(f"  [{i+1}/{len(questions)}] {question[:65]}...")
            try:
                session_id = start_session()
                print(f"   Session: {session_id}")
            except Exception as e:
                print(f"   ⚠️  Session start failed: {e}")
                results.append({
                    **q,
                    "provider":         provider,
                    "answer":           "",
                    "conversation_id":  "",
                    "sources":          [],
                    "status":           f"error: {e}",
                })
                continue

            response = ask_question(question, session_id, provider)
            results.append({**q, "provider": provider, **response})

            status  = response["status"]
            preview = response["answer"][:90] if response["answer"] else "(empty)"
            print(f"   [{status}] {preview}...")
            time.sleep(REQUEST_DELAY)

    success = sum(1 for r in results if r["status"] == "success")
    failed  = sum(1 for r in results if "error" in r.get("status", ""))
    timeout = sum(1 for r in results if r["status"] == "timeout")

    print(f"\n{'='*50}")
    print(f"📊 Summary:")
    print(f"   Total   : {len(results)}")
    print(f"   Success : {success}")
    print(f"   Failed  : {failed}")
    print(f"   Timeout : {timeout}")

    os.makedirs("data", exist_ok=True)
    with open(OUTPUT_PATH, "w", encoding="utf-8") as f:
        json.dump(results, f, indent=2, ensure_ascii=False)

    print(f"\n✅ Responses saved to {OUTPUT_PATH}")


if __name__ == "__main__":
    main()
