"""
run_chatbot.py
Sends generated questions to the chatbot and collects responses.
Supports: REST API mode OR Playwright browser automation mode.
Output saved to data/chatbot_responses.json
"""

import json
import os
import time
import requests
from dotenv import load_dotenv

load_dotenv()

# ── Config ────────────────────────────────────────────────────────────────────
MODE              = os.getenv("CHATBOT_MODE", "api")
REQUEST_DELAY     = 1.0                                   # seconds between requests
# When True, start a fresh session for every question so prior answers don't
# bleed into context and skew results. Set CHATBOT_FRESH_SESSION=false to reuse
# one session (faster but less isolated).
FRESH_SESSION     = os.getenv("CHATBOT_FRESH_SESSION", "true").lower() != "false"
INPUT_PATH        = "data/generated_questions.json"
OUTPUT_PATH       = "data/chatbot_responses.json"

# Chatbot API config
BASE_URL          = os.getenv("CHATBOT_BASE_URL",  "http://68.178.165.24:8027")
SESSION_START_URL = f"{BASE_URL}/api/chatbot/session/start"
CHAT_URL          = f"{BASE_URL}/api/chatbot/chat"
WIDGET_KEY        = os.getenv("WIDGET_KEY",        "csk_9904d8747208084cca81c419cb03bf50")
DOMAIN            = os.getenv("CHATBOT_DOMAIN",    "eoaths.com")
USER_TYPE         = "client"
LLM_PROVIDER      = os.getenv("LLM_PROVIDER",      "groq")

# Headers matching the chatbot's expected origin
CHAT_HEADERS = {
    "Content-Type":   "application/json",
    "Origin":         "https://eoaths.com",
    "Referer":        "https://eoaths.com/",
    "Sec-Fetch-Site": "cross-site",
    "Sec-Fetch-Mode": "cors",
    "Sec-Fetch-Dest": "empty",
}

# Browser mode config (Playwright)
CHATBOT_PAGE_URL  = os.getenv("CHATBOT_PAGE_URL", "http://localhost:3000")
INPUT_SELECTOR    = os.getenv("INPUT_SELECTOR",  "input[placeholder*='message']")
SEND_SELECTOR     = os.getenv("SEND_SELECTOR",   "button[type='submit']")
ANSWER_SELECTOR   = os.getenv("ANSWER_SELECTOR", ".bot-message:last-child")


# ── Session Management ────────────────────────────────────────────────────────

def start_session() -> str:
    """Call session/start to get a fresh session_id."""
    payload = {
        "widget_key": WIDGET_KEY,
        "domain":     DOMAIN,
        "user_type":  USER_TYPE,
    }
    resp = requests.post(SESSION_START_URL, json=payload, headers=CHAT_HEADERS, timeout=120)
    resp.raise_for_status()
    data = resp.json()
    session_id = data.get("data", {}).get("session_id", "")
    if not session_id:
        raise ValueError(f"No session_id in response: {data}")
    print(f"   Session started: {session_id}")
    return session_id


# ── API Mode ──────────────────────────────────────────────────────────────────

def ask_via_api(question: str, session_id: str) -> dict:
    """Send question to chatbot API."""
    payload = {
        "message":    question,
        "widgetKey":  WIDGET_KEY,
        "domain":     DOMAIN,
        "user_type":  USER_TYPE,
        "session_id": session_id,
        "llm":        LLM_PROVIDER,
    }

    try:
        resp = requests.post(CHAT_URL, json=payload, headers=CHAT_HEADERS, timeout=120)
        resp.raise_for_status()
        data = resp.json()

        answer = data.get("data", {}).get("answer", "") or data.get("answer", "")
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
        return {"answer": "", "conversation_id": "", "sources": [], "status": f"error: {str(e)}"}


# ── Browser Mode (Playwright) ─────────────────────────────────────────────────

def ask_via_browser(question: str, page) -> dict:
    """Send question using Playwright browser automation."""
    try:
        page.fill(INPUT_SELECTOR, "")
        page.fill(INPUT_SELECTOR, question)
        page.click(SEND_SELECTOR)
        page.wait_for_selector(ANSWER_SELECTOR, timeout=15000)
        time.sleep(2)
        answer = page.inner_text(ANSWER_SELECTOR)
        return {"answer": answer.strip(), "sources": [], "status": "success"}
    except Exception as e:
        return {"answer": "", "sources": [], "status": f"error: {str(e)}"}


def run_browser_mode(questions: list) -> list:
    """Run all questions through browser automation."""
    from playwright.sync_api import sync_playwright

    results = []
    with sync_playwright() as p:
        browser = p.chromium.launch(headless=True)
        page    = browser.new_page()
        page.goto(CHATBOT_PAGE_URL)
        time.sleep(2)

        for i, q in enumerate(questions):
            print(f"  [{i+1}/{len(questions)}] {q['question'][:60]}...")
            response = ask_via_browser(q["question"], page)
            results.append({**q, **response})
            time.sleep(REQUEST_DELAY)

        browser.close()
    return results


# ── API Mode Runner ───────────────────────────────────────────────────────────

def run_api_mode(questions: list) -> list:
    """Send all questions via API.

    When FRESH_SESSION=true (default), starts a new session per question so
    prior answers cannot contaminate the chatbot's context window. When false,
    reuses one session (faster but less isolated).
    """
    if FRESH_SESSION:
        print("\n🔑 Fresh-session mode: new session per question")
    else:
        print("\n🔑 Shared-session mode: starting one session for all questions...")

    shared_session_id = None
    if not FRESH_SESSION:
        shared_session_id = start_session()

    results = []
    for i, q in enumerate(questions):
        print(f"  [{i+1}/{len(questions)}] {q['question'][:60]}...")
        if FRESH_SESSION:
            try:
                session_id = start_session()
            except Exception as e:
                print(f"    ⚠️  Session start failed: {e}")
                results.append({**q, "answer": "", "conversation_id": "", "sources": [], "status": f"error: {e}"})
                continue
        else:
            session_id = shared_session_id
        response = ask_via_api(q["question"], session_id)
        results.append({**q, **response})
        time.sleep(REQUEST_DELAY)
    return results


# ── Mock Mode (for testing without a real chatbot) ────────────────────────────

def run_mock_mode(questions: list) -> list:
    print("  ⚠️  Running in MOCK mode — using fake chatbot responses")
    results = []
    for q in questions:
        mock_answer = f"[MOCK] This is a simulated answer for: {q['question']}"
        results.append({**q, "answer": mock_answer, "sources": [], "status": "mock"})
    return results


# ── Main ──────────────────────────────────────────────────────────────────────

def main():
    print("\n📋 Loading questions...")
    with open(INPUT_PATH, "r", encoding="utf-8") as f:
        questions = json.load(f)

    print(f"   {len(questions)} questions loaded")
    print(f"\n🤖 Sending questions to chatbot (mode: {MODE})...")

    if MODE == "api":
        results = run_api_mode(questions)
    elif MODE == "browser":
        results = run_browser_mode(questions)
    elif MODE == "mock":
        results = run_mock_mode(questions)
    else:
        raise ValueError(f"Unknown mode: {MODE}. Use 'api', 'browser', or 'mock'")

    success = sum(1 for r in results if r["status"] == "success" or r["status"] == "mock")
    failed  = sum(1 for r in results if "error" in r.get("status", ""))
    timeout = sum(1 for r in results if r["status"] == "timeout")

    print(f"\n📊 Summary:")
    print(f"   Total    : {len(results)}")
    print(f"   Success  : {success}")
    print(f"   Failed   : {failed}")
    print(f"   Timeout  : {timeout}")

    with open(OUTPUT_PATH, "w", encoding="utf-8") as f:
        json.dump(results, f, indent=2, ensure_ascii=False)

    print(f"\n✅ Responses saved to {OUTPUT_PATH}")


if __name__ == "__main__":
    main()
