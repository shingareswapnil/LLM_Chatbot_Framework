"""
validate_answers_v2.py

3-way comparison report:
  1. Actual Answer     — from your chatbot API
  2. Scraped Answer    — generated from raw scraped JSON (mechsoftgroup_com_pages.json)
  3. Chunks Answer     — generated from processed chunks (chunks_no_vectors.json)

This helps identify whether answer gaps are a CHUNK QUALITY problem
or a CODING/RETRIEVAL LOGIC problem.
"""

import json
import os
import re
import time
import requests
from datetime import datetime
from dotenv import load_dotenv
from llm_client import get_client, get_model

load_dotenv()


def _safe_json_loads(raw: str):
    """Parse JSON from LLM output, tolerating unescaped newlines/tabs in strings."""
    text = re.sub(r"```(?:json)?\s*", "", raw).strip().lstrip("﻿")
    try:
        return json.loads(text)
    except json.JSONDecodeError:
        pass
    def _escape_inner(m):
        return (m.group(0)
                .replace("\n", "\\n")
                .replace("\r", "\\r")
                .replace("\t", "\\t"))
    fixed = re.sub(r'"(?:[^"\\]|\\.)*"', _escape_inner, text)
    return json.loads(fixed)

# ── config ────────────────────────────────────────────────────────────────────

SCRAPED_JSON_PATH  = "data/mechsoftgroup_com_pages.json"
CHUNKS_JSON_PATH   = "data/chunks_no_vectors.json"
OUTPUT_REPORT_PATH = "report_v2.html"
OUTPUT_SUMMARY_PATH = "summary_v2.json"

OPENAI_MODEL = get_model(strong=True)

client = get_client()

# Chatbot API config (mirrors run_chatbot.py)
BASE_URL          = os.getenv("CHATBOT_BASE_URL",  "http://68.178.165.24:8027")
SESSION_START_URL = f"{BASE_URL}/api/chatbot/session/start"
CHAT_URL          = f"{BASE_URL}/api/chatbot/chat"
WIDGET_KEY        = os.getenv("WIDGET_KEY",        "csk_9904d8747208084cca81c419cb03bf50")
DOMAIN            = os.getenv("CHATBOT_DOMAIN",    "eoaths.com")
USER_TYPE         = "client"
LLM_PROVIDER      = os.getenv("LLM_PROVIDER",      "openai")

CHAT_HEADERS = {
    "Content-Type":   "application/json",
    "Origin":         "https://eoaths.com",
    "Referer":        "https://eoaths.com/",
    "Sec-Fetch-Site": "cross-site",
    "Sec-Fetch-Mode": "cors",
    "Sec-Fetch-Dest": "empty",
}

# ── load data once at startup ─────────────────────────────────────────────────

def load_scraped_chunks(path: str) -> list[dict]:
    """Flatten pages.json into chunks with chunk_id, heading, text."""
    with open(path, "r", encoding="utf-8") as f:
        data = json.load(f)
    chunks = []
    for page in data.get("pages", []):
        page_id    = page.get("page_id", "")
        url        = page.get("url", "")
        page_title = page.get("title", "")
        for s_idx, section in enumerate(page.get("sections", [])):
            text = (section.get("text") or "").strip()
            if text:
                chunks.append({
                    "chunk_id":   f"{page_id}_s{s_idx}",
                    "page_title": page_title,
                    "url":        url,
                    "heading":    section.get("heading", ""),
                    "text":       text,
                })
            for sub_idx, sub in enumerate(section.get("subsections", [])):
                sub_text = (sub.get("text") or "").strip()
                if sub_text:
                    chunks.append({
                        "chunk_id":   f"{page_id}_s{s_idx}_sub{sub_idx}",
                        "page_title": page_title,
                        "url":        url,
                        "heading":    sub.get("heading", ""),
                        "text":       sub_text,
                    })
    return chunks


def load_processed_chunks(path: str) -> list[dict]:
    """Load chunks_no_vectors.json into a flat list."""
    with open(path, "r", encoding="utf-8") as f:
        data = json.load(f)
    chunks = []
    for item in data:
        content = item.get("content", {})
        meta    = item.get("metadata", {})
        chunks.append({
            "chunk_id":   item.get("chunk_id", ""),
            "page_title": meta.get("page_title", ""),
            "url":        meta.get("source_url", ""),
            "heading":    content.get("heading", ""),
            "text":       content.get("chunk_text", "").strip(),
            "topic":      meta.get("topic", ""),
            "section":    meta.get("section", ""),
        })
    return chunks


print("Loading scraped chunks...")
SCRAPED_CHUNKS = load_scraped_chunks(SCRAPED_JSON_PATH)
print(f"  {len(SCRAPED_CHUNKS)} scraped chunks loaded")

print("Loading processed chunks...")
PROCESSED_CHUNKS = load_processed_chunks(CHUNKS_JSON_PATH)
print(f"  {len(PROCESSED_CHUNKS)} processed chunks loaded")


# ── core functions ────────────────────────────────────────────────────────────

def build_chunk_index(chunks: list[dict]) -> str:
    """Compact index: chunk_id | heading | first 120 chars of text."""
    lines = []
    for c in chunks:
        preview = c["text"][:120].replace("\n", " ")
        lines.append(f'{c["chunk_id"]} | {c["heading"]} | {preview}')
    return "\n".join(lines)


def select_relevant_chunks(question: str, chunks: list[dict]) -> list[dict]:
    """Step 1: LLM picks relevant chunk_ids from the index."""
    index = build_chunk_index(chunks)
    prompt = f"""You are a relevance filter. Given a question and a chunk index, return the chunk_ids that contain information relevant to answering the question.

Question: {question}

Chunk index (format: chunk_id | heading | text preview):
{index}

Rules:
- Select ALL chunks relevant to the question, even partially
- Do NOT select completely unrelated chunks
- Return ONLY a JSON array of chunk_ids, nothing else
- Example: ["p001_s0", "p001_s1_sub2"]
"""
    resp = client.chat.completions.create(
        model=OPENAI_MODEL,
        messages=[{"role": "user", "content": prompt}],
        temperature=0,
        max_tokens=500,
    )
    raw = resp.choices[0].message.content.strip()
    try:
        clean = raw.replace("```json", "").replace("```", "").strip()
        ids = _safe_json_loads(clean)
        if not isinstance(ids, list):
            ids = []
    except Exception:
        ids = []
    id_map = {c["chunk_id"]: c for c in chunks}
    return [id_map[cid] for cid in ids if cid in id_map]


def generate_answer_from_chunks(question: str, selected_chunks: list[dict], label: str) -> str:
    """Step 2: Generate answer from selected chunks."""
    if not selected_chunks:
        return f"[No relevant chunks found in {label}]"

    context_parts = []
    for c in selected_chunks:
        context_parts.append(f"[{c['page_title']} | {c['heading']}]\n{c['text']}")
    context = "\n\n---\n\n".join(context_parts)

    prompt = f"""You are a knowledge base expert. Using ONLY the source content below, write a comprehensive and accurate answer to the question.

Rules:
- Use ONLY information from the provided source content
- Cover ALL relevant points mentioned in the sources
- Be specific — include key details, examples, and differentiators
- Write as a direct answer, do not mention "source" or "chunk"

Question: {question}

Source content:
{context}

Answer:"""

    resp = client.chat.completions.create(
        model=OPENAI_MODEL,
        messages=[{"role": "user", "content": prompt}],
        temperature=0,
        max_tokens=1000,
    )
    return resp.choices[0].message.content.strip()


def get_actual_api_answer(question: str) -> str:
    """Get the real chatbot answer via the chatbot REST API."""
    # Start a fresh session for each question (isolated, no context bleed)
    payload = {
        "widget_key": WIDGET_KEY,
        "domain":     DOMAIN,
        "user_type":  USER_TYPE,
    }
    resp = requests.post(SESSION_START_URL, json=payload, headers=CHAT_HEADERS, timeout=120)
    resp.raise_for_status()
    session_id = resp.json().get("data", {}).get("session_id", "")
    if not session_id:
        raise ValueError(f"No session_id in response: {resp.json()}")

    # Send the question
    chat_payload = {
        "message":    question,
        "widgetKey":  WIDGET_KEY,
        "domain":     DOMAIN,
        "user_type":  USER_TYPE,
        "session_id": session_id,
        "llm":        LLM_PROVIDER,
    }
    chat_resp = requests.post(CHAT_URL, json=chat_payload, headers=CHAT_HEADERS, timeout=120)
    chat_resp.raise_for_status()
    data = chat_resp.json()
    return data.get("data", {}).get("answer", "") or data.get("answer", "")


def score_answer(question: str, expected: str, actual: str) -> dict:
    """Score actual answer against expected using weighted semantic scoring."""
    prompt = f"""You are an expert answer quality evaluator. You evaluate answers based on contextual meaning and concept importance, not keyword matching.

---

## STEP-BY-STEP PROCESS

### STEP 1 — Extract and classify concepts from the Expected Answer

IMPORTANT: Only extract concepts explicitly stated or clearly implied in the Expected Answer. Do NOT infer or add concepts not present in the text.

Classify each as:
- CRITICAL: direct client benefit, unique differentiator, or primary point
- SUPPORTING: examples, statistics, elaborations

### STEP 2 — Contextual match each concept against the Actual Answer

A concept MATCHES if the same idea appears anywhere in any paraphrased form.
A concept is MISSING only if completely absent.

Paraphrase examples:
- "Focus on Growth" = "concentrate on innovations" = "focus on core business" = MATCH
- "Mission-Critical" = "urgent challenges" = "step in when teams fail" = MATCH
- "Algorithm Development" = "advanced algorithm development" = MATCH
- "Study competitors" = "research industry trends and competition" = MATCH
- "MVP misconceptions" = "Minimum Viable Attractive Product" = MATCH
- "Unconventional thinking" = "out-of-the-box thinking" = MATCH

### STEP 3 — Weighted scoring
- Start at 10
- Each CRITICAL concept missed: subtract (6 / total_critical)
- Each SUPPORTING concept missed: subtract (2 / total_supporting)
- +1 if actual adds accurate extra value
- -1 if factually wrong
- -1 if very vague
- Round to nearest whole number, cap at 10

### STEP 4 — Output JSON only

{{
  "step2_matching": [
    {{"concept": "...", "importance": "CRITICAL or SUPPORTING", "matched": true/false, "found_as": "paraphrase or null"}}
  ],
  "step3_scoring": {{
    "total_critical": 0, "matched_critical": 0, "missed_critical": 0,
    "total_supporting": 0, "matched_supporting": 0, "missed_supporting": 0,
    "base_score": 0, "modifiers": 0, "final_score": 0
  }},
  "score": 0,
  "label": "FULL or PARTIAL or FAIL",
  "concepts_missing": [],
  "reasoning": "2-3 sentences",
  "suggested_improvement": "1-2 sentences"
}}

Label: FULL=8+, PARTIAL=4-7, FAIL=0-3

---

Question: {question}
Expected Answer: {expected}
Actual Answer: {actual}"""

    resp = client.chat.completions.create(
        model=OPENAI_MODEL,
        messages=[{"role": "user", "content": prompt}],
        temperature=0,
        max_tokens=1500,
    )
    raw = resp.choices[0].message.content.strip()
    try:
        clean = raw.replace("```json", "").replace("```", "").strip()
        return _safe_json_loads(clean)
    except Exception:
        return {
            "score": 0, "label": "FAIL",
            "concepts_missing": [], "reasoning": raw,
            "suggested_improvement": "", "step2_matching": [],
            "step3_scoring": {}
        }


# ── questions ─────────────────────────────────────────────────────────────────

QUESTIONS = [
    "What are the key reasons to choose Mechsoft for custom software product development?",
    "How does Mechsoft support startups with their technology needs?",
    "What industries does Mechsoft provide custom software development services for?",
    "What kind of support and services does Mechsoft offer to its clients?",
    "What strengths does Mechsoft have in software development?",
]


# ── main pipeline ─────────────────────────────────────────────────────────────

results = []

for i, question in enumerate(QUESTIONS, 1):
    print(f"\n[{i}/{len(QUESTIONS)}] {question}")

    # 1. Actual API answer
    print("  Getting actual API answer...")
    actual_answer = get_actual_api_answer(question)

    # 2. Scraped data answer
    print("  Generating scraped data answer...")
    scraped_selected  = select_relevant_chunks(question, SCRAPED_CHUNKS)
    scraped_answer    = generate_answer_from_chunks(question, scraped_selected, "scraped")
    print(f"  Used {len(scraped_selected)} scraped chunks")

    # 3. Processed chunks answer
    print("  Generating processed chunks answer...")
    chunks_selected   = select_relevant_chunks(question, PROCESSED_CHUNKS)
    chunks_answer     = generate_answer_from_chunks(question, chunks_selected, "processed chunks")
    print(f"  Used {len(chunks_selected)} processed chunks")

    # 4. Score actual vs scraped (scraped = baseline expected)
    print("  Scoring actual vs scraped...")
    score_vs_scraped  = score_answer(question, scraped_answer, actual_answer)

    # 5. Score actual vs chunks
    print("  Scoring actual vs chunks...")
    score_vs_chunks   = score_answer(question, chunks_answer, actual_answer)

    # 6. Score scraped vs chunks (to detect chunk quality issues)
    print("  Scoring scraped vs chunks (quality check)...")
    score_scraped_vs_chunks = score_answer(question, scraped_answer, chunks_answer)

    results.append({
        "question":             question,
        "actual_answer":        actual_answer,
        "scraped_answer":       scraped_answer,
        "chunks_answer":        chunks_answer,
        "scraped_chunks_used":  len(scraped_selected),
        "processed_chunks_used":len(chunks_selected),
        "score_vs_scraped":     score_vs_scraped,
        "score_vs_chunks":      score_vs_chunks,
        "score_scraped_vs_chunks": score_scraped_vs_chunks,
    })

    print(f"  Score vs scraped:  {score_vs_scraped.get('score')}/10 {score_vs_scraped.get('label')}")
    print(f"  Score vs chunks:   {score_vs_chunks.get('score')}/10 {score_vs_chunks.get('label')}")
    print(f"  Chunks quality:    {score_scraped_vs_chunks.get('score')}/10 {score_scraped_vs_chunks.get('label')}")


# ── summary JSON ──────────────────────────────────────────────────────────────

def verdict(score):
    if score >= 8: return "PASS"
    if score >= 4: return "PARTIAL"
    return "FAIL"

summary = {
    "total":          len(results),
    "generated_at":   datetime.now().isoformat(),
    "vs_scraped": {
        "passed":  sum(1 for r in results if verdict(r["score_vs_scraped"].get("score",0)) == "PASS"),
        "partial": sum(1 for r in results if verdict(r["score_vs_scraped"].get("score",0)) == "PARTIAL"),
        "failed":  sum(1 for r in results if verdict(r["score_vs_scraped"].get("score",0)) == "FAIL"),
    },
    "vs_chunks": {
        "passed":  sum(1 for r in results if verdict(r["score_vs_chunks"].get("score",0)) == "PASS"),
        "partial": sum(1 for r in results if verdict(r["score_vs_chunks"].get("score",0)) == "PARTIAL"),
        "failed":  sum(1 for r in results if verdict(r["score_vs_chunks"].get("score",0)) == "FAIL"),
    },
    "chunk_quality": {
        "passed":  sum(1 for r in results if verdict(r["score_scraped_vs_chunks"].get("score",0)) == "PASS"),
        "partial": sum(1 for r in results if verdict(r["score_scraped_vs_chunks"].get("score",0)) == "PARTIAL"),
        "failed":  sum(1 for r in results if verdict(r["score_scraped_vs_chunks"].get("score",0)) == "FAIL"),
    },
}

with open(OUTPUT_SUMMARY_PATH, "w", encoding="utf-8") as f:
    json.dump(summary, f, indent=2)
print(f"\nSummary saved to {OUTPUT_SUMMARY_PATH}")


# ── HTML report ───────────────────────────────────────────────────────────────

def label_badge(label):
    colors = {"PASS": "#1D9E75", "PARTIAL": "#BA7517", "FAIL": "#E24B4A"}
    color = colors.get(label, "#888")
    return f'<span style="background:{color};color:#fff;padding:2px 10px;border-radius:12px;font-size:12px;font-weight:500">{label}</span>'

def missing_html(concepts):
    if not concepts:
        return '<span style="color:#1D9E75;font-size:12px">None — full coverage</span>'
    items = "".join(f'<li>{c}</li>' for c in concepts)
    return f'<ul style="margin:4px 0;padding-left:16px;color:#E24B4A;font-size:12px">{items}</ul>'

html_rows = ""
for i, r in enumerate(results, 1):
    svs = r["score_vs_scraped"]
    svc = r["score_vs_chunks"]
    sqc = r["score_scraped_vs_chunks"]

    # determine root cause
    svs_score = svs.get("score", 0)
    sqc_score = sqc.get("score", 0)
    if sqc_score >= 8:
        root_cause = "🔵 Chunk quality is good — issue is in retrieval/coding logic"
        root_color = "#185FA5"
    elif sqc_score >= 5:
        root_cause = "🟡 Chunk quality is partial — both chunk and logic may need fixing"
        root_color = "#BA7517"
    else:
        root_cause = "🔴 Chunk quality is poor — processed chunks are missing key content"
        root_color = "#E24B4A"

    html_rows += f"""
    <tr>
      <td style="padding:12px;font-weight:500;vertical-align:top;border-bottom:1px solid #eee;min-width:160px">Q{i}: {r['question']}</td>
      <td style="padding:12px;vertical-align:top;border-bottom:1px solid #eee;max-width:280px;font-size:12px;line-height:1.5">{r['actual_answer'][:400]}...</td>
      <td style="padding:12px;vertical-align:top;border-bottom:1px solid #eee;max-width:280px;font-size:12px;line-height:1.5">{r['scraped_answer'][:400]}...</td>
      <td style="padding:12px;vertical-align:top;border-bottom:1px solid #eee;max-width:280px;font-size:12px;line-height:1.5">{r['chunks_answer'][:400]}...</td>
      <td style="padding:12px;vertical-align:top;border-bottom:1px solid #eee;text-align:center">
        {label_badge(verdict(svs_score))}<br>
        <span style="font-size:13px;font-weight:500">{svs_score}/10</span>
      </td>
      <td style="padding:12px;vertical-align:top;border-bottom:1px solid #eee;text-align:center">
        {label_badge(verdict(svc.get('score',0)))}<br>
        <span style="font-size:13px;font-weight:500">{svc.get('score',0)}/10</span>
      </td>
      <td style="padding:12px;vertical-align:top;border-bottom:1px solid #eee;text-align:center">
        {label_badge(verdict(sqc_score))}<br>
        <span style="font-size:13px;font-weight:500">{sqc_score}/10</span>
      </td>
      <td style="padding:12px;vertical-align:top;border-bottom:1px solid #eee;font-size:12px">
        <div style="color:{root_color};font-weight:500;margin-bottom:6px">{root_cause}</div>
        <b>Missing vs scraped:</b> {missing_html(svs.get('concepts_missing',[]))}
        <b>Missing vs chunks:</b> {missing_html(svc.get('concepts_missing',[]))}
        <b>Improvement:</b> <span style="color:#555;font-size:11px">{svs.get('suggested_improvement','')}</span>
      </td>
    </tr>
    """

html = f"""<!DOCTYPE html>
<html>
<head>
  <meta charset="UTF-8">
  <title>3-Way Comparison Report</title>
  <style>
    body {{ font-family: -apple-system, BlinkMacSystemFont, 'Segoe UI', sans-serif; margin: 0; padding: 24px; background: #f9f9f7; color: #222; }}
    h1 {{ font-size: 22px; font-weight: 500; margin-bottom: 4px; }}
    .subtitle {{ color: #888; font-size: 13px; margin-bottom: 24px; }}
    .summary {{ display: flex; gap: 16px; margin-bottom: 28px; flex-wrap: wrap; }}
    .summary-card {{ background: #fff; border: 1px solid #e5e5e0; border-radius: 10px; padding: 16px 20px; min-width: 160px; }}
    .summary-card .val {{ font-size: 28px; font-weight: 500; }}
    .summary-card .lbl {{ font-size: 12px; color: #888; margin-top: 2px; }}
    table {{ width: 100%; border-collapse: collapse; background: #fff; border-radius: 10px; overflow: hidden; box-shadow: 0 1px 4px rgba(0,0,0,0.06); }}
    th {{ background: #1a1a1a; color: #fff; padding: 12px; font-size: 12px; font-weight: 500; text-align: left; }}
    tr:hover td {{ background: #fafaf8; }}
    .legend {{ margin-top: 20px; font-size: 12px; color: #888; }}
  </style>
</head>
<body>
  <h1>3-Way Answer Comparison Report</h1>
  <div class="subtitle">Generated: {datetime.now().strftime('%Y-%m-%d %H:%M')} — {len(results)} questions evaluated</div>

  <div class="summary">
    <div class="summary-card">
      <div class="val" style="color:#1D9E75">{summary['vs_scraped']['passed']}</div>
      <div class="lbl">PASS vs Scraped</div>
    </div>
    <div class="summary-card">
      <div class="val" style="color:#1D9E75">{summary['vs_chunks']['passed']}</div>
      <div class="lbl">PASS vs Chunks</div>
    </div>
    <div class="summary-card">
      <div class="val" style="color:#185FA5">{summary['chunk_quality']['passed']}</div>
      <div class="lbl">Good Chunk Quality</div>
    </div>
    <div class="summary-card">
      <div class="val" style="color:#E24B4A">{summary['chunk_quality']['failed']}</div>
      <div class="lbl">Poor Chunk Quality</div>
    </div>
  </div>

  <table>
    <thead>
      <tr>
        <th>Question</th>
        <th>Actual Answer (API)</th>
        <th>Scraped Data Answer</th>
        <th>Processed Chunks Answer</th>
        <th>Score vs Scraped</th>
        <th>Score vs Chunks</th>
        <th>Chunk Quality Score</th>
        <th>Root Cause & Gaps</th>
      </tr>
    </thead>
    <tbody>
      {html_rows}
    </tbody>
  </table>

  <div class="legend">
    <b>How to read this report:</b><br>
    <b>Score vs Scraped</b> = how well actual API answer covers the raw scraped content<br>
    <b>Score vs Chunks</b> = how well actual API answer covers the processed chunks content<br>
    <b>Chunk Quality Score</b> = how well processed chunks cover the scraped data (diagnostic: is the chunking losing information?)<br>
    <b>Root cause logic:</b> If chunk quality is high but API score is low → retrieval/coding issue. If chunk quality is low → chunking pipeline is losing content.
  </div>
</body>
</html>"""

with open(OUTPUT_REPORT_PATH, "w", encoding="utf-8") as f:
    f.write(html)
print(f"Report saved to {OUTPUT_REPORT_PATH}")
