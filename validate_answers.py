"""
validate_answers.py
Validates chatbot answers against expected answers generated from two sources:
  - mechsoftgroup_com_pages.json  (raw scraped data)
  - chunks_no_vectors.json        (processed pipeline chunks)

For each question, two expected answers are generated and the actual API
answer is scored against both. The chunk quality score measures how much
information is preserved through the chunking pipeline.

Output:
  data/validation_results.json
  data/summary.json
  data/validation_report.html
"""

import json
import os
import re

from dotenv import load_dotenv


def _fix_json_strings(s: str) -> str:
    """Walk char-by-char and escape bare control chars inside JSON strings.

    Regex approaches fail when the string value itself contains quotes or spans
    many lines (common with Kimi / DeepSeek outputs).
    """
    out = []
    in_str = False
    skip_next = False
    for ch in s:
        if skip_next:           # character after a backslash — keep as-is
            out.append(ch)
            skip_next = False
        elif ch == "\\" and in_str:
            out.append(ch)
            skip_next = True
        elif ch == '"':
            in_str = not in_str
            out.append(ch)
        elif in_str and ch == "\n":
            out.append("\\n")
        elif in_str and ch == "\r":
            out.append("\\r")
        elif in_str and ch == "\t":
            out.append("\\t")
        else:
            out.append(ch)
    return "".join(out)


def _safe_json_loads(raw: str):
    """Parse JSON from LLM output, tolerating unescaped newlines/tabs in strings."""
    # Strip markdown fences and BOM
    text = re.sub(r"```(?:json)?", "", raw).strip().lstrip("﻿").strip("`").strip()
    try:
        return json.loads(text)
    except json.JSONDecodeError:
        pass
    # Fix bare control characters inside quoted string values
    try:
        return json.loads(_fix_json_strings(text))
    except json.JSONDecodeError:
        pass
    # Last resort: old regex approach (handles simpler cases)
    def _escape_inner(m):
        return (m.group(0)
                .replace("\n", "\\n")
                .replace("\r", "\\r")
                .replace("\t", "\\t"))
    fixed = re.sub(r'"(?:[^"\\]|\\.)*"', _escape_inner, text)
    return json.loads(fixed)

from generate_expected_answer import extract_all_chunks, generate_expected_answer
from llm_client import get_client, get_model, get_embed_client, EMBED_MODEL, call_with_retry

load_dotenv()

# ── Config ────────────────────────────────────────────────────────────────────
MODEL                = get_model()
SIMILARITY_THRESHOLD = 0.50
INPUT_PATH           = "data/chatbot_responses.json"
OUTPUT_PATH          = "data/validation_results.json"
SUMMARY_PATH         = "data/summary.json"
REPORT_PATH          = "data/validation_report.html"
SCRAPED_PATH         = "data/mechsoftgroup_com_pages.json"
CHUNKS_PATH          = "data/chunks_no_vectors.json"

client       = get_client()       # for chat completions
embed_client = get_embed_client() # for embeddings (OpenAI only; None if key absent)


# ── Load both data sources ONCE ───────────────────────────────────────────────

def extract_chunks_from_processed(json_path: str) -> list[dict]:
    """
    Load chunks_no_vectors.json (flat list of 690 items) into the standard
    chunk dict format expected by generate_expected_answer.
    """
    with open(json_path, "r", encoding="utf-8") as f:
        data = json.load(f)
    chunks = []
    for item in data:
        content  = item.get("content", {})
        metadata = item.get("metadata", {})
        text     = (content.get("chunk_text") or "").strip()
        if text:
            chunks.append({
                "chunk_id":   item.get("chunk_id", ""),
                "page_id":    item.get("page_id", ""),
                "url":        metadata.get("source_url", ""),
                "page_title": metadata.get("page_title", ""),
                "heading":    content.get("heading", ""),
                "text":       text,
            })
    return chunks


print("📂 Loading scraped data chunks...")
ALL_CHUNKS_SCRAPED = extract_all_chunks(SCRAPED_PATH)
print(f"   {len(ALL_CHUNKS_SCRAPED)} scraped chunks loaded")

print("📂 Loading processed pipeline chunks...")
ALL_CHUNKS_PROCESSED = extract_chunks_from_processed(CHUNKS_PATH)
print(f"   {len(ALL_CHUNKS_PROCESSED)} processed chunks loaded\n")


# ── Method 1: Semantic Similarity ─────────────────────────────────────────────

def semantic_score(expected: str, actual: str) -> float:
    if not expected or not actual:
        return 0.0
    if embed_client is None:
        return 0.0  # embeddings unavailable for this provider config
    resp = embed_client.embeddings.create(
        model=EMBED_MODEL,
        input=[expected, actual],
    )
    e1 = resp.data[0].embedding
    e2 = resp.data[1].embedding
    dot   = sum(a * b for a, b in zip(e1, e2))
    norm1 = sum(a * a for a in e1) ** 0.5
    norm2 = sum(b * b for b in e2) ** 0.5
    return round(dot / (norm1 * norm2), 4) if norm1 and norm2 else 0.0


# ── Method 2: LLM-as-Judge ───────────────────────────────────────────────────

_MAX_JUDGE_CHARS = 6000  # ~1 500 tokens each; keeps total well under 32 768 limit

def _trunc(text: str, max_chars: int = _MAX_JUDGE_CHARS) -> str:
    if len(text) <= max_chars:
        return text
    return text[:max_chars] + "\n...[truncated]"


def llm_judge(question: str, expected: str, actual: str) -> dict:
    expected = _trunc(expected)
    actual   = _trunc(actual)
    prompt = f"""You are an expert answer quality evaluator. You evaluate answers based on contextual meaning and concept importance, not keyword matching.

---

## STEP-BY-STEP PROCESS (follow all steps in order)

### STEP 1 — Extract and classify concepts from the Expected Answer

Read the Expected Answer carefully. For each key concept:
- Write it as a short phrase (5 words or less)
- Classify it as one of:
  - CRITICAL — core value proposition, unique differentiator, or primary benefit to the client
  - SUPPORTING — additional detail, example, or secondary point

Rules for classifying as CRITICAL:
- Any concept describing a direct benefit to the client (e.g. "focus on growth", "reduce burden", "peace of mind")
- Any concept that is a unique selling point or key differentiator
- Any concept that appears prominently or is emphasised in the expected answer
- Any concept that directly answers the question asked

Rules for classifying as SUPPORTING:
- Examples, statistics, or specific tool names
- Minor elaborations on a CRITICAL concept already covered

### STEP 2 — Contextual match each concept against the Actual Answer

For each concept, read the ENTIRE actual answer and ask:
"Is this idea genuinely conveyed anywhere, in any form?"

A concept MATCHES if:
- The same idea is expressed using different words or synonyms
- The concept is embedded inside a longer sentence
- The concept is strongly implied by the overall context
- A paraphrase or related term conveys the same meaning

A concept is MISSING if:
- The idea is completely absent — not mentioned, not implied, not paraphrased
- The actual answer only touches a related topic but does not convey the specific idea

Critical paraphrase examples you MUST recognise:
- "Focus on Growth" = "concentrate on their innovations" = "focus on core business" = MATCH
- "Mission-Critical Situations" = "urgent challenges" = "step in when teams fail" = MATCH
- "Algorithm Development" = "advanced algorithm development" = MATCH
- "Study competitors" = "research industry trends and competition" = MATCH
- "MVP misconceptions" = "Minimum Viable Attractive Product" = MATCH

### STEP 3 — Weighted scoring

Use this formula:
- Each CRITICAL concept missed: subtract (6 / total_critical) points from 10
- Each SUPPORTING concept missed: subtract (2 / total_supporting) points from 10
- Minimum score is 0

Then apply quality modifiers:
- +1 if actual answer adds accurate extra value not in expected answer
- -1 if actual answer contains factually wrong information
- -1 if actual answer is very vague with no specific details

Round to nearest whole number. Cap at 10.

### STEP 4 — Output JSON

Return ONLY this JSON with no text before or after:

{{
  "step1_concepts": [
    {{"concept": "concept name", "importance": "CRITICAL or SUPPORTING"}},
    ...
  ],
  "step2_matching": [
    {{"concept": "concept name", "importance": "CRITICAL or SUPPORTING", "matched": true or false, "found_as": "exact phrase or paraphrase found, or null if missing"}},
    ...
  ],
  "step3_scoring": {{
    "total_critical": N,
    "matched_critical": N,
    "missed_critical": N,
    "total_supporting": N,
    "matched_supporting": N,
    "missed_supporting": N,
    "base_score": N,
    "modifiers": N,
    "final_score": N
  }},
  "score": N,
  "label": "FULL or PARTIAL or FAIL",
  "concepts_missing": ["only genuinely missing concepts"],
  "reasoning": "2-3 sentences explaining score based on weighted concept coverage",
  "suggested_improvement": "1-2 sentences on what to add to reach 10/10"
}}

Label rules:
- FULL = score 8 or above
- PARTIAL = score 4 to 7
- FAIL = score 3 or below

---

## INPUTS

Question: {question}

Expected Answer:
{expected}

Actual Answer:
{actual}
"""
    try:
        resp = call_with_retry(
            client, model=MODEL,
            messages=[{"role": "user", "content": prompt}],
            temperature=0.1,
        )
        raw   = resp.choices[0].message.content.strip()
        raw = re.sub(r"<think>.*?</think>", "", raw, flags=re.DOTALL).strip()
        match = re.search(r"\{.*\}", raw, re.DOTALL)
        if match:
            data = _safe_json_loads(match.group())
            label_map = {"FULL": "PASS", "PARTIAL": "PARTIAL", "FAIL": "FAIL"}
            data["result"] = label_map.get(data.get("label", "FAIL"), "FAIL")
            data["key_concepts_expected"] = [c["concept"] for c in data.get("step1_concepts", [])]
            data["concepts_covered"]      = [m["concept"] for m in data.get("step2_matching", []) if m.get("matched")]
            data["missing_info"]          = data.get("concepts_missing", [])
            data["reason"]                = data.get("reasoning", "")
            data["to_reach_10"]           = data.get("suggested_improvement", "")
            scoring        = data.get("step3_scoring", {})
            total_critical = scoring.get("total_critical", 0)
            total_support  = scoring.get("total_supporting", 0)
            total          = total_critical + total_support
            matched        = scoring.get("matched_critical", 0) + scoring.get("matched_supporting", 0)
            data["coverage_percent"] = round(matched / total * 100, 1) if total else 0
            data.setdefault("step1_concepts", [])
            data.setdefault("step2_matching", [])
            data.setdefault("step3_scoring", {})
            data.setdefault("key_concepts_expected", [])
            data.setdefault("concepts_covered", [])
            data.setdefault("missing_info", [])
            data.setdefault("to_reach_10", "")
            return data
    except Exception as e:
        print(f"    ⚠️  LLM judge error: {e}")
    return {
        "result": "FAIL", "reason": "judge failed", "score": 0, "label": "FAIL",
        "missing_info": [], "key_concepts_expected": [], "concepts_covered": [],
        "coverage_percent": 0, "to_reach_10": "",
        "step1_concepts": [], "step2_matching": [], "step3_scoring": {},
    }


# ── Method 3: Cross-Source Coverage ──────────────────────────────────────────

def cross_source_coverage(question: str, actual: str, key_fact_1: str, key_fact_2: str) -> dict:
    prompt = f"""
A chatbot has access to two data sources. This question requires info from BOTH.

Question      : {question}
Bot Answer    : {actual}
Key fact from Source 1: {key_fact_1}
Key fact from Source 2: {key_fact_2}

Does the bot answer mention or incorporate information from BOTH sources?

Return ONLY valid JSON:
{{
  "covers_source1": true,
  "covers_source2": false,
  "coverage_verdict": "BOTH_COVERED",
  "note": "brief note"
}}

coverage_verdict options: "BOTH_COVERED", "SOURCE1_ONLY", "SOURCE2_ONLY", "NEITHER"
"""
    try:
        resp = call_with_retry(
            client, model=MODEL,
            messages=[{"role": "user", "content": prompt}],
            temperature=0.1,
        )
        raw   = resp.choices[0].message.content.strip()
        raw = re.sub(r"<think>.*?</think>", "", raw, flags=re.DOTALL).strip()
        match = re.search(r"\{.*\}", raw, re.DOTALL)
        if match:
            return _safe_json_loads(match.group())
    except Exception as e:
        print(f"⚠️  Coverage check error: {e}")
    return {"covers_source1": False, "covers_source2": False, "coverage_verdict": "NEITHER", "note": "check failed"}


# ── Root cause labeller ───────────────────────────────────────────────────────

def diagnose_root_cause(score_vs_scraped: int, score_vs_chunks: int, chunk_quality_score: int) -> str:
    avg_answer_score = (score_vs_scraped + score_vs_chunks) / 2
    if chunk_quality_score < 6:
        return "chunking_problem"
    if chunk_quality_score >= 8 and avg_answer_score <= 5:
        return "retrieval_problem"
    if avg_answer_score >= 7:
        return "none"
    return "partial_retrieval"


# ── Combined Validator ────────────────────────────────────────────────────────

def validate_single(record: dict) -> dict:
    question = record.get("question", "")
    actual   = record.get("answer", "")
    q_type   = record.get("question_type", "single_source")

    result = dict(record)

    # Generate two expected answers from different sources
    expected_scraped = generate_expected_answer(question, ALL_CHUNKS_SCRAPED,    client=client, model=get_model(strong=True))
    expected_chunks  = generate_expected_answer(question, ALL_CHUNKS_PROCESSED, client=client, model=get_model(strong=True))

    result["expected_answer_scraped"] = expected_scraped
    result["expected_answer_chunks"]  = expected_chunks

    # Score actual answer against scraped expected answer
    judge_vs_scraped = llm_judge(question, expected_scraped, actual)
    result["judge_vs_scraped"]  = judge_vs_scraped
    result["score_vs_scraped"]  = judge_vs_scraped.get("score", 0)
    result["result_vs_scraped"] = judge_vs_scraped.get("result", "FAIL")

    # Score actual answer against chunks expected answer
    judge_vs_chunks = llm_judge(question, expected_chunks, actual)
    result["judge_vs_chunks"]  = judge_vs_chunks
    result["score_vs_chunks"]  = judge_vs_chunks.get("score", 0)
    result["result_vs_chunks"] = judge_vs_chunks.get("result", "FAIL")

    # Score chunk quality: how well do chunks preserve the scraped data?
    # expected_scraped is ground truth; expected_chunks is what pipeline produces
    judge_chunk_quality = llm_judge(question, expected_scraped, expected_chunks)
    result["judge_chunk_quality"]  = judge_chunk_quality
    result["chunk_quality_score"]  = judge_chunk_quality.get("score", 0)
    result["result_chunk_quality"] = judge_chunk_quality.get("result", "FAIL")

    # Diagnose root cause
    result["root_cause"] = diagnose_root_cause(
        result["score_vs_scraped"],
        result["score_vs_chunks"],
        result["chunk_quality_score"],
    )

    # Cross-source coverage (kept for cross_source question type)
    if q_type == "cross_source":
        fact1 = record.get("key_fact_from_source1", "")
        fact2 = record.get("key_fact_from_source2", "")
        result["coverage"] = cross_source_coverage(question, actual, fact1, fact2)
    else:
        result["coverage"] = None

    return result


# ── HTML Report Generator ─────────────────────────────────────────────────────

def score_color(score: int) -> str:
    if score >= 8:
        return "#d4edda"   # green
    if score >= 4:
        return "#fff3cd"   # yellow
    return "#f8d7da"       # red


def result_badge(result: str) -> str:
    colors = {"PASS": "#28a745", "PARTIAL": "#ffc107", "FAIL": "#dc3545"}
    color  = colors.get(result, "#6c757d")
    return f'<span style="background:{color};color:white;padding:2px 8px;border-radius:4px;font-size:0.8em;font-weight:bold;">{result}</span>'


def root_cause_badge(cause: str) -> str:
    labels = {
        "retrieval_problem":  ("Retrieval Problem", "#dc3545"),
        "chunking_problem":   ("Chunking Problem",  "#e83e8c"),
        "partial_retrieval":  ("Partial Retrieval", "#fd7e14"),
        "none":               ("No Issue",          "#28a745"),
    }
    label, color = labels.get(cause, (cause, "#6c757d"))
    return f'<span style="background:{color};color:white;padding:2px 8px;border-radius:4px;font-size:0.8em;font-weight:bold;">{label}</span>'


def generate_html_report(validated: list[dict], summary: dict, output_path: str) -> None:
    rows_html = []
    for i, r in enumerate(validated):
        q    = r.get("question", "")
        act  = r.get("answer", "")
        es   = r.get("expected_answer_scraped", "")
        ec   = r.get("expected_answer_chunks", "")
        svs  = r.get("score_vs_scraped", 0)
        svc  = r.get("score_vs_chunks", 0)
        cqs  = r.get("chunk_quality_score", 0)
        rvs  = r.get("result_vs_scraped", "FAIL")
        rvc  = r.get("result_vs_chunks", "FAIL")
        rcq  = r.get("result_chunk_quality", "FAIL")
        rc   = r.get("root_cause", "")
        qtype = r.get("question_type", "")

        def esc(s: str) -> str:
            return str(s).replace("&", "&amp;").replace("<", "&lt;").replace(">", "&gt;")

        rows_html.append(f"""
        <tr>
          <td style="width:5%;text-align:center;color:#6c757d;font-size:0.8em;">#{i+1}<br><small>{esc(qtype)}</small></td>
          <td style="width:14%;"><strong>{esc(q)}</strong></td>
          <td style="width:14%;">{esc(act)}</td>
          <td style="width:14%;">{esc(es)}</td>
          <td style="width:14%;">{esc(ec)}</td>
          <td style="width:8%;background:{score_color(svs)};text-align:center;">
            <strong>{svs}/10</strong><br>{result_badge(rvs)}
          </td>
          <td style="width:8%;background:{score_color(svc)};text-align:center;">
            <strong>{svc}/10</strong><br>{result_badge(rvc)}
          </td>
          <!-- <td style="width:8%;background:{score_color(cqs)};text-align:center;">
            <strong>{cqs}/10</strong><br>{result_badge(rcq)}
          </td>
          <td style="width:15%;text-align:center;">{root_cause_badge(rc)}</td> -->
        </tr>""")

    total = summary["total"]
    vs    = summary["vs_scraped"]
    vc    = summary["vs_chunks"]
    cq    = summary["chunk_quality"]

    html = f"""<!DOCTYPE html>
<html lang="en">
<head>
  <meta charset="UTF-8">
  <meta name="viewport" content="width=device-width, initial-scale=1.0">
  <title>Validation Report</title>
  <style>
    body {{ font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", sans-serif; margin: 0; padding: 20px; background: #f8f9fa; color: #333; }}
    h1   {{ color: #333; border-bottom: 3px solid #007bff; padding-bottom: 10px; }}
    .summary-grid {{ display: grid; grid-template-columns: repeat(4, 1fr); gap: 15px; margin: 20px 0; }}
    .card {{ background: white; border-radius: 8px; padding: 15px; box-shadow: 0 2px 4px rgba(0,0,0,0.1); }}
    .card h3 {{ margin: 0 0 10px; font-size: 0.9em; color: #666; text-transform: uppercase; letter-spacing: 0.05em; }}
    .card .stat {{ display: flex; justify-content: space-between; margin: 4px 0; font-size: 0.9em; }}
    .pass {{ color: #28a745; font-weight: bold; }}
    .partial {{ color: #ffc107; font-weight: bold; }}
    .fail {{ color: #dc3545; font-weight: bold; }}
    .table-wrapper {{ overflow-x: auto; margin-top: 20px; }}
    table {{ width: 100%; border-collapse: collapse; background: white; border-radius: 8px; overflow: hidden; box-shadow: 0 2px 4px rgba(0,0,0,0.1); }}
    th {{ background: #343a40; color: white; padding: 10px 8px; text-align: left; font-size: 0.85em; white-space: nowrap; }}
    td {{ padding: 10px 8px; border-bottom: 1px solid #dee2e6; font-size: 0.82em; vertical-align: top; word-wrap: break-word; max-width: 200px; }}
    tr:hover td {{ background: #f1f3f5; }}
    tr:last-child td {{ border-bottom: none; }}
    .legend {{ margin: 15px 0; font-size: 0.85em; color: #666; }}
    .legend span {{ display: inline-block; width: 14px; height: 14px; border-radius: 3px; vertical-align: middle; margin-right: 4px; }}
  </style>
</head>
<body>
  <h1>Chatbot Validation Report</h1>

  <div class="summary-grid">
    <div class="card">
      <h3>Total Questions</h3>
      <div style="font-size:2em;font-weight:bold;color:#007bff;">{total}</div>
    </div>
    <div class="card">
      <h3>vs Scraped Data</h3>
      <div class="stat"><span>Passed</span><span class="pass">{vs['passed']}</span></div>
      <div class="stat"><span>Partial</span><span class="partial">{vs['partial']}</span></div>
      <div class="stat"><span>Failed</span><span class="fail">{vs['failed']}</span></div>
    </div>
    <div class="card">
      <h3>vs Chunk Pipeline</h3>
      <div class="stat"><span>Passed</span><span class="pass">{vc['passed']}</span></div>
      <div class="stat"><span>Partial</span><span class="partial">{vc['partial']}</span></div>
      <div class="stat"><span>Failed</span><span class="fail">{vc['failed']}</span></div>
    </div>
    <div class="card">
      <h3>Chunk Quality</h3>
      <div class="stat"><span>Good (≥8)</span><span class="pass">{cq['passed']}</span></div>
      <div class="stat"><span>Partial (4–7)</span><span class="partial">{cq['partial']}</span></div>
      <div class="stat"><span>Poor (≤3)</span><span class="fail">{cq['failed']}</span></div>
    </div>
  </div>

  <div class="legend">
    Score colours: &nbsp;
    <span style="background:#d4edda;"></span> 8–10 (PASS) &nbsp;
    <span style="background:#fff3cd;"></span> 4–7 (PARTIAL) &nbsp;
    <span style="background:#f8d7da;"></span> 0–3 (FAIL)
  </div>

  <div class="table-wrapper">
    <table>
      <thead>
        <tr>
          <th>#</th>
          <th>Question</th>
          <th>Actual Answer (API)</th>
          <th>Expected Answer from Scraped Data</th>
          <th>Expected Answer from Chunks</th>
          <th>Chatbot API score VS Scraped Data</th>
          <th>Chatbot API score VS Chunks</th>
          <!-- <th>Chunk Quality Score</th> -->
          <!-- <th>Root Cause</th> -->
        </tr>
      </thead>
      <tbody>
        {''.join(rows_html)}
      </tbody>
    </table>
  </div>
</body>
</html>"""

    with open(output_path, "w", encoding="utf-8") as f:
        f.write(html)


# ── Main ──────────────────────────────────────────────────────────────────────

def main():
    print("📋 Loading chatbot responses...")
    with open(INPUT_PATH, "r", encoding="utf-8") as f:
        records = json.load(f)
    print(f"   {len(records)} responses to validate\n")

    validated = []
    for i, record in enumerate(records):
        q_type = record.get("question_type", "?")
        print(f"  [{i+1}/{len(records)}] [{q_type}] {record.get('question','')[:55]}...")
        result = validate_single(record)
        validated.append(result)
        print(f"         scraped={result['score_vs_scraped']}/10 ({result['result_vs_scraped']}) | "
              f"chunks={result['score_vs_chunks']}/10 ({result['result_vs_chunks']}) | "
              f"chunk_quality={result['chunk_quality_score']}/10 | "
              f"root_cause={result['root_cause']}")

    # ── Aggregate stats ────────────────────────────────────────────────────
    total = len(validated)

    def count_results(field: str) -> dict:
        return {
            "passed":  sum(1 for r in validated if r.get(field) == "PASS"),
            "partial": sum(1 for r in validated if r.get(field) == "PARTIAL"),
            "failed":  sum(1 for r in validated if r.get(field) == "FAIL"),
        }

    summary = {
        "total":         total,
        "vs_scraped":    count_results("result_vs_scraped"),
        "vs_chunks":     count_results("result_vs_chunks"),
        "chunk_quality": count_results("result_chunk_quality"),
    }

    # ── Save JSON outputs ──────────────────────────────────────────────────
    os.makedirs("data", exist_ok=True)

    with open(OUTPUT_PATH, "w", encoding="utf-8") as f:
        json.dump({"summary": summary, "results": validated}, f, indent=2, ensure_ascii=False)

    with open(SUMMARY_PATH, "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2, ensure_ascii=False)

    # ── Generate HTML report ───────────────────────────────────────────────
    generate_html_report(validated, summary, REPORT_PATH)

    # ── Print summary ──────────────────────────────────────────────────────
    print(f"\n📊 Validation Summary ({total} questions):")
    for label, key in [("vs Scraped", "vs_scraped"), ("vs Chunks", "vs_chunks"), ("Chunk Quality", "chunk_quality")]:
        s = summary[key]
        print(f"   {label:15s}: {s['passed']} pass | {s['partial']} partial | {s['failed']} fail")

    root_causes = {}
    for r in validated:
        rc = r.get("root_cause", "unknown")
        root_causes[rc] = root_causes.get(rc, 0) + 1
    print("\n   Root causes:")
    for rc, count in sorted(root_causes.items()):
        print(f"     {rc:20s}: {count}")

    print(f"\n✅ Results   → {OUTPUT_PATH}")
    print(f"✅ Summary   → {SUMMARY_PATH}")
    print(f"✅ HTML      → {REPORT_PATH}")


if __name__ == "__main__":
    main()
