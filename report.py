"""
report.py
Generates a human-readable HTML report and a machine-readable JSON summary
from validation results.
Outputs: reports/report.html, reports/summary.json
"""

import json
import os
from datetime import datetime

INPUT_PATH   = "data/validation_results.json"
REPORTS_DIR  = "reports"
HTML_OUTPUT  = os.path.join(REPORTS_DIR, "report.html")
JSON_OUTPUT  = os.path.join(REPORTS_DIR, "summary.json")

os.makedirs(REPORTS_DIR, exist_ok=True)


# ── HTML Builder ──────────────────────────────────────────────────────────────

def verdict_badge(verdict: str) -> str:
    colors = {"PASS": "#22c55e", "PARTIAL": "#f59e0b", "FAIL": "#ef4444"}
    color  = colors.get(verdict, "#6b7280")
    return f'<span style="background:{color};color:white;padding:2px 8px;border-radius:12px;font-size:12px;font-weight:bold">{verdict}</span>'


def coverage_badge(verdict: str) -> str:
    colors = {
        "BOTH_COVERED":  "#22c55e",
        "SOURCE1_ONLY":  "#f59e0b",
        "SOURCE2_ONLY":  "#f59e0b",
        "NEITHER":       "#ef4444",
    }
    color = colors.get(verdict, "#6b7280")
    return f'<span style="background:{color};color:white;padding:2px 6px;border-radius:10px;font-size:11px">{verdict}</span>'


def _escape(text: str) -> str:
    """Minimal HTML escaping to prevent XSS and encoding artefacts."""
    return (str(text)
            .replace("&", "&amp;")
            .replace("<", "&lt;")
            .replace(">", "&gt;")
            .replace('"', "&quot;"))


def _concept_breakdown_html(judge: dict) -> str:
    """Build a collapsible concept-by-concept breakdown table."""
    matching = judge.get("step2_matching", [])
    if not matching:
        return ""

    rows = ""
    for m in matching:
        imp      = m.get("importance", "SUPPORTING")
        matched  = m.get("matched", False)
        concept  = _escape(m.get("concept", ""))
        found_as = _escape(m.get("found_as") or "")
        imp_color   = "#ef4444" if imp == "CRITICAL" else "#64748b"
        tick_color  = "#22c55e" if matched else "#ef4444"
        tick        = "&#10003;" if matched else "&#10007;"
        found_cell  = f'<span style="color:#64748b;font-style:italic">{found_as}</span>' if found_as else ""
        rows += (
            f"<tr>"
            f'<td><span style="color:{imp_color};font-weight:600;font-size:10px">{imp}</span></td>'
            f"<td>{concept}</td>"
            f'<td style="color:{tick_color};font-weight:700;text-align:center">{tick}</td>'
            f"<td>{found_cell}</td>"
            f"</tr>"
        )

    scoring = judge.get("step3_scoring", {})
    sc_html = ""
    if scoring:
        tc = scoring.get("total_critical", 0)
        mc = scoring.get("matched_critical", 0)
        ts = scoring.get("total_supporting", 0)
        ms = scoring.get("matched_supporting", 0)
        base = scoring.get("base_score", "?")
        mods = scoring.get("modifiers", 0)
        final = scoring.get("final_score", "?")
        mods_str = f"+{mods}" if isinstance(mods, (int, float)) and mods >= 0 else str(mods)
        sc_html = (
            f'<div style="margin-top:6px;padding:6px 8px;background:#f8fafc;'
            f'border-radius:6px;font-size:11px;color:#475569">'
            f"Critical: {mc}/{tc} &nbsp;|&nbsp; Supporting: {ms}/{ts} &nbsp;|&nbsp; "
            f"Base: {base} &nbsp; Modifiers: {mods_str} &nbsp; Final: {final}/10"
            f"</div>"
        )

    return (
        f'<details style="margin-top:8px">'
        f'<summary style="cursor:pointer;font-size:11px;color:#3b82f6;user-select:none">'
        f"Concept breakdown ({len(matching)} concepts)</summary>"
        f'<table style="margin-top:6px;width:100%;border-collapse:collapse;font-size:11px">'
        f"<tr>"
        f'<th style="background:#f1f5f9;padding:3px 6px;text-align:left">Type</th>'
        f'<th style="background:#f1f5f9;padding:3px 6px;text-align:left">Concept</th>'
        f'<th style="background:#f1f5f9;padding:3px 6px;text-align:center">Match</th>'
        f'<th style="background:#f1f5f9;padding:3px 6px;text-align:left">Found as</th>'
        f"</tr>"
        f"{rows}"
        f"</table>"
        f"{sc_html}"
        f"</details>"
    )


def _score_html(score) -> str:
    try:
        s = int(score)
        color = "#22c55e" if s >= 8 else "#f59e0b" if s >= 5 else "#ef4444"
        return f'<b style="color:{color};font-size:15px">{s}/10</b>'
    except (ValueError, TypeError):
        return "&mdash;"


def _root_cause_badge(cause: str) -> str:
    labels = {
        "retrieval_problem": ("Retrieval Problem", "#ef4444"),
        "chunking_problem":  ("Chunking Problem",  "#e83e8c"),
        "partial_retrieval": ("Partial Retrieval", "#f59e0b"),
        "none":              ("No Issue",          "#22c55e"),
    }
    label, color = labels.get(cause, (cause, "#6b7280"))
    return f'<span style="background:{color};color:white;padding:2px 8px;border-radius:10px;font-size:11px;font-weight:bold">{label}</span>'


def build_html(data: dict) -> str:
    summary = data["summary"]
    results = data["results"]
    now     = datetime.now().strftime("%Y-%m-%d %H:%M:%S")

    total = summary["total"]
    vs    = summary.get("vs_scraped",    {"passed": 0, "partial": 0, "failed": 0})
    vc    = summary.get("vs_chunks",     {"passed": 0, "partial": 0, "failed": 0})
    cq    = summary.get("chunk_quality", {"passed": 0, "partial": 0, "failed": 0})

    # ── Summary cards ─────────────────────────────────────────────────────
    def source_card(title: str, s: dict) -> str:
        total_s = s["passed"] + s["partial"] + s["failed"]
        rate = round(s["passed"] / total_s * 100, 1) if total_s else 0
        rate_color = "#22c55e" if rate >= 80 else "#f59e0b" if rate >= 50 else "#ef4444"
        return f"""
      <div class="card">
        <div class="card-label" style="font-size:11px;font-weight:700;margin-bottom:8px">{title}</div>
        <div style="display:flex;gap:12px;justify-content:center">
          <span class="mini green">{s['passed']} pass</span>
          <span class="mini yellow">{s['partial']} partial</span>
          <span class="mini red">{s['failed']} fail</span>
        </div>
        <div style="font-size:20px;font-weight:700;color:{rate_color};margin-top:6px">{rate}%</div>
      </div>"""

    cards_html = f"""
    <div class="cards">
      <div class="card blue">
        <div class="card-num">{total}</div>
        <div class="card-label">TOTAL QUESTIONS</div>
      </div>
      {source_card("vs Scraped Data", vs)}
      {source_card("vs Chunk Pipeline", vc)}
      {source_card("Chunk Quality", cq)}
    </div>
    """

    # ── Results table ──────────────────────────────────────────────────────
    has_provider = any(r.get("provider") for r in results)

    rows = ""
    for i, r in enumerate(results, 1):
        q_type   = r.get("question_type", "")
        provider = r.get("provider", "")
        actual   = _escape(r.get("answer", ""))
        exp_sc = _escape(r.get("expected_answer_scraped", ""))
        exp_ch = _escape(r.get("expected_answer_chunks", ""))

        judge_vs  = r.get("judge_vs_scraped", {})
        judge_vc  = r.get("judge_vs_chunks", {})
        judge_cq  = r.get("judge_chunk_quality", {})

        svs = r.get("score_vs_scraped", 0)
        svc = r.get("score_vs_chunks", 0)
        cqs = r.get("chunk_quality_score", 0)
        rvs = r.get("result_vs_scraped", "FAIL")
        rvc = r.get("result_vs_chunks", "FAIL")
        rcq = r.get("result_chunk_quality", "FAIL")
        rc  = r.get("root_cause", "")

        cov     = r.get("coverage")
        cov_html = coverage_badge(cov["coverage_verdict"]) if cov else ""

        # Notes: compare actual answer vs chunks expected answer
        reason_vc  = _escape(judge_vc.get("reason", ""))
        missing_vc = judge_vc.get("missing_info", [])
        miss_vc    = ", ".join(_escape(m) for m in missing_vc) if isinstance(missing_vc, list) else ""
        t10_vc     = _escape(judge_vc.get("to_reach_10", ""))
        notes_sc   = reason_vc
        if miss_vc:
            notes_sc += f'<br><i style="color:#ef4444">Missing: {miss_vc}</i>'
        if t10_vc:
            notes_sc += f'<br><span style="color:#3b82f6">To reach 10: {t10_vc}</span>'
        notes_sc += _concept_breakdown_html(judge_vc)

        provider_cell = (
            f'<td style="text-align:center;font-size:11px;font-weight:600;'
            f'color:#7c3aed">{_escape(provider)}</td>'
            if has_provider else ""
        )

        rows += f"""
        <tr>
          <td style="text-align:center;color:#64748b;font-size:11px">{i}<br><span class="src-badge">{q_type}</span></td>
          {provider_cell}
          <td class="q-cell">{_escape(r.get('question',''))}</td>
          <td class="ans-cell actual">{actual}</td>
          <td class="ans-cell expected">{exp_sc}</td>
          <td class="ans-cell" style="background:#eff6ff">{exp_ch}</td>
          <td style="text-align:center">{_score_html(svs)}<br>{verdict_badge(rvs)}</td>
          <td style="text-align:center">{_score_html(svc)}<br>{verdict_badge(rvc)}</td>
          <!-- <td style="text-align:center">{_score_html(cqs)}<br>{verdict_badge(rcq)}</td>
          <td style="text-align:center">{_root_cause_badge(rc)}{('<br>' + cov_html) if cov_html else ''}</td> -->
          <td class="reason">{notes_sc}</td>
        </tr>"""

    html = f"""<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="UTF-8"/>
<title>Chatbot Test Report</title>
<style>
  * {{ box-sizing: border-box; margin: 0; padding: 0; }}
  body {{ font-family: -apple-system, BlinkMacSystemFont, 'Segoe UI', sans-serif;
          background: #f8fafc; color: #1e293b; padding: 24px; }}
  h1   {{ font-size: 24px; margin-bottom: 4px; }}
  .meta {{ color: #64748b; font-size: 13px; margin-bottom: 24px; }}
  .cards {{ display: flex; gap: 16px; margin-bottom: 28px; flex-wrap: wrap; }}
  .card  {{ background: white; border-radius: 12px; padding: 16px 22px;
             box-shadow: 0 1px 4px rgba(0,0,0,.08); min-width: 140px; text-align: center; }}
  .card-num   {{ font-size: 32px; font-weight: 700; }}
  .card-label {{ font-size: 11px; color: #64748b; margin-top: 4px; letter-spacing:.5px; text-transform:uppercase; }}
  .card.blue .card-num {{ color: #3b82f6; }}
  .mini {{ font-size: 11px; font-weight: 600; padding: 2px 6px; border-radius: 8px; }}
  .mini.green  {{ background:#dcfce7; color:#16a34a; }}
  .mini.yellow {{ background:#fef9c3; color:#b45309; }}
  .mini.red    {{ background:#fee2e2; color:#dc2626; }}
  h2 {{ font-size: 16px; margin: 24px 0 10px; color: #334155; }}
  table {{ width: 100%; border-collapse: collapse; background: white;
           border-radius: 10px; overflow: hidden;
           box-shadow: 0 1px 4px rgba(0,0,0,.07); margin-bottom: 28px; }}
  th {{ background: #1e293b; color: white; padding: 10px 12px;
        font-size: 12px; text-align: left; white-space: nowrap; }}
  td {{ padding: 9px 12px; font-size: 13px; border-bottom: 1px solid #f1f5f9;
        vertical-align: top; }}
  tr:last-child td {{ border-bottom: none; }}
  tr:hover td {{ background: #f8fafc; }}
  .q-cell   {{ max-width: 180px; }}
  .src-badge {{ font-size: 11px; color: #3b82f6; white-space: nowrap; }}
  .reason   {{ font-size: 12px; color: #475569; max-width: 240px; }}
  .ans-cell  {{ font-size: 12px; max-width: 180px; white-space: pre-wrap; word-break: break-word; }}
  .expected  {{ background: #f0fdf4; }}
  .actual    {{ background: #fefce8; }}
  details summary::-webkit-details-marker {{ color: #3b82f6; }}
  .legend {{ margin-bottom: 16px; font-size: 12px; color: #64748b; }}
</style>
</head>
<body>
<h1>Chatbot Test Report</h1>
<p class="meta">Generated: {now} &nbsp;|&nbsp; Total questions: {total}</p>

{cards_html}

<div class="legend">
  Score colours: &nbsp;
  <b style="color:#22c55e">8–10</b> = PASS &nbsp;
  <b style="color:#f59e0b">4–7</b> = PARTIAL &nbsp;
  <b style="color:#ef4444">0–3</b> = FAIL
</div>

<h2>Detailed Results</h2>
<table>
  <tr>
    <th>#</th>{"<th>Provider</th>" if has_provider else ""}<th>Question</th><th>Actual Answer (API)</th>
    <th>Expected — Scraped</th><th>Expected — Chunks</th>
    <th>Chatbot API score VS Scraped Data</th><th>Chatbot API score VS Chunks</th>
    <!-- <th>Chunk Quality</th><th>Root Cause</th> --><th>Notes &amp; Concepts</th>
  </tr>
  {rows}
</table>
</body>
</html>"""

    return html


# ── Main ──────────────────────────────────────────────────────────────────────

def main():
    print("\n📋 Loading validation results...")
    with open(INPUT_PATH, "r", encoding="utf-8") as f:
        data = json.load(f)

    # HTML report
    html = build_html(data)
    with open(HTML_OUTPUT, "w", encoding="utf-8") as f:
        f.write(html)
    print(f"✅ HTML report  → {HTML_OUTPUT}")

    # JSON summary
    with open(JSON_OUTPUT, "w", encoding="utf-8") as f:
        json.dump(data["summary"], f, indent=2)
    print(f"✅ JSON summary → {JSON_OUTPUT}")

    s  = data["summary"]
    vs = s.get("vs_scraped", {})
    vc = s.get("vs_chunks", {})
    cq = s.get("chunk_quality", {})
    print(f"\n📊 Final Score: {s['total']} questions")
    print(f"   vs Scraped : {vs.get('passed',0)} pass | {vs.get('partial',0)} partial | {vs.get('failed',0)} fail")
    print(f"   vs Chunks  : {vc.get('passed',0)} pass | {vc.get('partial',0)} partial | {vc.get('failed',0)} fail")
    print(f"   Chunk Quality: {cq.get('passed',0)} pass | {cq.get('partial',0)} partial | {cq.get('failed',0)} fail")


if __name__ == "__main__":
    main()
